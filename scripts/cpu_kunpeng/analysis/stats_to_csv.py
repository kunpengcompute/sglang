# Copyright 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

# Usage:
#   Mode 1 (merge): stats_to_csv.py <profiler_dir_or_jsonl> <tp_rank>
#     Merges sglang_graph_pp*_dp*_tp<tp_rank>.jsonl into
#     sglang_graph_tp<tp_rank>_<YYYYMMDDHHMM>.csv (written to the current
#     working directory), with per-stage reference sections appended.
#     Filtered output adds an _auto / _r<R> / _mixed suffix to the name.
#   Mode 2 (legacy): stats_to_csv.py <in.jsonl> <out.csv> [batch_size]
#     Converts a single profile jsonl into stats csv.
#   Both modes merge ops carrying a shape suffix (e.g. igemm@M16N3584K7168)
#   into a single row (igemm). --split-shapes with NO argument keeps every
#   shape as its own row; with arguments it splits only the selected ops:
#     --split-shapes kv                 # just the KV / SDMA swap ops
#     --split-shapes gemm allgather     # GEMM family + allgather
#   Arguments are named groups (_SHAPE_SPLIT_GROUPS) or literal substrings of
#   the op's base name; groups may overlap and an unknown name is used as-is.
#   Whole forward runs are filtered per (mode, batch_size) group only when
#   enabled with --run-outlier (default method: adaptive median +- k*MAD,
#   k=3.5, at most 10% dropped). --run-outlier-ratio R switches the global
#   fallback to a fixed ratio, and --run-filter MODE[@BS]=R|off|auto
#   overrides individual groups. Without these flags nothing is dropped.
#   Prefill modes (EXTEND/MIXED/SPLIT_PREFILL) are never filtered unless
#   explicitly overridden with --run-filter: a prefill request is split into
#   several chunk forwards whose cost trends with the prefix length, and with
#   MTP the same EXTEND group also mixes target prefill with draft
#   prefill-extend, so dropping individual chunks is biased.
#   A (forward_mode, batch_size) group holding several captured graphs (e.g.
#   MTP target prefill vs draft prefill-extend) is split per graph by its
#   op-name signature into separate groups labelled EXTEND[target] /
#   EXTEND[draft].

import argparse
import bisect
import glob
import json
import os
import re
import statistics
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from itertools import zip_longest

_decoder = json.JSONDecoder()


def parse_line_objs(line):
    # Recover complete JSON objects from a possibly corrupted line
    # (truncated fragments or concatenated objects without newlines),
    # skipping unparseable bytes.
    idx, n = 0, len(line)
    while idx < n:

        while idx < n and line[idx] in " \t\r\n":
            idx += 1
        if idx >= n:
            break
        try:
            obj, end = _decoder.raw_decode(line, idx)
        except json.JSONDecodeError:
            nxt = line.find("{", idx + 1)
            idx = n if nxt == -1 else nxt
            continue
        # Skip decoded JSON scalars (e.g. truncated lines holding only a
        # number) — only dict records are profile events.
        if isinstance(obj, dict):
            yield obj
        idx = end


def compute_stats(durs, num_runs):
    durs.sort()
    total_us = sum(durs)
    # With MTP, the number of occurrences of an op per run may vary,
    # so len(durs) is not guaranteed to be divisible by num_runs.
    # Report the average count per run instead.
    return {
        "count": len(durs) / num_runs,
        "min_us": durs[0],
        "max_us": durs[-1],
        "avg_us": total_us / len(durs),
        "total_ms": total_us / num_runs / 1000.0,
    }


# Named op groups for --split-shapes. Each entry is a tuple of substrings
# matched against an op's BASE name (the part before the "@" shape suffix);
# a bare token that is not a known group is used as a literal pattern.
# The grouping is arbitrary and human-defined: ops may belong to several
# groups, and overlapping groups are intentional (e.g. "gemm" is the broad
# family that also contains "igemm" and "bgemm").
_SHAPE_SPLIT_GROUPS = {
    "kv": (
        "set_kv_buffer",
        "kupl_sdma_kv_swapin",
        "kupl_sdma_set_kv_buffer",
        "kupl_sdma_wait_all",
    ),
    "sdma": ("kupl_sdma_",),
    "gemm": ("gemm",),
    "igemm": ("igemm",),
    "bgemm": ("bgemm",),
    "allgather": ("allgather",),
    "alltoall": ("alltoall",),
    "allreduce": ("allreduce",),
    "moe": ("moe_",),
    "norm": ("rmsnorm", "layernorm"),
    "attn": ("flash_mla", "paged_mqa", "dsa_topk"),
    # Qwen3.8 Qwen backend graph operators (gdn/gqa/conv/qkv/rope/norm/...).
    "qwen": ("qwen_",),
}


class ShapeSplitPolicy:
    """Which ops keep their ``@shape`` suffix as a separate stats row.

    Three states, matching ``--split-shapes``:
      - absent flag      -> ``ShapeSplitPolicy()``        (merge every shape)
      - bare ``--split-shapes``  -> ``(split_all=True)``  (split every shape)
      - ``--split-shapes X Y``   -> ``patterns=(...)``    (split only matches)
    """

    __slots__ = ("split_all", "patterns")

    def __init__(self, split_all=False, patterns=()):
        self.split_all = split_all
        self.patterns = tuple(patterns)

    def __bool__(self):
        return self.split_all or bool(self.patterns)

    def keeps_shape(self, base_name):
        """True if *base_name* should stay split from its shape suffix."""
        if self.split_all:
            return True
        return any(pattern in base_name for pattern in self.patterns)

    def describe(self):
        if self.split_all:
            return "all ops"
        if not self.patterns:
            return "no ops (shapes merged)"
        return ", ".join(self.patterns)


def _as_split_policy(split_shapes):
    """Accept a bool (legacy callers) or an already-built policy."""
    if isinstance(split_shapes, ShapeSplitPolicy):
        return split_shapes
    return ShapeSplitPolicy(split_all=bool(split_shapes))


def _norm_op_name(name, split_shapes):
    # Ops may carry a shape suffix from their call-site profile_name
    # (e.g. "igemm@M16N3584K7168"); merge shapes into one row unless the
    # policy selects this op for splitting.
    base, sep, _ = name.partition("@")
    if not sep:
        return name
    return name if _as_split_policy(split_shapes).keeps_shape(base) else base


def _make_norm_fn(split_shapes):
    """Bind the policy once so the per-op hot loop skips the bool/policy
    normalization that :func:`_norm_op_name` would redo for every record."""
    policy = _as_split_policy(split_shapes)

    def norm(name):
        base, sep, _ = name.partition("@")
        if not sep:
            return name
        return name if policy.keeps_shape(base) else base

    return norm


def to_csv(
    input_path,
    output_path,
    bs_filter=None,
    split_shapes=False,
    filter_enabled=False,
    run_outlier_ratio=None,
    run_filters=None,
    run_keep=None,
):
    # Pool ALL runs per (forward_mode, batch_size) across the whole file via
    # load_stage_file + merge_stats. The same key may appear in several
    # non-contiguous segments (e.g. DECODE and DRAFT_EXTEND alternate); the
    # old per-segment implementation keyed op_stats/op_order by (mode, bs),
    # so later segments silently overwrote earlier ones with the same key.
    # merge_stats also drops each graph's first (warmup) run.
    group_order, groups = load_stage_file(input_path, split_shapes, run_keep)
    filter_log = []
    results = merge_stats(
        [(group_order, groups)],
        filter_enabled=filter_enabled,
        run_outlier_ratio=run_outlier_ratio,
        run_filters=run_filters,
        filter_log=filter_log,
    )
    output_path = _with_filter_suffix(
        output_path,
        {key for key, _, _ in results},
        filter_enabled,
        run_outlier_ratio,
        run_filters,
    )
    print(f"[info] wrote stats to {output_path}")

    with open(output_path, "w") as f:
        for (mode, batch_size), order, stats in results:
            # Optional filter: only keep groups matching a given batch size
            if bs_filter is not None and batch_size != bs_filter:
                continue
            title = (
                f"{mode} (batch_size={batch_size})" if batch_size is not None else mode
            )
            f.write(f"## {title}\n")
            f.write(",count,min_us,max_us,avg_us,total_ms,percent\n")
            total_ms = 0
            for name in order:
                s = stats[name]
                f.write(
                    f"{name},{s['count']:.1f},{s['min_us']:.1f},{s['max_us']:.1f},"
                    f"{s['avg_us']:.1f},{s['total_ms']:.3f},{s['percent']:.1f}%\n"
                )
                total_ms += s["total_ms"]
            f.write(f"total,,,,,{total_ms:.3f},100.0%\n")
            f.write("\n")

    _write_filter_log(output_path, filter_log)


def _run_graph_signature(run):
    """Op-name sequence identifying the captured graph a run came from.

    ``(forward_mode, batch_size)`` does not identify a graph.  With MTP the
    target prefill and the attached draft prefill-extend are both ordinary
    ``EXTEND`` batches with the same batch size, but they are different
    captured graphs (the draft has one full-attention layer; the target has
    the GDN layers and ``qwen_gdn_prefill``).  Warmup must be dropped per
    graph, otherwise the first target prefill can be discarded as the
    draft prefill-extend's warmup run.
    """
    return tuple(name for name, _ in run)


def _graph_tag(mode, sig, idx, used):
    """Display label for one captured graph inside a multi-graph group."""
    if mode in PREFILL_MODES:
        # Target prefill runs the GDN layers; the draft prefill-extend only
        # has its single full-attention layer.
        tag = "target" if any(n.startswith("qwen_gdn_prefill") for n in sig) else "draft"
    else:
        tag = f"g{idx + 1}"
    if tag in used:
        n = 2
        while f"{tag}#{n}" in used:
            n += 1
        tag = f"{tag}#{n}"
    used.add(tag)
    return tag


def load_stage_file(path, split_shapes=False, run_keep=None):
    """Parse one profile jsonl into per-group run lists.

    Returns (group_order, groups):
      group_order: first-appearance order of the group keys
      groups: {key: [run, ...]}, run = [(op_name, dur_us), ...]
      run_keep: optional callable(meta_dict) -> bool. Metas returning False are
                dropped together with their ops (used by --running to keep only
                forwards whose real #running-req matches).

    Runs are keyed by (forward_mode, batch_size); when that group holds
    several captured graphs (MTP records target prefill and draft
    prefill-extend both as EXTEND/bs1), the runs are clustered by their
    op-name signature (_run_graph_signature) and each graph gets its own
    key ``f"{mode}[{tag}]"`` (EXTEND[target] / EXTEND[draft]).  Single-graph
    groups keep the plain (mode, bs) key.
    """
    raw_runs = []  # [(mode, bs, sig, run), ...] in appearance order
    cur_key = None
    cur_run = None
    norm = _make_norm_fn(split_shapes)

    def close_run():
        # Keep empty runs too so run counts stay aligned across stages.
        if cur_run is not None and cur_key is not None:
            raw_runs.append((cur_key[0], cur_key[1], _run_graph_signature(cur_run), cur_run))

    for line in open(path):
        for obj in parse_line_objs(line):
            if obj.get("_type") == "meta":
                close_run()
                cur_key = (obj.get("forward_mode", "unknown"), obj.get("batch_size"))
                if run_keep is not None and not run_keep(obj):
                    cur_run = None
                    continue
                cur_run = []
            elif obj.get("_type") == "op" and cur_run is not None:
                cur_run.append((norm(obj["name"]), obj["dur_ns"] / 1000.0))
    close_run()

    # Cluster each (mode, bs) group by graph signature; only groups holding
    # more than one graph are split into labelled keys.
    sigs_by_group = {}
    for mode, bs, sig, _ in raw_runs:
        sigs_by_group.setdefault((mode, bs), {})
        if sig not in sigs_by_group[(mode, bs)]:
            sigs_by_group[(mode, bs)][sig] = len(sigs_by_group[(mode, bs)])
    sig_tags = {}
    multi = set()
    for (mode, bs), sig_index in sigs_by_group.items():
        if len(sig_index) < 2:
            continue
        multi.add((mode, bs))
        used = set()
        for sig, idx in sig_index.items():
            sig_tags[(mode, bs, sig)] = _graph_tag(mode, sig, idx, used)

    group_order = []
    groups = {}
    seen_keys = set()
    for mode, bs, sig, run in raw_runs:
        key = (mode, bs)
        if key in multi:
            key = (f"{mode}[{sig_tags[(mode, bs, sig)]}]", bs)
        if key not in seen_keys:
            seen_keys.add(key)
            group_order.append(key)
        groups.setdefault(key, []).append(run)
    return group_order, groups


def _run_totals(stage_runs):
    """Sum every op's duration for each forward run, across all stages.

    A run's total is summed over every stage (pp0, pp1, ...) so that an
    outlier round is dropped as a whole: all operators lose exactly the
    same rounds, and no layer keeps a partially filtered sample set.
    """
    n_runs = max((len(runs) for runs in stage_runs), default=0)
    totals = [
        sum(dur for runs in stage_runs if idx < len(runs) for _, dur in runs[idx])
        for idx in range(n_runs)
    ]
    return totals


def _pick_runs(totals, ratio):
    """Select run indices within median *- (1 +- ratio).

    Returns (keep, dropped, median). Falls back to keeping everything when
    nothing survives the filter.
    """
    n_runs = len(totals)
    if not totals:
        return set(), [], 0.0
    median_us = statistics.median(totals)
    if median_us <= 0:
        return set(range(n_runs)), [], median_us
    lo = median_us / (1.0 + ratio)
    hi = median_us * (1.0 + ratio)
    keep = {idx for idx, total in enumerate(totals) if lo <= total <= hi}
    if not keep:
        return set(range(n_runs)), [], median_us
    dropped = [idx for idx in range(n_runs) if idx not in keep]
    return keep, dropped, median_us


# Output order of forward modes within one batch-size block: prefill first,
# then the MTP target verify, the draft extend and finally the draft decode
# steps.  Unknown modes keep their first-appearance order after these.
_MODE_ORDER = {
    "EXTEND": 0,
    "MIXED": 1,
    "TARGET_VERIFY": 2,
    "DRAFT_EXTEND": 3,
    "DRAFT_EXTEND_V2": 4,
    "decode": 5,
    "DECODE": 5,
}


def _bs_sort_key(key):
    """Order groups by batch size ascending, then by forward-mode order
    (prefill -> TARGET_VERIFY -> DRAFT_EXTEND -> decode; groups without a
    batch size last)."""
    bs = key[1]
    mode = key[0]
    # Multi-graph groups carry a label suffix, e.g. "EXTEND[target]".
    base_mode = mode.partition("[")[0] if isinstance(mode, str) else mode
    mode_rank = _MODE_ORDER.get(base_mode, len(_MODE_ORDER) + 1)
    return (bs is None, bs if bs is not None else 0, mode_rank)


# Adaptive run filter: keep runs within median +- k * 1.4826 * MAD, where MAD
# is measured on the group's own run totals. This scales with the group's
# inherent jitter, unlike a fixed ratio (a noisy 5 ms decode group would lose
# ~40% of its runs at R=0.1). Dropped runs are capped so a heavy tail cannot
# wipe out a large share of the samples.
AUTO_MAD_K = 3.5
AUTO_MAX_DROP_FRAC = 0.1
# Fallback ratio used when MAD is zero (more than half the runs are identical).
AUTO_FALLBACK_RATIO = 0.1
# Prefill modes skipped by whole-run outlier filtering by default: a prefill
# request is split into several chunk forwards whose cost trends with the
# prefix length (and MTP records target prefill and draft prefill-extend under
# the same EXTEND group), so dropping individual chunks is biased.  An
# explicit --run-filter MODE=B|auto still enables filtering for them.
PREFILL_MODES = frozenset({"EXTEND", "MIXED", "SPLIT_PREFILL"})
# Decode-side modes (decode / TARGET_VERIFY / DRAFT_EXTEND ...) keep the
# original per-round filtering behavior.


def _pick_runs_mad(totals, k=AUTO_MAD_K, max_drop_frac=AUTO_MAX_DROP_FRAC):
    """Select run indices within median +- k * 1.4826 * MAD.

    Returns (keep, dropped, median, lo, hi). When the MAD is zero the fixed
    AUTO_FALLBACK_RATIO rule is used instead.
    """
    n_runs = len(totals)
    if not totals:
        return set(), [], 0.0, 0.0, 0.0
    median_us = statistics.median(totals)
    mad = statistics.median(abs(t - median_us) for t in totals)
    sigma = 1.4826 * mad
    if sigma <= 0 or median_us <= 0:
        keep, dropped, median_us = _pick_runs(totals, AUTO_FALLBACK_RATIO)
        lo = median_us / (1.0 + AUTO_FALLBACK_RATIO)
        hi = median_us * (1.0 + AUTO_FALLBACK_RATIO)
        return keep, dropped, median_us, lo, hi
    lo, hi = median_us - k * sigma, median_us + k * sigma
    keep = {idx for idx, total in enumerate(totals) if lo <= total <= hi}
    if not keep:
        return set(range(n_runs)), [], median_us, lo, hi
    dropped = [idx for idx in range(n_runs) if idx not in keep]
    cap = max(1, int(n_runs * max_drop_frac)) if n_runs > 1 else 0
    if len(dropped) > cap:
        # Keep the dropped runs closest to the median, so only the runs that
        # deviate the most from the group median are actually discarded.
        by_dev = sorted(dropped, key=lambda idx: abs(totals[idx] - median_us))
        kept_back = set(by_dev[: len(by_dev) - cap])
        keep |= kept_back
        dropped = [idx for idx in dropped if idx not in kept_back]
    return keep, dropped, median_us, lo, hi


def _parse_run_filters(specs):
    """Parse --run-filter MODE[@BS]=R|off|auto into {(mode, bs): value}."""
    filters = {}
    for spec in specs or []:
        lhs, sep, rhs = spec.partition("=")
        if not sep or not lhs:
            raise ValueError(
                f"invalid --run-filter {spec!r}: expected MODE[@BS]=R|off|auto"
            )
        mode, _, bs_text = lhs.partition("@")
        bs = int(bs_text) if bs_text else None
        value = rhs.strip().lower()
        if value in ("off", "auto"):
            filters[(mode, bs)] = value
        else:
            filters[(mode, bs)] = float(value)
    return filters


def _resolve_filter(key, filter_enabled, run_outlier_ratio, run_filters):
    """Per-group filter: exact (mode, bs) > mode-only > global R > adaptive.

    Groups only filter when filtering is enabled (--run-outlier, or an
    explicit global ratio / per-group rule); otherwise every group is "off".
    When enabled without a ratio, the adaptive MAD rule applies.
    """
    mode, bs = key
    # Multi-graph groups carry a label suffix, e.g. "EXTEND[target]".
    base_mode = mode.partition("[")[0] if isinstance(mode, str) else mode
    for probe in ((mode, bs), (mode, None), (base_mode, bs), (base_mode, None)):
        if probe in run_filters:
            return run_filters[probe]
    if not filter_enabled:
        return "off"
    if base_mode in PREFILL_MODES:
        return "off"
    return run_outlier_ratio if run_outlier_ratio is not None else "auto"


def _filter_suffix(keys, filter_enabled, run_outlier_ratio, run_filters):
    """Filename suffix describing the filter applied across all groups.

    No suffix when every group is unfiltered ("off"); "_auto" when all use
    the adaptive rule; "_r<R>" when one fixed ratio applies everywhere;
    "_mixed" otherwise (per-group overrides).
    """
    policies = {
        _resolve_filter(key, filter_enabled, run_outlier_ratio, run_filters)
        for key in keys
    }
    if not policies or policies == {"off"}:
        return ""
    if policies == {"auto"}:
        return "_auto"
    if len(policies) == 1:
        ratio = next(iter(policies))
        if isinstance(ratio, float):
            return f"_r{ratio:g}"
    return "_mixed"


def _with_filter_suffix(output_path, keys, filter_enabled, run_outlier_ratio, run_filters):
    """Insert the filter suffix before the file extension, e.g.
    sglang_graph_tp0_202611091435_auto.csv."""
    suffix = _filter_suffix(keys, filter_enabled, run_outlier_ratio, run_filters)
    if not suffix:
        return output_path
    root, ext = os.path.splitext(output_path)
    return f"{root}{suffix}{ext}"


def _write_filter_log(output_path, lines):
    """Write dropped-run details next to the csv as <stem>_filter.log."""
    if not lines:
        return
    log_path = os.path.splitext(output_path)[0] + "_filter.log"
    with open(log_path, "w") as f:
        f.write(f"# run filter log {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        for line in lines:
            f.write(line + "\n")
    print(f"[info] filter details written to {log_path}")


def _print_dispersion(key, totals, policy="auto"):
    """Report run-total spread so the user can choose a filter ratio."""
    n_runs = len(totals)
    if n_runs == 0:
        return
    median_us = statistics.median(totals)
    if median_us <= 0:
        return
    ordered = sorted(totals)

    def dev(us):
        return (us - median_us) / median_us * 100.0

    def fmt(us):
        return f"{us / 1000.0:.2f}ms({dev(us):+.1f}%)"

    p90 = ordered[min(n_runs - 1, int(n_runs * 0.9))]
    p99 = ordered[min(n_runs - 1, int(n_runs * 0.99))]
    print(
        f"[disp] {key[0]} bs={key[1]}: runs={n_runs} "
        f"median={median_us / 1000.0:.2f}ms min={fmt(ordered[0])} "
        f"p90={fmt(p90)} p99={fmt(p99)} max={fmt(ordered[-1])}"
    )
    buckets = []
    for r in (0.1, 0.2, 0.3, 0.5):
        cnt = sum(
            1
            for t in totals
            if not (median_us / (1.0 + r) <= t <= median_us * (1.0 + r))
        )
        buckets.append(f"R={r:.2f}:{cnt}/{n_runs}({cnt * 100.0 / n_runs:.0f}%)")
    _, auto_dropped, _, auto_lo, auto_hi = _pick_runs_mad(totals)
    buckets.append(
        f"auto:{len(auto_dropped)}/{n_runs}"
        f"({len(auto_dropped) * 100.0 / n_runs:.0f}%)"
    )
    buckets.append(f"filter:{policy}")
    print("[disp]   " + "  ".join(buckets))
    # The MAD window is symmetric around the median, so with a right-skewed
    # spread its low bound can land below the fastest run (and the high bound
    # above the slowest). Show the effective window clipped to the data range
    # and mark inactive bounds explicitly.
    eff_lo = max(auto_lo, ordered[0])
    eff_hi = min(auto_hi, ordered[-1])
    notes = []
    if auto_lo < ordered[0]:
        notes.append(f"lo {auto_lo / 1000.0:.2f}ms below data min, inactive")
    if auto_hi > ordered[-1]:
        notes.append(f"hi {auto_hi / 1000.0:.2f}ms above data max, inactive")
    note = f"; {', '.join(notes)}" if notes else ""
    print(
        f"[disp]   auto window {eff_lo / 1000.0:.2f}~{eff_hi / 1000.0:.2f}ms "
        f"(median +- {AUTO_MAD_K}*MAD = {auto_lo / 1000.0:.2f}~"
        f"{auto_hi / 1000.0:.2f}ms, drop cap {AUTO_MAX_DROP_FRAC:.0%}{note})"
    )


def merge_stats(
    stages,
    run_outlier_ratio=None,
    report_dispersion=True,
    run_filters=None,
    filter_log=None,
    filter_enabled=False,
):
    """Merge per-stage {(mode, bs): [run, ...]} into per-op stats.

    stages: list of (group_order, groups) in stage (pp) order. Runs of the
    same (mode, bs) group are paired by appearance order across stages;
    the first run of each captured graph per stage is warmup and dropped.
    A (mode, bs) group can hold several graphs (e.g. MTP target prefill and
    draft prefill-extend are both EXTEND with the same batch size).

    filter_enabled: master switch. When False nothing is dropped (groups
    report "off"); when True each group filters with the adaptive MAD rule
    unless overridden by run_outlier_ratio / run_filters.

    run_outlier_ratio: optional global fallback ratio (e.g. 0.3 = +-30%
    from the group median). Only applies when filter_enabled is True.

    run_filters: per-group overrides from --run-filter, mapping
    (mode, bs_or_None) to a ratio, "off" (never filter) or "auto". An exact
    (mode, bs) entry wins over a mode-only entry, which wins over the global
    ratio.

    report_dispersion: print the run-total spread for the merged table.
    Per-stage reference sections pass False so the report is emitted once.

    filter_log: optional list; per-group dropped-run details are appended to
    it instead of being printed. The caller writes it to a log file.
    """
    run_filters = run_filters or {}
    key_stages = {}
    key_order = []
    for group_order, groups in stages:
        for key in group_order:
            if key not in key_stages:
                key_stages[key] = []
                key_order.append(key)
            key_stages[key].append(groups.get(key, []))

    # Group by batch size so the dispersion report (and any other consumer)
    # lists bs8 groups first, then bs16, etc.
    key_order.sort(key=_bs_sort_key)

    results = []
    last_disp_bs = None
    for key in key_order:
        # Drop the first (warmup) run of each graph in this group per stage.
        # A single group can contain several captured graphs (e.g. MTP's
        # target prefill and draft prefill-extend are both EXTEND/bs1); a
        # run that is the only occurrence of its graph is real data, not
        # another graph's warmup.
        trimmed = []
        for runs in key_stages[key]:
            sigs = [_run_graph_signature(run) for run in runs]
            counts = {}
            for sig in sigs:
                counts[sig] = counts.get(sig, 0) + 1
            seen = set()
            kept = []
            for run, sig in zip(runs, sigs):
                if sig not in seen:
                    seen.add(sig)
                    if counts[sig] > 1:
                        continue
                kept.append(run)
            trimmed.append(kept)
        n_runs = max((len(runs) for runs in trimmed), default=0)
        ratio = _resolve_filter(
            key, filter_enabled, run_outlier_ratio, run_filters
        )
        policy = (
            "off"
            if ratio == "off"
            else "auto"
            if ratio == "auto"
            else f"R={ratio:.2f}"
        )
        if report_dispersion:
            if last_disp_bs is not None and key[1] != last_disp_bs:
                print()
            last_disp_bs = key[1]
            _print_dispersion(key, _run_totals(trimmed), policy)

        if ratio == "off":
            pass
        elif any(len(runs) != n_runs for runs in trimmed):
            # Stages no longer pair up one-to-one; indexing runs across
            # stages would drop unrelated rounds, so skip the filter.
            print(
                "[warn] uneven run counts across stages "
                f"({[len(r) for r in trimmed]}); skipping run outlier filter "
                f"for {key[0]} bs={key[1]}"
            )
        else:
            totals = _run_totals(trimmed)
            if ratio == "auto":
                keep, dropped, median_us, lo, hi = _pick_runs_mad(totals)
                rule = (
                    f"auto (MAD k={AUTO_MAD_K}, window "
                    f"{lo / 1000.0:.2f}~{hi / 1000.0:.2f} ms)"
                )
            else:
                keep, dropped, median_us = _pick_runs(totals, ratio)
                rule = f"R={ratio:.2f}"
            if dropped:
                # Dropped-run details are noisy; keep stdout to the [disp]
                # summary and send the index list to the filter log file.
                if filter_log is not None:
                    filter_log.append(
                        f"{key[0]} bs={key[1]}: {rule}, "
                        f"median={median_us / 1000.0:.2f}ms, "
                        f"dropped={len(dropped)}/{n_runs}, idx={dropped}"
                    )
                trimmed = [
                    [run for idx, run in enumerate(runs) if idx in keep]
                    for runs in trimmed
                ]
        num_runs = max(len(runs) for runs in trimmed)
        pooled = defaultdict(list)
        seen = set()
        order = []
        for runs in trimmed:
            for run in runs:
                for name, dur in run:
                    pooled[name].append(dur)
                    if name not in seen:
                        seen.add(name)
                        order.append(name)
        stats = {}
        for name, durs in pooled.items():
            stats[name] = compute_stats(durs, num_runs)
        total_all_ms = sum(s["total_ms"] for s in stats.values())
        for name, s in stats.items():
            s["percent"] = (
                (s["total_ms"] / total_all_ms * 100) if total_all_ms > 0 else 0.0
            )
        results.append((key, order, stats))
    return results


def _pp_sort_key(path):
    m = re.search(r"_pp(\d+)_dp", path)
    return int(m.group(1)) if m else -1


def build_section_lines(mode, batch_size, order, stats):
    """Render one (mode, bs) stats table as a list of CSV lines. Every line
    is padded to the table's 7-column width (title line included) so that
    side-by-side tables line up in fixed columns."""
    title = f"{mode} (batch_size={batch_size})" if batch_size is not None else mode
    lines = [f"## {title}" + "," * 6, ",count,min_us,max_us,avg_us,total_ms,percent"]
    total_ms = 0
    for name in order:
        s = stats[name]
        lines.append(
            f"{name},{s['count']:.1f},{s['min_us']:.1f},{s['max_us']:.1f},"
            f"{s['avg_us']:.1f},{s['total_ms']:.3f},{s['percent']:.1f}%"
        )
        total_ms += s["total_ms"]
    lines.append(f"total,,,,,{total_ms:.3f},100.0%")
    return lines


def _mode_rows(results):
    """Lay out (key, order, stats) sections side by side for comparison:
    one row per forward mode with ALL its batch sizes ascending in that
    row's columns (e.g. tv: bs8|bs16|bs24|bs32 in a single row)."""
    modes = []
    by_mode = {}
    for key, order, stats in results:
        if key[0] not in by_mode:
            by_mode[key[0]] = []
            modes.append(key[0])
        by_mode[key[0]].append((key, order, stats))
    rows = []
    for mode in modes:
        groups = sorted(
            by_mode[mode],
            key=lambda r: (r[0][1] is None, r[0][1] if r[0][1] is not None else 0),
        )
        rows.append([build_section_lines(mode, k[1], o, s) for k, o, s in groups])
    return rows


def write_table_rows(f, rows):
    """Write rows of tables side by side, separated by an empty column;
    shorter tables are padded with blank fields."""
    sep = ",,"
    for tables in rows:
        for line_group in zip_longest(*tables, fillvalue=""):
            f.write(sep.join(line_group) + "\n")
        f.write("\n")


def merge_to_csv(
    path,
    rank,
    split_shapes=False,
    with_sources=True,
    filter_enabled=False,
    run_outlier_ratio=None,
    run_filters=None,
    run_keep=None,
):
    """Merge per-stage profile files into a side-by-side stats csv."""
    profiler_dir = (
        path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    )
    files = sorted(
        glob.glob(
            os.path.join(profiler_dir, f"sglang_graph_pp*_dp*_tp{rank}.jsonl")
        ),
        key=_pp_sort_key,
    )
    if not files:
        legacy = os.path.join(profiler_dir, f"sglang_graph_rank{rank}.jsonl")
        if os.path.exists(legacy):
            files = [legacy]
            print(
                f"[warn] no sglang_graph_pp*_dp*_tp{rank}.jsonl found; falling back "
                f"to legacy {legacy} (may contain draft-only or mixed data)"
            )
        else:
            raise FileNotFoundError(
                f"no profile files for rank {rank} under {profiler_dir}"
            )

    stages = []
    for file_path in files:
        group_order, groups = load_stage_file(file_path, split_shapes, run_keep)
        stages.append((group_order, groups))

    # Write the summary CSV to the current working directory instead of the
    # (possibly remote/shared) profiler dir holding the jsonl files. The
    # filename carries the filter policy so filtered and unfiltered outputs
    # stay distinguishable (_auto / _r<R> / _mixed; none when unfiltered).
    output_path = _with_filter_suffix(
        f"sglang_graph_tp{rank}_{datetime.now():%Y%m%d%H%M}.csv",
        {key for group_order, _ in stages for key in group_order},
        filter_enabled,
        run_outlier_ratio,
        run_filters,
    )
    filter_log = []
    with open(output_path, "w") as f:
        # Merged stats: runs of the same (mode, bs) group paired across
        # stages (pp0 + pp1) so per-layer op counts cover all layers.
        write_table_rows(
            f,
            _mode_rows(
                merge_stats(
                    stages,
                    run_outlier_ratio,
                    run_filters=run_filters,
                    filter_log=filter_log,
                    filter_enabled=filter_enabled,
                )
            ),
        )

        # Per-stage converted stats as reference: what each stage's jsonl
        # yields on its own, labeled by source file. DRAFT_EXTEND (MTP
        # draft) groups are already covered by the merged summary above,
        # so skip them here to avoid repeating that data.
        if with_sources:
            for file_path, (group_order, groups) in zip(files, stages):
                f.write(f"## source: {os.path.basename(file_path)}\n")
                kept_order = [k for k in group_order if k[0] != "DRAFT_EXTEND"]
                kept_groups = {
                    k: v for k, v in groups.items() if k[0] != "DRAFT_EXTEND"
                }
                write_table_rows(
                    f,
                    _mode_rows(
                        merge_stats(
                            [(kept_order, kept_groups)],
                            run_outlier_ratio,
                            report_dispersion=False,
                            run_filters=run_filters,
                            filter_enabled=filter_enabled,
                        )
                    ),
                )

    print(f"Wrote merged stats from {len(files)} file(s) to {output_path}")
    _write_filter_log(output_path, filter_log)


def _parse_split_shapes(values, parser=None):
    """Build a :class:`ShapeSplitPolicy` from the --split-shapes arguments.

    ``None``        -> flag absent, merge every shape.
    ``[]``          -> bare flag, split every shape.
    ``[a, b, ...]`` -> split only ops matching any named group or literal
                       substring; unknown names are taken literally.
    """
    if values is None:
        return ShapeSplitPolicy()
    if not values:
        return ShapeSplitPolicy(split_all=True)
    patterns = []
    for value in values:
        group = _SHAPE_SPLIT_GROUPS.get(value)
        if group is None:
            if not value.strip():
                message = "--split-shapes: empty group name"
                if parser is not None:
                    parser.error(message)
                raise ValueError(message)
            # Not a known group: treat it as a literal substring so ad-hoc
            # drill-downs (e.g. --split-shapes paged_mqa) still work.
            patterns.append(value)
        else:
            patterns.extend(group)
    # De-duplicate, keeping the user's order for a stable echo.
    seen = set()
    ordered = [p for p in patterns if not (p in seen or seen.add(p))]
    return ShapeSplitPolicy(patterns=ordered)


def _load_running_timeline(log_path, tz_hours=8.0):
    """Parse a decode rank log into a sorted [(epoch_ns, running_req), ...].

    Log timestamps are naive local time; ``tz_hours`` fixes their offset
    (default +8, the cluster's CST) so they compare with the profile meta's
    epoch-ns ``ts_ns``.
    """
    tz = timezone(timedelta(hours=tz_hours))
    ts_re = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3})")
    run_re = re.compile(r"\] Decode batch, #running-req: (\d+)")
    out = []
    for line in open(log_path, errors="ignore"):
        m = ts_re.match(line)
        if not m:
            continue
        r = run_re.search(line)
        if not r:
            continue
        dt = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=tz)
        out.append((int(dt.timestamp() * 1e9), int(r.group(1))))
    out.sort()
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Convert Kunpeng graph profile jsonl(s) into stats csv. "
        "Mode 1: <profiler_dir_or_jsonl> <tp_rank> merges "
        "sglang_graph_pp*_dp*_tp<tp_rank>.jsonl into "
        "sglang_graph_tp<tp_rank>_<YYYYMMDDHHMM>.csv in the current directory. "
        "Mode 2: <in.jsonl> <out.csv> [batch_size] converts a single jsonl."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        metavar="ARG",
        help="mode 1: <profiler_dir_or_jsonl> <tp_rank>; "
        "mode 2: <in.jsonl> <out.csv> [batch_size]",
    )
    parser.add_argument(
        "--split-shapes",
        nargs="*",
        default=None,
        metavar="GROUP",
        help="keep ops with a shape suffix (e.g. igemm@M16N3584K7168) as "
        "separate rows. With NO argument every op is split. With arguments "
        "only matching ops are split; each argument is a named group or a "
        "substring of the op's base name. Named groups: "
        + ", ".join(sorted(_SHAPE_SPLIT_GROUPS))
        + ". Groups may overlap (e.g. 'gemm' also covers igemm/bgemm). "
        "Examples: --split-shapes kv | --split-shapes gemm allgather",
    )
    parser.add_argument(
        "--no-sources",
        action="store_true",
        help="skip the per-stage '## source:' reference sections in mode 1 "
        "(only the merged stats are written)",
    )
    parser.add_argument(
        "--run-outlier",
        action="store_true",
        help="enable whole-run outlier filtering for decode-side groups; with "
        "no other filter option every group uses the adaptive median+-k*MAD "
        "rule (k=3.5, at most 10%% of runs dropped). Prefill groups "
        "(EXTEND/MIXED/SPLIT_PREFILL) are left unfiltered unless overridden "
        "with --run-filter; pass MODE=auto/off to change that. Without this "
        "flag (or --run-outlier-ratio / --run-filter) nothing is dropped.",
    )
    parser.add_argument(
        "--run-outlier-ratio",
        type=float,
        default=None,
        metavar="R",
        help="enable filtering with a global fallback ratio: drop whole "
        "forward runs whose total time (summed over all stages) deviates "
        "from the group median by more than R, e.g. 0.3 = +-30%%. Groups "
        "overridden by --run-filter keep their own rule.",
    )
    parser.add_argument(
        "--run-filter",
        action="append",
        default=None,
        metavar="MODE[@BS]=R|off|auto",
        help="per-group run filter override, repeatable; e.g. "
        "'TARGET_VERIFY@8=0.5', 'decode=off', 'DRAFT_EXTEND=auto'. An exact "
        "MODE@BS entry wins over a MODE-only entry, which wins over "
        "--run-outlier-ratio. 'off' disables filtering for that group.",
    )
    parser.add_argument(
        "--running-log",
        default=None,
        metavar="LOG",
        help="decode rank log (pp0_dp0_tp0_*.log) used to recover the real "
        "#running-req of each forward; required by --running",
    )
    parser.add_argument(
        "--running",
        type=int,
        default=None,
        metavar="N",
        help="keep only runs whose real #running-req == N (read from "
        "--running-log). Needed because the profile jsonl only records the "
        "padded graph batch shape (bs is padded up to 8), so low-load and "
        "saturated forwards look identical.",
    )
    parser.add_argument(
        "--running-tol-ms",
        type=float,
        default=3000.0,
        help="max delay (ms) between a meta ts and the log line written when "
        "that forward finishes (default: 3000)",
    )
    parser.add_argument(
        "--log-tz-hours",
        type=float,
        default=8.0,
        help="timezone offset of the decode log's naive timestamps "
        "(default: 8 = CST)",
    )
    ns = parser.parse_args()
    inputs = ns.inputs
    # nargs="*" greedy-absorbs positional args when --split-shapes precedes
    # them, so a path/number landing in the group list is a swallowed
    # positional, not a user typo. Diagnose that before the generic
    # "missing inputs" error, which would otherwise hide the real cause.
    if ns.split_shapes:
        swallowed = [
            value
            for value in ns.split_shapes
            if "/" in value or "\\" in value or value.lstrip("-").isdigit()
        ]
        if swallowed:
            parser.error(
                "--split-shapes consumed positional argument(s) "
                f"{swallowed}; it takes an open-ended GROUP list, so pass it "
                "AFTER the positional arguments "
                "(e.g. '<dir> 0 --split-shapes kv') "
                "or give it explicit groups."
            )
    if not inputs:
        parser.error(
            "expected either <profiler_dir_or_jsonl> <tp_rank> "
            "or <in.jsonl> <out.csv> [batch_size]"
        )
    split_shapes = _parse_split_shapes(ns.split_shapes, parser)
    if split_shapes:
        print(f"[info] shape splitting: {split_shapes.describe()}")
    with_sources = not ns.no_sources
    run_outlier_ratio = ns.run_outlier_ratio
    try:
        run_filters = _parse_run_filters(ns.run_filter)
    except ValueError as exc:
        parser.error(str(exc))
    filter_enabled = (
        ns.run_outlier or run_outlier_ratio is not None or bool(run_filters)
    )

    # Optional real-load filter: the profile jsonl only holds the graph's
    # padded batch shape (bs is always padded up to 8), so the real
    # #running-req must come from the decode rank log. Each meta's ts_ns is
    # matched to the first 'Decode batch' line at/after it (the log line is
    # written when that forward finishes).
    run_keep = None
    run_match = None
    if ns.running is not None:
        if not ns.running_log:
            parser.error("--running requires --running-log <decode rank log>")
        timeline = _load_running_timeline(ns.running_log, ns.log_tz_hours)
        if not timeline:
            parser.error(f"no 'Decode batch' lines parsed from {ns.running_log}")
        times = [t for t, _ in timeline]
        tol_ns = int(ns.running_tol_ms * 1e6)
        want = ns.running
        run_match = {"total": 0, "matched": 0, "kept": 0}

        def run_keep(meta):
            ts = meta.get("ts_ns")
            run_match["total"] += 1
            if ts is None:
                return False
            i = bisect.bisect_left(times, ts)
            if i >= len(times) or times[i] - ts > tol_ns:
                return False
            run_match["matched"] += 1
            if timeline[i][1] == want:
                run_match["kept"] += 1
                return True
            return False

    if len(inputs) == 2 and inputs[1].lstrip("-").isdigit():
        merge_to_csv(
            inputs[0],
            int(inputs[1]),
            split_shapes=split_shapes,
            with_sources=with_sources,
            filter_enabled=filter_enabled,
            run_outlier_ratio=run_outlier_ratio,
            run_filters=run_filters,
            run_keep=run_keep,
        )
    elif 2 <= len(inputs) <= 3:
        to_csv(
            inputs[0],
            inputs[1],
            int(inputs[2]) if len(inputs) > 2 else None,
            split_shapes=split_shapes,
            filter_enabled=filter_enabled,
            run_outlier_ratio=run_outlier_ratio,
            run_filters=run_filters,
            run_keep=run_keep,
        )
    else:
        parser.error(
            "expected either <profiler_dir_or_jsonl> <tp_rank> "
            "or <in.jsonl> <out.csv> [batch_size]"
        )

    if run_match is not None:
        total = run_match["total"]
        pct = 100.0 * run_match["matched"] / total if total else 0.0
        print(
            f"[running] meta runs={total} matched_to_log={run_match['matched']} "
            f"({pct:.1f}%) kept(#running-req=={ns.running})={run_match['kept']}"
        )
        if pct < 90:
            print(
                "[running][warn] only {:.1f}% of runs matched the decode log; the "
                "log is throttled/incomplete, so the filter is unreliable. "
                "Raise decode_log_interval coverage or record running_reqs in the "
                "profile meta instead.".format(pct)
            )


if __name__ == "__main__":
    main()
