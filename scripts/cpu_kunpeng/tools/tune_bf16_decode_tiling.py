#!/usr/bin/env python3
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
"""Decode-stage bf16 packed-GEMM tiling autotuner for Kunpeng.

For every decode GEMM shape (N, K) this script:

  1. enumerates every (tile_n, tile_k) pair that splits the GEMM into exactly
     --workers tasks (default 32, one per core), matching the runtime default
     heuristic in csrc/cpu/cpu_kunpeng/matmul/tiling.cpp:
         N % tile_n == 0, K % tile_k == 0,
         tile_n >= 32, tile_n % 4 == 0, tile_k % 4 == 0,
         (N / tile_n) * (K / tile_k) == workers
  2. benchmarks bf16_packed_gemm_kunpeng -- the decode bottleneck -- for each
     M in --ms, and sums the medians to score the candidate; the A pack that
     precedes it is timed and reported separately but is not part of the score,
  3. flushes L2/L3 before every timed call.  A decode GEMM is DRAM bandwidth
     bound, so a candidate must not win by keeping its weight cache-resident
     across iterations; in DP serving 32 threads and many replicas share the
     caches, so the cold-cache latency is the one that matters.  The flush
     follows kutacc's own benchmark convention (test/flash_mla/cache_flush.h:
     a 10 MiB per-thread read pass, scaled up when L2/L3 is larger) and runs on
     the KuTACC thread pool (cache_flush_kunpeng).  This matters: flushing with
     torch/OpenMP leaves the KuPL workers asleep, and their wake-up latency
     lands inside the next timed call (~200us on a 28us kernel), which both
     inflates the absolute numbers and reorders the candidates,
  4. writes the winning candidate per (N, K) as a plan CSV in the
     GEMM_TILING_PLAN_FILE format: is_prefill,gemm_type,n,k,tile_n,tile_k

Runtime setup (done by this script before torch is imported, same contract as
test/srt/cpu_kunpeng/cpp_op_bench/tools/bench_common.py:setup_runtime_env):
  * KUPL_EXECUTOR_BACKEND=pthread, KUPL_EXECUTOR_COUNT=33,
    KUTACC_ASYNC_LAUNCH=1 -- kutacc parallel_for runs on the KuPL executor
    pool, not on torch/OMP threads, and the 33rd executor is the async
    launcher, so the GEMM computes on 32 threads (--cpus overrides the count);
  * the process is pinned to exactly that many CPUs: kupl_parallel_for_check
    rejects a worker request whose affinity does not match the pool size, and
    the failure mode is a silently skipped parallel_for with zeroed output.

Usage (pin to the NUMA node of one serving rank, like production does):

  numactl -N 0 -m 0 python tune_bf16_decode_tiling.py \\
      --model-path /path/to/Qwen3-0.6B-GPTQ-Int8 \\
      --ms 1,2,4,8,16 --cpus 33 --hbw --out gemm_tiling_decode.csv

  # or benchmark explicit "m,n,k" triples (grouped by n,k)
  python tune_bf16_decode_tiling.py --shapes "1,6144,1024;1,1024,3072"

Then launch with:

  GEMM_TILING_PLAN_FILE=$PWD/gemm_tiling_decode.csv GEMM_TILING_STAGE=0 ...

Notes:
  * requires a build that exposes bf16_packed_gemm_tiled_kunpeng
    (sgl-kernel/csrc/cpu/cpu_kunpeng/matmul/bgemm.cpp);
  * both A and the weight are packed with (tile_n, tile_k), so the tuned plan
    only takes effect after the model-load path re-packs the weights;
  * the CSV only carries decode rows; when the same process also serves
    prefill, merge them with the default plan file
    (scripts/cpu_kunpeng/configs/gemm_32_tiling.csv);
  * --hbw puts the weight and its packed copy in the HBM pool of the node
    paired with the pinned CPUs (node + 16).  The pool is auto-sized from the
    free 2 MiB huge pages of that node and --hbw degrades to DDR weights with
    a warning when they do not fit (raise nr_hugepages on that node to use it);
  * the dense LM-head fast path (bf16_lm_head.py) needs a full-K plan with
    exactly 32 output tasks (tile_k == K, N // tile_n == 32); a different
    lm_head winner silently drops logits onto the slower logical-weight mm,
    so pass --skip-names lm_head to keep the existing full-K entry.
"""

import argparse
import csv
import json
import os
import statistics
import sys
import time

# ---------------------------------------------------------------------------
# KuPL executor environment -- must be set before torch/sgl_kernel load.
# ---------------------------------------------------------------------------
_PINNED_AFFINITY = frozenset()
_ORIGINAL_AFFINITY = frozenset()


def _prescan_cpus(argv):
    for index, arg in enumerate(argv):
        if arg == "--cpus" and index + 1 < len(argv):
            return int(argv[index + 1])
        if arg.startswith("--cpus="):
            return int(arg.split("=", 1)[1])
    return 0


def _prescan_flag(argv, flag):
    return any(arg == flag or arg.startswith(flag + "=") for arg in argv)


def setup_runtime_env(cpus=0, hbw=False):
    """Mirror cpp_op_bench's setup_runtime_env for standalone runs."""
    os.environ.setdefault("KUPL_EXECUTOR_BACKEND", "pthread")
    os.environ.setdefault("KUPL_EXECUTOR_COUNT", "33")
    os.environ.setdefault("KUTACC_ASYNC_LAUNCH", "1")
    if hbw:
        # hbw_allocator_kunpeng mmaps with MAP_HUGETLB|MAP_POPULATE first and
        # mbinds afterwards; under `numactl -m <ddr-node>` that populates the
        # pool from the DDR node's (empty) hugetlb pool and fails with ENOMEM.
        # Binding the policy to the HBM node before the mmap is what the
        # deployment config (config.example.sh) does too.
        os.environ.setdefault("SGLANG_KUNPENG_HBW_BIND_BEFORE_MMAP", "1")
    if cpus:
        os.environ["KUPL_EXECUTOR_COUNT"] = str(cpus)
        os.environ.setdefault("OMP_NUM_THREADS", str(cpus))
    global _PINNED_AFFINITY, _ORIGINAL_AFFINITY
    try:
        count = int(os.environ.get("KUPL_EXECUTOR_COUNT", "0"))
        available = sorted(os.sched_getaffinity(0))
    except (ValueError, AttributeError):
        return
    _ORIGINAL_AFFINITY = frozenset(available)
    if 0 < count < len(available):
        os.sched_setaffinity(0, available[:count])
    _PINNED_AFFINITY = frozenset(os.sched_getaffinity(0))


def repin_cpus():
    """KuPL leaves the caller on one executor core; undo it before torch runs."""
    if not _PINNED_AFFINITY:
        return
    try:
        if os.sched_getaffinity(0) != _PINNED_AFFINITY:
            os.sched_setaffinity(0, _PINNED_AFFINITY)
    except AttributeError:
        pass


def compute_threads():
    """GEMM worker count: executors minus the async launcher."""
    try:
        count = int(os.environ.get("KUPL_EXECUTOR_COUNT", "33"))
    except ValueError:
        return 32
    async_launch = os.environ.get("KUTACC_ASYNC_LAUNCH", "1") != "0"
    return max(count - 1, 1) if async_launch else count


# ---------------------------------------------------------------------------
# HBW (high bandwidth memory) pool
# ---------------------------------------------------------------------------
def expand_cpulist(text):
    cpus = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low, high = part.split("-", 1)
            cpus.update(range(int(low), int(high) + 1))
        else:
            cpus.add(int(part))
    return cpus


def hbm_node_free_mb():
    """Free 2 MiB huge pages (in MiB) on the HBM node paired with this CPU node.

    hbw_allocator_kunpeng maps the pool on ``numa_node_of_cpu(sched_getcpu())
    + 16`` with MAP_HUGETLB, so the page count that matters is the one of that
    HBM node (the same check the Qwen launcher does before starting a rank).

    Returns (free_mb, hbm_node); free_mb is -1 when sysfs cannot be read, in
    which case the caller should still attempt the allocation and let the
    allocator fail if the pages are really missing.  hbm_node falls back to
    DEFAULT_HBM_NODE (the CPU-node-0 pairing) when the CPU->node mapping is
    not visible, e.g. inside a container with a trimmed /sys.
    """
    cpu = None
    try:
        cpu = os.sched_getcpu()
    except AttributeError:
        pass
    cpu_node = None
    if cpu is not None and cpu >= 0:
        try:
            for entry in os.listdir("/sys/devices/system/node"):
                if not entry.startswith("node") or not entry[4:].isdigit():
                    continue
                path = os.path.join("/sys/devices/system/node", entry, "cpulist")
                with open(path, "r", encoding="utf-8") as f:
                    if cpu in expand_cpulist(f.read()):
                        cpu_node = int(entry[4:])
                        break
        except OSError:
            cpu_node = None
    if cpu_node is None:
        return -1, DEFAULT_HBM_NODE
    hbm_node = cpu_node + 16
    path = (
        f"/sys/devices/system/node/node{hbm_node}"
        "/hugepages/hugepages-2048kB/free_hugepages"
    )
    try:
        with open(path, "r", encoding="utf-8") as f:
            return int(f.read().strip()) * 2, hbm_node
    except (OSError, ValueError):
        return -1, hbm_node


def numa_maps_nodes(addr):
    """{node: page_count} of the VMA containing addr, from /proc/self/numa_maps.

    Works without any /sys NUMA metadata, which is what containers with a
    trimmed sysfs expose. Returns None when /proc is unavailable.
    """
    try:
        with open("/proc/self/numa_maps", "r", encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return None
    vma = None
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        try:
            start = int(fields[0], 16)
        except ValueError:
            continue
        if start <= addr and (vma is None or start > vma[0]):
            vma = (start, fields)
    if vma is None:
        return None
    nodes = {}
    for field in vma[1]:
        if not field.startswith("N") or "=" not in field:
            continue
        node, pages = field[1:].split("=", 1)
        if node.isdigit():
            nodes[int(node)] = int(pages)
    return nodes


def verify_hbw_placement(pool, hbm_node, pool_mb):
    """Report (and check) the NUMA node the pool pages were actually mapped on."""
    tensor = getattr(pool, "_base_tensor", None)
    if tensor is None:
        print(f"HBW pool: {pool_mb} MiB (placement unverified)")
        return True
    nodes = numa_maps_nodes(tensor.data_ptr())
    if nodes is None:
        print(f"HBW pool: {pool_mb} MiB asked for node {hbm_node} (numa_maps unreadable)")
        return True
    on_hbm = nodes.get(hbm_node, 0)
    elsewhere = {n: p for n, p in nodes.items() if n != hbm_node and p}
    if on_hbm <= 0:
        print(
            f"WARN: HBW pool pages are NOT on node {hbm_node} "
            f"(numa_maps={nodes}); weights are effectively DDR"
        )
        return False
    suffix = f", also {elsewhere}" if elsewhere else ""
    print(f"HBW pool: {pool_mb} MiB on node {hbm_node} (verified by numa_maps{suffix})")
    return True


def create_hbw_pool(requested_mb, needed_mb):
    """Pool for --hbw; shrinks to the free huge pages and degrades to DDR."""
    free_mb, hbm_node = hbm_node_free_mb()
    pool_mb = requested_mb or needed_mb
    if free_mb < 0:
        print(
            f"NOTE: no /sys NUMA metadata for node {hbm_node} "
            f"(trimmed sysfs); trying a {pool_mb} MiB pool and verifying the "
            "placement afterwards"
        )
    elif pool_mb > free_mb:
        if needed_mb <= free_mb:
            print(
                f"NOTE: requested HBW pool {pool_mb} MiB exceeds the {free_mb} MiB "
                f"of free huge pages on node {hbm_node}; shrinking to {needed_mb} MiB"
            )
            pool_mb = needed_mb
        else:
            print(
                f"WARN: HBM node {hbm_node} has {free_mb} MiB free 2 MiB huge pages, "
                f"the largest shape needs {needed_mb} MiB of pool; "
                "--hbw disabled (DDR weights). Check "
                f"/sys/devices/system/node/node{hbm_node}/hugepages/"
                "hugepages-2048kB/nr_hugepages"
            )
            return None
    try:
        from sglang.srt.hardware_backend.cpu_kunpeng.allocator.kunpeng_hbw_allocator import (
            KunpengHBWPool,
        )
    except ImportError as exc:
        print(f"WARN: sglang HBW allocator not importable ({exc}); --hbw disabled")
        return None
    try:
        pool = KunpengHBWPool.get_instance(pool_size_bytes=pool_mb * 1024 * 1024)
    except (RuntimeError, OSError) as exc:
        print(
            f"WARN: HBW pool allocation failed ({exc}); using DDR weights. "
            f"Check free huge pages on node {hbm_node} "
            f"(/sys/devices/system/node/node{hbm_node}/hugepages/"
            "hugepages-2048kB/free_hugepages) and nr_hugepages there"
        )
        return None
    if not verify_hbw_placement(pool, hbm_node, pool_mb):
        print("WARN: --hbw disabled because the pool did not land on the HBM node")
        return None
    return pool


setup_runtime_env(
    _prescan_cpus(sys.argv[1:]), _prescan_flag(sys.argv[1:], "--hbw")
)

import torch  # noqa: E402  (must follow the KuPL env setup)

try:
    import sgl_kernel  # noqa: E402,F401  (registers torch.ops.sgl_kernel)
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        f"cannot import sgl_kernel ({exc}); run inside the built Kunpeng environment"
    )

REQUIRED_OPS = ("bf16_gemm_pack_kunpeng", "bf16_packed_gemm_tiled_kunpeng")


def _has_op(name):
    try:
        getattr(torch.ops.sgl_kernel, name)
        return True
    except AttributeError:
        return False


# Preferred flush path: the same KuPL executor pool as the GEMM. Without it the
# fallback (torch/OpenMP sum) leaves the KuPL workers asleep and their wake-up
# latency lands inside the next timed call (~200us on a 28us kernel).
_HAS_FLUSH_OP = _has_op("cache_flush_kunpeng")

# Mirror csrc/cpu/cpu_kunpeng/matmul/tiling.cpp (kDefaultMinTileN / kDefaultAlign).
DEFAULT_MIN_TILE_N = 32
DEFAULT_ALIGN = 4

# hbw_allocator_kunpeng maps the pool on numa_node_of_cpu(cpu) + 16; when the
# CPU -> node mapping is not visible in /sys, assume the usual node-0 pairing.
DEFAULT_HBM_NODE = 16

# Candidate outputs further than this (relative Frobenius error vs a bf16
# torch.mm reference) are treated as broken layouts and skipped.
MAX_REL_ERR = 5e-2


def check_ops():
    missing = []
    for name in REQUIRED_OPS:
        try:
            getattr(torch.ops.sgl_kernel, name)
        except AttributeError:
            missing.append(name)
    if missing:
        raise SystemExit(
            "sgl_kernel build is missing "
            + ", ".join(missing)
            + "; rebuild sgl-kernel from this tree first"
        )


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive int, got {text}")
    return value


# ---------------------------------------------------------------------------
# shape / candidate enumeration
# ---------------------------------------------------------------------------
def divisors(x, align):
    return [d for d in range(align, x + 1, align) if x % d == 0]


def enumerate_candidates(n, k, workers, align, min_tile_n):
    """All (tile_n, tile_k) splits of N x K into ``workers`` GEMM tasks."""
    tile_ks = divisors(k, align)
    candidates = []
    for tile_n in divisors(n, align):
        if tile_n < min_tile_n:
            continue
        split_n = n // tile_n
        if split_n > workers:
            continue
        for tile_k in tile_ks:
            if split_n * (k // tile_k) == workers:
                candidates.append((tile_n, tile_k))
    return candidates


def shapes_from_config(model_path, tp_size):
    """Decode GEMM shapes of a dense HF model, sharded like one TP rank."""
    with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if "text_config" in cfg:
        cfg = cfg["text_config"]

    hidden = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg.get("num_key_value_heads", heads)
    head_dim = cfg.get("head_dim") or hidden // heads

    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    shapes = [
        ("qkv_proj", (q_dim + 2 * kv_dim) // tp_size, hidden),
        ("o_proj", hidden, q_dim // tp_size),
        ("gate_up_proj", 2 * inter // tp_size, hidden),
        ("down_proj", hidden, inter // tp_size),
    ]
    # lm_head is intentionally not tuned: the dense fast path (bf16_lm_head.py)
    # only accepts a full-K plan with exactly 32 output tasks, so the runtime
    # heuristic already yields the only usable tiling.
    return shapes


def parse_shapes(text):
    """'m,n,k;...' -> { (n, k): sorted set of m }, preserving first-seen order."""
    grouped = {}
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(",") if p.strip()]
        if len(parts) != 3:
            raise SystemExit(f"bad --shapes entry {item!r}, expected m,n,k")
        m, n, k = (int(p) for p in parts)
        grouped.setdefault((n, k), set()).add(m)
    if not grouped:
        raise SystemExit("--shapes is empty")
    return [(f"N{n}K{k}", n, k, sorted(ms)) for (n, k), ms in grouped.items()]


# ---------------------------------------------------------------------------
# L2/L3 flush
# ---------------------------------------------------------------------------
def parse_cache_size(text):
    text = text.strip()
    scale = {"K": 1024, "M": 1024**2, "G": 1024**3}
    if text and text[-1].upper() in scale:
        return int(text[:-1]) * scale[text[-1].upper()]
    return int(text)


def detect_cache_sizes():
    """(per-core L2 bytes, shared L3 bytes) from cpu0 sysfs; (0, 0) if absent."""
    base = "/sys/devices/system/cpu/cpu0/cache"
    l2 = l3 = 0
    try:
        for entry in os.listdir(base):
            if not entry.startswith("index"):
                continue
            path = os.path.join(base, entry)
            with open(os.path.join(path, "level"), "r", encoding="utf-8") as f:
                level = int(f.read().strip())
            with open(os.path.join(path, "size"), "r", encoding="utf-8") as f:
                size = parse_cache_size(f.read())
            if level == 2:
                l2 = max(l2, size)
            elif level >= 3:
                l3 = max(l3, size)
    except OSError:
        return 0, 0
    return l2, l3


def make_flush_buffer(flush_mb, threads, l2, l3):
    """A read pass over this buffer evicts every core's L2 and the shared L3.

    Defaults to 10 MiB per thread, the per-thread size kutacc's own benchmark
    uses (test/flash_mla/cache_flush.h), and grows with the detected caches.
    """
    if flush_mb:
        flush_bytes = flush_mb * 1024 * 1024
    else:
        flush_bytes = max(
            10 * 1024 * 1024 * threads,
            2 * (threads * l2 + l3),
            64 * 1024 * 1024,
        )
    buf = torch.empty(flush_bytes, dtype=torch.uint8)
    buf.random_()
    return buf


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------
def flush_caches(buf):
    if _HAS_FLUSH_OP:
        # Same pool as the GEMM, mirroring kutacc's CacheFlush; the caller's
        # own affinity does not matter because the pool threads are pinned.
        torch.ops.sgl_kernel.cache_flush_kunpeng(buf)
        return
    # KuPL leaves the caller pinned to one executor core after each GEMM, so a
    # later torch read pass would be narrowed to that core; restore the mask.
    repin_cpus()
    buf.sum()


def time_calls(fn, iters, warmup, flush_buf):
    """Median single-call latency (us) with the caches flushed before each call."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        flush_caches(flush_buf)  # evict L2/L3 right before the timed call
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e3)
    return statistics.median(samples)


def bench_candidate(m, n, k, tile_n, tile_k, tensors, iters, warmup, flush_buf):
    """(pack_us, gemm_us) for one tiling; the GEMM is the score, pack is setup.

    bf16_packed_gemm_kunpeng is the decode bottleneck: it streams the whole
    (n, k) weight every step, while packing A touches only m*k elements.  The
    ranking therefore uses the GEMM alone; the pack median is reported only so
    a tile_k that makes packing pathological does not go unnoticed.
    """
    a, packed_a, packed_w, out = tensors

    blocks_in_k = k // tile_k
    ws_elems = blocks_in_k * n * m + 1024 if blocks_in_k > 1 else 1
    workspace = torch.empty(ws_elems, dtype=torch.bfloat16)

    def pack():
        torch.ops.sgl_kernel.bf16_gemm_pack_kunpeng(a, packed_a, m, tile_k)

    def gemm():
        torch.ops.sgl_kernel.bf16_packed_gemm_tiled_kunpeng(
            packed_a, packed_w, out, workspace, m, tile_n, tile_k
        )

    pack()
    gemm()  # warm both before anything is timed

    pack_us = time_calls(pack, max(3, iters // 4), warmup, flush_buf)
    pack()  # restore the packed A the timed GEMM reads
    gemm_us = time_calls(gemm, iters, warmup, flush_buf)
    return pack_us, gemm_us


def rel_error(out, ref):
    diff = (out.float() - ref.float()).norm()
    denom = ref.float().norm().clamp_min(1e-6)
    return (diff / denom).item()


def print_table(results, ms):
    """Per-M medians plus the score (gemm_sum = sum over the --ms list)."""
    head = f"  {'tile_n':>8} {'tile_k':>8} {'split':>11} {'gemm_sum':>9}"
    head += "".join(f" {'m=' + str(m):>10}" for m in ms)
    head += f" {'pack_sum':>8} {'GB/s':>7} {'rel_err':>8}"
    print(head)
    for row in results:
        split = f"{row['split_n']}x{row['split_k']}"
        fill = "" if row["valid"] else "  SKIP(bad layout)"
        line = (
            f"  {row['tile_n']:>8} {row['tile_k']:>8} {split:>11}"
            f" {row['gemm_us']:>9.2f}"
        )
        line += "".join(f" {row['per_m'][m]:>10.2f}" for m in ms)
        line += f" {row['pack_us']:>8.2f} {row['gbps']:>7.1f} {row['rel_err']:>8.2e}{fill}"
        print(line)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--model-path", help="HF checkpoint dir (config.json) to derive shapes from")
    src.add_argument("--shapes", help='explicit m,n,k triples, e.g. "1,6144,1024;1,1024,3072"')
    parser.add_argument("--tp-size", type=positive_int, default=1, help="shard N/K like one rank")
    parser.add_argument("--ms", default="1,2,4,8,16", help="decode batch sizes to optimize over")
    parser.add_argument(
        "--cpus",
        type=positive_int,
        default=0,
        help="KuPL executor count and pinned core count (0 = KUPL_EXECUTOR_COUNT, else 33)",
    )
    parser.add_argument(
        "--workers",
        type=positive_int,
        default=0,
        help=(
            "GEMM tasks to split N x K into "
            "(0 = KuPL compute threads, i.e. executors minus launcher)"
        ),
    )
    parser.add_argument(
        "--threads",
        type=positive_int,
        default=0,
        help="torch intra-op threads for the cache flush / reference (0 = worker count)",
    )
    parser.add_argument(
        "--cpu-set",
        default="",
        help="exact CPU list to pin (e.g. '0-16,21-36'), default: first <cpus> CPUs",
    )
    parser.add_argument("--align", type=positive_int, default=DEFAULT_ALIGN, help="tile alignment")
    parser.add_argument(
        "--min-tile-n", type=positive_int, default=DEFAULT_MIN_TILE_N, help="tile_n lower bound"
    )
    parser.add_argument(
        "--iters", type=positive_int, default=20, help="timed iterations per candidate"
    )
    parser.add_argument("--warmup", type=positive_int, default=3)
    parser.add_argument(
        "--flush-mb",
        type=positive_int,
        default=0,
        help="cache flush buffer size in MiB (0 = 10 MiB/thread, kutacc's convention)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--prefill-m",
        type=positive_int,
        default=4096,
        help="prefill chunk size used to estimate the K-split workspace warning",
    )
    parser.add_argument(
        "--skip-names", default="", help="comma separated shape names to skip (e.g. lm_head)"
    )
    parser.add_argument("--out", default="gemm_tiling_decode.csv", help="plan CSV to write")
    parser.add_argument(
        "--hbw",
        action="store_true",
        help="place the weights in the Kunpeng HBW pool, like serving does",
    )
    parser.add_argument(
        "--hbw-pool-mb",
        type=positive_int,
        default=0,
        help="HBW pool size for --hbw (0 = fit the largest shape, capped by free huge pages)",
    )
    args = parser.parse_args()

    check_ops()
    cpus = args.cpus or int(os.environ.get("KUPL_EXECUTOR_COUNT", "0") or 0)
    if args.cpu_set:
        # Serving pins the scheduler to its own mask (e.g. {0-16, 21-36}); use
        # the same set here instead of "first N CPUs of the node" to keep the
        # core placement identical.
        pinned = expand_cpulist(args.cpu_set)
        if not pinned:
            raise SystemExit(f"bad --cpu-set {args.cpu_set!r}")
        if not hasattr(os, "sched_setaffinity"):
            raise SystemExit("--cpu-set requires Linux affinity APIs")
        # Validate against the mask we inherited (numactl / taskset), not the
        # already-narrowed startup pin.
        missing = pinned - _ORIGINAL_AFFINITY
        if missing:
            raise SystemExit(f"--cpu-set CPUs outside the current mask: {sorted(missing)}")
        if cpus and len(pinned) != cpus:
            raise SystemExit(
                f"--cpu-set has {len(pinned)} CPUs but KUPL_EXECUTOR_COUNT is "
                f"{cpus}; kupl_parallel_for_check requires them to match"
            )
        os.sched_setaffinity(0, pinned)
        global _PINNED_AFFINITY
        _PINNED_AFFINITY = frozenset(pinned)
    workers = args.workers or compute_threads()
    threads = args.threads or max(workers, 1)
    if workers != compute_threads():
        print(
            f"NOTE: --workers={workers} differs from the KuPL compute thread count "
            f"({compute_threads()}); the kernel may leave cores idle or duplicate tiles"
        )
    torch.set_num_threads(threads)
    torch.manual_seed(args.seed)

    if args.model_path:
        ms = [int(x) for x in args.ms.split(",") if x.strip()]
        if not ms or any(m <= 0 for m in ms):
            raise SystemExit("--ms entries must be positive")
        shapes = shapes_from_config(args.model_path, args.tp_size)
        tasks = [(name, n, k, ms) for name, n, k in shapes]
    else:
        tasks = parse_shapes(args.shapes)
    skip_names = {name.strip() for name in args.skip_names.split(",") if name.strip()}

    hbw_pool = None
    if args.hbw:
        # The pool holds the logical weight plus its packed copy of the largest
        # shape, so auto-size to that instead of reserving a fixed 2 GiB.
        needed_mb = max(2 * n * k * 2 for _, n, k, _ in tasks) // 2**20 + 64
        hbw_pool = create_hbw_pool(args.hbw_pool_mb, needed_mb)

    l2, l3 = detect_cache_sizes()
    flush_buf = make_flush_buffer(args.flush_mb, threads, l2, l3)
    start = time.perf_counter()
    for _ in range(3):
        flush_caches(flush_buf)
    flush_ms = (time.perf_counter() - start) / 3 * 1e3
    print(
        f"cpus={cpus} (kupl executors, {compute_threads()} compute threads, "
        f"pinned={len(_PINNED_AFFINITY)}) workers={workers} torch_threads={threads} "
        f"iters={args.iters} warmup={args.warmup} hbw={'on' if hbw_pool else 'off'} "
        f"flush={flush_buf.numel() / 2**20:.0f}MiB via "
        f"{'kupl' if _HAS_FLUSH_OP else 'torch'} "
        f"({flush_ms:.2f}ms/pass, L2/core={l2 / 2**10:.0f}KiB, L3={l3 / 2**20:.0f}MiB)"
    )
    if hbw_pool is None:
        if args.hbw:
            print("WARN: --hbw fell back to DDR weights (see the warning above)")
        else:
            print("WARN: weights are DDR-resident; pass --hbw to match serving placement")

    plans = []
    out_file = open(args.out, "w", encoding="utf-8", newline="")
    out_file.write("# generated by tune_bf16_decode_tiling.py\n")
    out_file.write("# is_prefill,gemm_type,n,k,tile_n,tile_k\n")
    writer = csv.writer(out_file)
    for name, n, k, ms in tasks:
        if name in skip_names:
            print(f"\n[{name}] N={n} K={k}: skipped")
            continue
        print(f"\n[{name}] N={n} K={k} ms={ms}")

        candidates = enumerate_candidates(n, k, workers, args.align, args.min_tile_n)
        if not candidates:
            print(f"  WARN: no (tile_n, tile_k) splits into {workers} tasks; skipped")
            continue
        print("  candidates: " + ", ".join(f"({tn},{tk})" for tn, tk in candidates))

        weight = torch.empty(n, k, dtype=torch.bfloat16).normal_()
        if hbw_pool is not None:
            # Serving keeps the weights in the HBW pool; a DDR-resident weight
            # would make this bandwidth-bound GEMM look ~2x slower.
            hbw_weight = hbw_pool.alloc(
                weight.shape, weight.dtype, auto_free=True, label=f"tune_weight_{n}x{k}"
            )
            hbw_weight.copy_(weight)
            weight = hbw_weight
        weight_t = weight.t()
        # Per-M operands and bf16 torch.mm reference, shared by all candidates.
        buffers = {}
        refs = {}
        for m in ms:
            a = torch.empty(m, k, dtype=torch.bfloat16).normal_()
            buffers[m] = (a, torch.empty_like(a), torch.empty(m, n, dtype=torch.bfloat16))
            refs[m] = torch.mm(a, weight_t)

        if hbw_pool is not None:
            packed_w = hbw_pool.alloc(
                (n, k), torch.bfloat16, auto_free=True, label="tune_packed_w"
            )
        else:
            packed_w = torch.empty(n, k, dtype=torch.bfloat16)

        results = []
        for tile_n, tile_k in candidates:
            torch.ops.sgl_kernel.bf16_gemm_pack_kunpeng(weight, packed_w, tile_n, tile_k)

            per_m = {}
            pack_per_m = {}
            err = 0.0
            try:
                for m in ms:
                    a, packed_a, out = buffers[m]
                    pack_us, gemm_us = bench_candidate(
                        m, n, k, tile_n, tile_k, (a, packed_a, packed_w, out),
                        args.iters, args.warmup, flush_buf,
                    )
                    per_m[m] = gemm_us
                    pack_per_m[m] = pack_us
                    err = max(err, rel_error(out, refs[m]))
            except RuntimeError as exc:
                print(f"  ({tile_n},{tile_k}) rejected by the kernel: {exc}")
                continue

            mean_us = sum(per_m.values()) / len(per_m)
            results.append(
                {
                    "tile_n": tile_n,
                    "tile_k": tile_k,
                    "split_n": n // tile_n,
                    "split_k": k // tile_k,
                    "gemm_us": sum(per_m.values()),
                    "pack_us": sum(pack_per_m.values()),
                    "per_m": per_m,
                    "gbps": n * k * 2 / (mean_us * 1e3),
                    "rel_err": err,
                    "valid": err <= MAX_REL_ERR,
                }
            )

        valid = [r for r in results if r["valid"]]
        if not valid:
            print("  WARN: every candidate failed the reference check; skipped")
            continue
        results.sort(key=lambda r: (not r["valid"], r["gemm_us"]))
        print_table(results, ms)

        best = min(valid, key=lambda r: r["gemm_us"])
        print(
            f"  best: tile_n={best['tile_n']} tile_k={best['tile_k']} "
            f"gemm_sum={best['gemm_us']:.2f}us over ms={ms} "
            f"(pack_sum={best['pack_us']:.2f}us ignored)"
        )
        if best["split_k"] > 1:
            prefill_mb = best["split_k"] * n * args.prefill_m * 2 / 2**20
            print(
                f"  note: split_k={best['split_k']} needs a {prefill_mb:.0f} MiB "
                f"K-split buffer per call at prefill m={args.prefill_m}; "
                "use this plan on a decode-only instance (PD split)"
            )
        # Gain over the runtime default heuristic (or over the row already
        # present in GEMM_TILING_PLAN_FILE, which the lookup would return).
        try:
            _, def_tn, def_tk = torch.ops.sgl_kernel.bgemm_find_optimal_tiling_plan(
                ms[-1], n, k
            )
        except (RuntimeError, AttributeError):
            def_tn = def_tk = None
        if def_tn is not None:
            default_row = next(
                (r for r in results if r["tile_n"] == def_tn and r["tile_k"] == def_tk),
                None,
            )
            if default_row is not None and default_row["valid"]:
                gain = (
                    (default_row["gemm_us"] - best["gemm_us"])
                    / default_row["gemm_us"]
                    * 100
                )
                print(
                    f"  default: tile_n={def_tn} tile_k={def_tk} "
                    f"gemm={default_row['gemm_us']:.2f}us -> tuned {gain:+.1f}%"
                )
        plans.append((n, k, best["tile_n"], best["tile_k"]))
        writer.writerow([0, 1, n, k, best["tile_n"], best["tile_k"]])
        out_file.flush()

    out_file.close()
    if not plans:
        raise SystemExit("no plan produced")

    print(f"\nwrote {len(plans)} decode plans to {args.out}")
    print(
        "apply with: GEMM_TILING_PLAN_FILE="
        f"{os.path.abspath(args.out)} GEMM_TILING_STAGE=0 <launch command>"
    )


if __name__ == "__main__":
    sys.exit(main())
