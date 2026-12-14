"""Shared knobs for the Kunpeng TileLang operator precompilers.

The per-operator modules own their kernel shapes and compilation; this module
only holds the knobs that must mean the same thing for every TileLang op:
the process-wide build concurrency and the GDN layer lookup.  Keeping them here
avoids each adapter re-reading (and silently disagreeing about) the same env.
"""

import os


def affinity_cpus() -> list:
    """Logical CPUs this process may actually run on (cpuset-aware)."""
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return list(range(max(1, os.cpu_count() or 1)))


def affinity_cpu_count() -> int:
    return max(1, len(affinity_cpus()))


def affinity_summary() -> str:
    """``count/span (first..last)`` for the startup log.

    ``can_run`` is what the precompiler can use concurrently; ``span`` shows
    whether the cpuset is contiguous (``32/32 (0..31)``) or has gaps
    (``32/64 (0..63)``), which is the thing to eyeball against the deployment.
    """
    cpus = affinity_cpus()
    if not cpus:
        return "0"
    if len(cpus) == 1:
        return "1 (%d)" % cpus[0]
    span = cpus[-1] - cpus[0] + 1
    return "%d/%d (%d..%d)" % (len(cpus), span, cpus[0], cpus[-1])


def precompile_jobs(default: int = None) -> int:
    """Concurrent shape builds for one TileLang precompiler.

    ``SGLANG_KUNPENG_TL_OP_PRECOMPILE_JOBS`` overrides the default for every
    TileLang operator (gdn_verify, gdn_prefill, ...).  Empty or unset uses the
    operator's default, which is the process's affinity CPU count unless the
    operator explicitly says otherwise.  An invalid value fails closed at
    startup rather than silently compiling every shape one at a time.
    """
    if default is None:
        default = affinity_cpu_count()
    raw = os.environ.get("SGLANG_KUNPENG_TL_OP_PRECOMPILE_JOBS", "").strip()
    if not raw:
        return max(1, int(default))
    try:
        jobs = int(raw)
    except ValueError:
        jobs = 0
    if jobs < 1:
        raise ValueError(
            "SGLANG_KUNPENG_TL_OP_PRECOMPILE_JOBS must be a positive integer, "
            f"got {raw!r}"
        )
    return jobs


def first_gdn_layer(model):
    """Return a linear-attention layer, whose attributes describe the shape."""
    from sglang.srt.layers.radix_linear_attention import RadixLinearAttention

    for module in model.modules():
        if isinstance(module, RadixLinearAttention) and module.A_log is not None:
            return module
    return None
