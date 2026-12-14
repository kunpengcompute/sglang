"""Shared knobs for the Kunpeng TileLang operator precompilers.

The per-operator modules own their kernel shapes and compilation; this module
only holds the knobs that must mean the same thing for every TileLang op:
the process-wide build concurrency and the GDN layer lookup.  Keeping them here
avoids each adapter re-reading (and silently disagreeing about) the same env.
"""

import os


def affinity_cpu_count() -> int:
    """Logical CPUs this process may actually run on (cpuset-aware)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def precompile_jobs(default: int) -> int:
    """Concurrent shape builds for one TileLang precompiler.

    ``SGLANG_KUNPENG_TL_OP_PRECOMPILE_JOBS`` overrides the per-operator default
    for every TileLang operator (gdn_verify, gdn_prefill, ...).  Empty or unset
    keeps the operator's own default.  An invalid value fails closed at startup
    rather than silently compiling every shape one at a time.
    """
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
