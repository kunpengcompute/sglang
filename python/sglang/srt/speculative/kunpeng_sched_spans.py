# scheduler Python 段计时分解（NEXTN/EagleWorker MTP 迭代内相位分解）。
# 背景：同窗时间线分析证实 TARGET_VERIFY→DRAFT_EXTEND 间隙
# ~11ms/迭代 为 scheduler Python 段（native/gems 两侧逐项相等，属底板），
# 但其中哪些 Python 步骤占大头未知。本模块提供零侵入的相位累加器：
# SGLANG_KUNPENG_SCHED_SPANS=1 开启后，eagle_worker 在迭代内各 Python 段
# 打点，每 32 迭代输出一次均值（ms），关闭时为单 bool 检查零开销。
# 图内时延由 graph profile（SGLANG_ENABLE_GRAPH_PROFILE）另行覆盖，二者
# 相减即得各段 Python 净耗时。
import logging
import os
import time
from contextlib import contextmanager, nullcontext

logger = logging.getLogger(__name__)

_ENV = "SGLANG_KUNPENG_SCHED_SPANS"

_active = os.environ.get(_ENV, "0") not in ("", "0")
_accum: dict[str, float] = {}
_count = 0
_report_every = 32


def spans_active() -> bool:
    return _active


_off = nullcontext()


def span(name: str):
    return _measured(name) if _active else _off


@contextmanager
def _measured(name: str):
    """相位累加：active 时累计 wall 时间，inactive 时零开销直通。"""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        _accum[name] = _accum.get(name, 0.0) + time.perf_counter() - t0


def report(tag: str = "") -> None:
    """每 _report_every 次迭代输出窗口内各段均值（ms），随后清零窗口。"""
    global _count
    if not _active:
        return
    _count += 1
    if _count % _report_every:
        return
    parts = "  ".join(
        f"{k}={v / _report_every * 1000:.2f}ms" for k, v in sorted(_accum.items())
    )
    logger.info(
        "[sched-spans] iters=%d %s%s",
        _report_every,
        f"[{tag}] " if tag else "",
        parts if parts else "(no spans recorded)",
    )
    _accum.clear()
