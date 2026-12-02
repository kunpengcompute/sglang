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
"""Overlap tracer for Kunpeng async overlap scheduling.

Records timestamps of main-thread stages and worker-thread stages to verify
whether forward_decode / sample actually overlap with the main thread's
recv_requests / get_next_batch / data_prep.

Enable via ``SGLANG_ENABLE_OVERLAP_TRACE=1``. Optionally set
``SGLANG_ENABLE_OVERLAP_TRACE_ITERS=N`` (default 20) to control how many iterations
are collected before dumping.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class TraceEvent:
    """A single traced stage on a thread."""

    iter_id: int
    thread: str  # "main" or "worker"
    stage: str  # e.g. "recv_requests", "forward_decode"
    start: float  # perf_counter seconds
    end: float

    @property
    def dur(self) -> float:
        return self.end - self.start


class OverlapTracer:
    """Collects trace events and dumps a table + overlap statistics.

    Usage:
        tracer = get_overlap_tracer()
        if tracer.enabled:
            tracer.next_iter()
            with tracer.stage("main", "recv_requests"):
                ...
            # record a worker-thread stage from explicit timestamps:
            tracer.record("worker", "forward_decode", start, end)
    """

    def __init__(self, max_iters: int = 20):
        self.enabled = False
        self.max_iters = max_iters
        self._events: List[TraceEvent] = []
        self._iter = 0
        self._active = False  # False during idle iterations after revert
        self._lock = threading.Lock()

    def enable(self, max_iters: Optional[int] = None):
        self.enabled = True
        if max_iters is not None:
            self.max_iters = max_iters

    def next_iter(self):
        """Advance the iteration counter. Call at the start of each loop."""
        if not self.enabled:
            return
        self._iter += 1
        self._active = True
        if self._iter >= self.max_iters:
            self.dump()
            self._events.clear()
            self._iter = 0

    def revert_iter(self):
        """Cancel the current iteration (e.g. when the loop turns out to be
        idle with no batch to run). Removes events attributed to the current
        iteration, decrements the counter, and deactivates tracing so that
        subsequent no-op stages (proc_last_batch, launch_sample, etc.) in
        the same loop iteration are NOT recorded.
        """
        if not self.enabled or self._iter <= 0:
            return
        with self._lock:
            self._events = [e for e in self._events if e.iter_id != self._iter]
        self._iter -= 1
        self._active = False

    def record(self, thread: str, stage: str, start: float, end: float):
        if not self.enabled:
            return
        with self._lock:
            self._events.append(TraceEvent(self._iter, thread, stage, start, end))

    @contextmanager
    def stage(self, thread: str, stage: str):
        """Context manager to record a stage's start/end.

        No-op when tracing is disabled or the current iteration was reverted
        (idle loop).
        """
        if not self.enabled or not self._active:
            yield
            return
        start = time.perf_counter()
        try:
            yield
        finally:
            end = time.perf_counter()
            self.record(thread, stage, start, end)

    # ------------------------------------------------------------------
    # Dump / analysis
    # ------------------------------------------------------------------

    def dump(self):
        if not self._events:
            return
        with self._lock:
            events = list(self._events)
            self._events.clear()

        logger.info(
            "Overlap tracer: dumping %d events for %d iterations",
            len(events),
            len({e.iter_id for e in events}),
        )
        self._print_table(events)
        self._print_overlap_stats(events)

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _print_table(events: List[TraceEvent]):
        """Print a sorted table of all events."""
        events = sorted(events, key=lambda e: (e.iter_id, e.start))
        t0 = events[0].start
        logger.info("=== Overlap Trace Table (t=0 = first event, all times in ms) ===")
        logger.info(
            "%-4s %-6s %-18s %10s %10s %10s",
            "iter",
            "thread",
            "stage",
            "start_ms",
            "end_ms",
            "dur_ms",
        )
        for e in events:
            logger.info(
                "%-4d %-6s %-18s %10.3f %10.3f %10.3f",
                e.iter_id,
                e.thread,
                e.stage,
                (e.start - t0) * 1000,
                (e.end - t0) * 1000,
                e.dur * 1000,
            )

    @staticmethod
    def _print_overlap_stats(events: List[TraceEvent]):
        """Compute and print overlap efficiency per iteration.

        For each iteration we look at the worker ``forward_decode`` stage:
        it should overlap with main-thread work between ``submit_forward``
        and ``wait_forward``.  ``wait_forward`` is the time the main thread
        spends blocked waiting for the worker.

        Overlap ratio = (worker_dur - main_blocked_dur) / worker_dur
        """
        by_iter: dict[int, dict[str, List[TraceEvent]]] = {}
        for e in events:
            by_iter.setdefault(e.iter_id, {}).setdefault(e.thread, []).append(e)

        logger.info("=== Overlap Statistics ===")
        logger.info(
            "%-4s %-18s %10s %10s %10s %10s",
            "iter",
            "worker_stage",
            "wkr_ms",
            "blocked_ms",
            "overlap_ms",
            "ratio",
        )

        for iter_id in sorted(by_iter):
            main = {e.stage: e for e in by_iter[iter_id].get("main", [])}
            worker = by_iter[iter_id].get("worker", [])

            for w in worker:
                if w.stage == "forward_decode":
                    blocked = main.get("wait_forward")
                else:
                    continue

                wkr_ms = w.dur * 1000
                if blocked is not None:
                    blocked_ms = blocked.dur * 1000
                else:
                    blocked_ms = 0.0
                overlap_ms = max(0.0, wkr_ms - blocked_ms)
                ratio = (overlap_ms / wkr_ms) if wkr_ms > 0 else 0.0
                logger.info(
                    "%-4d %-18s %10.3f %10.3f %10.3f %9.1f%%",
                    iter_id,
                    w.stage,
                    wkr_ms,
                    blocked_ms,
                    overlap_ms,
                    ratio * 100,
                )


# ----------------------------------------------------------------------
# Global singleton
# ----------------------------------------------------------------------

_tracer: Optional[OverlapTracer] = None
_init_lock = threading.Lock()


def get_overlap_tracer() -> OverlapTracer:
    global _tracer
    if _tracer is not None:
        return _tracer
    with _init_lock:
        if _tracer is None:
            _tracer = OverlapTracer()
            if os.environ.get("SGLANG_ENABLE_OVERLAP_TRACE", "0") == "1":
                max_iters = int(os.environ.get("SGLANG_ENABLE_OVERLAP_TRACE_ITERS", "20"))
                _tracer.enable(max_iters=max_iters)
                logger.info("Overlap tracer enabled (max_iters=%d)", max_iters)
    return _tracer


__all__ = ["OverlapTracer", "TraceEvent", "get_overlap_tracer"]
