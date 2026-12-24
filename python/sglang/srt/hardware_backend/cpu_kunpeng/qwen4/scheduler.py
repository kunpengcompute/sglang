"""One local TP group per launcher-owned control page."""

import ctypes as c
import gc
import mmap
import os
import time
from pathlib import Path


class LocalInbox:
    def __init__(self, scheduler, library):
        args, ps, group = scheduler.server_args, scheduler.ps, scheduler.tp_group
        self.n = len(group.ranks)
        self.r = group.rank
        if (
            args.enable_dp_attention
            or args.pp_size != 1
            or args.nnodes != 1
            or args.dp_size != 1
            or args.attn_cp_size != 1
            or not 1 < self.n <= 32
            or list(group.ranks) != list(range(self.n))
            or args.tp_size != self.n
            or ps.tp_size != self.n
            or ps.tp_rank != self.r
            or not 0 <= self.r < self.n
            or ps.pp_rank != 0
            or ps.attn_tp_rank != self.r
            or ps.attn_cp_rank != 0
        ):
            raise RuntimeError(
                "Qwen4 polling requires one contiguous, local TP group without PP/DP/CP"
            )

        self.call = c.CDLL(library).qwen4_poll_work
        self.call.argtypes = [c.c_void_p, c.c_int, c.c_int, c.c_uint64, c.c_int]
        self.call.restype = c.c_int
        page = Path(os.environ["SGLANG_KUNPENG_QWEN4_POLL_FILE"])
        if not page.is_absolute() or page.stat().st_size != 4096:
            raise RuntimeError("Invalid Qwen4 polling page")
        # Reject duplicate participants and individual rank restarts. Never
        # reset a shared page in a worker, even after a timeout.
        page.with_name(f"{page.name}.rank{self.r}").touch(mode=0o600, exist_ok=False)
        with page.open("r+b") as f:
            self.mm = mmap.mmap(f.fileno(), 4096)
        self.ptr = c.addressof(c.c_char.from_buffer(self.mm))
        self.seq = 0

    def have(self, reqs):
        self.seq += 1
        work = self.call(self.ptr, self.r, self.n, self.seq, int(bool(reqs)))
        if work < 0:
            raise RuntimeError(
                f"inbox generation {self.seq} failed rank={self.r} code={work}"
            )
        return work


class IdleGen2:
    def __init__(self, clock=time.monotonic, collector=gc):
        self.gc, self.clock = collector, clock
        self.base = collector.get_threshold()
        # The interpreter retains its own hard fallback even if a forward blocks.
        self.limit = (*self.base[:2], self.base[2] + max(self.base[2], 4))
        self.active = self.expired = False
        self.idle_since = None

    def busy(self):
        self.idle_since = None
        if self.expired:
            return
        if self.active:
            if self.clock() - self.begin >= 60:
                self.restore()
                self.expired = True
            return
        if (
            self.base[2] > 0
            and self.gc.isenabled()
            and self.gc.get_threshold() == self.base
        ):
            self.begin = self.clock()
            self.gc.set_threshold(*self.limit)
            self.active = True

    def restore(self):
        if self.active and self.gc.get_threshold() == self.limit:
            self.gc.set_threshold(*self.base)
        self.active = False

    def idle(self, scheduler):
        if not (self.active or self.expired):
            return
        if self.idle_since is None:
            self.idle_since = self.clock()
            return
        if self.clock() - self.idle_since < 0.05 or not scheduler.is_fully_idle():
            return
        due = self.active and self.gc.get_count()[2] > self.base[2]
        self.restore()
        self.expired = False
        if due and self.gc.isenabled() and self.gc.get_threshold() == self.base:
            self.gc.collect(2)
