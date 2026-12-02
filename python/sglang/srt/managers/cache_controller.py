from __future__ import annotations

"""
Copyright 2023-2025 SGLang Team
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import logging
import os
import threading
import time
import zlib
from queue import Empty, Full, Queue
from typing import TYPE_CHECKING, List, NamedTuple, Optional

import numpy as np
import torch

from sglang.srt.mem_cache.hicache_storage import (
    FlatPageLayout,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    flat_kv_key_digest,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool_host import HostKVCache

from sglang.srt.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from sglang.srt.layers.dp_attention import (
    get_attention_dp_rank,
    get_attention_tp_rank,
    get_attention_tp_size,
    is_dp_attention_enabled,
)
from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool, NSATokenToKVPool
from sglang.srt.utils import get_device_module, is_cpu_920f
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


def _hicache_debug() -> bool:
    """True when per-transfer HiCache tracing is on (SGLANG_HICACHE_DEBUG=1)."""
    return envs.SGLANG_HICACHE_DEBUG.get()


def _page_shard_of(key: str, nranks: int) -> int:
    """Content-addressed shard of a page key.

    The L1 -> L3 backup and the L3 hit query must agree on who owns a page:
    the backup numbers pages from the node it writes while the query numbers
    them from the request, so an index-based shard drifts apart and a rank
    ends up stat-ing pages another rank has not written yet. Hashing the key
    makes the owner independent of that offset.
    """
    return zlib.crc32(key.encode()) % max(1, nranks)


# CPU added to SGLANG_KUNPENG_HICACHE_CPU_OFFSET per storage thread.
# prefetch / backup / read-ahead share the base+1 core, leaving the base core
# (+0) to the scheduler main thread; the I/O aux thread keeps the next one (+2).
_STORAGE_THREAD_CPU_DELTA = {
    "prefetch": 1,
    "backup": 1,
    "prefetch_io_aux": 2,
    # Read-ahead shares the prefetch core: it is NAS-bound and the prefetch
    # thread is idle while the aux thread gathers a batch.
    "tp_shard_ahead": 1,
}


class _ShardAheadJob:
    """One batch handed to the tp-shard read-ahead thread."""

    __slots__ = (
        "pages",
        "hashes",
        "prefix_keys",
        "seq",
        "slot",
        "batch_idx",
        "done",
        "error",
        "published",
    )

    def __init__(self, pages, hashes, prefix_keys, seq, slot, batch_idx):
        self.pages = pages
        self.hashes = hashes
        self.prefix_keys = prefix_keys
        self.seq = seq
        self.slot = slot
        self.batch_idx = batch_idx
        self.done = threading.Event()
        self.error = False
        self.published = False


def _pin_storage_thread(name: str) -> None:
    """Pin the calling HiCache storage thread to a dedicated CPU.

    The prefetch/backup threads (and the prefetch I/O aux thread) are created by
    Python, not by kupl, so nothing places them and they end up competing with
    the kupl executor pool, whose threads the SDK pins itself. Under load that
    starves them. The core is ``SGLANG_KUNPENG_HICACHE_CPU_OFFSET`` plus a
    per-thread delta.

    The mask is set outright, so it also overrides the single CPU ``taskset``
    handed the process. No-op off the Kunpeng path.
    """
    if not is_cpu_920f():
        return
    cpu = envs.SGLANG_KUNPENG_HICACHE_CPU_OFFSET.get() + _STORAGE_THREAD_CPU_DELTA.get(
        name, 0
    )
    try:
        os.sched_setaffinity(0, {cpu})
        if _hicache_debug():
            logger.info("[hicache] %s -> CPU %d", name, cpu)
    except (AttributeError, OSError) as e:
        logger.warning("[hicache] %s thread pinning failed: %s", name, e)


def _idx_range(idx: torch.Tensor) -> str:
    """Compact '[min..max]' span of a slot-index tensor, for debug logs."""
    if idx is None or idx.numel() == 0:
        return "-"
    return f"[{int(idx.min())}..{int(idx.max())}]"


def _native_tid() -> int:
    """Linux thread id of the calling thread.

    Not ``os.gettid()``: CPython only exposes that when the C library provides
    ``gettid()``, which glibc added in 2.30 -- on older (e.g. EulerOS) systems
    the attribute is missing entirely. ``threading.get_native_id`` uses the
    raw syscall, so it works there too.
    """
    try:
        return threading.get_native_id()
    except AttributeError:
        return -1


def _thread_stat() -> tuple:
    """(on-CPU seconds, runqueue-wait ns) for the calling thread.

    Lets the HiCache debug logs separate "this thread is doing slow work" from
    "this thread is not being scheduled". ``time.thread_time()`` counts only
    time actually running on a CPU, while schedstat field 2 counts time spent
    runnable but waiting for a CPU -- the signature of oversubscription by the
    Kunpeng parallel_for pools or by the framework collapsing every non-compute
    thread onto one core. GIL/lock waits appear as off-CPU time counted by
    neither. The wait is None (not 0) when schedstat is unreadable, so a broken
    counter is never mistaken for "never waited for a CPU".
    """
    cpu = time.thread_time()
    try:
        with open(f"/proc/self/task/{_native_tid()}/schedstat") as f:
            return cpu, int(f.read().split()[1])
    except (OSError, IndexError, ValueError, AttributeError):
        return cpu, None


def _fmt_wait(rq_end, rq_start) -> str:
    """Seconds spent waiting for a CPU, or 'n/a' when schedstat is unreadable."""
    if rq_end is None or rq_start is None:
        return "n/a"
    return f"{(rq_end - rq_start) / 1e9:.3f}"


if is_cpu_920f():
    # Kunpeng CPU: no accelerator streams/events. Both HiCache tiers are host
    # DDR and every transfer is a synchronous copy in the calling thread, so the
    # stream/event API is served by a synchronous stand-in (see the module
    # docstring of hardware_backend/cpu_kunpeng/hicache.py).
    from sglang.srt.hardware_backend.cpu_kunpeng.hicache import (
        cpu_device_module as device_module,
    )
    from sglang.srt.hardware_backend.cpu_kunpeng.hicache import (
        hicache_page_flatten_batch,
        hicache_page_unflatten_batch,
    )
else:
    device_module = get_device_module()


class LayerLoadingEvent:
    def __init__(self, num_layers: int):
        self._num_layers = num_layers
        self.load_events = [device_module.Event() for _ in range(num_layers)]
        self.start_event = device_module.Event()  # start event on controller stream

    def complete(self, layer_index: int):
        assert 0 <= layer_index < self._num_layers
        self.load_events[layer_index].record()

    def wait(self, layer_index: int):
        device_module.current_stream().wait_event(self.load_events[layer_index])

    @property
    def finish_event(self):
        return self.load_events[-1]


class LayerDoneCounter:
    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        # extra producer and consumer counters for overlap mode
        self.num_counters = 3
        self.events = [LayerLoadingEvent(num_layers) for _ in range(self.num_counters)]
        self.producer_index = -1
        self.consumer_index = -1

    def update_producer(self):
        self.producer_index = (self.producer_index + 1) % self.num_counters
        assert self.events[
            self.producer_index
        ].finish_event.query(), (
            "Producer finish event should be ready before being reused."
        )
        return self.producer_index

    def set_consumer(self, index: int):
        self.consumer_index = index

    def wait_until(self, threshold: int):
        if self.consumer_index < 0:
            return
        self.events[self.consumer_index].wait(threshold)

    def reset(self):
        self.producer_index = -1
        self.consumer_index = -1


class CacheOperation:

    counter = 0

    def __init__(
        self,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        node_id: int,
        priority: Optional[int] = None,
    ):
        self.host_indices = host_indices
        self.device_indices = device_indices
        self.node_ids = [node_id]
        self.data = None

        self.id = CacheOperation.counter
        CacheOperation.counter += 1
        # default priority is the order of creation
        self.priority = priority if priority is not None else self.id

    @staticmethod
    def merge_ops(ops: List[CacheOperation]) -> CacheOperation:
        assert len(ops) > 0
        if len(ops) == 1:
            return ops[0]

        host_indices = torch.cat([op.host_indices for op in ops])
        device_indices = torch.cat([op.device_indices for op in ops])
        node_ids = []
        priority = min(op.priority for op in ops)
        for op in ops:
            node_ids.extend(op.node_ids)
        merged_op = CacheOperation(host_indices, device_indices, -1, priority)
        merged_op.node_ids = node_ids
        return merged_op

    def __lt__(self, other: CacheOperation):
        return self.priority < other.priority


class HiCacheAck(NamedTuple):
    start_event: device_module.Event
    finish_event: device_module.Event
    node_ids: List[int]


class TransferBuffer:
    """
    Overlapping buffer preparation and transfer operations to improve throughput.
    """

    def __init__(
        self, stop_event, buffer_count: int = 3, max_buffer_size: int = 1024
    ) -> None:
        self.stop_event = stop_event
        self.buffers = Queue(maxsize=buffer_count)
        # todo: adjust the buffer size based on throughput profile of the system
        self.max_buffer_size = max_buffer_size

    def full(self) -> bool:
        return self.buffers.full()

    def empty(self) -> bool:
        return self.buffers.empty()

    def put(self, item, block=True, timeout=1) -> None:
        while not self.stop_event.is_set():
            try:
                self.buffers.put(item, block=block, timeout=timeout)
                break
            except Full:
                if not block:
                    break
                continue
            except Exception as e:
                logger.error(e)

    def get(self, block=True, timeout=1) -> Optional[CacheOperation]:
        try:
            return self.buffers.get(block=block, timeout=timeout)
        except Empty:
            return None
        except Exception as e:
            logger.error(e)

    def clear(self):
        self.buffers.queue.clear()


class StorageOperation:
    counter = 0

    def __init__(
        self,
        host_indices: torch.Tensor,
        token_ids: List[int],
        last_hash: Optional[str] = None,
        hash_value: Optional[List[str]] = None,
        prefix_keys: Optional[List[str]] = None,
        req_id: Optional[str] = None,
    ):
        self.host_indices = host_indices
        self.token_ids = token_ids
        self.last_hash = last_hash
        self.completed_tokens = 0
        self.hash_value = hash_value if hash_value is not None else []
        self.prefix_keys = prefix_keys
        # Only used to aggregate the L1->L3 write log per request.
        self.req_id = req_id
        # Read-side phase totals, aggregated into the per-request prefetch line.
        self.read_own = 0.0
        self.read_gather = 0.0
        self.read_wait = 0.0
        self.read_batches = 0

        self.id = StorageOperation.counter
        StorageOperation.counter += 1

    def __lt__(self, other: "StorageOperation"):
        return self.id < other.id


class _SealWriteSummary:
    """Queue message: the request finished inserting, flush its summary now."""

    def __init__(self, req_id: str):
        self.req_id = req_id


class PrefetchOperation(StorageOperation):
    def __init__(
        self,
        request_id: str,
        host_indices: torch.Tensor,
        token_ids: List[int],
        last_hash: Optional[str] = None,
        prefix_keys: Optional[List[str]] = None,
    ):
        self.request_id = request_id

        self._lock = threading.Lock()
        self._terminated_flag = False
        self.start_time = time.monotonic()

        super().__init__(host_indices, token_ids, last_hash, prefix_keys=prefix_keys)

    def mark_transfer_start(self):
        """Restart the timeout budget when the transfer actually begins.

        An operation may sit in the per-rank prefetch queue while earlier
        transfers drain. Counting that wait against the prefetch timeout made
        queued requests expire with 0 tokens loaded, so the budget must measure
        transfer time, not queue time.
        """
        self.start_time = time.monotonic()

    def increment(self, num_tokens: int):
        with self._lock:
            if self._terminated_flag:
                return False
            self.completed_tokens += num_tokens
            return True

    def mark_terminate(self):
        with self._lock:
            self._terminated_flag = True

    def is_terminated(self) -> bool:
        return self._terminated_flag


class HiCacheController:

    def __init__(
        self,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        mem_pool_host: HostKVCache,
        page_size: int,
        tp_group: torch.distributed.ProcessGroup,
        load_cache_event: threading.Event,
        attn_cp_group: Optional[torch.distributed.ProcessGroup] = None,
        attn_tp_group: Optional[torch.distributed.ProcessGroup] = None,
        write_policy: str = "write_through_selective",
        io_backend: str = "",
        storage_backend: Optional[str] = None,
        prefetch_threshold: int = 256,
        model_name: Optional[str] = None,
        storage_backend_extra_config: Optional[dict] = None,
        pp_rank: int = 0,
        pp_size: int = 1,
        enable_storage_metrics: bool = False,
        l1l3_only: bool = False,
    ):
        self.tp_group = tp_group
        self.attn_cp_group = attn_cp_group
        self.attn_tp_group = attn_tp_group
        self.prefetch_sync_groups: List[torch.distributed.ProcessGroup] = []
        self.mem_pool_device_allocator = token_to_kv_pool_allocator
        mem_pool_device = token_to_kv_pool_allocator.get_kvcache()
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

        if isinstance(mem_pool_device, HybridLinearKVPool):
            mem_pool_device = mem_pool_device.full_kv_pool
        self.mem_pool_device = mem_pool_device
        self.mem_pool_host = mem_pool_host
        # Two-tier mode (Kunpeng L1+L3): there is no L2 host pool at all. The
        # only extra memory is the fixed flat I/O buffer allocated at attach
        # time -- a bounce target for the L3 backend, never allocated/freed or
        # bound to a tree node. See the hiradix_cache 1l3 branches.
        self.l1l3_only = l1l3_only
        self.flat_write: Optional[torch.Tensor] = None
        self.flat_read: Optional[torch.Tensor] = None
        self.flat_io_batch_pages = 0
        self.flat_write_idx: Optional[torch.Tensor] = None
        self.flat_read_idx: Optional[torch.Tensor] = None
        self.indexer_page_elems = 0
        self.indexer_key_suffix = "@idx"
        # Two-tier L1<->L3 draft (MTP) layers are COALESCED into the target
        # page blobs, so they share the target's flat buffers, page sharding,
        # tp-shard read and shared-L1 scatter. The draft pool is registered
        # after the controller is built, so the buffers are allocated in
        # finalize_l1l3_io() instead of the constructor.
        self.has_l1l3_draft = False
        self.l1l3_kv_layers: list = []
        self._l1l3_io_pending = False
        # PP-independent page geometry, set by the scheduler before
        # finalize_l1l3_io().
        self.total_layers = 0
        self.total_draft_layers: Optional[int] = None
        self.global_skip_topk_layers: Optional[List[bool]] = None
        self.tp_shard_enabled = (
            os.environ.get("SGLANG_KUNPENG_HICACHE_TP_SHARD", "1") == "1"
        )
        self.tp_shard_shm = None
        self.tp_shard_views = None
        self.tp_shard_idx_views = None
        self.tp_shard_last_seq = []
        self.tp_shard_idx_last_seq = []
        self.tp_shard_no_ack_wait = False
        self.tp_shard_ahead_queue = None
        self.tp_shard_ahead_stop = None
        self.tp_shard_ahead_pending = None
        self.tp_shard_ahead_lock = threading.Lock()
        self.write_policy = write_policy
        self.page_size = page_size
        self.io_backend = io_backend
        self.enable_storage = False
        self.storage_backend = None
        self.storage_backend_type = None
        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.enable_storage_metrics = enable_storage_metrics

        # Draft KV pool support (best-effort piggyback on target L2/L3 ops).
        self.has_draft = False
        self.mem_pool_device_draft = None
        self.mem_pool_host_draft = None

        # Default storage page IO functions (may be overridden by attach).
        self.page_get_func = self._generic_page_get
        self.page_set_func = self._generic_page_set

        # Dedicated stop event for storage background threads (prefetch/backup).
        # NOTE: Do NOT reuse `self.stop_event` here since it also guards core HiCache
        # transfer buffers (CPU<->GPU). We want to allow runtime attach/detach of
        # storage without stopping the whole controller.
        self.storage_stop_event = threading.Event()

        self.device = self.mem_pool_device.device
        self.layer_num = self.mem_pool_device.layer_num
        self.layer_done_counter = LayerDoneCounter(self.layer_num)
        if not self.l1l3_only:
            self.mem_pool_device.register_layer_transfer_counter(self.layer_done_counter)
        elif not isinstance(self.mem_pool_device, MLATokenToKVPool):
            # The flat L3 blob is the MLA (layer, token, 1, kv_dim) layout; MHA
            # would need a k/v split per layer and NSA keeps a separate indexer
            # pool, so both are rejected instead of silently mis-encoding.
            raise NotImplementedError(
                "SGLANG_KUNPENG_HICACHE_L1L3_ONLY currently supports MLA pools "
                f"only, got {type(self.mem_pool_device).__name__}"
            )

        if write_policy not in [
            "write_through",
            "write_through_selective",
            "write_back",
        ]:
            raise ValueError(f"Invalid write policy: {write_policy}")
        if self.l1l3_only and write_policy == "write_back":
            # No L2 to hold the data until eviction, so write_back would have to
            # block eviction on an L3 ack. Only the write-through policies are
            # supported in the two-tier mode.
            raise ValueError(
                "SGLANG_KUNPENG_HICACHE_L1L3_ONLY supports write_through / "
                "write_through_selective only, got write_back"
            )

        # self.write_queue = PriorityQueue[CacheOperation]()
        self.load_queue: List[CacheOperation] = []
        self.write_queue: List[CacheOperation] = []
        self.ack_load_queue: List[HiCacheAck] = []
        self.ack_write_queue: List[HiCacheAck] = []

        self.stop_event = threading.Event()
        self.write_buffer = TransferBuffer(self.stop_event)
        self.load_buffer = TransferBuffer(
            self.stop_event, buffer_count=10, max_buffer_size=100
        )

        self.write_stream = device_module.Stream()
        self.load_stream = device_module.Stream()

        # If a storage backend is provided at startup, treat it as an implicit attach,
        # so init/runtime share the same lifecycle semantics and code paths.
        if storage_backend is not None:
            try:
                self.attach_storage_backend(
                    storage_backend=storage_backend,
                    prefetch_threshold=prefetch_threshold,
                    model_name=model_name,
                    storage_backend_extra_config=storage_backend_extra_config,
                )
            except ValueError as e:
                # Preserve the historical error shape on init for unknown backends.
                raise ValueError(f"Failed to create storage backend: {e}") from e

        if is_cpu_920f() and _hicache_debug():
            logger.info(
                "[hicache] ready: io=%s policy=%s page=%d layers=%d tiers=%s L3=%s",
                self.io_backend,
                self.write_policy,
                self.page_size,
                self.layer_num,
                "L1+L3" if self.l1l3_only else "L1+L2+L3",
                self.storage_backend_type if self.enable_storage else "off",
            )

    def get_attn_cp_rank_and_size(self) -> tuple[int, int]:
        """Derive CP rank/size from the attn_cp process group."""
        if self.attn_cp_group is not None:
            return (
                torch.distributed.get_rank(group=self.attn_cp_group),
                torch.distributed.get_world_size(group=self.attn_cp_group),
            )
        return 0, 1

    def _create_prefetch_sync_groups(self) -> None:
        from sglang.srt.distributed.parallel_state import create_custom_parallel_group

        self.prefetch_sync_groups = []
        seen_rank_sets = set()

        if self.attn_cp_group is not None or self.attn_tp_group is not None:
            base_groups = [self.attn_cp_group, self.attn_tp_group]
        else:
            base_groups = [self.tp_group]

        for group in base_groups:
            if group is None or torch.distributed.get_world_size(group=group) == 1:
                continue
            group_ranks = tuple(torch.distributed.get_process_group_ranks(group))
            if group_ranks in seen_rank_sets:
                continue
            seen_rank_sets.add(group_ranks)
            self.prefetch_sync_groups.append(
                create_custom_parallel_group(
                    group_ranks=list(group_ranks), backend="gloo"
                )
            )

    def _destroy_prefetch_sync_groups(self) -> None:
        for group in self.prefetch_sync_groups:
            try:
                torch.distributed.destroy_process_group(group)
            except Exception:
                pass
        self.prefetch_sync_groups = []

    def _all_reduce_prefetch_groups(self, tensor: torch.Tensor, op) -> None:
        for group in self.prefetch_sync_groups:
            torch.distributed.all_reduce(tensor, op=op, group=group)

    def _start_storage_threads(self):
        """Start storage prefetch/backup threads and their queues.

        This is used by runtime attach, and also by reset when storage is enabled.
        """
        assert self.enable_storage
        assert not self.storage_stop_event.is_set()

        self.prefetch_thread = threading.Thread(
            target=self.prefetch_thread_func, daemon=True
        )
        self.backup_thread = threading.Thread(
            target=self.backup_thread_func, daemon=True
        )
        self.prefetch_queue = Queue()
        self.backup_queue = Queue()
        # Per-request L1->L3 write log aggregation. Only the backup thread
        # touches these (seal requests arrive through backup_queue).
        self._write_summary = {}
        self._write_summary_sealed = set()

        self.prefetch_revoke_queue = Queue()
        self.ack_backup_queue = Queue()
        self.host_mem_release_queue = Queue()

        self.prefetch_thread.start()
        self.backup_thread.start()

    def _stop_storage_threads(self):
        """Stop storage prefetch/backup threads and drain internal queues.

        Caller should ensure no in-flight requests.
        """
        # Always request stop. This is safe even when storage is already disabled,
        # and makes detach truly idempotent (previous partial detach may have left
        # threads alive).
        # NOTE: do NOT clear stop_event unless threads have fully stopped; otherwise
        # a still-alive thread may resume and touch released state.
        self.storage_stop_event.set()

        # Best-effort wakeups so threads exit promptly even if blocked on queues.
        try:
            if hasattr(self, "prefetch_queue"):
                self.prefetch_queue.put_nowait(None)
            if hasattr(self, "backup_queue"):
                self.backup_queue.put_nowait(None)
            if hasattr(self, "prefetch_buffer"):
                self.prefetch_buffer.put_nowait(None)
        except Exception:
            pass

        # Best-effort joins (threads are daemon, but join keeps state clean).
        threads = []
        if hasattr(self, "prefetch_thread"):
            threads.append(self.prefetch_thread)
        if hasattr(self, "backup_thread"):
            threads.append(self.backup_thread)
        if hasattr(self, "prefetch_io_aux_thread"):
            threads.append(self.prefetch_io_aux_thread)

        for t in threads:
            try:
                t.join(timeout=10)
            except Exception:
                pass

        alive = [t for t in threads if getattr(t, "is_alive", lambda: False)()]
        if alive:
            logger.error(
                "Failed to stop HiCache storage threads cleanly: %s",
                [getattr(t, "name", repr(t)) for t in alive],
            )
            raise RuntimeError("Failed to stop HiCache storage threads cleanly.")

    def attach_storage_backend(
        self,
        storage_backend: str,
        prefetch_threshold: int = 256,
        model_name: Optional[str] = None,
        storage_backend_extra_config: Optional[dict] = None,
    ):
        """Attach (enable) storage backend at runtime.

        Requirement: no in-flight requests. This call is expected to run on the scheduler
        thread (control path), not concurrently with prefetch/backup.
        """
        if self.enable_storage:
            raise RuntimeError("Storage backend already attached.")

        # Defensive: a previous partial detach may have flipped `enable_storage` but
        # left background threads alive. Attaching on top of them is unsafe.
        try:
            self._stop_storage_threads()
        except Exception as e:
            raise RuntimeError(
                "Cannot attach storage backend: previous detach did not stop storage threads cleanly."
            ) from e

        # Rollback-safe init: if creation fails, keep controller state consistent
        # for future attach attempts.
        self.storage_backend_type = storage_backend
        from sglang.srt.mem_cache.utils import get_hash_str

        self.get_hash_str = get_hash_str
        self.storage_config = self._generate_storage_config(
            model_name, storage_backend_extra_config
        )
        # for MLA models, only one rank needs to backup the KV cache
        self.backup_skip = (
            self.storage_config.is_mla_model
            # todo: load balancing
            and self.storage_config.tp_rank != 0
            # Exception: the two-tier L1 -> L3 layout shards the pages across
            # the whole attention group, so every rank owns a disjoint share
            # and skipping any of them would leave that share unwritten.
            and not (self.l1l3_only and self.storage_config.tp_size > 1)
        )

        # Use storage backend factory for dynamic backend creation
        from sglang.srt.mem_cache.storage import StorageBackendFactory

        try:
            self.storage_backend = StorageBackendFactory.create_backend(
                storage_backend,
                self.storage_config,
                None if self.l1l3_only else self.mem_pool_host,
            )
            if self.l1l3_only:
                if not self.storage_backend.supports_flat_io():
                    raise ValueError(
                        f"Storage backend '{storage_backend}' does not implement the "
                        "flat I/O interface required by "
                        "SGLANG_KUNPENG_HICACHE_L1L3_ONLY."
                    )
                # Flat buffers and the tp-shard segment are sized once the
                # draft pool is known (its layers are coalesced into the same
                # page blobs), so both are built in finalize_l1l3_io().
                self.flat_io_batch_pages = max(
                    1, envs.SGLANG_KUNPENG_HICACHE_IO_BATCH_PAGES.get()
                )
                self._l1l3_io_pending = True
            else:
                self.storage_backend.register_mem_pool_host(self.mem_pool_host)

            self.enable_storage = True
            # todo: threshold policy for prefetching
            self.prefetch_threshold = max(prefetch_threshold, self.page_size)
            if self.l1l3_only:
                # No L2: the prefetch staging area is the L1 device pool itself,
                # so cap in-flight prefetched tokens by a share of it.
                self.prefetch_capacity_limit = max(
                    self.page_size,
                    int(
                        envs.SGLANG_KUNPENG_HICACHE_L1L3_PREFETCH_RATIO.get()
                        * self.mem_pool_device.size
                    ),
                )
                # granularity of batch storage IO operations, in number of pages
                self.storage_batch_size = self.flat_io_batch_pages
            else:
                self.prefetch_capacity_limit = max(
                    0, int(0.8 * (self.mem_pool_host.size - self.mem_pool_device.size))
                )
                # granularity of batch storage IO operations, in number of pages
                self.storage_batch_size = 128
            # tracking the number of tokens locked in prefetching, updated by the main scheduler thread
            self.prefetch_tokens_occupied = 0

            # Use dedicated gloo groups so storage prefetch sync is isolated
            # from other collectives and consistent across CPxTP participants.
            self._create_prefetch_sync_groups()

            # Select the get and set functions
            self.page_get_func = self._generic_page_get
            self.page_set_func = self._generic_page_set

            if not self.l1l3_only and (
                (
                    self.storage_backend_type
                    in ["hf3fs", "mooncake", "eic", "nixl", "simm"]
                )
                or (
                    self.storage_backend_type == "dynamic"
                    and bool(self.storage_config.extra_config.get("interface_v1", 0))
                )
            ):
                self.page_get_func = self._page_get_zero_copy
                self.page_set_func = self._page_set_zero_copy
            # In the two-tier mode the page functions are not used at all:
            # _page_transfer / _page_backup go through _page_transfer_l1l3 /
            # _page_backup_l1l3, which own the batch flatten/unflatten.

            # Ensure stop_event is clear before starting threads.
            self.storage_stop_event.clear()
            self._start_storage_threads()
            if is_cpu_920f() and _hicache_debug():
                if self.l1l3_only:
                    blob_bytes = (
                        self.flat_write.size(-1) * self.flat_write.element_size()
                        if self.flat_write is not None
                        else None
                    )
                else:
                    blob_bytes = self.mem_pool_host.get_size_per_token() * self.page_size
                logger.info(
                    "[hicache] L3 ready: backend=%s dir=%s page=%d/%s batch=%d "
                    "prefetch=%d/%d skip=%s",
                    self.storage_backend_type,
                    getattr(self.storage_backend, "file_path", "-"),
                    self.page_size,
                    "-" if blob_bytes is None else f"{blob_bytes}B",
                    self.storage_batch_size,
                    self.prefetch_threshold,
                    self.prefetch_capacity_limit,
                    self.backup_skip,
                )
        except Exception:
            # Best-effort cleanup for partial init.
            try:
                self._stop_storage_threads()
            except Exception:
                pass
            self._destroy_prefetch_sync_groups()
            try:
                if (
                    hasattr(self, "storage_backend")
                    and self.storage_backend is not None
                ):
                    if hasattr(self.storage_backend, "close"):
                        self.storage_backend.close()
            except Exception:
                pass
            self.storage_backend = None
            self.storage_backend_type = None
            self.enable_storage = False
            self.flat_write = None
            self.flat_read = None
            self.page_get_func = self._generic_page_get
            self.page_set_func = self._generic_page_set
            raise

    def _alloc_flat_io_buffers(self):
        """Allocate and register the two fixed flat I/O buffers (two-tier mode).

        One buffer per storage thread -- ``flat_read`` for the prefetch I/O aux
        thread, ``flat_write`` for the backup thread -- so neither needs a lock
        and neither can stall the other. They are allocated once, never freed
        and never split into slots: the transfer API completes before returning,
        so a single buffer per direction is enough.

        The MTP draft layers (when present) are appended to the target layer
        list, so the draft KV and index-K live inside the same page blob and
        ride the target's page sharding / tp-shard read / shared-L1 scatter.
        """
        self.flat_io_batch_pages = max(
            1, envs.SGLANG_KUNPENG_HICACHE_IO_BATCH_PAGES.get()
        )
        self.l1l3_kv_layers = list(self.mem_pool_device.kv_buffer)
        if self.has_l1l3_draft:
            draft_pool = getattr(self, "mem_pool_device_draft", None)
            draft_layers = getattr(draft_pool, "kv_buffer", None)
            if draft_layers:
                if int(draft_pool.kv_cache_dim) != int(
                    self.mem_pool_device.kv_cache_dim
                ):
                    raise RuntimeError(
                        "[hicache] draft KV dim %s != target KV dim %s; cannot "
                        "coalesce the L1<->L3 page blob"
                        % (draft_pool.kv_cache_dim, self.mem_pool_device.kv_cache_dim)
                    )
                self.l1l3_kv_layers.extend(list(draft_layers))
        blob_elems = len(self.l1l3_kv_layers) * self.page_size * self.mem_pool_device.kv_cache_dim
        self.flat_write = torch.empty(
            (self.flat_io_batch_pages, blob_elems),
            dtype=self.mem_pool_device.store_dtype,
        )
        self.flat_read = torch.empty_like(self.flat_write)

        indexer_layers, indexer_elems_per_token, indexer_dtype, self.indexer_key_suffix = (
            self._indexer_layout()
        )
        self.indexer_scale_key_suffix = "@idks"
        self.indexer_scale_layers = []
        self.indexer_scale_page_elems = 0
        if indexer_layers:
            self.indexer_page_elems = (
                len(indexer_layers) * self.page_size * indexer_elems_per_token
            )
            self.flat_write_idx = torch.empty(
                (self.flat_io_batch_pages, self.indexer_page_elems),
                dtype=indexer_dtype,
            )
            self.flat_read_idx = torch.empty_like(self.flat_write_idx)
            for buffer in (self.flat_write_idx, self.flat_read_idx):
                self.storage_backend.register_io_buffer(buffer)
            # fp8 index-K keeps its ue8m0 scale row in a separate tensor, so the
            # scale bytes are persisted as a sidecar blob (one byte per token
            # per layer). Written before the KV page's ``.done`` marker, hence
            # guaranteed to exist whenever the page is a hit.
            self.indexer_scale_layers = self._indexer_scale_layout()
            if self.indexer_scale_layers:
                self.indexer_scale_page_elems = (
                    len(self.indexer_scale_layers) * self.page_size
                )
                self.flat_write_idx_scale = torch.empty(
                    (self.flat_io_batch_pages, self.indexer_scale_page_elems),
                    dtype=torch.uint8,
                )
                self.flat_read_idx_scale = torch.empty_like(self.flat_write_idx_scale)
                for buffer in (self.flat_write_idx_scale, self.flat_read_idx_scale):
                    self.storage_backend.register_io_buffer(buffer)

        for buffer in (self.flat_write, self.flat_read):
            self.storage_backend.register_io_buffer(buffer)

        self._build_flat_shard_layout()

    def set_flat_shard_layout(
        self,
        num_hidden_layers: int,
        skip_topk_layers: Optional[List[bool]] = None,
        draft_layers: int = 0,
    ) -> None:
        """Declare the PP-independent page geometry of the L1<->L3 blob.

        Layer counts and DSA skip flags are model-wide, so every stage agrees
        on the whole-object size; per-stage offsets are derived later.
        """
        self.total_layers = int(num_hidden_layers)
        self.total_draft_layers = int(draft_layers)
        self.global_skip_topk_layers = (
            list(skip_topk_layers) if skip_topk_layers is not None else None
        )

    def _build_flat_shard_layout(self) -> None:
        """Slice of the whole-page L3 object that this PP stage owns.

        The object always keeps the PP1 layout (target layers, then draft), so
        any stage writes its own offset and both layouts stay readable. With
        ``pp_size == 1`` the single stage covers the whole object.
        """
        if self.flat_write is None:
            return
        kv_bytes = (
            self.page_size
            * int(self.mem_pool_device.kv_cache_dim)
            * self.flat_write.element_size()
        )
        draft_pool = (
            getattr(self, "mem_pool_device_draft", None)
            if self.has_l1l3_draft
            else None
        )
        draft_layers = len(getattr(draft_pool, "kv_buffer", None) or [])
        # Counted from the buffer so the segments tile it exactly.
        target_layers = len(self.l1l3_kv_layers) - draft_layers
        # Only the last stage can observe the draft size from its own pool.
        draft_total = (
            self.total_draft_layers
            if self.total_draft_layers is not None
            else draft_layers
        )
        start_layer = int(getattr(self.mem_pool_device, "start_layer", 0) or 0)
        # Model layer count, so a stage places its layers where PP1 did; with a
        # single stage the pool is authoritative.
        model_layers = self.total_layers
        if self.pp_size <= 1 or model_layers < start_layer + target_layers:
            if model_layers and model_layers != start_layer + target_layers:
                logger.warning(
                    "[hicache] model layer count %d != pool layers %d; "
                    "the L3 page blob uses the pool",
                    model_layers,
                    start_layer + target_layers,
                )
            total_layers = start_layer + target_layers
        else:
            total_layers = model_layers

        # Stages that actually write this object: a stage with no index-K
        # layers must not hold the index-K writer set open.
        from sglang.srt.distributed.utils import get_pp_indices

        pp_size = max(1, int(self.pp_size))
        pp_rank = int(self.pp_rank)
        pp_ranges = [
            get_pp_indices(total_layers, k, pp_size) for k in range(pp_size)
        ]

        def writer_index(contributes) -> tuple:
            staging = [k for k, ok in enumerate(contributes) if ok]
            if not staging:
                return 0, 1
            return (staging.index(pp_rank) if pp_rank in staging else 0), len(staging)

        kv_writer, kv_writers = writer_index([e > s for (s, e) in pp_ranges])
        # Only the last stage runs the MTP head, so only it holds real draft
        # KV; letting the others write that slot would zero the owner's bytes.
        owns_draft = pp_rank == pp_size - 1
        kv_segments = []
        if target_layers:
            kv_segments.append((0, start_layer * kv_bytes, target_layers * kv_bytes))
        if draft_layers and owns_draft:
            kv_segments.append(
                (
                    target_layers * kv_bytes,
                    total_layers * kv_bytes,
                    draft_layers * kv_bytes,
                )
            )
        kv_layout = FlatPageLayout(
            tuple(kv_segments),
            (total_layers + draft_total) * kv_bytes,
            kv_writer,
            kv_writers,
        )

        idx_layout = None
        if self.indexer_page_elems:
            idx_layers, idx_elems, _, _ = self._indexer_layout()
            idx_bytes = (
                self.page_size
                * int(idx_elems)
                * self.flat_write_idx.element_size()
            )
            idx_draft = sum(
                1
                for buf in (getattr(draft_pool, "index_k_buffer", None) or [])
                if buf is not None
            )
            skip = self.global_skip_topk_layers
            if skip is None:
                skip = [False] * max(total_layers, start_layer + target_layers)
            # Same source as the writer set (the skip table), otherwise a stage
            # could be counted as a writer with nothing to write.
            pool_idx_local = len(idx_layers or []) - idx_draft
            idx_local = sum(
                1
                for i in range(start_layer, start_layer + target_layers)
                if i < len(skip) and not skip[i]
            )
            # Same as KV: the draft size is model-wide.
            idx_draft_total = idx_draft or draft_total
            # Skip-topk layers own no index-K blob: offsets count allocating
            # layers, not layer ids.
            idx_before = sum(1 for s in skip[:start_layer] if not s)
            idx_total = sum(1 for s in skip[:total_layers] if not s)
            logger.info(
                "[hicache] index-K layers: pp=%d/%d start=%d target=%d "
                "pool=%d skip=%d draft=%d before=%d total=%d",
                pp_rank,
                pp_size,
                start_layer,
                target_layers,
                pool_idx_local,
                idx_local,
                idx_draft,
                idx_before,
                idx_total,
            )
            if pool_idx_local != idx_local:
                logger.warning(
                    "[hicache] index-K layer mismatch at pp=%d/%d: pool=%d "
                    "skip=%d (start=%d target=%d); using the skip table",
                    pp_rank,
                    pp_size,
                    pool_idx_local,
                    idx_local,
                    start_layer,
                    target_layers,
                )
            idx_writer, idx_writers = writer_index(
                [
                    any(not skip[i] for i in range(s, min(e, len(skip))))
                    for (s, e) in pp_ranges
                ]
            )
            idx_segments = []
            if idx_local:
                idx_segments.append(
                    (0, idx_before * idx_bytes, idx_local * idx_bytes)
                )
            if idx_draft and owns_draft:
                idx_segments.append(
                    (
                        idx_local * idx_bytes,
                        idx_total * idx_bytes,
                        idx_draft * idx_bytes,
                    )
                )
            idx_layout = FlatPageLayout(
                tuple(idx_segments),
                (idx_total + idx_draft_total) * idx_bytes,
                idx_writer,
                idx_writers,
            )

        scale_layout = None
        if idx_layout is not None and self.indexer_scale_page_elems:
            # One ue8m0 byte per token per LOCAL full layer (the draft row is
            # appended only on the PP stage that owns it); same PP-shared
            # offsets as the code blob so every stage writes its own segment.
            scale_bytes = self.page_size
            expected = len(self.indexer_scale_layers)
            got = idx_local + (idx_draft if owns_draft else 0)
            if expected != got:
                logger.error(
                    "[hicache] index-K scale layers %d != local layout layers "
                    "%d at pp=%d/%d; L3 index-K scales will not be persisted",
                    expected,
                    got,
                    pp_rank,
                    pp_size,
                )
            else:
                scale_segments = []
                if idx_local:
                    scale_segments.append(
                        (0, idx_before * scale_bytes, idx_local * scale_bytes)
                    )
                if idx_draft and owns_draft:
                    scale_segments.append(
                        (
                            idx_local * scale_bytes,
                            idx_total * scale_bytes,
                            idx_draft * scale_bytes,
                        )
                    )
                scale_layout = FlatPageLayout(
                    tuple(scale_segments),
                    (idx_total + idx_draft_total) * scale_bytes,
                    idx_writer,
                    idx_writers,
                )
        if (
            scale_layout is None
            and self.indexer_scale_page_elems
            and idx_layout is not None
        ):
            # The per-stage offsets could not be derived consistently, so the
            # sidecar cannot share the PP page geometry: drop it entirely
            # rather than write scales at KV-layout offsets.
            self.indexer_scale_page_elems = 0
            self.flat_write_idx_scale = None
            self.flat_read_idx_scale = None

        self.storage_backend.set_flat_layout(
            kv_layout,
            idx_layout,
            self.indexer_key_suffix,
            scale_layout,
            self.indexer_scale_key_suffix,
        )
        logger.info(
            "[hicache] L3 page layout: pp=%d/%d start=%d target=%d draft=%d "
            "draft_owner=%s kv_total=%d kv_seg=%s writer=%d/%d "
            "idx_total=%s idx_seg=%s scale_total=%s",
            pp_rank,
            pp_size,
            start_layer,
            target_layers,
            draft_layers,
            owns_draft,
            kv_layout.total_bytes,
            kv_layout.segments,
            kv_layout.writer,
            kv_layout.writers,
            None if idx_layout is None else idx_layout.total_bytes,
            None if idx_layout is None else idx_layout.segments,
            None if scale_layout is None else scale_layout.total_bytes,
        )

    def finalize_l1l3_io(self) -> None:
        """Build the flat buffers and the tp-shard segment (two-tier mode).

        Called by the scheduler after the MTP draft pool (if any) is
        registered, because the draft layers are part of the same page blob.
        """
        if not self.l1l3_only or not self._l1l3_io_pending:
            return
        self._l1l3_io_pending = False
        self._alloc_flat_io_buffers()
        if self.tp_shard_enabled:
            # Building the shared segment first-touches every region page; the
            # first prefetch would otherwise pay those page faults. A broken
            # group setup must not disable L3 storage, so fall back to per-rank
            # reads instead of failing the attach.
            try:
                self._init_tp_shard()
            except Exception:
                self.tp_shard_enabled = False
                self.tp_shard_shm = None
                logger.exception(
                    "[hicache] tp-shard init failed at startup; "
                    "disabling the cooperative read on this rank"
                )
        if _hicache_debug():
            blob_bytes = (
                self.flat_write.size(-1) * self.flat_write.element_size()
                if self.flat_write is not None
                else 0
            )
            logger.info(
                "[hicache] L3 ready: backend=%s page=%d/%dB batch=%d "
                "buf=%.1fGB prefetch=%d/%d skip=%s draft_layers=%d",
                self.storage_backend_type,
                self.page_size,
                blob_bytes,
                self.storage_batch_size,
                blob_bytes * self.storage_batch_size / 1e9,
                self.prefetch_threshold,
                self.prefetch_capacity_limit,
                self.backup_skip,
                len(self.l1l3_kv_layers) - self.layer_num,
            )

    def _device_page_starts(
        self, indices: torch.Tensor, pages: int, op: str
    ) -> torch.Tensor:
        """First slot of each page of a page-aligned contiguous index run."""
        if indices.numel() != pages * self.page_size:
            raise ValueError(
                f"{op}: index run length mismatch, got {indices.numel()} slots for "
                f"{pages} page(s) x {self.page_size}"
            )
        return indices.reshape(pages, self.page_size)[:, 0].contiguous()

    def _indexer_layout(self):
        """``(per-layer buffers, elems per token, dtype, L3 key suffix)`` of the
        DSA indexer pool. ``layers`` is None for a plain MLA pool (no indexer).

        The Kunpeng (920F) pool keeps flat bf16 ``[slots, head_dim]`` rows with
        no fp8 scale and no buffer for shared (skip-topk) layers, so both the
        blob geometry and the key namespace differ from ``NSATokenToKVPool``.
        """
        from sglang.srt.hardware_backend.cpu_kunpeng.memory_pool_kunpeng import (
            KunpengNSATokenToKVPool,
        )

        pool = self.mem_pool_device
        if isinstance(pool, KunpengNSATokenToKVPool):
            layers = [buf for buf in pool.index_k_buffer if buf is not None]
            if self.has_l1l3_draft:
                draft_pool = getattr(self, "mem_pool_device_draft", None)
                draft_layers = [
                    buf
                    for buf in (getattr(draft_pool, "index_k_buffer", None) or [])
                    if buf is not None
                ]
                if draft_layers:
                    if int(draft_pool.index_head_dim) != int(pool.index_head_dim):
                        raise RuntimeError(
                            "[hicache] draft index head dim %s != target %s; "
                            "cannot coalesce the L1<->L3 index-K blob"
                            % (draft_pool.index_head_dim, pool.index_head_dim)
                        )
                    layers = layers + draft_layers
            return (
                layers,
                pool.index_head_dim,
                pool.index_k_dtype,
                # fp8 v2: the ue8m0 scales ride in a @idks sidecar, so the code
                # namespace is bumped to keep scale-less v1 blobs misses (bf16
                # blobs keep their v1 namespace and stay readable).
                "@idxk2" if pool.index_k_is_fp8 else "@idxk",
            )
        if isinstance(pool, NSATokenToKVPool):
            return (
                pool.index_k_with_scale_buffer,
                pool.index_head_dim
                + pool.index_head_dim // pool.quant_block_size * 4,
                NSATokenToKVPool.index_k_with_scale_buffer_dtype,
                "@idx",
            )
        return None, 0, None, "@idx"

    def _indexer_keys(self, hashes) -> list:
        """Flat-interface keys of the NSA indexer blobs (parallel to the KV ones).

        The suffix keeps them in their own namespace: a page's indexer blob is
        a different size than its KV blob and is written/read separately.
        """
        return [f"{h}{self.indexer_key_suffix}" for h in hashes]

    def _indexer_page_layers(self) -> list:
        """Per-layer ``(page_num, 1, page_stride)`` views of the indexer buffer.

        A page occupies exactly one row of every per-layer tensor, so the batch
        flatten/unflatten kernels are used with ``page_size=1``.
        """
        layers = self._indexer_layout()[0]
        stride = self.indexer_page_elems // len(layers)
        return [t.view(-1, 1, stride) for t in layers]

    def _indexer_scale_layout(self) -> list:
        """Per-layer ue8m0 scale tensors this PP stage persists.

        fp8 index-K keeps one scale byte per token per layer in a separate
        tensor, so it is persisted as its own page object. Only fp8 has scales;
        a plain (bf16) index-K pool and every non-Kunpeng pool return an empty
        list and keep the legacy single-blob path.

        The list is layer-aligned with this stage's code views: the target
        pool is already PP-local, and the MTP draft is appended only on the
        last PP stage, which is the only one that owns (and writes) the draft
        slot in the shared page. Appending it everywhere would make the local
        row count disagree with the per-stage scale layout segment on the
        other stages.
        """
        from sglang.srt.hardware_backend.cpu_kunpeng.memory_pool_kunpeng import (
            KunpengNSATokenToKVPool,
        )

        pool = self.mem_pool_device
        if not isinstance(pool, KunpengNSATokenToKVPool) or not getattr(
            pool, "index_k_is_fp8", False
        ):
            return []
        codes = getattr(pool, "index_k_buffer", None) or []
        scales = getattr(pool, "index_k_scale_buffer", None) or []
        layers = [s for c, s in zip(codes, scales) if c is not None]
        if len(layers) != sum(1 for c in codes if c is not None):
            return []
        owns_draft = int(self.pp_rank) == max(1, int(self.pp_size)) - 1
        if self.has_l1l3_draft and owns_draft:
            draft_pool = getattr(self, "mem_pool_device_draft", None)
            d_codes = getattr(draft_pool, "index_k_buffer", None) or []
            d_scales = getattr(draft_pool, "index_k_scale_buffer", None) or []
            d_layers = [s for c, s in zip(d_codes, d_scales) if c is not None]
            if len(d_layers) != sum(1 for c in d_codes if c is not None):
                return []
            layers += d_layers
        return layers

    def _indexer_scale_page_layers(self) -> list:
        """Per-layer ``(slots, 1, 1)`` views of the ue8m0 scale tensors.

        One byte per token, so the flatten/unflatten kernels walk the buffer
        with the pool's real ``page_size`` (unlike the code views, which fold a
        page into one row).
        """
        return [t.view(-1, 1, 1) for t in self.indexer_scale_layers]

    def _indexer_scale_keys(self, hashes) -> list:
        """Flat-interface keys of the fp8 index-K scale sidecars."""
        return [f"{h}{self.indexer_scale_key_suffix}" for h in hashes]

    def _restore_index_k_scales(
        self,
        batch_hashes,
        hit_pages: int,
        page_starts,
        prefix_keys,
        all_pages: bool = True,
    ) -> int:
        """Fetch the ue8m0 scale sidecars of a hit prefix and scatter them.

        The scale bytes are a separate L3 object; only the KV object carries
        completion markers, and the backup writes scales first, so a present KV
        page always has them. A miss still truncates the hit prefix instead of
        restoring codes with a zero/stale scale (which would silently score
        every restored token as 0).

        ``all_pages`` reads every page on this rank (private L1, and the
        single-rank path). Otherwise the read is split across the index-K share
        group, whose ranks scatter into the one shared scale buffer.
        """
        flat = getattr(self, "flat_read_idx_scale", None)
        if not self.indexer_scale_page_elems or flat is None or hit_pages <= 0:
            return hit_pages
        if all_pages:
            pages = list(range(hit_pages))
        else:
            group = max(
                1, int(getattr(self, "tp_shard_share_g", [0, 0])[1])
            )
            my = int(getattr(self, "tp_rank", 0)) % max(
                1, int(getattr(self, "tp_shard_nranks", 1))
            )
            pages = [i for i in range(hit_pages) if i % group == my % group]
        if not pages:
            return hit_pages
        hits = self.storage_backend.batch_get_flat(
            self._indexer_scale_keys([batch_hashes[i] for i in pages]),
            [flat[k] for k in range(len(pages))],
            HiCacheStorageExtraInfo(prefix_keys=prefix_keys),
            # Already confirmed by the hit query / KV completion marker.
            verify=False,
        )
        n = 0
        for hit in hits:
            if not hit:
                break
            n += 1
        if n:
            hicache_page_unflatten_batch(
                self._indexer_scale_page_layers(),
                flat[:n],
                page_starts[pages[:n]],
                self.page_size,
            )
        if all_pages and n < hit_pages:
            logger.warning(
                "[hicache] index-K scale sidecar missing for page %d of %d; "
                "truncating the restored prefix",
                n,
                hit_pages,
            )
            return n
        return hit_pages

    def detach_storage_backend(self):
        """Detach (disable) storage backend at runtime.

        Requirement: no in-flight requests. This will stop storage threads and release
        the backend instance (best-effort close).
        """
        # Idempotent cleanup: even if `enable_storage` is already False,
        # we may still have leftover resources (threads/backend/process group) from a
        # previous partial detach. We attempt cleanup whenever possible.
        try:
            self._stop_storage_threads()
        except Exception as e:
            # Do not proceed tearing down backend/process group if threads are not
            # fully stopped; otherwise still-alive threads may touch released state.
            # Caller can retry detach.
            logger.exception("Stop storage threads failed: %s", e)
            # IMPORTANT: Do not silently succeed. Upper layers rely on exceptions here
            # to avoid flipping `enable_storage` flags while threads are still alive.
            raise RuntimeError("Stop storage threads failed; detach aborted.") from e

        # Best-effort destroy process groups created for storage ops.
        self._destroy_prefetch_sync_groups()

        # Best-effort close (some backends rely on GC/destructor).
        try:
            if (
                hasattr(self, "storage_backend")
                and self.storage_backend is not None
                and hasattr(self.storage_backend, "close")
            ):
                self.storage_backend.close()
        except Exception:
            logger.exception("Failed to close storage backend cleanly.")

        self.storage_backend = None
        self.storage_backend_type = None
        self.enable_storage = False
        self.flat_write = None
        self.flat_read = None
        self.flat_write_idx = None
        self.flat_read_idx = None
        self.flat_write_idx_scale = None
        self.flat_read_idx_scale = None
        self.has_l1l3_draft = False
        # The segment geometry follows the flat buffers, so drop it on detach;
        # the next attach rebuilds it (the name carries the slot size).
        self.tp_shard_shm = None
        self.tp_shard_views = None
        self.tp_shard_idx_views = None
        self.tp_shard_last_seq = []
        self.tp_shard_idx_last_seq = []
        # Stop the read-ahead consumer; the next attach starts a new one.
        if self.tp_shard_ahead_stop is not None:
            self.tp_shard_ahead_stop.set()
        self.tp_shard_ahead_queue = None
        self.tp_shard_ahead_stop = None
        self.tp_shard_ahead_pending = None
        self.page_get_func = self._generic_page_get
        self.page_set_func = self._generic_page_set
        # Now it's safe to clear the stop event for future re-attach.
        self.storage_stop_event.clear()

    def _generate_storage_config(
        self,
        model_name: Optional[str] = None,
        storage_backend_extra_config: Optional[dict] = None,
    ):
        if storage_backend_extra_config is None:
            storage_backend_extra_config = {}

        if is_dp_attention_enabled():
            self.tp_rank = get_attention_tp_rank()
            self.tp_size = get_attention_tp_size()
            self.dp_rank = get_attention_dp_rank()
        else:
            self.tp_rank = get_tensor_model_parallel_rank()
            self.tp_size = get_tensor_model_parallel_world_size()
            self.dp_rank = 0

        # Currently, NPUMLATokenToKVPool is the subclass of MLATokenToKVPool.
        is_mla_backend = isinstance(self.mem_pool_device, MLATokenToKVPool)
        # Least Common Multiple among heterogeneous tp size
        tp_lcm_size = storage_backend_extra_config.pop("tp_lcm_size", None)
        should_split_heads = False

        if tp_lcm_size:
            assert (
                tp_lcm_size % self.tp_size == 0
            ), "tp_lcm_size must be divisible by tp_size."
            should_split_heads = (
                not is_mla_backend
                and not self.l1l3_only
                and self.mem_pool_host.layout == "page_head"
                and tp_lcm_size > self.tp_size
            )

        attn_cp_rank, attn_cp_size = self.get_attn_cp_rank_and_size()

        # Two-tier: name a page by what it holds, never by who wrote it.
        key_digest = None
        if self.l1l3_only:
            key_digest = flat_kv_key_digest(
                model_name,
                self.mem_pool_device.dtype,
                self.page_size,
                int(getattr(self.mem_pool_device, "kv_cache_dim", 0) or 0),
                int(getattr(self.mem_pool_device, "index_head_dim", 0) or 0),
            )

        return HiCacheStorageConfig(
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            pp_rank=self.pp_rank,
            pp_size=self.pp_size,
            attn_cp_rank=attn_cp_rank,
            attn_cp_size=attn_cp_size,
            is_mla_model=is_mla_backend,
            enable_storage_metrics=self.enable_storage_metrics,
            # No L2 pool in the two-tier mode, so there is no host layout; the
            # flat blob keeps the page_first-equivalent (per-page contiguous)
            # encoding the backends already expect.
            is_page_first_layout=(
                True if self.l1l3_only else self.mem_pool_host.layout == "page_first"
            ),
            model_name=model_name,
            tp_lcm_size=tp_lcm_size,
            should_split_heads=should_split_heads,
            extra_config=storage_backend_extra_config,
            key_digest=key_digest,
        )

    def reset(self):
        self.stop_event.set()
        self.storage_stop_event.set()

        self.write_queue.clear()
        self.load_queue.clear()
        self.write_buffer.clear()
        self.load_buffer.clear()
        self.ack_write_queue.clear()
        self.ack_load_queue.clear()
        if self.enable_storage:
            self.prefetch_thread.join()
            self.backup_thread.join()
            # The aux thread only checks storage_stop_event between transfers,
            # so it must be joined *before* the event is cleared below. Otherwise
            # it survives the reset, follows the new prefetch_buffer and runs a
            # second concurrent transfer path on the same flat_read buffer and
            # the same broadcast slots.
            if getattr(self, "prefetch_io_aux_thread", None) is not None:
                try:
                    self.prefetch_buffer.put_nowait(None)
                except Exception:
                    pass
                self.prefetch_io_aux_thread.join()
                self.prefetch_io_aux_thread = None
            self.prefetch_queue.queue.clear()
            self.backup_queue.queue.clear()
            self.prefetch_revoke_queue.queue.clear()
            self.ack_backup_queue.queue.clear()

        self.stop_event.clear()
        self.storage_stop_event.clear()

        if self.enable_storage:
            self.prefetch_thread = threading.Thread(
                target=self.prefetch_thread_func, daemon=True
            )
            self.backup_thread = threading.Thread(
                target=self.backup_thread_func, daemon=True
            )
            self.prefetch_thread.start()
            self.backup_thread.start()

    def write(
        self,
        device_indices: torch.Tensor,
        priority: Optional[int] = None,
        node_id: int = -1,
    ) -> Optional[torch.Tensor]:
        """
        Back up KV caches from device memory to host memory.
        """
        host_indices = self.mem_pool_host.alloc(len(device_indices))
        if host_indices is None:
            return None
        self.write_queue.append(
            CacheOperation(host_indices, device_indices, node_id, priority)
        )
        self.start_writing()
        return host_indices

    def start_writing(self) -> None:
        if len(self.write_queue) == 0:
            return

        op = CacheOperation.merge_ops(self.write_queue)
        host_indices, device_indices = self.move_indices(
            op.host_indices, op.device_indices
        )
        self.write_queue.clear()

        if _hicache_debug():
            logger.info(
                "[hicache] L1->L2 copy: %d tokens, %d node(s), host%s <- device%s",
                host_indices.numel(),
                len(op.node_ids),
                _idx_range(host_indices),
                _idx_range(device_indices),
            )

        start_event = device_module.Event()
        finish_event = device_module.Event()

        start_event.record()
        with device_module.stream(self.write_stream):
            start_event.wait(self.write_stream)
            self.mem_pool_host.backup_from_device_all_layer(
                self.mem_pool_device, host_indices, device_indices, self.io_backend
            )
            if self.has_draft:
                self.mem_pool_host_draft.backup_from_device_all_layer(
                    self.mem_pool_device_draft,
                    host_indices,
                    device_indices,
                    self.io_backend,
                )
            finish_event.record()
            # NOTE: We must save the host indices and device indices here,
            # this is because we need to guarantee that these tensors are
            # still alive when the write stream is executing.
            if host_indices.is_cuda:
                host_indices.record_stream(self.write_stream)
            if device_indices.is_cuda:
                device_indices.record_stream(self.write_stream)

        self.ack_write_queue.append(HiCacheAck(start_event, finish_event, op.node_ids))

    def load(
        self,
        host_indices: torch.Tensor,
        priority: Optional[int] = None,
        node_id: int = -1,
    ) -> Optional[torch.Tensor]:
        """
        Load KV caches from host memory to device memory.
        """
        device_indices = self.mem_pool_device_allocator.alloc(len(host_indices))
        if device_indices is None:
            return None
        self.load_queue.append(
            CacheOperation(host_indices, device_indices, node_id, priority)
        )
        return device_indices

    def move_indices(self, host_indices: torch.Tensor, device_indices: torch.Tensor):
        # move indices to GPU if using kernels, to host if using direct indexing
        if self.io_backend == "kernel":
            if not host_indices.is_cuda:
                host_indices = host_indices.to(self.device, non_blocking=True)
            return host_indices, device_indices
        elif self.io_backend == "direct":
            if self.mem_pool_host.layout == "layer_first":
                device_indices = device_indices.cpu()
                host_indices, idx = host_indices.sort()
                return host_indices, device_indices.index_select(0, idx)
            elif self.mem_pool_host.layout == "page_first_direct":
                return host_indices, device_indices.cpu()
            else:
                raise ValueError(
                    f"Unsupported layout {self.mem_pool_host.layout!r} for io backend 'direct'"
                )
        elif self.io_backend == "kunpeng":
            # CPU-only backend: the L1 device pool and the L2 host pool are both
            # host DDR, so the indices are already on the right device and no
            # layout shuffle is needed -- hicache_page_copy_kunpeng pairs the
            # two index tensors directly.
            return host_indices, device_indices.cpu()
        elif self.io_backend == "kernel_ascend":
            return host_indices, device_indices.cpu()
        else:
            raise ValueError(f"Unsupported io backend")

    def start_loading(self) -> int:
        if len(self.load_queue) == 0:
            return -1

        producer_id = self.layer_done_counter.update_producer()
        op = CacheOperation.merge_ops(self.load_queue)
        host_indices, device_indices = self.move_indices(
            op.host_indices, op.device_indices
        )
        self.load_queue.clear()
        producer_event = self.layer_done_counter.events[producer_id]
        producer_event.start_event.record()

        if _hicache_debug():
            logger.info(
                "[hicache] L2->L1 copy: %d tokens, %d node(s), device%s <- host%s",
                device_indices.numel(),
                len(op.node_ids),
                _idx_range(device_indices),
                _idx_range(host_indices),
            )

        t_copy_start = time.perf_counter() if _hicache_debug() else 0.0
        if _hicache_debug():
            cpu_copy_start, rq_copy_start = _thread_stat()
        with device_module.stream(self.load_stream):
            producer_event.start_event.wait(self.load_stream)
            for i in range(self.layer_num):
                self.mem_pool_host.load_to_device_per_layer(
                    self.mem_pool_device,
                    host_indices,
                    device_indices,
                    i,
                    self.io_backend,
                )
                if self.has_draft and i < self.mem_pool_host_draft.layer_num:
                    self.mem_pool_host_draft.load_to_device_per_layer(
                        self.mem_pool_device_draft,
                        host_indices,
                        device_indices,
                        i,
                        self.io_backend,
                    )
                producer_event.complete(i)
            # NOTE: We must save the host indices and device indices here,
            # this is because we need to guarantee that these tensors are
            # still alive when the load stream is executing.
            if host_indices.is_cuda:
                host_indices.record_stream(self.load_stream)
            if device_indices.is_cuda:
                device_indices.record_stream(self.load_stream)

        if _hicache_debug():
            # The Kunpeng device module's stream is a synchronous no-op, so this
            # wall time is the real L2->L1 copy cost on that path.
            cpu_copy_end, rq_copy_end = _thread_stat()
            cpu_used = cpu_copy_end - cpu_copy_start
            wall = time.perf_counter() - t_copy_start
            logger.info(
                "[hicache] L2->L1 copy done: %d tokens, %.3fs, cpu=%.3fs "
                "offcpu=%.3fs rqwait=%ss",
                device_indices.numel(),
                wall,
                cpu_used,
                wall - cpu_used,
                _fmt_wait(rq_copy_end, rq_copy_start),
            )

        self.ack_load_queue.append(
            HiCacheAck(
                start_event=producer_event.start_event,
                finish_event=producer_event.finish_event,
                node_ids=op.node_ids,
            )
        )
        return producer_id

    def evict_device(self, device_indices: torch.Tensor) -> int:
        self.mem_pool_device_allocator.free(device_indices)
        return len(device_indices)

    def evict_host(self, host_indices: torch.Tensor, backup_only: bool = True) -> int:
        if not backup_only:
            raise ValueError("Other eviction policies are not supported yet.")

        self.mem_pool_host.free(host_indices)
        return len(host_indices)

    def set_draft_kv_pool(self, draft_device_pool, draft_host_pool=None) -> None:
        """Register the MTP draft pool for HiCache.

        Three-tier mode passes a host pool and piggybacks the draft on the
        L2/L3 transfers. Two-tier mode (l1l3_only) coalesces the draft KV and
        index-K into the target page blobs: only the geometry is validated
        here, and the buffers are built later by finalize_l1l3_io().
        """
        self.mem_pool_device_draft = draft_device_pool
        self.mem_pool_host_draft = draft_host_pool
        if draft_host_pool is not None:
            self.has_draft = True
            logger.info(
                "HiCache draft KV registered: %s (host %d slots)",
                type(draft_device_pool).__name__,
                draft_host_pool.size,
            )
            return
        self.has_draft = False
        if not self.l1l3_only:
            return
        layers = getattr(draft_device_pool, "kv_buffer", None)
        if (
            not layers
            or not isinstance(layers, (list, tuple))
            or int(getattr(draft_device_pool, "page_size", 0)) != self.page_size
            or not int(getattr(draft_device_pool, "kv_cache_dim", 0))
        ):
            logger.warning(
                "[hicache] draft pool geometry mismatch (page_size=%s/%s, "
                "kv_dim=%s); the L1<->L3 page blob stays target-only",
                getattr(draft_device_pool, "page_size", None),
                self.page_size,
                getattr(draft_device_pool, "kv_cache_dim", None),
            )
            return
        self.has_l1l3_draft = True

    def prefetch(
        self,
        request_id: str,
        host_indices: torch.Tensor,
        new_input_tokens: List[int],
        last_hash: Optional[str] = None,
        prefix_keys: Optional[List[str]] = None,
    ) -> PrefetchOperation:
        """
        Prefetch KV caches from storage backend to host memory.
        """
        operation = PrefetchOperation(
            request_id, host_indices, new_input_tokens, last_hash, prefix_keys
        )
        self.prefetch_queue.put(operation)
        return operation

    def terminate_prefetch(self, operation):
        operation.mark_terminate()
        return operation.completed_tokens, operation.hash_value

    def append_host_mem_release(self, host_indices: torch.Tensor):
        if host_indices.numel() == 0:
            return
        if self.l1l3_only:
            # No L2 pool in the two-tier mode: the released runs are L1 slots.
            pages = host_indices.split(self.page_size)
        else:
            pages = host_indices.split(self.mem_pool_host.page_size)
        for page in pages:
            self.host_mem_release_queue.put(page)

    def _page_get_zero_copy(
        self, operation, hash_values, host_indices, extra_info=None
    ):
        results = self.storage_backend.batch_get_v1(
            hash_values, host_indices, extra_info
        )
        inc = 0
        for i in range(len(hash_values)):
            if not results[i]:
                logger.warning(
                    f"Prefetch operation {operation.request_id} failed to retrieve page {hash_values[i]}."
                )
                break
            inc += self.page_size
        operation.increment(inc)

    # todo: deprecate
    def _generic_page_get(self, operation, hash_values, host_indices, extra_info=None):
        debug = _hicache_debug()
        t_alloc = t_read = 0.0
        if debug:
            t_start = time.perf_counter()
            cpu_start, rq_start = _thread_stat()
        # Coalescing backends keep a page's draft KV inside the target object:
        # the draft buffers are filled by the single backend call below, so the
        # page costs one open instead of two.
        coalesced = self.has_draft and self.storage_backend.supports_coalesced_pages()
        # Whole-batch path (Kunpeng): one C++ call reads the batch's page files and
        # scatters them into the L2 pools. The per-page path below pays several
        # Python -> C++ round trips per page, and this runs on a storage thread,
        # where each of those costs a GIL re-acquisition (tens of ms under load).
        batched = (
            self.storage_backend.supports_batched_page_load()
            and self.mem_pool_host.supports_batched_flat_io()
            and (not coalesced or self.mem_pool_host_draft.supports_batched_flat_io())
        )

        hits = None
        page_data = None
        draft_hits = None
        draft_dummy_dst = None
        if batched:
            # The data goes straight into the L2 pools; only the per-page hit
            # flags come back, as plain Python lists (no per-page tensor indexing
            # in the loop below).
            hits, draft_hits = self.storage_backend.batch_get_pages_into_pools(
                hash_values,
                self.mem_pool_host,
                host_indices,
                self.mem_pool_host_draft if coalesced else None,
                host_indices if coalesced else None,
            )
            if debug:
                # read and scatter are one call now, so they share the "read" slot
                t_read = time.perf_counter() - t_start
        else:
            dummy_page_dst = [
                self.mem_pool_host.get_dummy_flat_data_page() for _ in hash_values
            ]
            draft_dummy_dst = (
                [
                    self.mem_pool_host_draft.get_dummy_flat_data_page()
                    for _ in hash_values
                ]
                if coalesced
                else None
            )
            if debug:
                t_alloc = time.perf_counter() - t_start
            if coalesced:
                page_data, draft_hits = self.storage_backend.batch_get_coalesced_pages(
                    hash_values, dummy_page_dst, draft_dummy_dst
                )
            else:
                page_data = self.storage_backend.batch_get(hash_values, dummy_page_dst)
            if debug:
                t_read = time.perf_counter() - t_start - t_alloc
        if not batched and page_data is None:
            return
        for i in range(len(hash_values)):
            if not (hits[i] if batched else page_data[i] is not None):
                logger.warning(
                    f"Prefetch operation {operation.request_id} failed to retrieve page {hash_values[i]}."
                )
                break
            if not batched:
                # Must set the data before increasing the completed tokens.
                # Otherwise this page may be read before being set.
                self.mem_pool_host.set_from_flat_data_page(
                    host_indices[i * self.page_size],
                    page_data[i],
                )
            if not operation.increment(self.page_size):
                break  # Operation terminated by controller

        if coalesced and not batched:
            for i, hit in enumerate(draft_hits):
                if hit:
                    self.mem_pool_host_draft.set_from_flat_data_page(
                        host_indices[i * self.page_size], draft_dummy_dst[i]
                    )

        if debug:
            t_end = time.perf_counter()
            cpu_end, rq_end = _thread_stat()
            page_bytes = self.mem_pool_host.get_size_per_token() * self.page_size
            cpu_used = cpu_end - cpu_start
            logger.info(
                "[hicache] L3->L2 phases: %d page(s), alloc=%.3fs read=%.3fs "
                "set=%.3fs total=%.3fs, read=%.1f MB/s, cpu=%.3fs offcpu=%.3fs "
                "rqwait=%ss%s",
                len(hash_values),
                t_alloc,
                t_read,
                t_end - t_start - t_alloc - t_read,
                t_end - t_start,
                (len(hash_values) * page_bytes / 1e6 / t_read) if t_read > 0 else 0.0,
                cpu_used,
                (t_end - t_start) - cpu_used,
                _fmt_wait(rq_end, rq_start),
                " (batched: read+scatter in one call)" if batched else "",
            )

    def _page_transfer(self, operation):
        if self.l1l3_only:
            self._page_transfer_l1l3(operation)
            return
        # Transfer batch by batch
        debug = _hicache_debug()
        prefix_keys = operation.prefix_keys
        for i in range(0, len(operation.hash_value), self.storage_batch_size):
            batch_hashes = operation.hash_value[i : i + self.storage_batch_size]
            batch_host_indices = operation.host_indices[
                i * self.page_size : (i + len(batch_hashes)) * self.page_size
            ]

            t_batch_start = time.perf_counter() if debug else 0.0
            if debug:
                cpu_batch_start, rq_batch_start = _thread_stat()
            # Best-effort draft L3 read before publishing target completion.
            # Otherwise wait_complete can race and load back target KV before
            # draft KV reaches host memory. Coalescing backends read the draft
            # together with the target inside page_get_func instead, from the
            # very same object, so no second open per page is needed.
            if self.has_draft and not self.storage_backend.supports_coalesced_pages():
                self._draft_page_get(batch_hashes, batch_host_indices)
            t_after_draft = time.perf_counter() if debug else 0.0

            prev_completed_tokens = operation.completed_tokens
            # Get one batch token, and update the completed_tokens if succeed
            extra_info = HiCacheStorageExtraInfo(prefix_keys=prefix_keys)
            self.page_get_func(operation, batch_hashes, batch_host_indices, extra_info)

            if debug:
                t_end = time.perf_counter()
                cpu_batch_end, rq_batch_end = _thread_stat()
                cpu_used = cpu_batch_end - cpu_batch_start
                logger.info(
                    "[hicache] L3->L2 read: req=%s, %d page(s), host%s, done=%d/%d, "
                    "draft=%.3fs kv=%.3fs total=%.3fs, cpu=%.3fs offcpu=%.3fs "
                    "rqwait=%ss",
                    operation.request_id,
                    len(batch_hashes),
                    _idx_range(batch_host_indices),
                    operation.completed_tokens,
                    len(operation.hash_value) * self.page_size,
                    t_after_draft - t_batch_start,
                    t_end - t_after_draft,
                    t_end - t_batch_start,
                    cpu_used,
                    (t_end - t_batch_start) - cpu_used,
                    _fmt_wait(rq_batch_end, rq_batch_start),
                )

            # Check termination
            if (
                operation.completed_tokens
                != prev_completed_tokens + len(batch_hashes) * self.page_size
            ):
                operation.mark_terminate()
                break  # Some operations fail or operation terminated by controller

            if prefix_keys and len(prefix_keys) > 0:
                prefix_keys += batch_hashes

    def _tp_shard_active(self):
        if not getattr(self, "tp_shard_enabled", False) or not getattr(
            self, "l1l3_only", False
        ):
            return False
        if getattr(self, "tp_shard_shm", None) is None:
            try:
                self._init_tp_shard()
            except Exception:
                # A broken group setup must not disable prefetching for this
                # rank (the whole TP group would then lose L3 reuse); fall back
                # to the per-rank read path for this process.
                self.tp_shard_enabled = False
                self.tp_shard_shm = None
                logger.exception(
                    "[hicache] tp-shard init failed; disabling the cooperative "
                    "read on this rank and falling back to per-rank reads"
                )
                return False
        return self.tp_shard_shm is not None

    def _share_group_size(self, kind: str) -> int:
        """Share group of ``kind`` when that pool lives in a shared segment.

        ``SGLANG_KUNPENG_KV_SHARE_GROUP`` / ``..._INDEXER_SHARE_GROUP`` = 4/8/16
        make that group's ranks write ONE physical L1 pool, so a staged region
        has to be scattered once per group instead of once per rank. 0 and 1
        mean a private L1 (baseline; 1 is an alias of 0) or a group that does
        not divide this TP shard / does not place this rank where the shard
        expects it, in which case the per-rank scatter is kept.
        """
        try:
            from sglang.srt.hardware_backend.cpu_kunpeng.shared_kv_pool import (
                get_share_group,
                get_share_state,
            )
        except Exception:
            return 0
        state = get_share_state(kind)
        if not state["enabled"]:
            return 0
        group = int(get_share_group(kind))
        shards = int(self.tp_shard_nranks)
        if group <= 1 or group > shards or shards % group != 0:
            logger.warning(
                "[hicache] tp-shard: ignoring share group %d of the %s pool "
                "(TP shard has %d rank(s)); keeping the per-rank scatter",
                group,
                kind,
                shards,
            )
            return 0
        my = int(self.tp_rank) % shards
        if int(state["intra_group_rank"]) != my % group:
            logger.warning(
                "[hicache] tp-shard: rank %d sits at intra=%d of the %s share "
                "group but the TP shard expects intra=%d; keeping the per-rank "
                "scatter",
                my,
                int(state["intra_group_rank"]),
                kind,
                my % group,
            )
            return 0
        return group

    def _init_tp_shard(self):
        """One segment per (node, DP rank); one page-interleaved region per rank."""
        import hashlib
        import socket
        from multiprocessing import shared_memory

        self.tp_shard_nranks = int(self.tp_size)
        # Pages per rank in one batch; the tail batch leaves high ranks empty.
        self.tp_shard_cap = max(
            1,
            (self.flat_io_batch_pages + self.tp_shard_nranks - 1)
            // self.tp_shard_nranks,
        )
        self.tp_shard_page_bytes = (
            self.flat_read[0].numel() * self.flat_read.element_size()
        )
        self.tp_shard_timeout = float(
            os.environ.get("SGLANG_KUNPENG_HICACHE_TP_SHARD_TIMEOUT", "10")
        )
        # Ping-pong slots; each extra slot costs another nranks*cap*page_bytes.
        self.tp_shard_slots = max(
            2, int(os.environ.get("SGLANG_KUNPENG_HICACHE_TP_SHARD_SLOTS", "2"))
        )
        self.tp_shard_last_seq = [0] * self.tp_shard_slots
        self.tp_shard_no_ack_wait = False
        # Per-rank pub/ack/mask triplets for the KV and index-K shards, plus one
        # (seq, ok) record per rank and kind of the shared-L1 barrier (see
        # ``_shard_grp_sync``): 16 bytes each -> 32 * n.
        n = self.tp_shard_nranks
        self.tp_shard_pub_off = 64
        self.tp_shard_ack_off = 64 + 8 * n
        self.tp_shard_mask_off = 64 + 16 * n
        self.tp_shard_idx_pub_off = 64 + 24 * n
        self.tp_shard_idx_ack_off = 64 + 32 * n
        self.tp_shard_idx_mask_off = 64 + 40 * n
        self.tp_shard_grp_off = 64 + 48 * n
        self.tp_shard_idx_grp_off = self.tp_shard_grp_off + 16 * n
        self.tp_shard_data_off = self.tp_shard_idx_grp_off + 16 * n
        # Share group of [KV, index-K] when that pool is shared in THIS process
        # (SGLANG_KUNPENG_{KV,INDEXER}_SHARE_GROUP=4/8/16); 0 = private L1, in
        # which case every rank still scatters every region (baseline).
        self.tp_shard_share_g = [
            self._share_group_size("kv"),
            self._share_group_size("indexer"),
        ]
        if any(self.tp_shard_share_g):
            logger.info(
                "[hicache] tp-shard shared-L1: kv_group=%d idx_group=%d "
                "(nranks=%d); each region is scattered once per share group",
                self.tp_shard_share_g[0],
                self.tp_shard_share_g[1],
                n,
            )
        self.tp_shard_idx_page_bytes = 0
        if self.indexer_page_elems and self.flat_read_idx is not None:
            self.tp_shard_idx_page_bytes = (
                self.indexer_page_elems * self.flat_read_idx.element_size()
            )
        self.tp_shard_idx_data_off = (
            self.tp_shard_data_off
            + n * self.tp_shard_cap * self.tp_shard_page_bytes
        )
        self.tp_shard_slot_bytes = (
            self.tp_shard_idx_data_off
            + n * self.tp_shard_cap * self.tp_shard_idx_page_bytes
        )
        key = hashlib.md5(
            f"{socket.gethostname()}:{os.environ.get('SGLANG_DP_RANK', '0')}".encode()
        ).hexdigest()[:12]
        # Geometry is part of the name: never attach a stale segment. ``_v2``
        # also covers the header growth of the shared-L1 barrier, whose 32*n
        # bytes can be lost in the KB-truncated slot size.
        name = (
            f"sgk_hicache_shard_{key}_{self.tp_shard_slot_bytes >> 10}K"
            f"_s{self.tp_shard_slots}_v2"
        )
        size = self.tp_shard_slots * self.tp_shard_slot_bytes
        try:
            shm = shared_memory.SharedMemory(name=name, create=True, size=size)
        except FileExistsError:
            shm = shared_memory.SharedMemory(name=name)
        self.tp_shard_shm = shm
        # Region views: [slot][rank] -> [tp_shard_cap, blob_elems]. The owner
        # reads L3 into the per-rank flat buffer and copies its shard here, the
        # consumers copy straight out of the region into their own L1.
        blob_elems = self.flat_read.size(1)
        self.tp_shard_views = [
            torch.frombuffer(
                shm.buf,
                dtype=self.flat_read.dtype,
                count=self.tp_shard_nranks * self.tp_shard_cap * blob_elems,
                offset=slot * self.tp_shard_slot_bytes + self.tp_shard_data_off,
            ).view(self.tp_shard_nranks, self.tp_shard_cap, blob_elems)
            for slot in range(self.tp_shard_slots)
        ]
        # First touch of this rank's own regions only: each region then sits on
        # the NUMA node of the rank that writes it, and every rank reads them.
        my = int(self.tp_rank) % self.tp_shard_nranks
        for slot in range(self.tp_shard_slots):
            self.tp_shard_views[slot][my].zero_()
        # Index-K regions: one row per page, same rank split as the KV shard.
        self.tp_shard_idx_views = None
        self.tp_shard_idx_last_seq = [0] * self.tp_shard_slots
        if self.tp_shard_idx_page_bytes:
            self.tp_shard_idx_views = [
                torch.frombuffer(
                    shm.buf,
                    dtype=self.flat_read_idx.dtype,
                    count=(
                        self.tp_shard_nranks
                        * self.tp_shard_cap
                        * self.indexer_page_elems
                    ),
                    offset=(
                        slot * self.tp_shard_slot_bytes + self.tp_shard_idx_data_off
                    ),
                ).view(
                    self.tp_shard_nranks, self.tp_shard_cap, self.indexer_page_elems
                )
                for slot in range(self.tp_shard_slots)
            ]
            for slot in range(self.tp_shard_slots):
                self.tp_shard_idx_views[slot][my].zero_()
        # Read-ahead: the prefetch core reads batch i+1 while the aux core gathers i.
        self.tp_shard_ahead_pending = None
        import queue as _queue

        self.tp_shard_ahead_queue = _queue.Queue(maxsize=1)
        self.tp_shard_ahead_stop = threading.Event()
        threading.Thread(
            target=self._tp_shard_ahead_func,
            name="hicache_shard_ahead",
            daemon=True,
        ).start()
        if _hicache_debug():
            logger.info(
                "[hicache] tp-shard: %s rank=%d slots=%d/%d pages=%d "
                "page=%dB idx=%dB timeout=%.0fs share_group=kv%d/idx%d",
                name,
                self.tp_rank,
                self.tp_shard_slots,
                self.tp_shard_nranks,
                self.tp_shard_cap,
                self.tp_shard_page_bytes,
                self.tp_shard_idx_page_bytes,
                self.tp_shard_timeout,
                self.tp_shard_share_g[0],
                self.tp_shard_share_g[1],
            )
        # Warm up every slot: the segment itself is the barrier (each rank waits
        # for all peers to publish the sentinel seq before touching regions,
        # because rank start-up times differ by seconds), then touch every
        # region once so the first request does not pay the cold cross-rank read
        # inside its gather.
        t0 = time.perf_counter()
        try:
            for slot in range(self.tp_shard_slots):
                seq = (1 << 64) - 1 - slot
                self._shard_publish(slot, my, seq, 0)
                ready = []
                deadline = time.monotonic() + self.tp_shard_timeout
                for k in range(n):
                    r = (my + k) % n
                    while not self._shard_ready(slot, r, seq):
                        if time.monotonic() > deadline:
                            break
                        time.sleep(0.0005)
                    else:
                        ready.append(r)
                for r in ready:
                    self.flat_read[: self.tp_shard_cap].copy_(
                        self.tp_shard_views[slot][r][: self.tp_shard_cap]
                    )
                    if self.tp_shard_idx_views is not None:
                        self.flat_read_idx[: self.tp_shard_cap].copy_(
                            self.tp_shard_idx_views[slot][r][: self.tp_shard_cap]
                        )
                self._shard_ack(slot, seq)
                self.tp_shard_last_seq[slot] = seq
                if _hicache_debug() and len(ready) < n:
                    logger.warning(
                        "[hicache] tp-shard warmup: %d/%d rank(s) missing on %s",
                        n - len(ready),
                        n,
                        name,
                    )
            if _hicache_debug():
                logger.info(
                    "[hicache] tp-shard warmup done: slots=%d elapsed=%.3fs",
                    self.tp_shard_slots,
                    time.perf_counter() - t0,
                )
        except Exception:
            logger.exception("[hicache] tp-shard warmup failed")

    def _shard_offsets(self, idx):
        """(pub, ack, mask) header offsets of the KV or the index-K shard."""
        if idx:
            return (
                self.tp_shard_idx_pub_off,
                self.tp_shard_idx_ack_off,
                self.tp_shard_idx_mask_off,
            )
        return self.tp_shard_pub_off, self.tp_shard_ack_off, self.tp_shard_mask_off

    def _shard_publish(self, slot, rank, seq, kv_mask, idx=False):
        """Publish one rank's shard: the hit mask first, then the ready flag."""
        import struct

        pub_off, _, mask_off = self._shard_offsets(idx)
        base = slot * self.tp_shard_slot_bytes
        struct.pack_into(
            "<Q",
            self.tp_shard_shm.buf,
            base + mask_off + 8 * rank,
            kv_mask,
        )
        # Payload and mask are written before this flag.
        struct.pack_into(
            "<Q",
            self.tp_shard_shm.buf,
            base + pub_off + 8 * rank,
            seq,
        )

    def _shard_ready(self, slot, rank, seq, idx=False) -> bool:
        import struct

        pub_off, _, _ = self._shard_offsets(idx)
        return (
            struct.unpack_from(
                "<Q",
                self.tp_shard_shm.buf,
                slot * self.tp_shard_slot_bytes + pub_off + 8 * rank,
            )[0]
            == seq
        )

    def _shard_region_mask(self, slot, rank, idx=False) -> int:
        import struct

        _, _, mask_off = self._shard_offsets(idx)
        return struct.unpack_from(
            "<Q",
            self.tp_shard_shm.buf,
            slot * self.tp_shard_slot_bytes + mask_off + 8 * rank,
        )[0]

    def _shard_wait_publish(self, slot, rank, seq, idx=False):
        """Wait for ``rank`` to publish the batch tagged ``seq``; return its mask."""
        deadline = time.monotonic() + self.tp_shard_timeout
        while True:
            if self._shard_ready(slot, rank, seq, idx):
                return True, self._shard_region_mask(slot, rank, idx)
            if time.monotonic() > deadline:
                return False, 0
            time.sleep(0.0005)

    def _shard_ack(self, slot, seq, idx=False):
        import struct

        _, ack_off, _ = self._shard_offsets(idx)
        struct.pack_into(
            "<Q",
            self.tp_shard_shm.buf,
            slot * self.tp_shard_slot_bytes
            + ack_off
            + 8 * (int(self.tp_rank) % self.tp_shard_nranks),
            seq,
        )

    def _shard_wait_acks(self, slot, seq, idx=False) -> bool:
        """Wait until every rank released the previous use of ``slot``."""
        import struct

        _, ack_off, _ = self._shard_offsets(idx)
        base = slot * self.tp_shard_slot_bytes + ack_off
        my = int(self.tp_rank) % self.tp_shard_nranks
        pending = {rank for rank in range(self.tp_shard_nranks) if rank != my}
        deadline = time.monotonic() + self.tp_shard_timeout
        while pending:
            for rank in list(pending):
                acked = struct.unpack_from(
                    "<Q", self.tp_shard_shm.buf, base + 8 * rank
                )[0]
                if acked == seq:
                    pending.discard(rank)
            if not pending:
                return True
            if time.monotonic() > deadline:
                self.tp_shard_no_ack_wait = True
                logger.warning(
                    "[hicache] tp-shard ack timeout: slot=%d seq=%d, %d/%d rank(s) "
                    "pending ranks=%s; publishing without the wait from now on",
                    slot,
                    seq,
                    len(pending),
                    self.tp_shard_nranks - 1,
                    sorted(pending),
                )
                return False
            time.sleep(0.0005)
        return True

    def _shard_page_count(self, rank, pages) -> int:
        """Pages of a ``pages``-long batch that belong to ``rank``."""
        if rank >= pages:
            return 0
        return (pages - 1 - rank) // self.tp_shard_nranks + 1

    def _tp_shard_ahead_func(self):
        """Read-ahead consumer: own shard of one batch, on the prefetch core."""
        import queue as _queue

        _pin_storage_thread("tp_shard_ahead")
        stop = self.tp_shard_ahead_stop
        while not stop.is_set():
            try:
                job = self.tp_shard_ahead_queue.get(timeout=0.5)
            except _queue.Empty:
                continue
            if job is None:
                return
            try:
                self._tp_shard_read_own(job)
            except Exception:
                job.error = True
                logger.exception(
                    "[hicache] tp-shard read-ahead failed: batch=%d", job.batch_idx
                )
            finally:
                job.done.set()

    def _tp_shard_read_own(self, job):
        """Read this rank's shard into its region and publish it."""
        with self.tp_shard_ahead_lock:
            slot, pages = job.slot, job.pages
            nranks = self.tp_shard_nranks
            my = int(self.tp_rank) % nranks
            last = self.tp_shard_last_seq[slot]
            if last and not self.tp_shard_no_ack_wait:
                self._shard_wait_acks(slot, last)
            n_mine = self._shard_page_count(my, pages)
            kv_mask = 0
            if n_mine:
                hits = self.storage_backend.batch_get_flat(
                    [job.hashes[j] for j in range(my, pages, nranks)],
                    [self.flat_read[s] for s in range(n_mine)],
                    HiCacheStorageExtraInfo(prefix_keys=job.prefix_keys),
                    # Just confirmed by the hit query on this rank.
                    verify=False,
                )
                for s, hit in enumerate(hits):
                    if hit:
                        kv_mask |= 1 << s
                np.copyto(
                    self.tp_shard_views[slot][my][:n_mine].view(torch.uint8).numpy(),
                    self.flat_read[:n_mine].view(torch.uint8).numpy(),
                )
            self._shard_publish(slot, my, job.seq, kv_mask)
            self.tp_shard_last_seq[slot] = job.seq
            job.published = True

    def _tp_shard_ahead_submit(self, operation, op_tag, i, batch_idx, prefix_keys):
        hashes = operation.hash_value[i : i + self.storage_batch_size]
        if not hashes or self.tp_shard_ahead_queue is None:
            return
        seq = ((op_tag << 32) | (batch_idx & 0xFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        self.tp_shard_ahead_pending = _ShardAheadJob(
            len(hashes),
            list(hashes),
            list(prefix_keys) if prefix_keys else None,
            seq,
            batch_idx % self.tp_shard_slots,
            batch_idx,
        )
        self.tp_shard_ahead_queue.put(self.tp_shard_ahead_pending)

    def _tp_shard_ahead_drain(self):
        """Drop the queued job; ack the slot this rank will never gather."""
        job, self.tp_shard_ahead_pending = self.tp_shard_ahead_pending, None
        if job is None:
            return
        if job.done.wait(timeout=self.tp_shard_timeout) and job.published:
            self._shard_ack(job.slot, job.seq)
        else:
            logger.warning(
                "[hicache] tp-shard ahead dropped: batch=%d", job.batch_idx
            )

    def _shard_gather(
        self, operation, slot, seq, batch_idx, pages, layers, views, starts,
        page_size, idx=False,
    ):
        """Copy the published regions into L1; returns (ok, hit_pages).

        Private L1 (share group 0): every rank scatters all ``nranks`` regions,
        i.e. it copies ``(nranks - 1)/nranks`` of the batch from its peers.
        Shared L1 (SGLANG_KUNPENG_{KV,INDEXER}_SHARE_GROUP = 4/8/16): the group's
        ranks write ONE physical pool, so a region is scattered by its owner
        when it belongs to my group and by exactly one member of my group
        otherwise; ``_shard_grp_sync`` replaces the local completion because the
        pool is only complete once every member wrote its share.
        """
        nranks = self.tp_shard_nranks
        my = int(self.tp_rank) % nranks
        order = [(my + k) % nranks for k in range(nranks)]
        tag = "tp-shard idx" if idx else "tp-shard"
        fail = f"[hicache] {tag} fallback: req=%s batch=%d rank=%d"
        gone = f"[hicache] {tag} recycled: req=%s batch=%d rank=%d"
        group = getattr(self, "tp_shard_share_g", [0, 0])[1 if idx else 0]
        masks = [0] * nranks
        ok_all = True
        for r in order:
            ok, mask = self._shard_wait_publish(slot, r, seq, idx)
            if not ok:
                logger.warning(fail, operation.request_id, batch_idx, r)
                ok_all = False
                break
            masks[r] = mask
            if not self._shard_mine(r, my, group):
                continue
            n_r = self._shard_page_count(r, pages)
            if not n_r:
                continue
            # Own pages: never read flat_read here, the read-ahead may refill it.
            src = views[slot][r][:n_r]
            st = starts[r::nranks].contiguous()
            hicache_page_unflatten_batch(layers, src, st, page_size)
            if not self._shard_ready(slot, r, seq, idx):
                logger.warning(gone, operation.request_id, batch_idx, r)
                ok_all = False
                break
        if group > 0:
            ok_all = self._shard_grp_sync(slot, seq, my, group, ok_all, idx)
            if not ok_all:
                logger.warning(
                    "[hicache] %s shared-L1 barrier failed: req=%s batch=%d "
                    "rank=%d; the group reads the full batch per rank instead",
                    tag,
                    operation.request_id,
                    batch_idx,
                    my,
                )
        hit_pages = 0
        if ok_all:
            hit_pages = pages
            for j in range(pages):
                if not (masks[j % nranks] >> (j // nranks)) & 1:
                    hit_pages = j
                    break
        return ok_all, hit_pages

    def _shard_mine(self, rank: int, my: int, group: int) -> bool:
        """Whether THIS rank scatters region ``rank`` into its L1 pool.

        ``group == 0``: private pool, every rank needs every region.
        Otherwise my group owns one physical pool: a region of my own group is
        scattered by its owner only, and a region of another group by exactly one
        member of my group, so the group pays one scatter per region instead of
        ``group``. The assignment is a pure function of the rank ids, so every
        member computes the same split without any handshake.
        """
        if group <= 0:
            return True
        gbase = (my // group) * group
        if gbase <= rank < gbase + group:
            return rank == my
        nranks = self.tp_shard_nranks
        foreign = [r for r in range(nranks) if not (gbase <= r < gbase + group)]
        return foreign.index(rank) % group == my - gbase

    def _shard_grp_sync(self, slot, seq, my, group, my_ok, idx=False) -> bool:
        """Shared-L1 barrier: publish my status, wait for the group, return all-ok.

        A rank may only report the batch as prefetched once every member wrote
        its share of the shared pool. Any failure (publish timeout, recycled
        region, barrier timeout) makes the WHOLE group fall back to the per-rank
        full read: serving a partially written shared pool would read stale KV.
        """
        self._shard_grp_publish(slot, my, seq, my_ok, idx)
        gbase = (my // group) * group
        pending = {r for r in range(gbase, gbase + group) if r != my}
        ok = my_ok
        deadline = time.monotonic() + self.tp_shard_timeout
        while pending:
            for r in list(pending):
                ready, ok_r = self._shard_grp_read(slot, r, seq, idx)
                if ready:
                    pending.discard(r)
                    ok = ok and ok_r
            if not pending:
                break
            if time.monotonic() > deadline:
                logger.warning(
                    "[hicache] tp-shard group barrier timeout: slot=%d seq=%d, "
                    "%d/%d rank(s) pending=%s",
                    slot,
                    seq,
                    len(pending),
                    group - 1,
                    sorted(pending),
                )
                return False
            time.sleep(0.0005)
        return ok

    def _shard_grp_publish(self, slot, rank, seq, ok, idx=False):
        """Publish the (seq, ok) record of one rank; ``seq`` is written LAST."""
        import struct

        off = self.tp_shard_idx_grp_off if idx else self.tp_shard_grp_off
        base = slot * self.tp_shard_slot_bytes + off + 16 * rank
        struct.pack_into("<Q", self.tp_shard_shm.buf, base + 8, 1 if ok else 0)
        struct.pack_into("<Q", self.tp_shard_shm.buf, base, seq)

    def _shard_grp_read(self, slot, rank, seq, idx=False):
        """``(published this seq, ok)`` of one rank's shared-L1 record."""
        import struct

        off = self.tp_shard_idx_grp_off if idx else self.tp_shard_grp_off
        base = slot * self.tp_shard_slot_bytes + off + 16 * rank
        if struct.unpack_from("<Q", self.tp_shard_shm.buf, base)[0] != seq:
            return False, False
        return True, struct.unpack_from("<Q", self.tp_shard_shm.buf, base + 8)[0] != 0

    def _l1l3_read_scatter_batch(self, batch_hashes, batch_indices, prefix_keys):
        """Read one whole batch per-rank from L3 and scatter it into L1.

        Returns the number of leading pages that landed in L1 (0 when the first
        page is missing).
        """
        pages = len(batch_hashes)
        extra_info = HiCacheStorageExtraInfo(prefix_keys=prefix_keys)
        hits = self.storage_backend.batch_get_flat(
            batch_hashes,
            [self.flat_read[j] for j in range(pages)],
            extra_info,
        )
        hit_pages = 0
        for hit in hits:
            if not hit:
                break
            hit_pages += 1
        if hit_pages and self.indexer_page_elems:
            # Index-K carries no marker of its own: the KV page's ``.done`` is
            # written only after every stage closed its Index-K object, and the
            # KV page hit above already proved that.
            idx_hits = self.storage_backend.batch_get_flat(
                self._indexer_keys(batch_hashes[:hit_pages]),
                [self.flat_read_idx[j] for j in range(hit_pages)],
                extra_info,
                verify=False,
            )
            idx_hit_pages = 0
            for hit in idx_hits:
                if not hit:
                    break
                idx_hit_pages += 1
            hit_pages = min(hit_pages, idx_hit_pages)
        if hit_pages:
            page_starts = self._device_page_starts(
                batch_indices[: hit_pages * self.page_size],
                hit_pages,
                "L3->L1",
            )
            # fp8 index-K restores its ue8m0 scales from the @idks sidecar;
            # a missing sidecar truncates the prefix (never restore codes with
            # an unknown scale).
            if self.indexer_scale_page_elems:
                hit_pages = self._restore_index_k_scales(
                    batch_hashes, hit_pages, page_starts, prefix_keys
                )
        if hit_pages:
            hicache_page_unflatten_batch(
                self.l1l3_kv_layers,
                self.flat_read[:hit_pages],
                page_starts[:hit_pages],
                self.page_size,
            )
            if self.indexer_page_elems:
                hicache_page_unflatten_batch(
                    self._indexer_page_layers(),
                    self.flat_read_idx[:hit_pages],
                    page_starts[:hit_pages] // self.page_size,
                    1,
                )
        return hit_pages

    def _page_transfer_l1l3_shard(self, operation):
        """Cooperative L3 -> L1 read: rank r fetches pages r, r+nranks, ..., and
        the regions are scattered into L1 (all of them per rank when the L1 pool
        is private, one share per rank when the pool is shared by a group); only
        the leading run of hits is published, after its bytes landed in L1.
        """
        import zlib

        debug = _hicache_debug()
        prefix_keys = operation.prefix_keys
        layers = self.l1l3_kv_layers
        nranks = self.tp_shard_nranks
        my = int(self.tp_rank) % nranks
        op_tag = zlib.crc32(operation.request_id.encode())
        shared_ok = True
        for i in range(0, len(operation.hash_value), self.storage_batch_size):
            batch_hashes = operation.hash_value[i : i + self.storage_batch_size]
            pages = len(batch_hashes)
            batch_indices = operation.host_indices[
                i * self.page_size : (i + pages) * self.page_size
            ]
            batch_idx = i // self.storage_batch_size
            slot = batch_idx % self.tp_shard_slots
            # Derived from the request and the batch index, so every rank
            # computes the same tag without a shared counter.
            seq = ((op_tag << 32) | (batch_idx & 0xFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
            page_starts = self._device_page_starts(batch_indices, pages, "L3->L1")

            t_b = time.perf_counter() if debug else 0.0
            t_wait = t_read = 0.0

            # ---- own shard: the read-ahead published it while we gathered i-1 ----
            if self.tp_shard_ahead_pending is None:
                self._tp_shard_ahead_submit(operation, op_tag, i, batch_idx, prefix_keys)
            job = self.tp_shard_ahead_pending
            self.tp_shard_ahead_pending = None
            if not job.done.wait(timeout=self.tp_shard_timeout) or job.error:
                logger.warning(
                    "[hicache] tp-shard ahead late: batch=%d", job.batch_idx
                )
            self._tp_shard_ahead_submit(
                operation,
                op_tag,
                i + self.storage_batch_size,
                batch_idx + 1,
                (prefix_keys + batch_hashes) if prefix_keys else None,
            )
            if debug:
                t_read = time.perf_counter() - t_b

            # ---- all-gather: copy every region into L1, staggered by rank ----
            if shared_ok:
                shared_ok, hit_pages = self._shard_gather(
                    operation, slot, seq, batch_idx, pages,
                    layers, self.tp_shard_views, page_starts, self.page_size,
                )
            self._shard_ack(slot, seq)

            if not shared_ok:
                # Fallback reuses flat_read: wait for the in-flight read.
                if self.tp_shard_ahead_pending is not None:
                    self.tp_shard_ahead_pending.done.wait(
                        timeout=self.tp_shard_timeout
                    )
                hit_pages = self._l1l3_read_scatter_batch(
                    batch_hashes, batch_indices, prefix_keys
                )

            if shared_ok and hit_pages and self.indexer_page_elems:
                # Same "@idx" key on every rank, so shard it like the MLA latent.
                idx_page_starts = page_starts[:hit_pages] // self.page_size
                idx_seq = seq ^ 0x9E3779B97F4A7C15
                n_mine_idx = self._shard_page_count(my, hit_pages)
                idx_mask = 0
                idx_ok = self.tp_shard_idx_views is not None
                if idx_ok:
                    if (
                        self.tp_shard_idx_last_seq[slot]
                        and not self.tp_shard_no_ack_wait
                    ):
                        self._shard_wait_acks(
                            slot, self.tp_shard_idx_last_seq[slot], idx=True
                        )
                    if n_mine_idx:
                        idx_hits = self.storage_backend.batch_get_flat(
                            self._indexer_keys(batch_hashes[my:hit_pages:nranks]),
                            [self.flat_read_idx[s] for s in range(n_mine_idx)],
                            HiCacheStorageExtraInfo(prefix_keys=prefix_keys),
                            # Already confirmed by the hit query.
                            verify=False,
                        )
                        for s, hit in enumerate(idx_hits):
                            if hit:
                                idx_mask |= 1 << s
                        np.copyto(
                            self.tp_shard_idx_views[slot][my][:n_mine_idx]
                            .view(torch.uint8)
                            .numpy(),
                            self.flat_read_idx[:n_mine_idx].view(torch.uint8).numpy(),
                        )
                    self._shard_publish(slot, my, idx_seq, idx_mask, idx=True)
                    self.tp_shard_idx_last_seq[slot] = idx_seq
                    idx_ok, idx_hit_pages = self._shard_gather(
                        operation, slot, idx_seq, batch_idx, hit_pages,
                        self._indexer_page_layers(), self.tp_shard_idx_views,
                        idx_page_starts, 1, idx=True,
                    )
                    self._shard_ack(slot, idx_seq, idx=True)
                    if idx_ok:
                        hit_pages = idx_hit_pages
                if not idx_ok:
                    # Per-rank fallback: read the whole index-K prefix.
                    idx_hits = self.storage_backend.batch_get_flat(
                        self._indexer_keys(batch_hashes[:hit_pages]),
                        [self.flat_read_idx[j] for j in range(hit_pages)],
                        HiCacheStorageExtraInfo(prefix_keys=prefix_keys),
                        verify=False,
                    )
                    idx_hit_pages = 0
                    for hit in idx_hits:
                        if not hit:
                            break
                        idx_hit_pages += 1
                    if idx_hit_pages < hit_pages:
                        hit_pages = idx_hit_pages
                    if hit_pages:
                        hicache_page_unflatten_batch(
                            self._indexer_page_layers(),
                            self.flat_read_idx[:hit_pages],
                            page_starts[:hit_pages] // self.page_size,
                            1,
                        )
                if hit_pages:
                    # fp8 index-K scales ride in the @idks sidecar; the read is
                    # split across the index-K share group, which scatters into
                    # the one buffer its ranks share.
                    self._restore_index_k_scales(
                        batch_hashes,
                        hit_pages,
                        page_starts,
                        prefix_keys,
                        all_pages=False,
                    )

            if hit_pages == 0:
                operation.mark_terminate()
                break
            still_running = operation.increment(hit_pages * self.page_size)
            if debug:
                t_end = time.perf_counter()
                operation.read_wait += t_wait
                operation.read_own += t_read
                operation.read_gather += t_end - t_b - t_wait - t_read
                operation.read_batches += 1
            if not still_running:
                operation.mark_terminate()
                break
            if hit_pages != pages:
                for j in range(hit_pages, pages):
                    logger.warning(
                        f"Prefetch operation {operation.request_id} failed to "
                        f"retrieve page {batch_hashes[j]}."
                    )
                operation.mark_terminate()
                break
            if prefix_keys and len(prefix_keys) > 0:
                prefix_keys += batch_hashes

        # Ack the last queued job that was never gathered.
        self._tp_shard_ahead_drain()

    def _page_transfer_l1l3(self, operation):
        if self._tp_shard_active():
            return self._page_transfer_l1l3_shard(operation)
        return self._page_transfer_l1l3_plain(operation)

    def _page_transfer_l1l3_plain(self, operation):
        """Two-tier L3 -> L1 read: get a batch into the flat buffer, then scatter
        it straight into the batch's pre-allocated L1 device slots.

        Runs on the prefetch I/O aux thread, which kupl does not know about, so
        both the backend call and the scatter stay serial (the batch scatter is
        the serial kernel, not the parallel ``hicache_page_copy`` used from the
        scheduler thread).

        Ordering contract, same as the pool path: the data must be in L1 before
        ``completed_tokens`` moves, because the scheduler thread publishes the
        node as soon as it observes the completed tokens.
        """
        debug = _hicache_debug()
        prefix_keys = operation.prefix_keys
        for i in range(0, len(operation.hash_value), self.storage_batch_size):
            batch_hashes = operation.hash_value[i : i + self.storage_batch_size]
            pages = len(batch_hashes)
            batch_indices = operation.host_indices[
                i * self.page_size : (i + pages) * self.page_size
            ]

            t_batch_start = time.perf_counter() if debug else 0.0
            if debug:
                cpu_batch_start, rq_batch_start = _thread_stat()

            hit_pages = self._l1l3_read_scatter_batch(
                batch_hashes, batch_indices, prefix_keys
            )
            still_running = operation.increment(hit_pages * self.page_size)

            if debug:
                t_end = time.perf_counter()
                cpu_batch_end, rq_batch_end = _thread_stat()
                cpu_used = cpu_batch_end - cpu_batch_start
                logger.info(
                    "[hicache] L3->flat read + flat->L1 scatter: req=%s, %d/%d page(s), "
                    "device%s, done=%d/%d, total=%.3fs, cpu=%.3fs offcpu=%.3fs rqwait=%ss",
                    operation.request_id,
                    hit_pages,
                    pages,
                    _idx_range(batch_indices),
                    operation.completed_tokens,
                    len(operation.hash_value) * self.page_size,
                    t_end - t_batch_start,
                    cpu_used,
                    (t_end - t_batch_start) - cpu_used,
                    _fmt_wait(rq_batch_end, rq_batch_start),
                )

            if not still_running:
                # Cancelled while this batch was in flight: every slot past the
                # completed prefix may be recycled already, so stop writing.
                break
            if hit_pages != pages:
                for j in range(hit_pages, pages):
                    logger.warning(
                        f"Prefetch operation {operation.request_id} failed to "
                        f"retrieve page {batch_hashes[j]}."
                    )
                operation.mark_terminate()
                break

            if prefix_keys and len(prefix_keys) > 0:
                prefix_keys += batch_hashes

    def prefetch_io_aux_func(self):
        """
        Auxiliary function conducting IO operations for prefetching.
        """
        _pin_storage_thread("prefetch_io_aux")
        while not self.storage_stop_event.is_set():
            try:
                operation = self.prefetch_buffer.get(block=True, timeout=1)
                if operation is None:
                    continue
                operation.mark_transfer_start()
                try:
                    self._page_transfer(operation)
                except Exception:
                    # One bad transfer must not kill this thread and starve all
                    # later prefetches on the rank.
                    logger.exception(
                        "[hicache] prefetch transfer failed: req=%s; terminating "
                        "the operation and continuing",
                        operation.request_id,
                    )
                    operation.mark_terminate()
                # operation terminated by controller, release pre-allocated memory
                self.append_host_mem_release(
                    operation.host_indices[operation.completed_tokens :]
                )
            except Empty:
                continue

    def prefetch_rate_limited(self) -> bool:
        """
        Rate limit the prefetching operations to avoid overwhelming the storage backend.
        """
        # cancel prefetch if too much memory is occupied
        if self.prefetch_tokens_occupied >= self.prefetch_capacity_limit:
            return True
        # todo: more sophisticated rate limiting based on storage backend performance
        return False

    def _query_shards(self) -> int:
        """Ranks sharing the existence query; must match the read's shard space."""
        if os.environ.get("SGLANG_KUNPENG_HICACHE_QUERY_SHARD", "1") != "1":
            return 1
        nranks = getattr(self, "tp_shard_nranks", None) or getattr(
            self, "tp_size", 1
        )
        return max(1, int(nranks))

    def _storage_hit_query(self, operation) -> tuple[list[str], int]:
        """Return the operation's hash chain and its first missing page.

        Each page is checked by one rank; the caller MIN-reduces the result.
        """
        last_hash = operation.last_hash
        tokens_to_fetch = operation.token_ids
        prefix_keys = operation.prefix_keys.copy() if operation.prefix_keys else None
        shards = self._query_shards()
        my_shard = int(getattr(self, "tp_rank", 0)) % shards

        first_miss_page = len(tokens_to_fetch) // self.page_size
        hash_value = []
        page_base = 0

        for start in range(
            0, len(tokens_to_fetch), self.page_size * self.storage_batch_size
        ):
            end = min(
                start + self.page_size * self.storage_batch_size, len(tokens_to_fetch)
            )
            batch_tokens = tokens_to_fetch[start:end]
            batch_hashes = []
            for i in range(0, len(batch_tokens), self.page_size):
                last_hash = self.get_hash_str(
                    batch_tokens[i : i + self.page_size], last_hash
                )
                batch_hashes.append(last_hash)
            extra_info = HiCacheStorageExtraInfo(prefix_keys=prefix_keys)
            pages = len(batch_hashes)
            if page_base < first_miss_page:
                if shards == 1:
                    hit_page_num = self.storage_backend.batch_exists(
                        batch_hashes, extra_info
                    )
                    if hit_page_num < pages:
                        first_miss_page = page_base + hit_page_num
                else:
                    # Same content-addressed rule as the L1 -> L3 write, so a
                    # rank only stats the pages it wrote itself.
                    mine = [
                        i
                        for i in range(pages)
                        if _page_shard_of(batch_hashes[i], shards) == my_shard
                    ]
                    if mine:
                        bits = self.storage_backend.batch_exists_bits(
                            [batch_hashes[i] for i in mine], extra_info
                        )
                        for i, exists in zip(mine, bits):
                            if not exists:
                                first_miss_page = page_base + i
                                break
            hash_value.extend(batch_hashes)
            page_base += pages
            if prefix_keys and len(prefix_keys) > 0 and page_base <= first_miss_page:
                prefix_keys += batch_hashes

        return hash_value, first_miss_page

    def prefetch_thread_func(self):
        """
        Manage prefetching operations from storage backend to host memory.
        """
        _pin_storage_thread("prefetch")
        aux = getattr(self, "prefetch_io_aux_thread", None)
        if aux is None or not aux.is_alive():
            self.prefetch_buffer = Queue()
            self.prefetch_io_aux_thread = threading.Thread(
                target=self.prefetch_io_aux_func, daemon=True
            )
            self.prefetch_io_aux_thread.start()
        else:
            # Reuse the live consumer: a second one would race on the shared
            # flat_read buffer.
            logger.warning(
                "[hicache] prefetch_io_aux thread already running; "
                "reusing it instead of starting a second one"
            )
        while (not self.storage_stop_event.is_set()) or not self.prefetch_queue.empty():
            try:
                operation = self.prefetch_queue.get(block=True, timeout=1)
                if operation is None:
                    continue
                hash_value, first_miss_page = self._storage_hit_query(operation)
                first_miss_page_tensor = torch.tensor(first_miss_page, dtype=torch.int)
                self._all_reduce_prefetch_groups(
                    first_miss_page_tensor, torch.distributed.ReduceOp.MIN
                )
                storage_hit_count = int(first_miss_page_tensor.item()) * self.page_size

                if _hicache_debug():
                    logger.info(
                        "[hicache] L3 hit query: req=%s, hit=%d token(s), "
                        "threshold=%d, %s",
                        operation.request_id,
                        storage_hit_count,
                        self.prefetch_threshold,
                        (
                            "prefetch"
                            if storage_hit_count >= self.prefetch_threshold
                            else "revoke"
                        ),
                    )

                if storage_hit_count < self.prefetch_threshold:
                    # not to prefetch if not enough benefits
                    if self.l1l3_only:
                        # Nothing will be fetched for this request, so mark the
                        # operation terminated. A scheduler waiting for it then
                        # stops on the next check instead of burning its whole
                        # query grace window, which costs 5s per PP stage.
                        operation.mark_terminate()
                    self.prefetch_revoke_queue.put(operation.request_id)
                    self.append_host_mem_release(operation.host_indices)
                    logger.debug(
                        f"Revoking prefetch for request {operation.request_id} due to insufficient hits ({storage_hit_count})."
                    )
                else:
                    operation.hash_value = hash_value[
                        : (storage_hit_count // self.page_size)
                    ]
                    # free the pre-allocated memory for pages that are not hit
                    self.append_host_mem_release(
                        operation.host_indices[storage_hit_count:]
                    )
                    operation.host_indices = operation.host_indices[:storage_hit_count]
                    logger.debug(
                        f"Prefetching {len(operation.hash_value)} pages for request {operation.request_id}."
                    )
                    self.prefetch_buffer.put(operation)

            except Empty:
                continue

    def write_storage(
        self,
        host_indices: torch.Tensor,
        token_ids: List[int],
        hash_value: Optional[List[str]] = None,
        prefix_keys: Optional[List[str]] = None,
        req_id: Optional[str] = None,
    ) -> int:
        """
        Write KV caches from host memory to storage backend.

        In the two-tier mode (l1l3_only) the indices are L1 device slots instead:
        there is no L2 to copy into first, so the backup thread gathers the pages
        straight out of L1 into the flat buffer and writes that out.
        """
        operation = StorageOperation(
            host_indices,
            token_ids,
            hash_value=hash_value,
            prefix_keys=prefix_keys,
            req_id=req_id,
        )
        self.backup_queue.put(operation)
        return operation.id

    # todo: deprecate
    def _generic_page_set(self, hash_values, host_indices, extra_info=None) -> bool:
        data = [
            self.mem_pool_host.get_data_page(host_indices[i * self.page_size])
            for i in range(len(hash_values))
        ]
        return self.storage_backend.batch_set(hash_values, data)

    def _page_set_zero_copy(self, hash_values, host_indices, extra_info=None) -> bool:
        return all(
            self.storage_backend.batch_set_v1(hash_values, host_indices, extra_info)
        )

    def _draft_page_set(self, hash_values, host_indices) -> None:
        """Best-effort write draft KV pages to L3 with 'd:' prefixed keys.

        TODO: support batch_set_v1 (zero-copy) for high-performance backends.
        """
        try:
            draft_keys = [f"d:{h}" for h in hash_values]
            draft_data = [
                self.mem_pool_host_draft.get_data_page(host_indices[i * self.page_size])
                for i in range(len(draft_keys))
            ]
            self.storage_backend.batch_set(draft_keys, draft_data)
        except Exception:
            logger.debug(
                "Draft L3 write failed (best-effort), skipping.", exc_info=True
            )

    def _coalesced_page_set(self, hash_values, host_indices) -> bool:
        """Write each page's target KV and draft KV into one storage object.

        Used when the backend reports ``supports_coalesced_pages()``: the draft
        page rides along inside the target object instead of under its own
        ``"d:"`` key, which removes one object (and one open/close round trip)
        per page.
        """
        target_data = [
            self.mem_pool_host.get_data_page(host_indices[i * self.page_size])
            for i in range(len(hash_values))
        ]
        draft_data = [
            self.mem_pool_host_draft.get_data_page(host_indices[i * self.page_size])
            for i in range(len(hash_values))
        ]
        return self.storage_backend.batch_set_coalesced_pages(
            hash_values, target_data, draft_data
        )

    def _draft_page_get(self, hash_values, host_indices) -> None:
        """Best-effort read draft KV pages from L3 with 'd:' prefixed keys.

        TODO: support batch_get_v1 (zero-copy) for high-performance backends.
        """
        try:
            draft_keys = [f"d:{h}" for h in hash_values]
            draft_dummy = [
                self.mem_pool_host_draft.get_dummy_flat_data_page() for _ in draft_keys
            ]
            draft_pages = self.storage_backend.batch_get(draft_keys, draft_dummy)
            if draft_pages is None:
                return

            for i, p in enumerate(draft_pages):
                if p is not None:
                    self.mem_pool_host_draft.set_from_flat_data_page(
                        host_indices[i * self.page_size], p
                    )
        except Exception:
            logger.debug("Draft L3 read failed (best-effort), skipping.", exc_info=True)

    # Backup batch by batch
    def _page_backup(self, operation):
        if self.l1l3_only:
            self._page_backup_l1l3(operation)
            return
        # Backup batch by batch
        prefix_keys = operation.prefix_keys
        for i in range(0, len(operation.hash_value), self.storage_batch_size):
            batch_hashes = operation.hash_value[i : i + self.storage_batch_size]
            batch_host_indices = operation.host_indices[
                i * self.page_size : (i + len(batch_hashes)) * self.page_size
            ]
            # Set one batch token, and record if success.
            # todo: allow partial success
            extra_info = HiCacheStorageExtraInfo(prefix_keys=prefix_keys)
            draft_is_coalesced = (
                self.has_draft and self.storage_backend.supports_coalesced_pages()
            )
            if draft_is_coalesced:
                success = self._coalesced_page_set(batch_hashes, batch_host_indices)
            else:
                success = self.page_set_func(
                    batch_hashes, batch_host_indices, extra_info
                )
            if not success:
                logger.warning(
                    f"Write page to storage: {len(batch_hashes)} pages failed."
                )
                break

            # Best-effort draft L3 write alongside target.
            if self.has_draft and not draft_is_coalesced:
                self._draft_page_set(batch_hashes, batch_host_indices)

            if prefix_keys and len(prefix_keys) > 0:
                prefix_keys += batch_hashes
            operation.completed_tokens += self.page_size * len(batch_hashes)

            if _hicache_debug():
                logger.info(
                    "[hicache] L2->L3 write: op=%d, %d page(s), host%s, done=%d/%d",
                    operation.id,
                    len(batch_hashes),
                    _idx_range(batch_host_indices),
                    operation.completed_tokens,
                    len(operation.hash_value) * self.page_size,
                )

    def _page_backup_l1l3(self, operation):
        """Two-tier L1 -> L3 write: gather a batch into the flat buffer, then
        hand it to the backend (zero-copy out of the registered buffer).

        Pages are sharded across the attention group, so each page is stored
        once; the hit query applies the same rule.
        """
        debug = _hicache_debug()
        t_start = time.perf_counter() if debug else 0.0
        sum_mine = 0
        sum_cpu = sum_offcpu = 0.0
        prefix_keys = operation.prefix_keys
        layers = self.l1l3_kv_layers
        src_indices = operation.host_indices
        nranks = max(1, int(getattr(self, "tp_size", 1)))
        my = int(getattr(self, "tp_rank", 0)) % nranks
        for i in range(0, len(operation.hash_value), self.storage_batch_size):
            batch_hashes = operation.hash_value[i : i + self.storage_batch_size]
            pages = len(batch_hashes)
            batch_indices = src_indices[
                i * self.page_size : (i + pages) * self.page_size
            ]
            # Content-addressed shard: same rule as the L3 hit query below.
            mine = [
                j
                for j in range(pages)
                if _page_shard_of(batch_hashes[j], nranks) == my
            ]
            sum_mine += len(mine)

            t_batch_start = time.perf_counter() if debug else 0.0
            if debug:
                cpu_batch_start, _ = _thread_stat()

            extra_info = HiCacheStorageExtraInfo(prefix_keys=prefix_keys)
            success = True
            failed = 0
            page_starts = None
            if mine:
                page_starts = self._device_page_starts(batch_indices, pages, "L1->L3")
                # fp8 index-K: the ue8m0 scale bytes live in their own object.
                # Written before the code blob, and the KV completion marker is
                # last, so a page hit implies both index-K objects exist.
                if self.indexer_scale_page_elems:
                    hicache_page_flatten_batch(
                        self._indexer_scale_page_layers(),
                        self.flat_write_idx_scale[: len(mine)],
                        page_starts[mine],
                        self.page_size,
                    )
                    scale_res = self.storage_backend.batch_set_flat(
                        self._indexer_scale_keys([batch_hashes[j] for j in mine]),
                        [self.flat_write_idx_scale[k] for k in range(len(mine))],
                        extra_info,
                    )
                    failed += sum(1 for ok in scale_res if not ok)
                    success = failed == 0
                # Index-K next: the KV completion marker is what a reader
                # trusts for the whole page, so it must appear last.
                if success and self.indexer_page_elems:
                    page_ids = page_starts // self.page_size
                    hicache_page_flatten_batch(
                        self._indexer_page_layers(),
                        self.flat_write_idx[: len(mine)],
                        page_ids[mine],
                        1,
                    )
                    idx_res = self.storage_backend.batch_set_flat(
                        self._indexer_keys([batch_hashes[j] for j in mine]),
                        [self.flat_write_idx[k] for k in range(len(mine))],
                        extra_info,
                    )
                    failed += sum(1 for ok in idx_res if not ok)
                    success = failed == 0
                if success:
                    hicache_page_flatten_batch(
                        layers,
                        self.flat_write[: len(mine)],
                        page_starts[mine],
                        self.page_size,
                    )
                    kv_res = self.storage_backend.batch_set_flat(
                        [batch_hashes[j] for j in mine],
                        [self.flat_write[k] for k in range(len(mine))],
                        extra_info,
                    )
                    failed += sum(1 for ok in kv_res if not ok)
                    success = failed == 0

            if debug:
                t_end = time.perf_counter()
                cpu_batch_end, _ = _thread_stat()
                cpu_used = cpu_batch_end - cpu_batch_start
                sum_cpu += cpu_used
                sum_offcpu += (t_end - t_batch_start) - cpu_used

            if not success:
                logger.warning(
                    "Write page to storage: %d of %d page(s) failed "
                    "(this rank owns %d).",
                    failed,
                    pages,
                    len(mine),
                )
                break

            if prefix_keys and len(prefix_keys) > 0:
                prefix_keys += batch_hashes
            # Full batch, not just this rank's shard: the metric counts pages.
            operation.completed_tokens += self.page_size * pages

        if debug:
            # Aggregate per request; emitted once the request is finished.
            total = time.perf_counter() - t_start
            agg = self._write_summary.get(operation.req_id)
            if agg is None:
                agg = {"ops": 0, "pages": 0, "mine": 0, "total": 0.0,
                       "cpu": 0.0, "offcpu": 0.0, "ts": time.monotonic()}
                self._write_summary[operation.req_id] = agg
            agg["ops"] += 1
            agg["pages"] += len(operation.hash_value)
            agg["mine"] += sum_mine
            agg["total"] += total
            agg["cpu"] += sum_cpu
            agg["offcpu"] += sum_offcpu
            agg["ts"] = time.monotonic()

    def seal_write_summary(self, req_id: str) -> None:
        """Ask the backup thread to emit this request's summary once drained."""
        if not _hicache_debug():
            return
        self.backup_queue.put(_SealWriteSummary(req_id))

    def _flush_write_summary(self, force: bool = False):
        """Emit one line per finished request; unfinished ones keep aggregating."""
        if not self._write_summary:
            return
        now = time.monotonic()
        for req_id, agg in list(self._write_summary.items()):
            sealed = req_id in self._write_summary_sealed or req_id is None
            if not (sealed or force or now - agg.get("ts", now) > 120.0):
                continue
            logger.info(
                "[hicache] L1->L3 write summary: req=%s, %d page(s), %d op(s), "
                "mine=%d, total=%.3fs, cpu=%.3fs offcpu=%.3fs",
                "-" if req_id is None else req_id,
                agg["pages"],
                agg["ops"],
                agg["mine"],
                agg["total"],
                agg["cpu"],
                agg["offcpu"],
            )
            self._write_summary.pop(req_id, None)
            self._write_summary_sealed.discard(req_id)

    def backup_thread_func(self):
        """
        Manage backup operations from host memory to storage backend.
        """
        _pin_storage_thread("backup")
        while not self.storage_stop_event.is_set():
            try:
                operation = self.backup_queue.get(block=True, timeout=1)
                if operation is None:
                    continue
                if isinstance(operation, _SealWriteSummary):
                    # Writes of this request are all ahead of the seal in FIFO
                    # order, so the aggregate is complete now.
                    if operation.req_id in self._write_summary:
                        self._write_summary_sealed.add(operation.req_id)
                    continue

                if not self.backup_skip:
                    self._page_backup(operation)
                self.ack_backup_queue.put(operation)

            except Empty:
                # Queue drained: the current write burst is over, emit its summary.
                if self._write_summary:
                    self._flush_write_summary()
                continue
