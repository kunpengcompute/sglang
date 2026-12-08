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

import ctypes
import logging
import math
import os
import threading
import weakref
from typing import Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

__all__ = [
    "KunpengHBWPool",
]


def dtype_str(dtype: torch.dtype) -> str:
    """Convert torch.dtype to numpy dtype string.

    Note: numpy does not support bfloat16, use uint16 as base.
    """
    if dtype == torch.bfloat16:
        return "uint16"
    return {
        torch.float32: "float32",
        torch.float16: "float16",
        torch.float64: "float64",
        torch.int32: "int32",
        torch.int64: "int64",
        torch.int8: "int8",
        torch.uint8: "uint8",
        torch.bool: "bool",
    }.get(dtype, str(dtype).split(".")[-1])


def _mapping_residency(base: int, size: int) -> Tuple[int, int]:
    """(covered_bytes, resident_bytes) of the VMAs intersecting [base, base+size).

    ``MAP_HUGETLB | MAP_POPULATE`` is best-effort: when the node's hugepage pool
    runs short, mmap still succeeds with some pages unpopulated, and the first
    touch later raises SIGBUS (BUS_ADRERR) instead of a Python traceback. Parse
    ``/proc/self/smaps`` so the pool can refuse to start instead of dying
    mid-serving.

    HugeTLB pages are NOT counted in ``Rss``; they are reported separately as
    ``Private_Hugetlb`` / ``Shared_Hugetlb``. Summing only ``Rss`` would always
    read 0 for a hugetlb mapping, so include both hugetlb fields.
    """
    end = base + size
    covered = 0
    resident = 0
    cur_start = cur_end = None
    cur_rss_kb = None
    cur_hugetlb_kb = None

    def _account():
        nonlocal covered, resident
        if cur_start is None:
            return
        lo, hi = max(base, cur_start), min(end, cur_end)
        if lo >= hi:
            return
        covered += hi - lo
        if cur_rss_kb is not None or cur_hugetlb_kb is not None:
            resident_kb = (cur_rss_kb or 0) + (cur_hugetlb_kb or 0)
            resident += min(hi - lo, resident_kb * 1024)

    try:
        with open("/proc/self/smaps", "r", encoding="ascii") as fh:
            for line in fh:
                head = line.split(None, 1)[0] if line.strip() else ""
                if head and "-" in head:
                    _account()
                    try:
                        lo_hex, hi_hex = head.split("-")
                        cur_start, cur_end = int(lo_hex, 16), int(hi_hex, 16)
                    except ValueError:
                        cur_start = cur_end = None
                    cur_rss_kb = None
                    cur_hugetlb_kb = None
                elif cur_start is None:
                    continue
                elif line.startswith("Rss:"):
                    try:
                        cur_rss_kb = int(line.split()[1])
                    except (IndexError, ValueError):
                        cur_rss_kb = None
                elif line.startswith("Private_Hugetlb:") or line.startswith(
                    "Shared_Hugetlb:"
                ):
                    try:
                        cur_hugetlb_kb = (cur_hugetlb_kb or 0) + int(
                            line.split()[1]
                        )
                    except (IndexError, ValueError):
                        pass
            _account()
    except OSError:
        return 0, 0
    return covered, resident


class KunpengHBWPool:
    """Free-list based HBW memory allocator.

    Pre-allocates a large HBW memory region and manages sub-allocations
    using a free-list strategy. Supports both individual tensor deallocation
    and bulk reset. Ideal for scenarios where tensors have varying lifetimes.

    Usage::

        from sglang.srt.hardware_backend.cpu_kunpeng.allocator.kunpeng_hbw_allocator import hbw_pool

        tensor  = hbw_pool.alloc((bs, num_heads, head_dim), torch.bfloat16, auto_free=auto_free)

        # ... free tensor ...
        if not auto_free:
            hbw_pool.free(tensor)  # Free individual tensor
    """

    def __init__(
        self, pool_size_bytes: int, alignment: int = 64, name: str = "default"
    ):
        self.name = name
        self.pool_size = pool_size_bytes
        self.alignment = alignment

        # Bind the HBM node before the pool mmap so MAP_POPULATE reserves the
        # hugepages on the node the pool will actually use. The allocator reads
        # this env at call time, so defaulting it here takes effect without a
        # kernel rebuild; export =0 to opt out (pages then fault lazily on the
        # HBM node after mbind, which is what leaves a late-SIGBUS window).
        os.environ.setdefault("SGLANG_KUNPENG_HBW_BIND_BEFORE_MMAP", "1")

        # Allocate the entire pool (returns a uint8 tensor wrapping the HBM memory)
        self._borrowed_shared = (
            os.environ.get("SGLANG_KUNPENG_SHARED_HBW_BACKING") == "1"
        )
        self._split_shared = (
            os.environ.get("SGLANG_KUNPENG_SHARED_HBW_BACKING") == "split"
        )
        self.total_budget_bytes = pool_size_bytes
        self._payload_reserved_bytes = 0
        if self._split_shared:
            if name != "default" or pool_size_bytes != 4000 * 1024 * 1024:
                raise RuntimeError(
                    "Split HBW mode requires the default pool and 4000 MiB total rank budget"
                )
            info = torch.ops.sgl_kernel.shared_hbw_info_kunpeng()
            if not info[0] or info[2] != info[3] or info[6] != 0 or info[7] != 0:
                raise RuntimeError(
                    "Split HBW mode requires one initialized prefix-only KuPL window"
                )
            pool_size_bytes -= int(info[2])
            if pool_size_bytes <= 0:
                raise RuntimeError("SHM payload exhausts total rank budget")
            self.pool_size = pool_size_bytes
        local_node: Optional[int] = None
        if not (self._borrowed_shared or self._split_shared):
            try:
                from sglang.srt.utils.numa_utils import get_current_numa_node

                local_node = get_current_numa_node()
            except Exception:
                local_node = None
        if self._borrowed_shared:
            if name != "default":
                raise RuntimeError(
                    "Shared HBW backing supports only the existing default pool"
                )
            self._base_tensor = torch.ops.sgl_kernel.shared_hbw_backing_kunpeng(
                pool_size_bytes
            )
            info = torch.ops.sgl_kernel.shared_hbw_info_kunpeng()
            if not info[0] or info[2] != pool_size_bytes:
                raise RuntimeError("Shared HBW window/pool budget mismatch")
            self._payload_reserved_bytes = int(info[3])
        else:
            node = -1 if local_node is None else local_node
            try:
                self._base_tensor = torch.ops.sgl_kernel.hbw_allocator_kunpeng(
                    pool_size_bytes, node
                )
            except RuntimeError as exc:
                # Backward compatibility: an sgl-kernel built before the
                # numa_node argument still exposes the 1-arg schema.  Keep
                # starting, but the pool then falls back to sched_getcpu()
                # placement until the extension is rebuilt.
                if "argument" not in str(exc):
                    raise
                logger.warning(
                    "sgl_kernel hbw_allocator_kunpeng does not accept numa_node "
                    "yet; falling back to 1-arg call. Rebuild sgl-kernel to "
                    "enable explicit NUMA-local HBW pool placement."
                )
                self._base_tensor = torch.ops.sgl_kernel.hbw_allocator_kunpeng(
                    pool_size_bytes
                )
        self._base_addr = self._base_tensor.data_ptr()
        if self._base_addr == 0:
            raise RuntimeError(
                f"HBW pool allocation failed for {pool_size_bytes} bytes"
            )
        if not self._borrowed_shared and not self._split_shared:
            if os.environ.get("SGLANG_KUNPENG_HBW_BIND_BEFORE_MMAP") == "1":
                # MAP_POPULATE faults under the mempolicy in effect at mmap time.
                # Only with bind-before-mmap does it target this rank's HBM node;
                # otherwise it runs on the DDR node (whose hugepage pool the
                # launcher sets to 0) and populates nothing while the mbind'ed
                # VMA faults lazily from the HBM node later. Checking residency
                # in that configuration would be a false positive.
                self._verify_population(int(self._base_tensor.numel()))
            else:
                logger.info(
                    "[KunpengHBWPool] residency check skipped: "
                    "MAP_POPULATE runs before the HBM mbind unless "
                    "SGLANG_KUNPENG_HBW_BIND_BEFORE_MMAP=1, so the pool pages "
                    "fault lazily on the HBM node instead of at mmap time"
                )

        self._free_blocks: list = [
            (
                self._payload_reserved_bytes,
                pool_size_bytes - self._payload_reserved_bytes,
            )
        ]
        self._allocated: dict = {}
        self._pending_free: list = []
        self._reserved_offsets = set()
        if self._payload_reserved_bytes:
            self._allocated[0] = (0, self._payload_reserved_bytes, 0)
            self._reserved_offsets.add(0)

        self._alloc_version = 0
        self._lock = threading.Lock()

        logger.info(
            "KunpengHBWPool[%s] name=%s %d bytes (%d MB) at %#x",
            hex(id(self)),
            name,
            pool_size_bytes,
            pool_size_bytes / 1024 / 1024,
            self._base_addr,
        )

    def _verify_population(self, mapped_bytes: int) -> None:
        """Refuse to start if the hugepage backing is only partially populated.

        The pool is mmap'ed with ``MAP_HUGETLB | MAP_POPULATE``; the kernel does
        not fail the mmap when prefaulting cannot obtain every hugepage, so the
        missing pages surface later as SIGBUS (BUS_ADRERR, "nonexistent physical
        address") on first touch -- typically on a graph replay writing into
        fresh offsets. Check residency up front and abort with the real cause.
        """
        covered, resident = _mapping_residency(self._base_addr, mapped_bytes)
        if covered != mapped_bytes:
            logger.warning(
                "[KunpengHBWPool] cannot prove residency of [%#x, %#x+%d): "
                "covered=%d; skipping the hugepage population check",
                self._base_addr,
                self._base_addr,
                mapped_bytes,
                covered,
            )
            return
        if resident >= mapped_bytes:
            return
        missing_pages = (mapped_bytes - resident) // (2 * 1024 * 1024)
        raise RuntimeError(
            f"HBW pool at {self._base_addr:#x} is only {resident / 2**30:.2f} GiB "
            f"resident of {mapped_bytes / 2**30:.2f} GiB: MAP_HUGETLB|MAP_POPULATE "
            f"left {missing_pages} 2 MiB hugepage(s) unpopulated. Touching them "
            f"later would raise SIGBUS (BUS_ADRERR). Enlarge nr_hugepages on the "
            f"target HBM NUMA node, set SGLANG_KUNPENG_HBW_BIND_BEFORE_MMAP=1 so "
            f"pages come from that node, or reduce "
            f"SGLANG_KUNPENG_WEIGHTS_HBW_POOL_SIZE_MB."
        )

    _instances: dict = {}
    _instances_lock = threading.Lock()

    @classmethod
    def get_instance(
        cls,
        name: str = "default",
        pool_size_bytes: Optional[int] = None,
        alignment: int = 64,
    ):
        """Return (or create) a named ``KunpengHBWPool`` instance.

        The *first* call for a given ``name`` **must** provide ``pool_size_bytes``;
        subsequent calls with the same name ignore the size argument and return
        the existing instance.
        """
        if name not in cls._instances:
            with cls._instances_lock:
                if name not in cls._instances:
                    if pool_size_bytes is None:
                        raise ValueError(
                            f"First call to get_instance(name='{name}') must specify pool_size_bytes"
                        )
                    cls._instances[name] = cls(pool_size_bytes, alignment, name=name)
        return cls._instances[name]

    def _process_pending_free(self) -> None:
        """Flush handles queued by weakref finalizers.  Caller must hold ``_lock``."""
        if not self._pending_free:
            return
        for h, ver in self._pending_free:
            if h in self._allocated and self._allocated[h][2] == ver:
                _, size, _ = self._allocated.pop(h)
                self._free_blocks.append((h, size))
        self._pending_free.clear()
        self._merge_free_blocks()

    def _attach_auto_free(self, tensor: torch.Tensor, handle: int, version: int) -> None:
        """Weakref finalizer — returns (handle, version) to pool when tensor is GC'd."""
        pool_ref = weakref.ref(self)

        def _auto_free():
            pool = pool_ref()
            if pool is not None:
                pool._pending_free.append((handle, version))

        weakref.finalize(tensor, _auto_free)

    def alloc(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        auto_free: bool = False,
        label: Optional[str] = None,
    ) -> torch.Tensor:
        """Allocate a contiguous tensor from the pool.

        Args:
            auto_free: If True, attach a weakref finalizer that returns the
                       memory to the pool when the tensor is garbage-collected.
                       Set to False for long-lived tensors (e.g. model weights)
                       to prevent accidental recycling.
            label: Optional category label (e.g. "non_expert_weights") added
                   to the exhaustion error message for fine-grained control.
        """
        num_bytes = math.prod(shape) * dtype.itemsize

        if num_bytes == 0:
            return torch.empty(shape, dtype=dtype, device=self._base_tensor.device)

        with self._lock:
            self._process_pending_free()
            tensor = self._find_and_alloc(num_bytes, shape, dtype, auto_free=auto_free)
            if tensor is not None:
                return tensor

            self._merge_free_blocks()
            tensor = self._find_and_alloc(num_bytes, shape, dtype, auto_free=auto_free)

        if tensor is None:
            raise RuntimeError(
                f"HBW pool exhausted{f' (category: {label})' if label else ''}: "
                f"requested {num_bytes} bytes "
                f"(alignment={self.alignment}), "
                f"utilization={self.utilization * 100:.1f}%, "
                f"free blocks={len(self._free_blocks)}, "
                f"largest free={max((s for _, s in self._free_blocks), default=0)} bytes"
            )
        return tensor

    def _find_and_alloc(
        self,
        num_bytes: int,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        auto_free: bool = True,
    ) -> Optional[torch.Tensor]:
        """Try to find a free block and allocate from it."""
        for i, (block_start, block_size) in enumerate(self._free_blocks):
            aligned_start = (block_start + self.alignment - 1) & ~(self.alignment - 1)
            padding = aligned_start - block_start
            if padding + num_bytes > block_size:
                continue

            # Create tensor
            if self._borrowed_shared:
                tensor = (
                    torch.ops.sgl_kernel.shared_hbw_slice_kunpeng(
                        aligned_start, num_bytes
                    )
                    .view(dtype)
                    .reshape(shape)
                )
            else:
                chunk = (ctypes.c_char * num_bytes).from_address(
                    self._base_addr + aligned_start
                )
                np_arr = np.frombuffer(chunk, dtype=np.dtype(dtype_str(dtype)))
                tensor = torch.from_numpy(np_arr).reshape(shape)
                if dtype == torch.bfloat16:
                    tensor = tensor.view(torch.int16).view(torch.bfloat16)

            self._free_blocks.pop(i)
            if padding > 0:
                self._free_blocks.append((block_start, padding))
            remaining = block_size - padding - num_bytes
            if remaining > 0:
                self._free_blocks.append((aligned_start + num_bytes, remaining))

            handle = aligned_start
            self._alloc_version += 1
            ver = self._alloc_version
            self._allocated[handle] = (aligned_start, num_bytes, ver)

            if auto_free:
                self._attach_auto_free(tensor, handle, ver)

            return tensor
        return None

    def reserve(self, shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """Pin a process-lifetime arena; its Storage owns suballocation leases."""
        tensor = self.alloc(shape, dtype, auto_free=False)
        with self._lock:
            self._reserved_offsets.add(tensor.data_ptr() - self._base_addr)
        return tensor

    def free(self, tensor: torch.Tensor) -> None:
        """Free a previously allocated tensor."""
        offset = tensor.data_ptr() - self._base_addr
        with self._lock:
            self._process_pending_free()
            if offset in self._reserved_offsets:
                raise RuntimeError("HBW arena is reserved for process lifetime")
            if offset not in self._allocated:
                raise KeyError(
                    f"Tensor at offset {offset} is not from this pool "
                    f"(base={self._base_addr:#x})"
                )
            _, size, _ = self._allocated.pop(offset)
            self._free_blocks.append((offset, size))
            self._merge_free_blocks()

    def sweep(self) -> None:
        """Process pending auto-freed handles."""
        with self._lock:
            self._process_pending_free()

    def move_to_hbw(
        self,
        ddr_tensor: torch.Tensor,
        label: Optional[str] = None,
    ) -> torch.Tensor:
        """Copy a DDR tensor to HBW memory via the pool."""
        hbw_tensor = self.alloc(ddr_tensor.shape, ddr_tensor.dtype, label=label)
        hbw_tensor.copy_(ddr_tensor)
        return hbw_tensor

    def _merge_free_blocks(self) -> None:
        """Merge adjacent free blocks to reduce fragmentation."""
        if len(self._free_blocks) < 2:
            return

        self._free_blocks.sort(key=lambda x: x[0])

        merged = [self._free_blocks[0]]
        for cur_start, cur_size in self._free_blocks[1:]:
            last_start, last_size = merged[-1]
            if cur_start == last_start + last_size:
                merged[-1] = (last_start, last_size + cur_size)
            else:
                merged.append((cur_start, cur_size))
        self._free_blocks = merged

    def reset(self) -> None:
        """Reset the pool, freeing all allocations at once."""
        with self._lock:
            if self._reserved_offsets:
                raise RuntimeError("Cannot reset HBW pool with live reserved arenas")
            self._free_blocks = [(0, self.pool_size)]
            self._allocated.clear()
            self._pending_free.clear()

    @property
    def used_bytes(self) -> int:
        """Return total bytes currently allocated."""
        return sum(size for _, size, _ in self._allocated.values())

    @property
    def utilization(self) -> float:
        """Return pool utilization as a fraction."""
        return self.used_bytes / self.pool_size if self.pool_size > 0 else 0.0

    @property
    def largest_free_bytes(self) -> int:
        """Return size of the largest contiguous free block."""
        return max((s for _, s in self._free_blocks), default=0)

    def allocatable_bytes(self, block_start: int, block_size: int) -> int:
        """Bytes ``_find_and_alloc`` can actually hand out from one free block.

        The allocator rounds every block start UP to ``self.alignment`` and
        charges the rounding delta as padding against the block, so a block of
        ``block_size`` at an unaligned offset yields ``block_size - padding``.
        """
        aligned_start = (block_start + self.alignment - 1) & ~(self.alignment - 1)
        return max(0, block_size - (aligned_start - block_start))

    @property
    def largest_allocatable_bytes(self) -> int:
        """Largest single allocation this pool can still serve right now.

        Unlike :attr:`largest_free_bytes` this subtracts the alignment padding
        that ``_find_and_alloc`` charges against an unaligned block start.
        Callers that size a request FROM the free list (the graph capture
        arena reserves exactly the largest free block) must use this: asking
        for the raw ``largest_free_bytes`` can never succeed once the block
        starts off an alignment boundary, which is exactly how an
        odd-sized allocation (e.g. an fp8 index-K scale row of ``num_slots``
        uint8 bytes) turns the next graph capture into a spurious
        "HBW pool exhausted" with requested == largest free.

        Pending auto-free handles are flushed first, so the answer reflects
        blocks that are already free but not yet merged back into the list.
        """
        with self._lock:
            self._process_pending_free()
            best = 0
            for start, size in self._free_blocks:
                best = max(best, self.allocatable_bytes(start, size))
            return best

    @property
    def num_allocated(self) -> int:
        """Return number of currently allocated tensors."""
        return len(self._allocated)

    @property
    def free_bytes(self) -> int:
        """Return total free bytes after flushing pending finalizers."""
        with self._lock:
            self._process_pending_free()
            return sum(size for _, size in self._free_blocks)

    def backing_snapshot(self):
        """Read-only accounting; physical placement is verified independently."""
        if self._split_shared:
            enabled, shm_base, shm_bytes, prefix, used_shm, remaining, _, _, rank = map(
                int, torch.ops.sgl_kernel.shared_hbw_info_kunpeng()
            )
            leases, pending = map(
                int, torch.ops.sgl_kernel.shared_hbw_lease_info_kunpeng()
            )
            with self._lock:
                self._process_pending_free()
                used = self.used_bytes
                free = sum(size for _, size in self._free_blocks)
            return dict(
                enabled=bool(enabled),
                transport_mode="split",
                mapping_count=2,
                backing_owner="kupl_shm_and_private_hbw",
                owns_mapping=True,
                shared_owns_mapping=False,
                total_budget_bytes=self.total_budget_bytes,
                shm_base=shm_base,
                shm_bytes=shm_bytes,
                shm_prefix_bytes=prefix,
                shm_used_bytes=used_shm,
                shm_remaining_bytes=remaining,
                intra_node_rank=rank,
                private_base=self._base_addr,
                private_bytes=self.pool_size,
                pool_bytes=self.pool_size,
                pool_used_bytes=used,
                pool_free_bytes=free,
                pool_payload_reserved_bytes=0,
                budget_reserved_shm_bytes=shm_bytes,
                tail_used_bytes=used,
                tail_free_bytes=free,
                total_used_bytes=shm_bytes + used,
                total_free_bytes=free,
                lease_count=leases,
                destroy_requested=bool(pending),
                mapping_ranges=[
                    dict(kind="shm_payload", base=shm_base, bytes=shm_bytes),
                    dict(
                        kind="private_hbw", base=self._base_addr, bytes=self.pool_size
                    ),
                ],
            )
        if not self._borrowed_shared:
            return {
                "enabled": False,
                "backing_owner": "private_hbw",
                "owns_mapping": True,
            }
        keys = (
            "enabled",
            "window_base",
            "window_bytes",
            "shm_prefix_bytes",
            "shm_used_bytes",
            "shm_remaining_bytes",
            "tail_base",
            "tail_bytes",
            "intra_node_rank",
        )
        info = dict(zip(keys, map(int, torch.ops.sgl_kernel.shared_hbw_info_kunpeng())))
        leases, pending = map(int, torch.ops.sgl_kernel.shared_hbw_lease_info_kunpeng())
        with self._lock:
            self._process_pending_free()
            used = self.used_bytes
            free = sum(size for _, size in self._free_blocks)
        info.update(
            pool_bytes=self.pool_size,
            pool_used_bytes=used,
            pool_free_bytes=free,
            payload_reserved_bytes=self._payload_reserved_bytes,
            tail_used_bytes=used - self._payload_reserved_bytes,
            tail_free_bytes=free,
            backing_owner="kupl_window",
            owns_mapping=False,
            lease_count=leases,
            destroy_requested=bool(pending),
        )
        return info

    def __del__(self):
        tensor = getattr(self, "_base_tensor", None)
        if tensor is not None:
            try:
                if not getattr(self, "_borrowed_shared", False):
                    torch.ops.sgl_kernel.hbw_destroy_kunpeng(tensor)
            except Exception:
                pass
            self._base_tensor = None
