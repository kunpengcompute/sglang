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
"""Private index-K sharding for the Kunpeng 920F DSA indexer.

The shared pool
(``SGLANG_KUNPENG_INDEXER_SHARE_GROUP``) maps ONE interleaved segment into every
rank, so each rank's indexer scan is 1/N local and (N-1)/N remote. This module
is the other extreme: every rank keeps ONLY its own 1/N of the index-K rows in a
PRIVATE segment that is ``MPOL_BIND``-ed to its own NUMA node, so the scan is
fully local and the node's total index-K memory is unchanged.

Ownership is a stateless, invertible bijection on the logical slot space
(``req_to_token`` is identical on every rank, so no second allocator and no
second ``req_to_token`` are needed)::

    page(slot)      = slot // page_size
    owner(slot)     = page(slot) % N                        # N = group size
    local_row(slot) = (slot // (N * page_size)) * page_size + slot % page_size

The granularity is the physical PAGE: rank ``r`` owns pages ``r, r+N, r+2N, ...``,
so the local window of a request is a contiguous run of local pages with no
intra-page holes and the indexer block-table semantics stay unchanged.

.. note::
   ``owner`` divides by ``page_size``, NOT by ``N * page_size``:
   ``(slot // (N * page_size)) % N`` gives pages ``0 .. N-1`` the same owner
   (rank 0) and the same local rows (N-way collision), so it is not a
   bijection. The implemented pair is the one
   :func:`assert_shard_bijection` proves injective and complete at startup.

Private segments (not torch anonymous tensors) on purpose: a tmpfs segment can
be attributed exactly in ``/proc/self/numa_maps`` via ``file=/dev/shm/<name>``,
which is what makes the strict "every page on MY node" verification below
possible -- an anonymous arena cannot be told apart from other allocations.

Failure policy: NO FALLBACK, like the shared pool. Any failure raises
:class:`IndexKShardError` and aborts startup; a rank that silently kept a
private full pool would serve wrong top-k.
"""

from __future__ import annotations

import atexit
import logging
import os
from multiprocessing import shared_memory
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from sglang.srt.hardware_backend.cpu_kunpeng.shared_kv_pool import (
    POOL_KIND_INDEXER,
    _align_up,
    _dev_shm_free_bytes,
    _instance_key,
    _make_view,
    _node_available_bytes,
    _numa_maps_pages,
    _prefault_region,
    _remove_stale_segment,
    _resolve_dp_rank,
    get_share_group,
    pool_role,
    resolve_leader_numa_node,
    validate_share_preconditions,
)

logger = logging.getLogger(__name__)

#: ``SGLANG_KUNPENG_INDEXER_SLICE_GROUP`` values.
SLICE_GROUP_DISABLED: int = 0
#: 1 means "one rank per group" = nothing is sharded; normalized to 0.
SLICE_GROUP_NO_SHARD: int = 1
#: Only 8 is supported: the global top-k merge all-gathers with
#: ``shm_allgather_kunpeng``, whose layout is fixed intra-node rank-major and
#: which asserts ``comm_size == intra_node_size`` (8 on 920F). A 4 / 16 group
#: would therefore only fail at the first decode step, so it is rejected in
#: :func:`get_slice_group` at startup instead.
SLICE_GROUP_SUPPORTED: int = 8
SLICE_GROUP_CHOICES: Tuple[int, ...] = (SLICE_GROUP_SUPPORTED,)

#: Segment layout version; part of the name, so a stale segment of an older
#: build is never reused.
_SLICE_LAYOUT_VERSION: int = 1
#: Reserved head of the segment, so the first layer starts page aligned.
_SLICE_HEADER_SIZE: int = 4096

#: Fraction of the node's free memory the shard may occupy (same safety margin
#: as the shared pool).
_SLICE_BUDGET_SAFETY: float = 0.95

#: Segments created by THIS process: kept alive for the whole run (the tensor
#: views alias their buffers) and unlinked at exit.
_CREATED_SEGMENTS: List[shared_memory.SharedMemory] = []


class IndexKShardError(RuntimeError):
    """Fatal index-K sharding problem; startup must abort."""


# ---------------------------------------------------------------------------
# Switch
# ---------------------------------------------------------------------------


def get_slice_group() -> int:
    """``SGLANG_KUNPENG_INDEXER_SLICE_GROUP``; 0 = disabled (1 reads back as 0).

    Only 0 / 1 / 8 are accepted, and any other value is fatal HERE on the
    first read, so a misconfiguration aborts startup instead of the first
    decode step.
    """
    try:
        from sglang.srt.environ import envs
    except Exception:
        return SLICE_GROUP_DISABLED
    value = int(envs.SGLANG_KUNPENG_INDEXER_SLICE_GROUP.get())
    if value in (SLICE_GROUP_DISABLED, SLICE_GROUP_NO_SHARD):
        return SLICE_GROUP_DISABLED
    if value != SLICE_GROUP_SUPPORTED:
        raise IndexKShardError(
            f"SGLANG_KUNPENG_INDEXER_SLICE_GROUP={value} is not supported; only "
            f"0, 1 (no sharding) and {SLICE_GROUP_SUPPORTED} are valid. The "
            "global top-k merge all-gathers over the attention-TP group with "
            "shm_allgather_kunpeng, whose layout is fixed intra-node rank-major "
            "and which asserts comm_size == intra_node_size (8 on 920F), so a "
            "smaller/larger group has no gather to run on"
        )
    return value


def slice_group_rank(model_runner: Any) -> int:
    """This rank's index inside its slice group (same formula as the request)."""
    return int(getattr(model_runner, "tp_rank", 0)) % get_slice_group()


def is_slice_enabled() -> bool:
    return get_slice_group() > 0


# ---------------------------------------------------------------------------
# Pure ownership functions
# ---------------------------------------------------------------------------


def owner_of_slots(
    slots: torch.Tensor, group_size: int, page_size: int
) -> torch.Tensor:
    """``owner(slot) = (slot // page_size) % N`` -- page granular.

    Rank ``r`` owns pages ``r, r+N, r+2N, ...``. Negative slots (padding /
    foreign) are NOT handled here: callers mask them out first, otherwise
    ``-1`` would floor-divide into the last rank.
    """
    return torch.div(slots, int(page_size), rounding_mode="floor") % int(group_size)


def local_rows_of_slots(
    slots: torch.Tensor, group_size: int, page_size: int
) -> torch.Tensor:
    """``local_row(slot) = (slot // (N * page_size)) * page_size + slot % page_size``.

    Keeps the intra-page offset, so a page lands contiguously in the shard.
    """
    page_size = int(page_size)
    page = torch.div(
        slots, int(group_size) * page_size, rounding_mode="floor"
    )
    return page * page_size + slots % page_size


def shard_num_slots(num_slots: int, group_size: int, page_size: int) -> int:
    """Rows ONE rank keeps: ``ceil(num_pages / N)`` pages, page aligned.

    Every rank allocates the same number of rows (the busiest rank's count), so
    the geometry is identical across the group even when ``num_pages`` is not a
    multiple of ``N``.
    """
    page_size = int(page_size)
    num_pages = (int(num_slots) + page_size - 1) // page_size
    return ((num_pages + int(group_size) - 1) // int(group_size)) * page_size


def shard_local_pages(pool_size: int, group_size: int, page_size: int) -> int:
    """Pages ONE rank's shard holds (``shard_num_slots`` of the pool, in pages).

    Also the provable ceiling on how many of a sequence's physical pages can
    carry one residue ``mod N``: the pages are distinct and below the pool's
    page count, so ``build_shard_tables`` sizes the local table as
    ``min(block table width, this)``.
    """
    page_size = int(page_size)
    return shard_num_slots(int(pool_size) + page_size, group_size, page_size) // page_size


def assert_shard_bijection(
    num_slots: int, group_size: int, page_size: int
) -> Tuple[int, List[int]]:
    """Prove "shards are disjoint and their union is the whole slot space".

    Vectorised over every logical slot at startup (no sampling):

    * every slot gets an owner in ``[0, N)`` and a local row in ``[0, rows)``;
    * all ``(owner, local_row)`` pairs are distinct -- so no two slots compete
      for one physical row, and no row is claimed twice (disjointness);
    * since every slot of the space is enumerated, the union is complete.

    Returns ``(rows_per_rank, per_rank_slot_counts)``.
    """
    num_slots = int(num_slots)
    rows = shard_num_slots(num_slots, group_size, page_size)
    slots = torch.arange(num_slots, dtype=torch.int64)
    owner = owner_of_slots(slots, group_size, page_size)
    local = local_rows_of_slots(slots, group_size, page_size)
    if int(owner.min()) < 0 or int(owner.max()) >= int(group_size):
        raise IndexKShardError(
            f"owner range [{int(owner.min())}, {int(owner.max())}] outside "
            f"[0, {group_size}) for num_slots={num_slots}"
        )
    if int(local.min()) < 0 or int(local.max()) >= rows:
        raise IndexKShardError(
            f"local row range [{int(local.min())}, {int(local.max())}] outside "
            f"[0, {rows}) for num_slots={num_slots}"
        )
    keys = owner * rows + local
    if int(torch.unique(keys).numel()) != num_slots:
        raise IndexKShardError(
            "the (owner, local_row) mapping is not injective: two slots claim "
            f"the same physical row (num_slots={num_slots}, N={group_size}, "
            f"page_size={page_size})"
        )
    counts = torch.bincount(owner, minlength=int(group_size))
    if int(counts.sum()) != num_slots:
        raise IndexKShardError(
            f"owner counts sum to {int(counts.sum())} != num_slots {num_slots}"
        )
    return rows, [int(value) for value in counts]


# The write path's owner filter lives in the C++ graph op
# ``index_k_shard_write_locs_kunpeng`` (memory/index_k_shard_locs.cpp), NOT in
# torch ops: the MLA graph runner does not enable automatic ATen capture, so a
# torch version would run once at capture time and never be replayed.
#
# Padding entry for the columns of a row that this rank does NOT own: strictly
# ascending in the column index and above every real logical page, so the
# kernel's ``gpage * page_size < visible`` test never lets it into the causal
# window (kutacc compares in int64, so ``page * page_size`` cannot overflow).
_SHARD_PAD_PAGE = 1 << 30
#: Public alias: the attention backend masks the padding columns of the local
#: block table with it (index-K block-wise swap builds its DDR->HBM map in the
#: shard's LOCAL page space, so padding columns must never enter that map).
SHARD_PAD_PAGE = _SHARD_PAD_PAGE


def build_shard_tables(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    group_size: int,
    page_size: int,
    rank: int,
    max_local_pages: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Local block table + global page table for the sharded index-K scan.

    ``block_table[b, i]`` is the PHYSICAL page of logical page ``i`` of sequence
    ``b`` (columns past ``ceil(seq_lens[b] / page_size)`` are padding). This
    rank owns exactly the logical pages whose physical page satisfies
    ``phys % N == rank`` and keeps them at local page ``phys // N`` (see
    :func:`owner_of_slots` / :func:`local_rows_of_slots`).

    Returns ``(local_block_table, pos_pages)``, both int32 ``[B, L]`` with
    ``L = min(W, max_local_pages)`` (``W`` = ``block_table.shape[1]``,
    ``max_local_pages`` = :func:`shard_local_pages` of the pool):

    * column ``l`` is the ``l``-th OWNED logical page in ascending global order:
      ``local_block_table[b, l]`` addresses this rank's shard pool and
      ``pos_pages[b, l]`` is that page's GLOBAL logical index;
    * columns past the owned count are padding -- ``pos_pages`` gets
      ``(1 << 30) + l`` (strictly ascending, above every real page) so they
      contribute nothing to the causal window, and the local page is 0 (never
      read).

    ``L`` is deliberately NOT ``ceil(W / N)``. The paged allocator hands out
    the lowest free pages, so once the free list fragments a sequence's
    physical pages -- distinct, but not consecutive -- can share one residue
    class ``mod N`` ({1, 9, ..., 73} is 10 distinct pages, all rank 1's). A
    ``ceil(W / N)`` table then overflows on that rank (the old crash "a row
    owns 10 pages, more than the local table width 9"). The two provable
    bounds are the block table width and the number of residue-``rank`` pages
    in the whole pool (= the shard's local page capacity), hence the ``min``.
    The padded tail costs only two int32 entries per column; the dense score
    vector of the distributed radix selection (``[T, C]`` fp32 per layer) is
    sized by the shard capacity, not by ``L``.

    The ordering is the contract: a strictly ascending ``pos_pages`` makes the
    local selection order (larger score first, smaller id on a tie) a
    restriction of the global one, so merging the per-rank lists is bit-exact
    against an unsharded scan.

    Cost: this runs once per decode step, OUTSIDE the graph, so it must stay
    cheap. The preferred path is the kutacc op
    ``index_k_shard_tables_kunpeng`` (one pass per row, parallel over rows),
    called EAGERLY here -- this is metadata time, outside the capture, and the
    two outputs are registered as graph inputs by the graph runner. The numpy
    code below is the fallback for a build without the op: one int32 mask over
    the columns the batch really uses plus a compaction over the owned pages
    only (``np.nonzero`` index pairs, no cumsum, no full-width scatter). numpy
    rather than torch for the same reason the block-table builder had a numpy
    fast path -- small metadata, where torch's per-op dispatch and int64
    promotion cost more than the arithmetic; ``.numpy()`` /
    ``torch.from_numpy`` are zero-copy on these CPU tensors.
    """
    page_size = int(page_size)
    group_size = int(group_size)
    rank = int(rank)
    if block_table.dim() != 2:
        raise IndexKShardError(
            f"block_table must be 2D [batch, pages], got shape {tuple(block_table.shape)}"
        )
    batch, width = int(block_table.shape[0]), int(block_table.shape[1])
    if width >= _SHARD_PAD_PAGE:
        raise IndexKShardError(
            f"block_table width {width} collides with the padding sentinel {_SHARD_PAD_PAGE}"
        )
    max_local_pages = int(max_local_pages)
    if max_local_pages < 1:
        raise IndexKShardError(f"max_local_pages must be positive, got {max_local_pages}")
    local_width = min(width, max_local_pages)
    device = block_table.device

    # Preferred path: the kutacc op. Its contract is narrower than the numpy
    # fallback (int32 contiguous block table, int32 / int64 seq_lens), so only
    # take it when the inputs already fit.
    if (
        block_table.device.type == "cpu"
        and seq_lens.device.type == "cpu"
        and block_table.dtype == torch.int32
        and block_table.is_contiguous()
        and seq_lens.dtype in (torch.int32, torch.int64)
        and int(seq_lens.numel()) == batch
    ):
        try:
            shard_tables_op = torch.ops.sgl_kernel.index_k_shard_tables_kunpeng
        except AttributeError:
            shard_tables_op = None
        if shard_tables_op is not None:
            try:
                local, pos = shard_tables_op(
                    block_table,
                    seq_lens.reshape(-1),
                    group_size,
                    page_size,
                    rank,
                    max_local_pages,
                )
            except RuntimeError as exc:
                raise IndexKShardError(str(exc)) from exc
            return local, pos

    table = block_table.detach().to("cpu").contiguous().numpy()
    lens = seq_lens.detach().reshape(-1).to("cpu").numpy().astype(np.int64, copy=False)
    if int(lens.shape[0]) != batch:
        raise IndexKShardError(
            f"seq_lens has {int(lens.shape[0])} entries for {batch} block-table rows"
        )
    n_pages = (lens + page_size - 1) // page_size

    # Only the columns a sequence really uses take part: the block table is
    # sized by the longest sequence, so shorter rows (and a caller that passes
    # the pool-capacity width) would otherwise be scanned as padding. This mask
    # is the one O(batch * used) step; everything below is O(owned pages).
    used = min(width, max(int(n_pages.max()), 0)) if batch else 0
    phys = table[:, :used].astype(np.int32, copy=False)
    cols = np.arange(used, dtype=np.int32)[np.newaxis, :]
    pages = np.clip(n_pages, 0, used).astype(np.int32)[:, np.newaxis]
    # N is a power of two (8): mask / shift instead of the integer div / mod a
    # runtime divisor would need.
    power_of_two = group_size & (group_size - 1) == 0
    if power_of_two:
        owned = (cols < pages) & ((phys & (group_size - 1)) == rank)
    else:
        owned = (cols < pages) & (np.remainder(phys, group_size) == rank)

    row, col = np.nonzero(owned)
    nnz = int(row.shape[0])
    pos_pages = np.empty((batch, local_width), dtype=np.int32)
    pos_pages[:] = (_SHARD_PAD_PAGE + np.arange(local_width, dtype=np.int32))[
        np.newaxis, :
    ]
    local_block_table = np.zeros((batch, local_width), dtype=np.int32)
    if nnz:
        owned_max = int(np.bincount(row, minlength=batch).max())
        if owned_max > local_width:
            # Unreachable for a correct req_to_token: a row's pages are
            # distinct and below the pool's page count, so at most
            # local_width of them can carry this rank's residue.
            raise IndexKShardError(
                f"a row owns {owned_max} pages, more than the local table "
                f"width {local_width} (block table width {width}, N={group_size}, "
                f"max_local_pages={max_local_pages}): req_to_token has duplicate "
                "or out-of-pool pages"
            )
        if power_of_two:
            local = phys[row, col] >> (group_size.bit_length() - 1)
        else:
            local = phys[row, col] // group_size
        # The owned pages come out row-major and ascending inside a row, so a
        # page's slot in its row is its offset from the row's first entry.
        row_start = np.searchsorted(row, np.arange(batch))
        slot = np.arange(nnz) - row_start[row]
        pos_pages[row, slot] = col.astype(np.int32)
        local_block_table[row, slot] = local.astype(np.int32, copy=False)

    out_local = torch.from_numpy(local_block_table)
    out_pos = torch.from_numpy(pos_pages)
    if device.type != "cpu":
        out_local = out_local.to(device)
        out_pos = out_pos.to(device)
    return out_local, out_pos


# ---------------------------------------------------------------------------
# Request (resolved once per rank, before the pool is built)
# ---------------------------------------------------------------------------


class IndexKSliceRequest:
    """Everything needed to open this rank's private shard."""

    __slots__ = (
        "model_runner",
        "role",
        "group_size",
        "group_base",
        "intra_group_rank",
        "dp_rank",
        "pp_rank",
        "pp_size",
        "start_layer",
        "numa_node",
        "instance_key",
    )

    def __init__(
        self,
        model_runner: Any,
        role: str,
        group_size: int,
        group_base: int,
        intra_group_rank: int,
        dp_rank: int,
        pp_rank: int,
        pp_size: int,
        start_layer: int,
        numa_node: int,
        instance_key: str,
    ) -> None:
        self.model_runner = model_runner
        self.role = role
        self.group_size = int(group_size)
        self.group_base = int(group_base)
        self.intra_group_rank = int(intra_group_rank)
        self.dp_rank = int(dp_rank)
        self.pp_rank = int(pp_rank)
        self.pp_size = int(pp_size)
        self.start_layer = int(start_layer)
        self.numa_node = int(numa_node)
        self.instance_key = instance_key

    def __repr__(self) -> str:
        return (
            "IndexKSliceRequest("
            f"role={self.role}, group={self.group_size}, base={self.group_base}, "
            f"intra={self.intra_group_rank}, dp_rank={self.dp_rank}, "
            f"pp_rank={self.pp_rank}, pp_size={self.pp_size}, "
            f"start_layer={self.start_layer}, numa_node={self.numa_node}, "
            f"instance={self.instance_key})"
        )


def _validate_slice_preconditions(model_runner: Any, group_size: int) -> None:
    """Legality checks; every reason is fatal (no fallback)."""

    ok, reasons = validate_share_preconditions(model_runner, group_size)
    if not ok:
        raise IndexKShardError(
            "SGLANG_KUNPENG_INDEXER_SLICE_GROUP=%d preconditions failed: %s"
            % (group_size, ", ".join(reasons))
        )

    reasons = []
    if get_share_group(POOL_KIND_INDEXER) > 0:
        reasons.append(
            "SGLANG_KUNPENG_INDEXER_SHARE_GROUP>1 is mutually exclusive with "
            "SGLANG_KUNPENG_INDEXER_SLICE_GROUP>1: one pool cannot be both a "
            "shared segment and private shards"
        )
    # Both index-K swap granularities are shard-compatible. The LAYER-WISE swap
    # DMAs the whole buffer of a layer as one flat block (no physical page
    # number, no DDR->HBM page table), so a 1/N shard just mirrors 1/N of the
    # bytes. The BLOCK-WISE swap builds its DDR->HBM map in the shard's LOCAL
    # page space (local page = phys // N) instead of the global one -- see
    # KunpengCpuBackend._init_index_k_blockwise_map -- so its pages address the
    # shard buffer exactly like the layer-wise mirror does.
    # The scorer runs on the local 1/N shard and the distributed radix
    # selection recovers the global top-k, so slice no longer needs the
    # QA-only pool gate. prefill/extend still refuses explicitly (see
    # kunpeng_cpu_backend.py); the HBM block-wise swap is shard-aware.
    server_args = getattr(model_runner, "server_args", None)
    if server_args is not None:
        if getattr(server_args, "enable_memory_saver", False):
            reasons.append(
                "--enable-memory-saver cannot be combined with index-K "
                "sharding: the shard segment is not reclaimable per rank"
            )
        if getattr(server_args, "disaggregation_mode", "null") == "prefill":
            reasons.append(
                "the prefill side of PD disaggregation cannot shard index-K: "
                "its scoring emits global slot coordinates and it must keep the "
                "full pool; run the sharded pool on the DECODE side only"
            )
        # The decode side transfers index-K by PAGE OWNER: it maps the
        # destination pages to the local shard and leaves -1 for foreign pages,
        # which only the MOONCAKE sender filters
        # (_send_kvcache_generic: dst_data_indices >= 0). The nixl/mori senders
        # are separate implementations that would dereference those -1 pages,
        # i.e. write out of bounds silently.
        if (
            getattr(server_args, "disaggregation_mode", "null") != "null"
            and getattr(server_args, "disaggregation_transfer_backend", "mooncake")
            != "mooncake"
        ):
            reasons.append(
                "PD disaggregation with index-K sharding requires "
                "disaggregation_transfer_backend='mooncake': only its sender "
                "drops the -1 destination pages of the pages another rank owns; "
                "got '%s'"
                % getattr(server_args, "disaggregation_transfer_backend", "")
            )
        if getattr(server_args, "enable_hierarchical_cache", False):
            reasons.append("HiCache is not shard-aware for index-K yet")
    if reasons:
        raise IndexKShardError(
            "SGLANG_KUNPENG_INDEXER_SLICE_GROUP=%d rejected: %s"
            % (group_size, "; ".join(reasons))
        )


def index_k_slice_request(model_runner: Any) -> Optional[IndexKSliceRequest]:
    """This rank's shard request, or ``None`` when the switch is off.

    Called from ``_init_pools`` before the 920F pool is constructed, so a
    misconfiguration aborts before any memory is touched.
    """
    group_size = get_slice_group()
    if group_size == SLICE_GROUP_DISABLED:
        return None
    _validate_slice_preconditions(model_runner, group_size)

    tp_rank = int(getattr(model_runner, "tp_rank", 0))
    group_base = (tp_rank // group_size) * group_size
    return IndexKSliceRequest(
        model_runner=model_runner,
        role=pool_role(model_runner),
        group_size=group_size,
        group_base=group_base,
        intra_group_rank=tp_rank - group_base,
        dp_rank=_resolve_dp_rank(model_runner),
        pp_rank=int(getattr(model_runner, "pp_rank", 0)),
        pp_size=int(getattr(model_runner, "pp_size", 1)),
        start_layer=int(getattr(model_runner, "start_layer", 0)),
        numa_node=resolve_leader_numa_node(),
        instance_key=_instance_key(),
    )


def slice_pool_budget_bytes(model_runner: Any) -> Optional[int]:
    """Budget of ONE rank in slice mode: its own NUMA node's free memory.

    Unlike the shared pool (whose segment spans the group's nodes and therefore
    gets their SUM), every shard lives entirely on its own node, so the ceiling
    is that single node. ``_shared_pool_available_bytes`` keeps the MIN
    all-reduce over the tp group so all ranks agree on the geometry.
    """
    if not is_slice_enabled():
        return None
    node = resolve_leader_numa_node()
    available = _node_available_bytes(node)
    if available is None:
        return None
    return int(available * _SLICE_BUDGET_SAFETY)


# ---------------------------------------------------------------------------
# Private segment
# ---------------------------------------------------------------------------


class IndexKShardStorage:
    """This rank's private index-K shard (code rows + optional scale rows)."""

    __slots__ = (
        "name",
        "shm",
        "group_size",
        "rank",
        "numa_node",
        "logical_slots",
        "num_rows",
        "owned_slots",
        "total_bytes",
        "index_k_views",
        "index_k_scale_views",
        "pages_per_node",
    )

    def __init__(
        self,
        name: str,
        shm: shared_memory.SharedMemory,
        group_size: int,
        rank: int,
        numa_node: int,
        logical_slots: int,
        num_rows: int,
        owned_slots: int,
        total_bytes: int,
        index_k_views: List[Optional[torch.Tensor]],
        index_k_scale_views: List[Optional[torch.Tensor]],
        pages_per_node: Dict[int, int],
    ) -> None:
        self.name = name
        self.shm = shm
        self.group_size = int(group_size)
        self.rank = int(rank)
        self.numa_node = int(numa_node)
        self.logical_slots = int(logical_slots)
        self.num_rows = int(num_rows)
        self.owned_slots = int(owned_slots)
        self.total_bytes = int(total_bytes)
        self.index_k_views = index_k_views
        self.index_k_scale_views = index_k_scale_views
        self.pages_per_node = pages_per_node


@atexit.register
def _unlink_created_segments() -> None:
    for shm in list(_CREATED_SEGMENTS):
        try:
            shm.close()
            shm.unlink()
        except Exception:
            pass


def _segment_name(request: IndexKSliceRequest) -> str:
    tp_rank = request.group_base + request.intra_group_rank
    return (
        f"sgis{request.group_size}_{request.instance_key}"
        f"_p{request.pp_rank}_{request.dp_rank}_{tp_rank}_{request.role}"
        f"_v{_SLICE_LAYOUT_VERSION}"
    )


def _create_segment(name: str, total_bytes: int) -> shared_memory.SharedMemory:
    try:
        return shared_memory.SharedMemory(name=name, create=True, size=total_bytes)
    except FileExistsError:
        _remove_stale_segment(name)
        try:
            return shared_memory.SharedMemory(
                name=name, create=True, size=total_bytes
            )
        except Exception as exc:
            raise IndexKShardError(
                f"cannot create the index-K shard segment {name} even after "
                f"removing the stale one: {exc}"
            ) from exc
    except Exception as exc:
        raise IndexKShardError(
            f"cannot create the index-K shard segment {name} "
            f"({total_bytes} bytes): {exc}"
        ) from exc


def _check_capacity(name: str, total_bytes: int, node: int) -> None:
    """Fail before touching memory: the node and /dev/shm must fit the shard."""
    available = _node_available_bytes(node)
    if available is not None and total_bytes > available:
        raise IndexKShardError(
            f"the index-K shard {name} needs {total_bytes / 2**30:.2f} GiB but "
            f"NUMA node {node} has only {available / 2**30:.2f} GiB "
            "free+reclaimable"
        )
    shm_free = _dev_shm_free_bytes()
    if shm_free is not None and total_bytes > shm_free:
        raise IndexKShardError(
            f"the index-K shard {name} needs {total_bytes / 2**30:.2f} GiB but "
            f"/dev/shm has only {shm_free / 2**30:.2f} GiB free"
        )


def _place_on_own_node(
    shm: shared_memory.SharedMemory, total_bytes: int, node: int
) -> Dict[int, int]:
    """``MPOL_BIND`` to ``node``, pre-fault, then VERIFY the placement.

    ``set_membind_memory_policy`` is a THREAD policy, so the allocation and the
    pre-fault must happen in the same thread; the policy is restored right
    after. Unlike the shared pool, placement is verified instead of assumed:
    "zero cross-die" is the whole point of this pool, so a page that landed on
    another node aborts startup rather than silently costing remote bandwidth.
    """
    from sglang.srt.utils.numa_utils import (
        set_local_memory_policy,
        set_membind_memory_policy,
    )

    if not set_membind_memory_policy(node):
        raise IndexKShardError(
            f"numa_set_membind(node={node}) failed; cannot bind the index-K "
            "shard to this rank's NUMA node"
        )
    try:
        _prefault_region(shm, total_bytes)
    finally:
        set_local_memory_policy()

    pages = _numa_maps_pages(shm.name)
    total = sum(pages.values())
    if total <= 0:
        raise IndexKShardError(
            f"cannot find the numa_maps entry of /dev/shm/{shm.name}; refusing "
            "to start with an unverified index-K shard"
        )
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        page_size = 4096
    expected = (total_bytes + page_size - 1) // page_size
    on_node = pages.get(int(node), 0)
    if on_node < expected:
        remote = {n: c for n, c in sorted(pages.items()) if n != int(node)}
        raise IndexKShardError(
            f"index-K shard {shm.name} is not fully local: {on_node} of "
            f"{expected} pages are on node {node}, the rest is on {remote}. "
            "SGLANG_KUNPENG_INDEXER_SLICE_GROUP promises a NUMA-local scan; "
            "refusing to start"
        )
    return pages


def open_index_k_shard_storage(
    request: IndexKSliceRequest, pool_geometry: Any
) -> IndexKShardStorage:
    """Create this rank's private shard and build the per-layer views.

    Called from ``KunpengNSATokenToKVPool`` INSTEAD of allocating the rank's
    private full ``torch.zeros`` index-K buffers.
    """
    pool = pool_geometry
    page_size = int(pool.page_size)
    group_size = int(request.group_size)
    logical_slots = int(pool.size) + page_size
    rows, counts = assert_shard_bijection(logical_slots, group_size, page_size)

    head_dim = int(pool.index_head_dim)
    code_dtype = pool.index_k_dtype
    is_fp8 = bool(getattr(pool, "index_k_is_fp8", False))
    scale_dtype = getattr(pool, "index_k_scale_dtype", torch.uint8)
    skip_topk_layers = [bool(skip) for skip in pool.skip_topk_layers]
    num_full_layers = sum(1 for skip in skip_topk_layers if not skip)

    code_layer_stride = rows * head_dim * code_dtype.itemsize
    scale_layer_stride = rows * scale_dtype.itemsize if is_fp8 else 0
    code_offset = _SLICE_HEADER_SIZE
    scale_offset = _align_up(code_offset + num_full_layers * code_layer_stride)
    total_bytes = _align_up(scale_offset + num_full_layers * scale_layer_stride)

    name = _segment_name(request)
    node = int(request.numa_node)
    # A rank that just loaded weights still holds GBs that neither MemFree nor
    # MemAvailable account for; give them back before judging the capacity.
    from sglang.srt.utils import trim_cpu_heap

    trim_cpu_heap()
    _check_capacity(name, total_bytes, node)

    shm = _create_segment(name, total_bytes)
    _CREATED_SEGMENTS.append(shm)
    try:
        pages = _place_on_own_node(shm, total_bytes, node)
        code_views: List[Optional[torch.Tensor]] = [None] * len(skip_topk_layers)
        scale_views: List[Optional[torch.Tensor]] = [None] * len(skip_topk_layers)
        full_idx = 0
        for layer_idx, skip in enumerate(skip_topk_layers):
            if skip:
                # Shared (skip-topk) layers never read index-K: keep the same
                # None placeholder as the baseline so the list stays
                # layer-aligned for get_state_buf_infos().
                continue
            code_views[layer_idx] = _make_view(
                shm,
                code_offset + full_idx * code_layer_stride,
                (rows, head_dim),
                code_dtype,
            )
            if is_fp8:
                scale_views[layer_idx] = _make_view(
                    shm,
                    scale_offset + full_idx * scale_layer_stride,
                    (rows,),
                    scale_dtype,
                )
            full_idx += 1
    except BaseException:
        try:
            shm.close()
            shm.unlink()
        except Exception:
            pass
        _CREATED_SEGMENTS.remove(shm)
        raise

    owned_slots = counts[request.intra_group_rank]
    logger.info(
        "[index-k-slice] rank %d/%d (tp_rank=%d, node %d): private shard %s, "
        "%d/%d logical slots owned (%d rows, %.2f GiB), %d full layers, "
        "placement verified local (%d pages on node %d)",
        request.intra_group_rank,
        group_size,
        request.group_base + request.intra_group_rank,
        node,
        name,
        owned_slots,
        logical_slots,
        rows,
        total_bytes / 2**30,
        num_full_layers,
        pages.get(node, 0),
        node,
    )
    logger.info(
        "[index-k-slice] ownership check: shards are disjoint and their union "
        "covers all %d slots (per-rank owned slots: %s)",
        logical_slots,
        counts,
    )
    return IndexKShardStorage(
        name=name,
        shm=shm,
        group_size=group_size,
        rank=request.intra_group_rank,
        numa_node=node,
        logical_slots=logical_slots,
        num_rows=rows,
        owned_slots=owned_slots,
        total_bytes=total_bytes,
        index_k_views=code_views,
        index_k_scale_views=scale_views,
        pages_per_node=pages,
    )
