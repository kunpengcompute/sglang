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
"""Unified swap manager for Kunpeng CPU backend.

HBM buffers are allocated via ``torch.empty`` and populated using SDMA
asynchronous copy (``kupl_sdma_async`` / ``kupl_sdma_wait``).  See
``3rdparty/DeepSeek-V3-Sample/csrc/async_copy/async_copy.cpp`` for the
C++ reference implementation that this mirrors.

This manager is the **single data-access gateway** for attention and MoE:
regardless of whether swap is enabled, callers fetch KV cache and expert
weights from here.

Behavior (controlled by environment variables):
- SGLANG_KUNPENG_SWAP_EXPERT: enable expert weights swap
    - Layer-wise, read-only (no write back), single-layer HBM recycling.
- SGLANG_KUNPENG_SWAP_KV_IN: enable KV cache swap-in (DDR → HBM via SDMA)
    - Layer-wise (prefill / when BLOCKWISE=0): copy entire layer KV, write back.
    - Block-wise (decode when BLOCKWISE=1): copy only needed blocks, write back.
- SGLANG_KUNPENG_SWAP_KV_OUT: enable KV cache write-back (SDMA write to DDR)
- SGLANG_KUNPENG_SWAP_KV_BLOCKWISE: use block-wise KV swap in decode mode.
- SGLANG_KUNPENG_SWAP_INDEX_K_IN: DSA index-K DDR->HBM mirror; two ping-pong
    HBM buffers prefetch two full indexers ahead so the whole-pool DMA is
    hidden under the intervening layer compute. The mirror dtype follows the
    pool's index_k_dtype (uint8 e4m3 codes with SGLANG_KUNPENG_INDEXER_K_FP8):
    it covers ONLY the code rows -- the per-token ue8m0 scale bytes stay
    DDR-resident and are read straight from DDR at scoring time.
    SGLANG_KUNPENG_SWAP_INDEX_K_BLOCKWISE=1 narrows this to block-wise
    granularity in decode/verify: instead of the whole pool, only the DDR
    pages the indexer block table touches (plus the new-token pages) are
    DMA'd into one compacted HBM buffer, and the indexer page table / write
    locs are remapped to it. Prefill keeps the whole-layer ping-pong mirror.
    Block-wise swap uses one SDMA event per page with two mirrors in flight,
    so when a layer's unique page count exceeds the event budget (default 256,
    half of the driver's 1024-event pool, overridable via
    SGLANG_KUNPENG_INDEX_K_BLOCKWISE_MAX_BLOCKS) the step automatically falls
    back to the whole-layer swap instead of overflowing the SDMA driver.
    The direct-DDR set is the config-derived leading run of FULL indexers plus
    the NEXT full indexer (GLM-5.3: layers 0/1/2 + layer 6); the first two
    swap-in issues are deferred until that run ends (L10 after the leading run,
    L14 after the extra direct layer), so no index-K DMA competes with the
    direct layers' DDR reads at the forward head.
    Cross-rank CP replaces the whole-pool copy with a per-rank shard copy into
    the KuPL SHM window plus a cross-rank gather of this rank's scoring window.
    It rides the same two-layer ping-pong schedule (shard issued two layers
    ahead, gather at the layer's swap-in wait) and follows
    SGLANG_KUNPENG_INDEXER_SHARE_GROUP in {8, 16} instead of its own switch;
    SGLANG_KUNPENG_INDEX_K_CP=0 forces the legacy whole-layer swap.

    fp8 additionally needs a SCALE mirror in block-wise mode. The pool keeps
    one ue8m0 scale byte per token in a separate ``[num_slots]`` uint8 row,
    and the scorer indexes that row with the same flat slot id it resolves
    through the page table for the code rows. Whole-layer swap keeps the DDR
    flat slot space 1:1, so the code mirror and the DDR scale row stay in one
    coordinate system and the scale row is read straight from DDR (never
    mirrored). Block-wise swap compacts the code pages to HBM ids 0..N-1, so
    an absolute-slot indexed DDR scale row would supply the WRONG token's
    scale at every scored position. A scaled pool therefore allocates one
    compacted uint8 scale mirror per code mirror, DMAs the page's scale bytes
    with the same page ids over the same event table (one extra event per
    page, hence the halved page cap), and double-writes this step's new-token
    scale bytes onto it. The DDR scale row stays authoritative for PD /
    shared-segment / HiCache. The swap layer keys off ``has_scale`` (a pool
    with a per-token scale row) rather than a concrete quant format.

Usage:
    mgr = KunpengSwapManager.get_instance()

    # Init: swap layer 0 into HBM (after weight loading).
    mgr.swap_expert_layer(0, layer0.w13_weight, layer0.w2_weight)

    # Per MoE layer forward:
    w13, w2 = mgr.get_expert_weights(layer_id)   # use for compute
    # ... forward ...
    mgr.swap_expert_layer(layer_id + 1, next.w13_weight, next.w2_weight)  # prefetch

    # KV cache:
    mgr.swap_kv_layer(layer_id, kv_cache_ddr)   # DDR -> HBM
    kv = mgr.get_kv_layer(layer_id)              # HBM (drains events)
"""

import atexit
import logging
import os
import threading
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from sglang.srt.graph import ops as kunpeng
from sglang.srt.hardware_backend.cpu_kunpeng.allocator.kunpeng_hbw_allocator import (
    KunpengHBWPool,
)
from sglang.srt.utils.common import (
    is_kunpeng_hbw_pool,
    is_kunpeng_index_k_cp,
    is_kunpeng_swap_expert,
    is_kunpeng_swap_index_k_blockwise,
    is_kunpeng_swap_index_k_in,
    is_kunpeng_swap_kv_blockwise,
    is_kunpeng_swap_kv_in,
    is_kunpeng_swap_kv_out,
)

logger = logging.getLogger(__name__)

__all__ = ["KunpengSwapManager"]

_is_kunpeng_hbw_pool = is_kunpeng_hbw_pool()

# Block-wise index-K swap issues one SDMA event per 64-token page per mirror,
# and the two ping-pong HBM mirrors keep two layers in flight. The driver caps
# in-flight events at 1024 per process, and index-K shares that single pool
# with the rest of the forward (KV store, main-KV swap, draft residency), so
# the mirrors must never be sized at the whole pool: a per-layer page set of P
# costs 2 * P * events_per_page events, and this default budgets the mirrors at
# HALF the pool (512 events = 256 pages with one event per page). Sizing them
# at the full pool (fp8: 256 pages * 2 events * 2 mirrors = 1024) leaves no
# headroom, and the next SDMA submission of the same step makes
# kupl_memcpy_async return -1 instead of falling back gracefully. Past this
# budget the step takes the whole-layer swap, which copies the pool in 14 MiB
# chunks (~19 events per layer) instead.
DEFAULT_INDEX_K_BLOCKWISE_MAX_BLOCKS = 256
DEFAULT_INDEX_K_CP_MAX_RUNS = 4096
# The CP shard/gather group is exactly one socket (8 ranks), matching the
# kupl_win_intra_socket collective barrier used by the other comm kernels.
INDEX_K_CP_GROUP_SIZE = 8


def _index_k_cp_owner_write_enabled() -> bool:
    """Whether CP layers write only the blocks this rank owns.

    Direct layers always write the whole layer (their scorer reads DDR
    directly); prefill/fallback steps also keep the full write. This only
    changes the steady-state decode write for the CP-swapped layers.
    """
    return os.environ.get("SGLANG_KUNPENG_INDEX_K_CP_OWNER_WRITE") == "1"


def _index_k_cp_max_runs() -> int:
    raw = os.environ.get("SGLANG_KUNPENG_INDEX_K_CP_MAX_RUNS")
    if raw is None or raw == "":
        return DEFAULT_INDEX_K_CP_MAX_RUNS
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "Invalid SGLANG_KUNPENG_INDEX_K_CP_MAX_RUNS=%r; falling back to %d",
            raw,
            DEFAULT_INDEX_K_CP_MAX_RUNS,
        )
        return DEFAULT_INDEX_K_CP_MAX_RUNS
    return max(1, value)


def _index_k_blockwise_max_blocks() -> int:
    """Max unique DDR pages one layer may block-wise swap before falling back."""
    raw = os.environ.get("SGLANG_KUNPENG_INDEX_K_BLOCKWISE_MAX_BLOCKS")
    if raw is None or raw == "":
        return DEFAULT_INDEX_K_BLOCKWISE_MAX_BLOCKS
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "Invalid SGLANG_KUNPENG_INDEX_K_BLOCKWISE_MAX_BLOCKS=%r; "
            "falling back to %d",
            raw,
            DEFAULT_INDEX_K_BLOCKWISE_MAX_BLOCKS,
        )
        return DEFAULT_INDEX_K_BLOCKWISE_MAX_BLOCKS
    return max(1, value)


class KunpengSwapManager:
    """Unified data-access gateway for Kunpeng CPU backend.

    Singleton. Serves KV cache and expert weights to attention and MoE.
    When swap is disabled, returns DDR tensors directly (zero-copy).
    When swap is enabled, copies data to HBM via SDMA async copy and
    returns the HBM tensors.
    """

    _instance: Optional["KunpengSwapManager"] = None
    _instance_lock = threading.Lock()
    _sdma_initialized = False
    _sdma_init_lock = threading.Lock()

    @classmethod
    def _ensure_sdma_initialized(cls) -> None:
        """Initialize the global SDMA event/queue pool once per process."""
        if cls._sdma_initialized:
            return
        with cls._sdma_init_lock:
            if cls._sdma_initialized:
                return
            sdma_threshold = int(os.environ.get("SGLANG_KUNPENG_SDMA_THRESHOLD"))
            torch.ops.sgl_kernel.kupl_sdma_init(sdma_threshold)
            cls._sdma_initialized = True

    def __init__(self):
        self.enable_swap_expert = is_kunpeng_swap_expert()
        self.enable_swap_kv_in = is_kunpeng_swap_kv_in()
        self.enable_swap_kv_out = is_kunpeng_swap_kv_out()
        self.enable_swap_kv_blockwise = is_kunpeng_swap_kv_blockwise()
        # DSA/NSA index-K swap (DDR -> HBM), independent of the main KV swap.
        # DDR stays the authoritative index-K copy; the HBM buffers only
        # mirror the current full (non-skip-topk) layer. In the PD-separated
        # deployment only the decode rank enables this.
        self.enable_swap_index_k_in = is_kunpeng_swap_index_k_in()
        # Block-wise index-K swap (decode/verify only): DMA just the DDR pages
        # the indexer scores this step instead of the whole pool. It REUSES the
        # same two HBM mirrors -- no third buffer is allocated, so the swap
        # footprint is exactly 2 layers whether or not this is enabled.
        self.enable_swap_index_k_blockwise = is_kunpeng_swap_index_k_blockwise()
        # Cross-rank CP-style shard + gather. The shard copy still uses SDMA
        # (DDR->HBM); the gather is a plain-memcpy cross-rank kernel and never
        # consumes SDMA events.
        self.enable_swap_index_k_cp = is_kunpeng_index_k_cp()
        # Owner-only DDR write for CP-swapped layers (direct layers keep the
        # full write because their scorer reads DDR directly).
        self.enable_index_k_cp_owner_write = _index_k_cp_owner_write_enabled()

        # Expert: HBM buffer for expert weights.
        self._expert_buffer_w13: Optional[torch.Tensor] = None
        self._expert_buffer_w2: Optional[torch.Tensor] = None
        self._expert_buffer_layer: Optional[int] = None

        self._cur_kv_ddr: Optional[torch.Tensor] = None
        self._cur_kv_hbm: Optional[torch.Tensor] = None
        self._kv_start_layer: int = 0
        self._kv_end_layer: int = 0
        self._idle_forward: bool = False

        # Index-K swap: EXACTLY TWO HBM mirrors, recycled in a ping-pong
        # pipeline and used by both whole-layer and block-wise mode. With one
        # buffer the prefetch distance is a single full indexer (only 3 shared
        # layers of compute), too short for a DDR->HBM DMA when the index-K
        # pool is shared across NUMA nodes. Two buffers let the next-but-one
        # full layer be copied while the current layer is scored, roughly
        # doubling the overlap window.
        self._cur_index_k_ddr: Optional[torch.Tensor] = None
        self._index_k_hbm_buffers = [None, None]
        self._index_k_buffer_layers = [None, None]
        self._index_k_buffer_free = [True, True]
        self._index_k_next_buffer = 0
        self._index_k_layer: Optional[int] = None
        # Forward-level schedule. The leading direct run scores from DDR with
        # no DMA pending, so issuing its copies at forward entry only competes
        # for DDR bandwidth with that compute and stalls the first swapped
        # layer. Instead the first copy is issued after the leading run ends
        # and the second after the first extra direct layer (or the same point
        # when there is no extra direct layer).
        self._index_k_warmup_after_layer: Optional[int] = None
        self._index_k_second_after_layer: Optional[int] = None
        self._index_k_armed: bool = False
        self._index_k_second_pending: bool = False
        # Cross-rank CP shard + gather state. Allocated once (SHM window +
        # barrier state); the per-step plan only rewrites fixed-shape metadata.
        self._cp_group_size = 0
        self._cp_group_rank = 0
        self._cp_shard: Optional[torch.Tensor] = None
        self._cp_event_tensors = [None, None]
        self._cp_event_num_tensors = [None, None]
        # Scaled pools only (today fp8 e4m3 + ue8m0): the one-byte-per-token
        # scale shard and its full-pool local gather buffers (one per ping-pong
        # mirror). The scorer resolves codes and scale through the SAME
        # compacted page table, so both must be sharded and gathered into one
        # coordinate system.
        self._cp_has_scale: bool = False
        self._cp_scale_shard: Optional[torch.Tensor] = None
        self._cp_scale_gather_bufs = [None, None]
        self._cp_plan_run_num: Optional[torch.Tensor] = None
        self._cp_plan_owners: Optional[torch.Tensor] = None
        self._cp_plan_src: Optional[torch.Tensor] = None
        self._cp_plan_dst: Optional[torch.Tensor] = None
        self._cp_plan_blocks: Optional[torch.Tensor] = None
        self._cp_page_size = 0
        self._cp_pool = None
        self._cp_active_step = False
        self._cp_write_loc: Optional[torch.Tensor] = None
        self._cp_ddr_to_local: Optional[torch.Tensor] = None
        self._cp_hbm_cache_loc: Optional[torch.Tensor] = None
        self._index_k_cp_phase_map = None
        self._cp_shard_blocks = 0
        self._cp_num_blocks = 0
        # Legacy alias (buffer 0) for introspection / external callers.
        self._cur_index_k_hbm: Optional[torch.Tensor] = None
        # Scaled index-K pools only (today the fp8 e4m3 + ue8m0 layout): one
        # compacted scale-byte mirror per code mirror, allocated only when
        # block-wise swap is on. Whole-layer mode keeps the scale row
        # DDR-resident (the code mirror shares the DDR flat slot space, so the
        # kernel indexes the DDR scale row directly); block-wise mode compacts
        # the code pages to HBM ids 0..N-1 and needs a scale row in that SAME
        # compacted coordinate, hence these mirrors. Both entries stay None for
        # code-only (bf16) pools and whole-layer-only scaled runs.
        self._index_k_scale_hbm_buffers = [None, None]
        # Whether the index-K pool carries a per-token scale row that must be
        # mirrored alongside the codes in block-wise mode. Today only fp8
        # (e4m3 + ue8m0) sets it, but the swap layer keys off "has a scale row"
        # rather than the concrete quant format so other scaled dtypes plug in
        # without touching this manager.
        self._index_k_has_scale: bool = False

        # Block-wise index-K swap (decode/verify): per-step DDR->HBM page map,
        # shared by all full layers (the index-K pool is one flat slot space).
        # The two mirrors above ARE the DMA destinations -- in a block-wise
        # step only their pages 0..N-1 are populated, so the scorer and the
        # new-token store use the remapped page table / write loc below.
        # Built once per forward step by the attention backend from the
        # indexer block table + new-token blocks.
        self._index_k_blockwise_ddr_block_ids: Optional[torch.Tensor] = None
        self._index_k_blockwise_hbw_block_ids: Optional[torch.Tensor] = None
        # Flat DDR block id -> compacted HBM block id (-1 = not swapped in).
        self._index_k_blockwise_ddr_to_hbw: Optional[torch.Tensor] = None
        self._index_k_blockwise_page_size: int = 0
        # Remapped HBM flat write positions for this step's new-token rows
        # (1:1 with forward_batch.out_cache_loc, -1 rows skipped). Built once
        # per step OUTSIDE graph capture and registered as a graph input, so
        # the in-graph index-K store consumes a fixed tensor instead of doing
        # the remap inside the captured region.
        self._index_k_blockwise_hbm_cache_loc: Optional[torch.Tensor] = None

        # Block-wise KV swap: DDR->HBM block mapping for the current decode
        # step (computed by the attention backend, cached here for all layers).
        self._blockwise_ddr_block_ids: Optional[torch.Tensor] = None
        self._blockwise_hbw_block_ids: Optional[torch.Tensor] = None
        self._blockwise_page_size: int = 0
        self._blockwise_hbw_cache_loc: Optional[torch.Tensor] = None
        self._blockwise_token_slice_start: int = 0
        self._blockwise_remapped_block_table: Optional[torch.Tensor] = None
        self._blockwise_ddr_to_hbw: Optional[torch.Tensor] = None
        self._blockwise_ddr_new_token_blocks: Optional[torch.Tensor] = None
        self._blockwise_offset_in_block: Optional[torch.Tensor] = None
        # Capacity of the single HBM swap buffer in KV blocks (blockwise mode).
        self.max_blocks_on_package: int = (
            int(os.environ.get("SGLANG_KUNPENG_SWAP_MAX_KV_BLOCKS", "0"))
            if self.enable_swap_kv_blockwise
            else 0
        )

        # HBW memory pool for swap buffer allocations (lazy init on first use).
        self._hbw_pool: Optional[KunpengHBWPool] = None
        if _is_kunpeng_hbw_pool:
            self._hbw_pool = KunpengHBWPool.get_instance()

        swap_disabled = not any(
            (
                self.enable_swap_expert,
                self.enable_swap_kv_in,
                self.enable_swap_kv_out,
                self.enable_swap_kv_blockwise,
                self.enable_swap_index_k_in,
            )
        )
        if swap_disabled:
            # No enabled swap operation consumes an SDMA event or queue.
            sdma_event_num = 0
            logger.info("All swap operations disabled: SDMA initialization skipped")
        else:
            self._ensure_sdma_initialized()
            sdma_event_num = torch.ops.sgl_kernel.get_sdma_event_num()
        self._expert_event_tensor = torch.zeros(sdma_event_num, dtype=torch.int32)
        self._expert_event_num_tensor = torch.tensor([0], dtype=torch.int32)
        self._kv_swap_in_event_tensor = torch.zeros(sdma_event_num, dtype=torch.int32)
        self._kv_swap_in_event_num_tensor = torch.tensor([0], dtype=torch.int32)
        self._kv_ddr_event_tensor = torch.zeros(sdma_event_num, dtype=torch.int32)
        self._kv_ddr_event_num_tensor = torch.tensor([0], dtype=torch.int32)
        # One dedicated event table per index-K HBM mirror (same global SDMA
        # event pool), shared by whole-layer and block-wise copies alike.
        # Each table is drained when its own buffer is consumed, so a wait
        # never blocks on the copy filling the other buffer.
        self._index_k_swap_in_event_tensors = [
            torch.zeros(sdma_event_num, dtype=torch.int32) for _ in range(2)
        ]
        self._index_k_swap_in_event_num_tensors = [
            torch.tensor([0], dtype=torch.int32) for _ in range(2)
        ]
        # Legacy aliases (buffer 0) for introspection / external callers.
        self._index_k_swap_in_event_tensor = self._index_k_swap_in_event_tensors[0]
        self._index_k_swap_in_event_num_tensor = self._index_k_swap_in_event_num_tensors[0]

        logger.info(
            "KunpengSwapManager initialized: sdma_events=%s swap_expert=%s swap_kv_in=%s "
            "swap_kv_out=%s kv_blockwise=%s swap_index_k_in=%s",
            sdma_event_num,
            self.enable_swap_expert,
            self.enable_swap_kv_in,
            self.enable_swap_kv_out,
            self.enable_swap_kv_blockwise,
            self.enable_swap_index_k_in,
        )

        atexit.register(self._cleanup_sdma)

    def _cleanup_sdma(self):
        """Release SDMA resources on exit."""
        if KunpengSwapManager._sdma_initialized:
            torch.ops.sgl_kernel.kupl_sdma_clear()

    @classmethod
    def get_instance(cls) -> "KunpengSwapManager":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def register_moe_swap_order(self, moe_layers: list) -> None:
        """Register MoE layers and their swap prefetch order.

        After registration, call :meth:`swap_next_expert_layer` from
        within each MoE layer's forward to prefetch the next layer's
        weights via SDMA.

        Args:
            moe_layers: list of layer objects (in model order) that have
                MoE MLPs. Each must have ``.layer_id`` and
                ``.mlp.experts.w13_weight`` / ``.mlp.experts.w2_weight``.
        """
        self._moe_layers = {ly.layer_id: ly for ly in moe_layers}
        self._moe_layer_order = [ly.layer_id for ly in moe_layers]

    def register_kv_swap_range(self, start_layer: int, end_layer: int) -> None:
        """Register the valid layer range for KV buffer swap prefetch.

        Args:
            start_layer: first layer index (inclusive) handled by this PP rank.
            end_layer: last layer index (exclusive) handled by this PP rank.
        """
        self._kv_start_layer = start_layer
        self._kv_end_layer = end_layer

    def swap_next_kv_layer(self, current_layer_id: int, forward_batch) -> None:
        """Prefetch the next layer's KV cache buffer via SDMA.

        Call this after the attention computation of *current_layer_id*
        is done.  Sets ``_cur_kv_ddr`` to the next layer's DDR KV cache
        so that ``set_kv_buffer`` can write to the correct buffer.

        Args:
            current_layer_id: the layer that just finished attention.
            forward_batch: the current forward batch (needed to access
                ``token_to_kv_pool``).
        """
        next_layer_id = current_layer_id + 1
        if next_layer_id >= self._kv_end_layer:
            return
        self.swap_kv_layer(
            next_layer_id,
            forward_batch.token_to_kv_pool.get_key_buffer(next_layer_id),
        )

    def swap_next_expert_layer(self, current_layer_id: int) -> None:
        """Prefetch the next MoE layer's weights via SDMA.

        Call this after the MLP computation of *current_layer_id* is done.

        Args:
            current_layer_id: the layer that just finished its MoE forward.
        """
        moe_layers = getattr(self, "_moe_layers", None)
        moe_order = getattr(self, "_moe_layer_order", None)
        if moe_layers is None or moe_order is None:
            return
        try:
            pos = moe_order.index(current_layer_id)
        except ValueError:
            return
        if pos + 1 >= len(moe_order):
            return  # last MoE layer, no next to prefetch
        next_layer_id = moe_order[pos + 1]
        next_layer = moe_layers[next_layer_id]
        self.swap_expert_layer(
            next_layer_id,
            next_layer.mlp.experts.w13_weight,
            next_layer.mlp.experts.w2_weight,
        )

    def init_expert_buffer(
        self,
        hidden_size: int,
        moe_intermediate_size: int,
        num_experts: int,
        moe_expert_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """Allocate HBM expert weight buffer. Idempotent.

        w13 (gate+up): (num_experts, moe_intermediate_size * 2, hidden_size)
        w2 (down):      (num_experts, hidden_size, moe_intermediate_size)

        Must be called before any :meth:`swap_expert_layer` call.
        """
        if not self.enable_swap_expert or self._expert_buffer_w13 is not None:
            return
        w13_shape = (num_experts, moe_intermediate_size * 2, hidden_size)
        w2_shape = (num_experts, hidden_size, moe_intermediate_size)
        self._expert_buffer_w13 = self._hbw_pool.alloc(
            w13_shape, dtype=moe_expert_dtype
        )
        self._expert_buffer_w2 = self._hbw_pool.alloc(w2_shape, dtype=moe_expert_dtype)

    def swap_expert_layer(
        self,
        layer_id: int,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
    ) -> None:
        """Populate expert buffer for *layer_id* via SDMA async copy.

        Call this for layer 0 at init time, and for layer N+1 after
        layer N's MoE forward completes (prefetch).

        - Swap enabled: copies weights to HBM using graph-compatible
          ``kunpeng.kupl_sdma_memcpy_chunked`` with internal event management.
        - Swap disabled: stores DDR references directly (zero-copy).

        Args:
            layer_id: absolute layer index in the model.
            w13_weight: gate+up projection weight (DDR).
            w2_weight:  down projection weight (DDR).
        """
        if not self.enable_swap_expert:
            self._expert_buffer_w13 = w13_weight
            self._expert_buffer_w2 = w2_weight
            self._expert_buffer_layer = layer_id
            return

        if self._expert_buffer_w13 is None or self._expert_buffer_w2 is None:
            raise RuntimeError(
                "Expert HBM buffer not allocated. Call init_expert_buffer(...) first."
            )

        self._expert_event_num_tensor.zero_()

        total_w13 = w13_weight.numel() * w13_weight.element_size()
        total_w2 = w2_weight.numel() * w2_weight.element_size()

        kunpeng.kupl_sdma_memcpy_chunked(
            self._expert_buffer_w13,
            w13_weight,
            self._expert_event_tensor,
            self._expert_event_num_tensor,
            0,  # dst_byte_offset
            0,  # src_byte_offset
            total_w13,
            14 * 1024 * 1024,  # chunk_bytes = 14 MB
            512,  # max_pending_events
        )
        kunpeng.kupl_sdma_memcpy_chunked(
            self._expert_buffer_w2,
            w2_weight,
            self._expert_event_tensor,
            self._expert_event_num_tensor,
            0,  # dst_byte_offset
            0,  # src_byte_offset
            total_w2,
            14 * 1024 * 1024,  # chunk_bytes = 14 MB
            512,  # max_pending_events
        )
        self._expert_buffer_layer = layer_id

        logger.debug(
            "Expert swap in: layer=%d w13=%s w2=%s pending_events=%d",
            layer_id,
            tuple(self._expert_buffer_w13.shape),
            tuple(self._expert_buffer_w2.shape),
            int(self._expert_event_num_tensor.item()),
        )

    # ------------------------------------------------------------------
    # Expert weights: get (already-swapped)
    # ------------------------------------------------------------------

    def get_expert_weights(
        self,
        layer_id: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return expert weights for *layer_id* from expert buffer.

        Always returns from expert buffer (DDR refs when swap is
        disabled, HBM copies when swap is enabled).

        No copy happens inside this call.
        """
        if self._expert_buffer_w13 is None or self._expert_buffer_layer != layer_id:
            raise RuntimeError(
                f"Expert weights for layer {layer_id} not in buffer "
                f"(current buffer layer: {self._expert_buffer_layer}). "
                f"Call swap_expert_layer({layer_id}, ...) first."
            )

        if self.enable_swap_expert:
            kunpeng.kupl_sdma_wait_all(
                self._expert_event_tensor,
                self._expert_event_num_tensor,
                profile_name="kupl_sdma_wait_all@expert",
            )
        return self._expert_buffer_w13, self._expert_buffer_w2

    def init_kv_buffer(
        self,
        num_tokens: int,
        head_num: int,
        kv_cache_dim: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """Allocate single-layer HBM KV cache buffer. Idempotent.

        Shape: (num_tokens, head_num, kv_cache_dim).  The buffer is
        recycled across layers — only one layer's KV cache resides in
        HBM at any time, matching the expert weight swap pattern.

        Must be called before any :meth:`swap_kv_layer` call when
        KV swap is enabled.
        """
        if not self.enable_swap_kv_in or self._cur_kv_hbm is not None:
            return
        shape = (num_tokens, head_num, kv_cache_dim)
        self._cur_kv_hbm = self._hbw_pool.alloc(shape, dtype=dtype)
        logger.info(
            "KV HBM buffer allocated: shape=%s dtype=%s",
            shape,
            dtype,
        )

    def set_blockwise_block_ids(
        self,
        ddr_block_ids: torch.Tensor,
        hbw_block_ids: torch.Tensor,
        page_size: int,
        ddr_to_hbw: torch.Tensor,
        remapped_block_table: torch.Tensor,
        ddr_block_of_new_tokens: torch.Tensor,
        offset_in_block: torch.Tensor,
    ) -> None:
        """Store the DDR block set and remapped block_table.

        Called by :meth:`_init_block_table` once per forward step.  The
        block set is identical across all layers; the swap manager reuses
        it in :meth:`swap_kv_layer` and :meth:`get_remapped_block_table`.
        """
        self._blockwise_ddr_block_ids = ddr_block_ids
        self._blockwise_hbw_block_ids = hbw_block_ids
        self._blockwise_page_size = page_size
        self._blockwise_ddr_to_hbw = ddr_to_hbw
        self._blockwise_remapped_block_table = remapped_block_table
        self._blockwise_ddr_new_token_blocks = ddr_block_of_new_tokens
        self._blockwise_offset_in_block = offset_in_block

    def set_blockwise_swap_cache_loc(
        self,
        hbw_cache_loc: torch.Tensor,
        token_row_start: int,
    ) -> None:
        """Store the remapped cache_loc for writing new K/V into HBM.

        Called by :meth:`_init_blockwise_swap_metadata` once per forward
        step, after :meth:`set_blockwise_block_ids`.

        Args:
            hbw_cache_loc: remapped HBM flat positions for this rank's write
                slice (one entry per row the HBM write covers; entries that do
                not belong to this rank's real new tokens point at a reserved
                safe block and are never read).
            token_row_start: flat token-row offset where this rank's write
                slice starts in out_cache_loc / k_nope / k_pe.  The HBM write
                path slices k_nope/k_pe by
                [token_row_start : token_row_start + hbw_cache_loc.shape[0]].
        """
        self._blockwise_hbw_cache_loc = hbw_cache_loc
        self._blockwise_token_slice_start = token_row_start

    def get_remapped_block_table(self) -> Optional[torch.Tensor]:
        """Return the block_table remapped to HBM slots, or None when not
        in block-wise mode."""
        return self._blockwise_remapped_block_table

    def get_cache_loc(self, forward_batch) -> torch.Tensor:
        """Return the KV write positions for the current layer.

        Block-wise (decode): remapped HBM flat positions covering this rank's
        Btp tokens. Otherwise: the original DDR ``forward_batch.out_cache_loc``
        (all B tokens).
        """
        if self._blockwise_ddr_block_ids is not None:
            return self._blockwise_hbw_cache_loc
        return forward_batch.out_cache_loc

    def get_cache_k(self, cache_k: torch.Tensor, forward_batch) -> torch.Tensor:
        """Return the K slice aligned with :meth:`get_cache_loc`.

        Block-wise (decode): slice ``cache_k`` to this rank's Btp tokens so its
        length matches ``hbw_cache_loc``. Otherwise: unchanged.
        """
        if self._blockwise_ddr_block_ids is not None:
            start = self._blockwise_token_slice_start
            n = self._blockwise_hbw_cache_loc.shape[0]
            return cache_k[start : start + n]
        return cache_k

    def set_idle_forward(self, is_idle: bool) -> None:
        """Mark the current forward as idle (no tokens) or not.

        Idle forwards must skip KV swap entirely; this flag is refreshed
        per forward by the attention backend / graph runner entry points.
        """
        self._idle_forward = bool(is_idle)
        if self._idle_forward:
            # Idle carries no tokens: drop the previous decode step's per-step
            # index-K page map. The graph input builder registers those tensors
            # whenever the map is present, which would break replay of the
            # idle graph captured without them.
            self.reset_index_k_blockwise_map()

    def swap_kv_layer(self, layer_id: int, kv_buffer: torch.Tensor) -> None:
        """Populate KV HBM buffer for *layer_id* via SDMA async copy.

        Call this for the first layer at forward entry, and for layer
        N+1 after layer N's attention completes (prefetch).

        - Swap enabled: copies DDR → HBM via graph-compatible
          ``kunpeng.kupl_sdma_memcpy_chunked`` with internal event management.
        - Block-wise (decode): only copies the DDR blocks registered by
          :meth:`set_blockwise_swap_meta` for this decode step, via
          ``kunpeng.kupl_sdma_kv_block_swapin``.
        - Swap disabled: stores DDR reference directly (zero-copy).

        Args:
            layer_id: absolute layer index in the model.
            kv_buffer: DDR KV cache tensor for the current layer.
        """
        self._cur_kv_ddr = kv_buffer

        # Idle forward (no tokens): nothing to swap. Skip both block-wise and
        # full-layer swap so a stale/absent block mapping never triggers a
        # swap against an undersized HBM buffer.
        if self._idle_forward:
            return

        if not self.enable_swap_kv_in:
            return

        if self._cur_kv_hbm is None:
            raise RuntimeError(
                "KV HBM buffer not allocated. Call init_kv_buffer(...) first."
            )

        if self._blockwise_ddr_block_ids is not None:
            # Block-wise swap-in: copy only the blocks needed by the current
            # decode step. The mapping is identical across all layers, so the
            # meta set once per step is reused for every layer.
            block_bytes = (
                self._blockwise_page_size
                * kv_buffer.shape[-1]
                * kv_buffer.element_size()
            )
            kunpeng.kupl_sdma_kv_block_swapin(
                self._cur_kv_hbm,
                kv_buffer,
                self._blockwise_ddr_block_ids,
                self._blockwise_hbw_block_ids,
                block_bytes,
                self._kv_swap_in_event_tensor,
                self._kv_swap_in_event_num_tensor,
            )
            return

        if self.enable_swap_kv_blockwise:
            return

        # Full-layer mirror: the single shared HBM buffer is sized by the
        # FIRST runner that called init_kv_buffer (target or draft). A layer
        # buffer larger than it would make the SDMA copy write past the
        # buffer into adjacent HBW pool allocations, so fail loudly instead.
        if (
            kv_buffer.shape[0] > self._cur_kv_hbm.shape[0]
            or kv_buffer.shape[1:] != self._cur_kv_hbm.shape[1:]
        ):
            raise RuntimeError(
                f"KV swap-in size mismatch: layer kv_buffer "
                f"{tuple(kv_buffer.shape)} does not fit the shared HBM KV "
                f"buffer {tuple(self._cur_kv_hbm.shape)} (sized by the first "
                f"runner's pool; target and draft pools must both fit)"
            )
        total_bytes = kv_buffer.numel() * kv_buffer.element_size()
        kunpeng.kupl_sdma_kv_swapin(
            self._cur_kv_hbm,
            kv_buffer,
            self._kv_swap_in_event_tensor,
            self._kv_swap_in_event_num_tensor,
            total_bytes,
            profile_name="kupl_sdma_kv_swapin@main_kv",
        )

    def set_kv_buffer(
        self,
        target_kv_buffer: torch.Tensor,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        profile_name: str = "",
    ) -> None:
        """Scatter-write computed K into the current layer's DDR KV cache.

        Uses the buffer set by the preceding :meth:`swap_kv_layer` call.
        Routes through the graph-compatible ``set_kv_buffer_kunpeng`` op.

        ``profile_name`` tags the op in the graph trace so a report can tell
        which buffer was written (main-KV DDR vs HBM mirror) -- the op name
        alone is identical for both.
        """
        kdim = target_kv_buffer.shape[-1]
        kunpeng.set_kv_buffer_kunpeng(
            target_kv_buffer.squeeze(1),
            loc,
            cache_k.reshape(-1, kdim),
            profile_name=profile_name,
        )

    def set_kv_buffer_2(
        self,
        target_kv_buffer: torch.Tensor,
        loc: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        profile_name: str = "",
    ) -> None:
        """Scatter-write computed K (two halves) into the current KV cache.

        Same as :meth:`set_kv_buffer` but takes the nope/rope halves
        separately, avoiding the k_combined assembly copy.
        Routes through the graph-compatible ``set_kv_buffer_2_kunpeng`` op.

        ``profile_name`` tags the op in the graph trace (main-KV DDR vs HBM
        mirror); without it every write of this kind collapses into one row.
        """
        kunpeng.set_kv_buffer_2_kunpeng(
            target_kv_buffer.squeeze(1),
            loc,
            k_nope.reshape(-1, k_nope.shape[-1]),
            k_pe.reshape(-1, k_pe.shape[-1]),
            profile_name=profile_name,
        )

    def set_kv_buffer_2_sdma(self, loc: torch.Tensor, k_nope: torch.Tensor, k_pe: torch.Tensor) -> None:
        """Scatter-write computed K (two halves) into DDR KV cache via SDMA.

        Same as :meth:`set_kv_buffer_sdma` but takes the nope/rope halves
        separately, avoiding the k_combined assembly copy.
        Routes through the graph-compatible ``kupl_sdma_set_kv_buffer_2`` op.
        Pending DDR write events are drained via :meth:`wait_kv_ddr`.
        """
        kunpeng.kupl_sdma_set_kv_buffer_2(
            self._cur_kv_ddr.squeeze(1),
            loc,
            k_nope.reshape(-1, k_nope.shape[-1]),
            k_pe.reshape(-1, k_pe.shape[-1]),
            self._kv_ddr_event_tensor,
            self._kv_ddr_event_num_tensor,
            profile_name="kupl_sdma_set_kv_buffer_2@main_kv_ddr",
        )

    def set_kv_buffer_sdma(self, loc: torch.Tensor, cache_k: torch.Tensor) -> None:
        """Scatter-write computed K into DDR KV cache via kupl_sdma_set_kv_buffer.

        Uses the internal ``_cur_kv_ddr`` buffer set by the preceding
        :meth:`swap_kv_layer` call.
        Routes through the graph-compatible ``kupl_sdma_set_kv_buffer`` op.
        Pending DDR write events are drained via :meth:`wait_kv_ddr`.
        """
        kdim = self._cur_kv_ddr.shape[-1]
        kunpeng.kupl_sdma_set_kv_buffer(
            self._cur_kv_ddr.squeeze(1),
            loc,
            cache_k.reshape(-1, kdim),
            self._kv_ddr_event_tensor,
            self._kv_ddr_event_num_tensor,
            profile_name="kupl_sdma_set_kv_buffer@main_kv_ddr",
        )

    def wait_kv_ddr(self) -> None:
        """Drain all pending DDR SDMA write events.

        Call this at the end of an inference round to ensure DDR KV
        cache writes are complete.
        """
        kunpeng.kupl_sdma_wait_all(
            self._kv_ddr_event_tensor,
            self._kv_ddr_event_num_tensor,
            profile_name="kupl_sdma_wait_all@kv_ddr",
        )

    def wait_kv_swap_in(self) -> None:
        """Drain pending DDR->HBM swap-in events for the current layer.

        Must run BEFORE writing this step's new K/V into ``_cur_kv_hbm``:
        the swap-in is an async DMA over the whole pool, so a copy of the
        stale DDR contents landing at the new-token slots after the write
        would clobber the freshly written K/V (the later read via
        :meth:`get_kv_cache` waits for the same events but only after the
        write already happened).
        """
        if self.enable_swap_kv_in:
            kunpeng.kupl_sdma_wait_all(
                self._kv_swap_in_event_tensor,
                self._kv_swap_in_event_num_tensor,
                profile_name="kupl_sdma_wait_all@kv_swap_in_before_write",
            )

    def get_kv_cache(self) -> torch.Tensor:
        """Return KV cache for the current layer from HBM buffer.

        Always returns a tensor ready for attention compute:
        - Swap enabled: HBM buffer (drains pending DDR→HBM copy events).
        - Swap disabled: DDR buffer directly (zero-copy).
        """
        if self.enable_swap_kv_in:
            kunpeng.kupl_sdma_wait_all(
                self._kv_swap_in_event_tensor,
                self._kv_swap_in_event_num_tensor,
                profile_name="kupl_sdma_wait_all@kv_swap_in_before_read",
            )
            return self._cur_kv_hbm
        return self._cur_kv_ddr

    # ------------------------------------------------------------------
    # DSA/NSA index-K whole-layer swap (DDR -> HBM via SDMA)
    # ------------------------------------------------------------------

    def _ensure_index_k_state(self) -> None:
        """Fill ping-pong state for instances built via ``object.__new__``.

        Tests construct the manager without ``__init__`` to avoid SDMA / HBW
        initialisation; keep those instances working with the two buffers.
        """
        if not hasattr(self, "_index_k_hbm_buffers"):
            self._index_k_hbm_buffers = [None, None]
        if not hasattr(self, "_index_k_buffer_layers"):
            self._index_k_buffer_layers = [None, None]
        if not hasattr(self, "_index_k_buffer_free"):
            self._index_k_buffer_free = [True, True]
        if not hasattr(self, "_index_k_next_buffer"):
            self._index_k_next_buffer = 0
        if not hasattr(self, "_index_k_layer"):
            self._index_k_layer = None
        if not hasattr(self, "_index_k_warmup_after_layer"):
            self._index_k_warmup_after_layer = None
        if not hasattr(self, "_index_k_second_after_layer"):
            self._index_k_second_after_layer = None
        if not hasattr(self, "_index_k_armed"):
            self._index_k_armed = False
        if not hasattr(self, "_index_k_second_pending"):
            self._index_k_second_pending = False
        if not hasattr(self, "_index_k_swap_in_event_tensors"):
            self._index_k_swap_in_event_tensors = [None, None]
        if not hasattr(self, "_index_k_swap_in_event_num_tensors"):
            self._index_k_swap_in_event_num_tensors = [None, None]
        if not hasattr(self, "_index_k_scale_hbm_buffers"):
            self._index_k_scale_hbm_buffers = [None, None]
        if not hasattr(self, "_index_k_has_scale"):
            self._index_k_has_scale = False
        # Block-wise state: object.__new__ test instances never ran __init__,
        # so default to "block-wise off" and lazily materialise the fields.
        if not hasattr(self, "enable_swap_index_k_blockwise"):
            self.enable_swap_index_k_blockwise = False
        if not hasattr(self, "enable_swap_index_k_cp"):
            self.enable_swap_index_k_cp = is_kunpeng_index_k_cp()
        if not hasattr(self, "enable_index_k_cp_owner_write"):
            self.enable_index_k_cp_owner_write = _index_k_cp_owner_write_enabled()
        if not hasattr(self, "_cp_group_size"):
            self._cp_group_size = 0
        if not hasattr(self, "_cp_group_rank"):
            self._cp_group_rank = 0
        if not hasattr(self, "_cp_shard"):
            self._cp_shard = None
        if not hasattr(self, "_cp_event_tensors"):
            self._cp_event_tensors = [None, None]
        if not hasattr(self, "_cp_event_num_tensors"):
            self._cp_event_num_tensors = [None, None]
        if not hasattr(self, "_cp_has_scale"):
            self._cp_has_scale = False
        if not hasattr(self, "_cp_scale_shard"):
            self._cp_scale_shard = None
        if not hasattr(self, "_cp_scale_gather_bufs"):
            self._cp_scale_gather_bufs = [None, None]
        if not hasattr(self, "_cp_ddr_to_local"):
            self._cp_ddr_to_local = None
        if not hasattr(self, "_cp_hbm_cache_loc"):
            self._cp_hbm_cache_loc = None
        if not hasattr(self, "_index_k_cp_phase_map"):
            self._index_k_cp_phase_map = None
        if not hasattr(self, "_cp_plan_run_num"):
            self._cp_plan_run_num = None
        if not hasattr(self, "_cp_plan_owners"):
            self._cp_plan_owners = None
        if not hasattr(self, "_cp_plan_src"):
            self._cp_plan_src = None
        if not hasattr(self, "_cp_plan_dst"):
            self._cp_plan_dst = None
        if not hasattr(self, "_cp_plan_blocks"):
            self._cp_plan_blocks = None
        if not hasattr(self, "_cp_page_size"):
            self._cp_page_size = 0
        if not hasattr(self, "_cp_pool"):
            self._cp_pool = None
        if not hasattr(self, "_cp_active_step"):
            self._cp_active_step = False
        if not hasattr(self, "_cp_write_loc"):
            self._cp_write_loc = None
        if not hasattr(self, "_cp_shard_blocks"):
            self._cp_shard_blocks = 0
        if not hasattr(self, "_cp_num_blocks"):
            self._cp_num_blocks = 0
        if not hasattr(self, "_index_k_blockwise_ddr_block_ids"):
            self._index_k_blockwise_ddr_block_ids = None
        if not hasattr(self, "_index_k_blockwise_hbw_block_ids"):
            self._index_k_blockwise_hbw_block_ids = None
        if not hasattr(self, "_index_k_blockwise_ddr_to_hbw"):
            self._index_k_blockwise_ddr_to_hbw = None
        if not hasattr(self, "_index_k_blockwise_page_size"):
            self._index_k_blockwise_page_size = 0
        if not hasattr(self, "_index_k_blockwise_hbm_cache_loc"):
            self._index_k_blockwise_hbm_cache_loc = None

    def _index_k_buffer_for(self, layer_id: Optional[int]) -> Optional[int]:
        """Index (0/1) of the HBM mirror currently holding ``layer_id``."""
        self._ensure_index_k_state()
        if layer_id is None:
            return None
        for idx, owner in enumerate(self._index_k_buffer_layers):
            if owner == layer_id:
                return idx
        return None

    def init_index_k_buffer(
        self,
        num_slots: int,
        index_head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        page_size: Optional[int] = None,
        cp_eligible: bool = True,
        has_scale: bool = False,
    ) -> None:
        """Allocate the ONLY two HBM index-K mirrors. Idempotent.

        Shape: ``(num_slots, index_head_dim)`` each, ``dtype`` from the pool
        (bf16 rows, or uint8 e4m3 codes with SGLANG_KUNPENG_INDEXER_K_FP8).
        Recycled in ping-pong order across full layers: while one is being
        scored by the current full indexer, the other can already hold the
        next layer's copy.

        Both whole-layer and block-wise swap share these mirrors: block-wise
        only changes the DMA granularity (pages actually scored, written at
        compacted ids 0..N-1) and never allocates a third code buffer.

        ``has_scale`` marks a pool that carries a per-token scale row beside
        the codes (today only the fp8 e4m3 + ue8m0 layout). With block-wise
        swap it additionally allocates one compacted scale-byte mirror
        ``(num_slots,)`` uint8 per code mirror: the scale row cannot stay
        DDR-resident in block-wise mode because the scorer's page table is
        remapped to the compacted HBM ids, so a flat absolute-slot DDR scale
        row would be read at the wrong token. The scale mirrors are DMAs over
        the same page set / event table as the codes and double-written at the
        compacted new-token slots. Whole-layer swap keeps the scale row
        DDR-resident and allocates nothing extra here.

        ``page_size`` / ``cp_eligible`` size the cross-rank CP shard window from
        the TARGET pool: a draft/MTP runner shares this singleton and must
        neither re-size nor re-shard it, so it passes ``cp_eligible=False``.
        Must be called before :meth:`swap_index_k_layer`.
        """
        self._ensure_index_k_state()
        if not self.enable_swap_index_k_in:
            return
        if self._index_k_hbm_buffers[0] is None:
            shape = (num_slots, index_head_dim)
            self._index_k_hbm_buffers = [
                self._hbw_pool.alloc(shape, dtype=dtype) for _ in range(2)
            ]
            self._cur_index_k_hbm = self._index_k_hbm_buffers[0]
            logger.info(
                "index-K HBM buffers allocated: 2 x shape=%s dtype=%s",
                shape,
                dtype,
            )
        self._index_k_has_scale = bool(has_scale)
        if (
            has_scale
            and self.enable_swap_index_k_blockwise
            and self._index_k_scale_hbm_buffers[0] is None
        ):
            # One scale byte per token, full-pool sized just like the code
            # mirror so the same compacted page ids address both.
            scale_shape = (num_slots,)
            self._index_k_scale_hbm_buffers = [
                self._hbw_pool.alloc(scale_shape, dtype=torch.uint8)
                for _ in range(2)
            ]
            logger.info(
                "index-K scale HBM mirrors allocated: 2 x shape=%s "
                "dtype=uint8 (block-wise compacted per-token scale rows)",
                scale_shape,
            )
        # CP state is sized from the TARGET pool. A draft/MTP runner shares the
        # singleton but must not re-size or re-shard it, so it opts out.
        if (
            cp_eligible
            and self.enable_swap_index_k_cp
            and self._cp_shard is None
        ):
            self._init_index_k_cp(
                num_slots, index_head_dim, dtype, page_size, has_scale
            )

    def _disable_index_k_cp(self, reason: str, *args) -> None:
        logger.warning("index-K CP disabled: " + reason, *args)
        self.enable_swap_index_k_cp = False

    def _init_index_k_cp(
        self,
        num_slots: int,
        index_head_dim: int,
        dtype: torch.dtype,
        page_size: Optional[int],
        has_scale: bool = False,
    ) -> None:
        """Allocate the CP shard window; every rank must allocate it in the
        same order so ``get_peer_shm_baseptr`` maps the same offset.

        A scaled pool (``has_scale``, today fp8 e4m3 + ue8m0) also gets a
        one-byte-per-token scale shard and a full-pool local scale gather
        buffer: the scorer resolves codes and scale through the SAME compacted
        page table, so both must be sharded and gathered into one coordinate
        system. The scale shard is shaped ``[2, tokens, 1]`` so the existing
        gather kernel's ``[2, tokens, dim]`` contract serves both.
        """
        if not self.enable_swap_index_k_cp:
            return
        if page_size is None or page_size <= 0:
            self._disable_index_k_cp("page_size missing in init_index_k_buffer")
            return
        gather_buf = self._index_k_hbm_buffers[0]
        if (
            gather_buf is None
            or gather_buf.shape[0] < int(num_slots)
            or gather_buf.shape[1] != int(index_head_dim)
        ):
            raise RuntimeError(
                "index-K CP needs the target pool's full-size gather buffer; "
                "initialize the target runner's index-K buffers first."
            )
        if dtype == torch.uint8 and not has_scale:
            self._disable_index_k_cp(
                "uint8 index-K without a per-token scale row"
            )
            return
        try:
            from sglang.srt.layers.dp_attention import (
                get_attention_tp_rank,
                get_attention_tp_size,
            )

            group_rank = int(get_attention_tp_rank()) % INDEX_K_CP_GROUP_SIZE
            attn_tp_size = int(get_attention_tp_size())
        except Exception:
            self._disable_index_k_cp("attention TP group unavailable")
            return
        if attn_tp_size not in (8, 16):
            self._disable_index_k_cp(
                "shm_fence_kunpeng supports attn_tp 8/16, got %d", attn_tp_size
            )
            return
        try:
            remaining = int(torch.ops.sgl_kernel.shm_remaining_bytes_kunpeng())
        except Exception:
            remaining = 0
        if remaining <= 0:
            self._disable_index_k_cp("KuPL shared window is not initialized")
            return

        num_blocks = int(num_slots) // int(page_size)
        shard_blocks = (num_blocks + INDEX_K_CP_GROUP_SIZE - 1) // (
            INDEX_K_CP_GROUP_SIZE
        )
        shard_tokens = shard_blocks * int(page_size)
        elem_size = int(torch.empty(0, dtype=dtype).element_size())
        shard_bytes = shard_tokens * index_head_dim * elem_size
        try:
            self._cp_shard = torch.ops.sgl_kernel.create_shm_tensor_kunpeng(
                dtype, [2, shard_tokens, index_head_dim]
            )
        except Exception as exc:
            raise RuntimeError(
                "index-K CP is enabled but the SHM shard allocation failed "
                f"({exc}); requested {shard_bytes / (1024 * 1024):.1f} MiB x2."
            ) from exc
        self._cp_has_scale = bool(has_scale)
        self._cp_scale_shard = None
        self._cp_scale_gather_bufs = [None, None]
        if has_scale:
            # Same allocation order on every rank: code shard first, scale
            # shard second, so get_peer_shm_baseptr maps identical offsets.
            try:
                self._cp_scale_shard = (
                    torch.ops.sgl_kernel.create_shm_tensor_kunpeng(
                        torch.uint8, [2, shard_tokens, 1]
                    )
                )
            except Exception as exc:
                raise RuntimeError(
                    "index-K CP is enabled but the SHM scale shard allocation "
                    f"failed ({exc}); requested "
                    f"{shard_tokens / (1024 * 1024):.1f} MiB x2."
                ) from exc
            # One gathered scale row per ping-pong mirror: the prefetch pipeline
            # keeps two layers in flight, each with its own gathered window.
            self._cp_scale_gather_bufs = [
                self._hbw_pool.alloc((int(num_slots),), dtype=torch.uint8)
                for _ in range(2)
            ]
        chunk_bytes = 14 * 1024 * 1024
        max_events = max(8, shard_bytes // chunk_bytes + 2)
        if has_scale:
            # The scale shard adds one more chunked copy to the same table.
            max_events += 1
        self._cp_event_tensors = [
            torch.zeros(max_events, dtype=torch.int32) for _ in range(2)
        ]
        self._cp_event_num_tensors = [
            torch.zeros(1, dtype=torch.int32) for _ in range(2)
        ]
        self._cp_group_size = INDEX_K_CP_GROUP_SIZE
        self._cp_group_rank = group_rank
        self._cp_shard_blocks = shard_blocks
        self._cp_num_blocks = num_blocks
        self._cp_page_size = int(page_size)
        self._ensure_index_k_cp_plan_tensors()
        logger.info(
            "index-K CP: group=%d rank=%d blocks=%d shard_blocks=%d "
            "shard=%.1f MiB x2 has_scale=%s",
            INDEX_K_CP_GROUP_SIZE,
            group_rank,
            num_blocks,
            shard_blocks,
            shard_bytes / (1024 * 1024),
            self._cp_has_scale,
        )

    def _ensure_index_k_cp_plan_tensors(self) -> None:
        self._ensure_index_k_state()
        max_runs = _index_k_cp_max_runs()
        if (
            getattr(self, "_cp_plan_run_num", None) is not None
            and self._cp_plan_run_num.numel() == 1
            and getattr(self, "_cp_plan_owners", None) is not None
            and self._cp_plan_owners.numel() == max_runs
        ):
            return
        self._cp_plan_run_num = torch.zeros(1, dtype=torch.int32)
        self._cp_plan_owners = torch.zeros(max_runs, dtype=torch.int32)
        self._cp_plan_src = torch.zeros(max_runs, dtype=torch.int32)
        self._cp_plan_dst = torch.zeros(max_runs, dtype=torch.int32)
        self._cp_plan_blocks = torch.zeros(max_runs, dtype=torch.int32)

    def cp_group_size(self) -> int:
        return int(self._cp_group_size)

    def cp_num_blocks(self) -> int:
        return int(getattr(self, "_cp_num_blocks", 0))

    def index_k_cp_max_runs(self) -> int:
        return _index_k_cp_max_runs()

    def index_k_cp_active_for(self, pool) -> bool:
        return bool(
            self.enable_swap_index_k_cp
            and self._cp_active_step
            and self._cp_shard is not None
            and self._cp_pool is pool
        )

    def clear_index_k_cp_plan(self) -> None:
        self._cp_active_step = False
        self._cp_pool = None
        self._cp_write_loc = None
        self._cp_ddr_to_local = None
        self._cp_hbm_cache_loc = None
        if self._cp_plan_run_num is not None:
            self._cp_plan_run_num.zero_()

    def set_index_k_cp_plan(self, pool, layout, page_size: int) -> None:
        """Publish this step's owner/src/dst runs into the graph-input tensors."""
        self._ensure_index_k_state()
        self._ensure_index_k_cp_plan_tensors()
        max_runs = int(self._cp_plan_owners.numel())
        n_runs = len(layout.runs)
        if not layout.ok or n_runs > max_runs:
            self.clear_index_k_cp_plan()
            return
        for i, run in enumerate(layout.runs):
            self._cp_plan_owners[i] = int(run.owner)
            self._cp_plan_src[i] = int(run.src_block)
            self._cp_plan_dst[i] = int(run.dst_block)
            self._cp_plan_blocks[i] = int(run.num_blocks)
        for col in (
            self._cp_plan_owners,
            self._cp_plan_src,
            self._cp_plan_dst,
            self._cp_plan_blocks,
        ):
            col[n_runs:].zero_()
        self._cp_plan_run_num[0] = n_runs
        self._cp_page_size = int(page_size)
        self._cp_ddr_to_local = layout.ddr_to_local
        self._cp_pool = pool
        self._cp_active_step = True

    def index_k_cp_owner_write_active_for(self, pool) -> bool:
        return bool(
            self.enable_index_k_cp_owner_write
            and self.index_k_cp_active_for(pool)
        )

    def build_cp_owner_write_loc(
        self, loc: torch.Tensor, page_size: int
    ) -> torch.Tensor:
        """Mask ``loc`` to the global blocks owned by this rank (others -> -1)."""
        shard_blocks = int(getattr(self, "_cp_shard_blocks", 0))
        if shard_blocks <= 0 or loc.numel() == 0:
            return loc
        block = loc.clamp(min=0) // int(page_size)
        keep = (loc >= 0) & (block // shard_blocks == int(self._cp_group_rank))
        return torch.where(keep, loc, torch.full_like(loc, -1))

    def set_index_k_cp_write_loc(self, loc: Optional[torch.Tensor]) -> None:
        self._cp_write_loc = loc

    def get_index_k_cp_write_loc(self, loc: torch.Tensor) -> torch.Tensor:
        return loc if self._cp_write_loc is None else self._cp_write_loc

    def get_index_k_cp_scale_buffer(
        self, layer_id: Optional[int] = None
    ) -> torch.Tensor:
        """Gathered ue8m0 scale row of ``layer_id``, in the codes' coordinates."""
        buf_idx = self._index_k_buffer_for(layer_id)
        if buf_idx is None:
            buf_idx = self._index_k_next_buffer
        buf = self._cp_scale_gather_bufs[buf_idx]
        if buf is None:
            raise RuntimeError("index-K CP scale buffer not allocated.")
        return buf

    def _index_k_cp_phase_for(self, pool, layer_id: int) -> int:
        """SHM phase of ``layer_id``: its position among the swapped layers.

        Derived from the pool's layer topology alone, so every rank of the CP
        group picks the same phase for the same layer and two in-flight layers
        never share one.
        """
        key = id(pool)
        cached = self._index_k_cp_phase_map
        if cached is None or cached[0] != key:
            swapped = [
                lid
                for lid in self._index_k_layer_ids(pool)
                if not self._is_direct_index_k_layer(lid, pool)
            ]
            cached = (key, {lid: i % 2 for i, lid in enumerate(swapped)})
            self._index_k_cp_phase_map = cached
        return cached[1].get(layer_id, int(layer_id) % 2)

    def remap_index_k_cp_slots(self, loc: torch.Tensor) -> torch.Tensor:
        """Remap flat DDR slots to the gathered window's compacted positions.

        Same contract as the block-wise remap: rows outside this rank's window
        (padding / foreign blocks) stay ``-1`` so the store kernel skips them.
        """
        self._ensure_index_k_state()
        ddr_to_local = self._cp_ddr_to_local
        if ddr_to_local is None:
            raise RuntimeError(
                "index-K CP: no gather plan published for this step; "
                "remap_index_k_cp_slots must run after set_index_k_cp_plan."
            )
        page_size = int(self._cp_page_size)
        if int(ddr_to_local.numel()) == 0:
            return torch.full_like(loc, -1)
        safe = loc >= 0
        clamped = loc.clamp(min=0)
        block = clamped // page_size
        offset = clamped % page_size
        block = block.clamp(max=int(ddr_to_local.numel()) - 1)
        local_block = ddr_to_local[block]
        slot = local_block * page_size + offset
        slot[~safe | (local_block < 0)] = -1
        return slot

    def set_index_k_cp_cache_loc(self, hbm_cache_loc: torch.Tensor) -> None:
        """Store this step's compacted CP write loc (built outside capture)."""
        self._ensure_index_k_state()
        self._cp_hbm_cache_loc = hbm_cache_loc

    def get_index_k_cp_hbm_write_loc(self, loc: torch.Tensor) -> torch.Tensor:
        self._ensure_index_k_state()
        cached = self._cp_hbm_cache_loc
        if cached is None:
            return self.remap_index_k_cp_slots(loc)
        return cached

    def _issue_index_k_cp_shard(
        self,
        layer_id: int,
        pool,
        ddr_buf: torch.Tensor,
        scale_ddr: Optional[torch.Tensor] = None,
    ) -> None:
        """SDMA this rank's 1/group_size shard of ``layer_id`` into the SHM window.

        Issued WITHOUT waiting: the ping-pong pipeline runs it while earlier
        layers compute. The shard therefore holds the pool as of issue time --
        this step's new tokens are patched into the gathered window instead.
        """
        if self._cp_has_scale and scale_ddr is None:
            raise RuntimeError(
                "index-K CP on a scaled pool needs the layer's DDR scale "
                "row; pass pool.index_k_scale_buffer[layer] as scale_ddr."
            )
        if scale_ddr is not None and self._cp_scale_shard is None:
            raise RuntimeError(
                "index-K CP: a DDR scale row was passed but no scale shard was "
                "allocated; init_index_k_buffer must run with has_scale=True."
            )
        if scale_ddr is not None and int(scale_ddr.shape[0]) != int(
            ddr_buf.shape[0]
        ):
            raise RuntimeError(
                "index-K CP: scale row length "
                f"{int(scale_ddr.shape[0])} != code slot count "
                f"{int(ddr_buf.shape[0])}; the scale shard shares the code "
                "pool's flat slot space."
            )
        phase = self._index_k_cp_phase_for(pool, layer_id)
        shard_tokens = int(self._cp_shard.shape[1])
        start = int(self._cp_group_rank) * shard_tokens
        avail = max(0, min(shard_tokens, int(ddr_buf.shape[0]) - start))
        if avail <= 0:
            return
        row_bytes = ddr_buf.shape[1] * ddr_buf.element_size()
        max_pending = max(1, int(self._cp_event_tensors[phase].numel()))
        phase_bytes = (
            self._cp_shard.numel() * self._cp_shard.element_size() // 2
        )
        kunpeng.kupl_sdma_memcpy_chunked(
            self._cp_shard,
            ddr_buf,
            self._cp_event_tensors[phase],
            self._cp_event_num_tensors[phase],
            int(phase) * phase_bytes,
            int(start) * row_bytes,
            int(avail) * row_bytes,
            14 * 1024 * 1024,
            max_pending,
        )
        if scale_ddr is not None:
            scale_row_bytes = int(scale_ddr.element_size())
            scale_phase_bytes = (
                self._cp_scale_shard.numel()
                * self._cp_scale_shard.element_size()
                // 2
            )
            kunpeng.kupl_sdma_memcpy_chunked(
                self._cp_scale_shard,
                scale_ddr,
                self._cp_event_tensors[phase],
                self._cp_event_num_tensors[phase],
                int(phase) * scale_phase_bytes,
                int(start) * scale_row_bytes,
                int(avail) * scale_row_bytes,
                14 * 1024 * 1024,
                max_pending,
            )

    def _gather_index_k_cp_layer(self, layer_id: int, pool, buf_idx: int) -> None:
        """Drain this rank's shard copy, fence the group, gather into a mirror.

        One collective fence per layer: every rank must have published its
        shard before any rank reads a peer's window.
        """
        phase = self._index_k_cp_phase_for(pool, layer_id)
        kunpeng.kupl_sdma_wait_all(
            self._cp_event_tensors[phase],
            self._cp_event_num_tensors[phase],
            profile_name="kupl_sdma_wait_all@index_k_cp_shard",
        )
        kunpeng.shm_fence_kunpeng(INDEX_K_CP_GROUP_SIZE)
        hbm = self._index_k_hbm_buffers[buf_idx]
        row_bytes = hbm.shape[1] * hbm.element_size()
        kunpeng.shm_index_k_gather_kunpeng(
            self._cp_shard,
            hbm,
            self._cp_plan_run_num,
            self._cp_plan_owners,
            self._cp_plan_src,
            self._cp_plan_dst,
            self._cp_plan_blocks,
            int(self._cp_page_size) * row_bytes,
            phase,
            int(self._cp_group_rank),
            int(self._cp_group_size),
        )
        if self._cp_has_scale:
            scale_buf = self._cp_scale_gather_bufs[buf_idx]
            kunpeng.shm_index_k_gather_kunpeng(
                self._cp_scale_shard,
                scale_buf,
                self._cp_plan_run_num,
                self._cp_plan_owners,
                self._cp_plan_src,
                self._cp_plan_dst,
                self._cp_plan_blocks,
                int(self._cp_page_size) * int(scale_buf.element_size()),
                phase,
                int(self._cp_group_rank),
                int(self._cp_group_size),
            )

    def index_k_blockwise_uses_scale_mirror(self) -> bool:
        """Whether block-wise scoring must read a compacted HBM scale row.

        True only for a scaled index-K pool while block-wise swap is active
        this step. Whole-layer swap (compaction off / event-budget fallback)
        and direct DDR indexers keep reading the authoritative DDR scale row
        instead. CP and block-wise are mutually exclusive: a CP step gathers
        its own scale row into the compacted CP coordinates, so the block-wise
        scale mirror must not be handed out.
        """
        self._ensure_index_k_state()
        return bool(
            self._index_k_has_scale
            and self._index_k_scale_hbm_buffers[0] is not None
            and self.index_k_blockwise_active()
            and not (self.enable_swap_index_k_cp and self._cp_active_step)
        )

    def index_k_hbm_capacity_pages(self, page_size: int) -> int:
        """Whole index-K pages one HBM mirror can hold.

        The two mirrors are sized for the full DDR index-K pool, so this is an
        upper bound on any block-wise step's unique page set. No separate
        capacity switch or third buffer is needed.
        """
        self._ensure_index_k_state()
        buf = self._index_k_hbm_buffers[0]
        if buf is None:
            raise RuntimeError(
                "index-K block-wise swap: the 2 HBM mirrors were not allocated "
                "(init_index_k_buffer was never called)."
            )
        return int(buf.shape[0] // page_size)

    def reset_index_k_blockwise_map(self) -> None:
        """Drop the per-step block-wise index-K mapping.

        Called at every forward entry so a prefill / idle step (which never
        builds the map) cannot reuse the previous decode step's compacted
        buffer through the block-wise path.
        """
        self._ensure_index_k_state()
        self._index_k_blockwise_ddr_block_ids = None
        self._index_k_blockwise_hbw_block_ids = None
        self._index_k_blockwise_ddr_to_hbw = None
        self._index_k_blockwise_hbm_cache_loc = None
        # Drop the per-step CP gather plan with the block-wise map so a
        # prefill / idle / fallback step cannot reuse last step's runs.
        self.clear_index_k_cp_plan()

    def set_index_k_blockwise_map(
        self,
        ddr_block_ids: torch.Tensor,
        hbw_block_ids: torch.Tensor,
        ddr_to_hbw: torch.Tensor,
        page_size: int,
    ) -> None:
        """Store the DDR->HBM index-K page map for the current decode step.

        The index-K pool is one flat slot space shared by every full layer, so
        the same map drives the block-wise swap-in of every layer this step.
        Built by the attention backend from the indexer block table plus the
        new-token blocks.
        """
        self._ensure_index_k_state()
        self._index_k_blockwise_ddr_block_ids = ddr_block_ids
        self._index_k_blockwise_hbw_block_ids = hbw_block_ids
        self._index_k_blockwise_ddr_to_hbw = ddr_to_hbw
        self._index_k_blockwise_page_size = int(page_size)

    def _index_k_events_per_page(self) -> int:
        """SDMA events one swapped page consumes on a single mirror.

        Code-only pools: one event (the code page only). A scaled pool in
        block-wise mode also DMAs the page's scale bytes into its scale mirror,
        so each page costs two events sharing the mirror's one event table.
        """
        self._ensure_index_k_state()
        if self._index_k_has_scale and self._index_k_scale_hbm_buffers[0] is not None:
            return 2
        return 1

    def index_k_blockwise_max_blocks(self) -> int:
        """Max unique DDR pages one layer may block-wise swap this run.

        The base cap (default 256, overridable via
        ``SGLANG_KUNPENG_INDEX_K_BLOCKWISE_MAX_BLOCKS``) is the per-mirror SDMA
        event budget for ONE event per page, i.e. half of the driver's
        1024-event pool; the other half stays available to the rest of the
        forward (KV store, main-KV swap, draft residency) that shares the same
        pool. Two ping-pong mirrors are in flight at once, so the whole
        index-K footprint stays within that budget. Block-wise fp8 consumes two
        events per page (code + scale), so the page cap is halved again (128).
        """
        base = _index_k_blockwise_max_blocks()
        return max(1, base // self._index_k_events_per_page())

    def index_k_blockwise_supported(self, num_blocks: int) -> bool:
        """Whether *num_blocks* unique pages fit the block-wise SDMA budget.

        When this returns False the step must skip the per-page block-wise
        swap (which would exhaust the driver events) and fall back to a
        whole-layer swap of the same two HBM mirrors.
        """
        return int(num_blocks) <= self.index_k_blockwise_max_blocks()

    def index_k_blockwise_active(self) -> bool:
        """Whether the current forward step swaps index-K block-wise."""
        self._ensure_index_k_state()
        if not (
            self.enable_swap_index_k_blockwise
            and self._index_k_blockwise_ddr_block_ids is not None
        ):
            return False
        # Defensive: a map published past the event budget would make the
        # in-graph block swap-in overflow the SDMA driver. Treat it as
        # inactive so the whole-layer path takes over this step.
        num_blocks = int(self._index_k_blockwise_ddr_block_ids.shape[0])
        return self.index_k_blockwise_supported(num_blocks)

    def remap_index_k_slots(self, loc: torch.Tensor) -> torch.Tensor:
        """Remap flat DDR index-K slots to compacted HBM slot positions.

        Entries that do not point at a swapped-in page (``-1`` padding /
        foreign slots, or any block outside this step's set) stay negative so
        the store kernel skips them exactly as it skips the original ``-1``
        rows. Only real new-token slots -- whose blocks are always in the map --
        remap to a valid HBM position.
        """
        self._ensure_index_k_state()
        ddr_to_hbw = self._index_k_blockwise_ddr_to_hbw
        page_size = self._index_k_blockwise_page_size
        safe = loc >= 0
        # Clamp for the table lookup; negative rows are restored afterwards.
        clamped = loc.clamp(min=0)
        block = clamped // page_size
        offset = clamped % page_size
        hbw_block = ddr_to_hbw[block]
        hbm_slot = hbw_block * page_size + offset
        hbm_slot[~safe | (hbw_block < 0)] = -1
        return hbm_slot

    def remap_index_k_block_table(self, block_table: torch.Tensor) -> torch.Tensor:
        """Remap an indexer DDR page table to compacted HBM page ids."""
        self._ensure_index_k_state()
        return self._index_k_blockwise_ddr_to_hbw[block_table]

    def set_index_k_blockwise_cache_loc(self, hbm_cache_loc: torch.Tensor) -> None:
        """Store this step's remapped HBM write positions for the index-K store.

        Built once per step OUTSIDE graph capture (1:1 with
        ``forward_batch.out_cache_loc``, ``-1`` rows skipped by the store
        kernel) and consumed inside the captured region by the HBM double-write.
        """
        self._ensure_index_k_state()
        self._index_k_blockwise_hbm_cache_loc = hbm_cache_loc

    def get_index_k_hbm_write_loc(self, loc: torch.Tensor) -> torch.Tensor:
        """Return the HBM write loc for the index-K double-write.

        Block-wise mode reuses the precomputed per-step tensor (graph input);
        other modes keep the original DDR loc (whole-layer mirrors share the
        DDR slot space).
        """
        self._ensure_index_k_state()
        if self.index_k_blockwise_active():
            cached = self._index_k_blockwise_hbm_cache_loc
            if cached is None:
                # Defensive fallback (eager / unit tests that build the map but
                # never precomputed the write loc): remap on the fly.
                return self.remap_index_k_slots(loc)
            return cached
        return loc

    def _is_direct_index_k_layer(self, layer_id: int, pool) -> bool:
        """Whether ``layer_id`` keeps its index-K in DDR (no HBM swap).

        The leading full indexers are marked on the pool (absolute layer ids,
        config-derived). They read/write DDR directly, so the swap manager
        must neither mirror them into HBM nor wait on their (nonexistent)
        swap-in events.
        """
        return layer_id in getattr(pool, "index_k_direct_layers", ())

    @staticmethod
    def _index_k_scale_ddr_for(pool, layer_id: int) -> Optional[torch.Tensor]:
        """The layer's DDR ue8m0 scale row for fp8 pools, else None.

        bf16 pools and skip-topk layers carry no scale buffer; returning None
        keeps the block swap-in on the code-only path.
        """
        if not getattr(pool, "index_k_is_fp8", False):
            return None
        start = getattr(pool, "start_layer", 0)
        scale_buffers = getattr(pool, "index_k_scale_buffer", None)
        if not scale_buffers:
            return None
        return scale_buffers[layer_id - start]

    def swap_index_k_layer(
        self,
        layer_id: int,
        index_k_ddr: torch.Tensor,
        index_k_scale_ddr: Optional[torch.Tensor] = None,
        pool=None,
    ) -> None:
        """Copy one FULL layer's index-K DDR cache into an HBM mirror via SDMA.

        Picks a free mirror, DMAs into it with that mirror's own event table,
        and records the layer->mirror mapping used by
        :meth:`wait_index_k_swap_in` / :meth:`get_index_k_cache`. If both
        mirrors are in use the copy is skipped and the caller retries later
        in the forward, so no DMA overwrites a buffer whose layer is still
        being scored.

        Whole-layer mode copies the entire DDR pool 1:1. Block-wise mode DMAs
        only this step's scored pages into pages 0..N-1 of the SAME mirror;
        the ping-pong pipeline and the two-buffer HBM footprint are identical
        in both modes.

        ``index_k_scale_ddr`` is the layer's ue8m0 scale row (fp8 only). It is
        ignored except in block-wise fp8 mode, where the matching compacted
        scale pages are DMA'd into the scale mirror over the same event table
        as the codes (one extra event per page), so scoring can index code and
        scale through one remapped page table.

        Callers must skip layers in ``pool.index_k_direct_layers`` (the
        leading full indexers that stay in DDR); recording one of those here
        would hand a stale mirror to a different layer.
        """
        self._ensure_index_k_state()
        self._cur_index_k_ddr = index_k_ddr

        if self._idle_forward or not self.enable_swap_index_k_in:
            return

        if layer_id in self._index_k_buffer_layers:
            return  # already mirrored / in flight
        free = [i for i, is_free in enumerate(self._index_k_buffer_free) if is_free]
        if not free:
            return
        buf_idx = free[self._index_k_next_buffer % len(free)]
        hbm = self._index_k_hbm_buffers[buf_idx]
        if hbm is None:
            raise RuntimeError(
                "index-K HBM buffer not allocated. "
                "Call init_index_k_buffer(...) first."
            )
        # Mirrors are sized by the FIRST runner (target or draft); a larger
        # layer pool would write past them into adjacent HBW allocations.
        # The dtype check guards the byte count too: an fp8 (uint8) DDR pool
        # copied into a bf16 mirror (or vice versa) would DMA 2x the mirror
        # capacity before the shape check's guard fires.
        if (
            index_k_ddr.shape[0] > hbm.shape[0]
            or index_k_ddr.shape[1:] != hbm.shape[1:]
            or index_k_ddr.dtype != hbm.dtype
        ):
            raise RuntimeError(
                f"index-K swap-in size mismatch: ddr {tuple(index_k_ddr.shape)} "
                f"{index_k_ddr.dtype} does not fit the shared HBM buffer "
                f"{tuple(hbm.shape)} {hbm.dtype}"
            )
        event_tensor = self._index_k_swap_in_event_tensors[buf_idx]
        event_num_tensor = self._index_k_swap_in_event_num_tensors[buf_idx]
        if event_tensor is None or event_num_tensor is None:
            raise RuntimeError("index-K SDMA event tables not initialised.")

        if pool is not None and self.index_k_cp_active_for(pool):
            self._issue_index_k_cp_shard(
                layer_id, pool, index_k_ddr, index_k_scale_ddr
            )
        elif self.index_k_blockwise_active():
            scale_hbm = self._index_k_scale_hbm_buffers[buf_idx]
            if self._index_k_has_scale and scale_hbm is None:
                raise RuntimeError(
                    "index-K scaled block-wise swap active but no compacted "
                    "HBM scale mirror was allocated; init_index_k_buffer must "
                    "run with has_scale=True while block-wise swap is enabled."
                )
            self._issue_index_k_block_swapin(
                hbm,
                index_k_ddr,
                event_tensor,
                event_num_tensor,
                scale_hbm=scale_hbm,
                scale_ddr=index_k_scale_ddr,
            )
        else:
            total_bytes = index_k_ddr.numel() * index_k_ddr.element_size()
            kunpeng.kupl_sdma_kv_swapin(
                hbm,
                index_k_ddr,
                event_tensor,
                event_num_tensor,
                total_bytes,
                profile_name="kupl_sdma_kv_swapin@index_k",
            )
        self._index_k_buffer_layers[buf_idx] = layer_id
        self._index_k_buffer_free[buf_idx] = False
        self._index_k_next_buffer = 1 - buf_idx
        self._index_k_layer = layer_id

    def _issue_index_k_block_swapin(
        self,
        hbm: torch.Tensor,
        index_k_ddr: torch.Tensor,
        event_tensor: torch.Tensor,
        event_num_tensor: torch.Tensor,
        scale_hbm: Optional[torch.Tensor] = None,
        scale_ddr: Optional[torch.Tensor] = None,
    ) -> None:
        """DMA this step's scored DDR pages into one of the two HBM mirrors.

        The DDR->HBM page map is identical for every full layer (the index-K
        pool is one flat slot space), so each layer DMAs the same page set into
        its OWN mirror over that mirror's dedicated event table, which
        :meth:`wait_index_k_swap_in` drains before the new-token HBM write.
        Pages land at compacted ids 0..N-1, matching the remapped scorer page
        table and write loc.

        fp8 block-wise mode additionally DMAs each page's ue8m0 scale bytes
        into the matching compacted scale mirror. The scale block is
        ``page_size`` uint8 bytes (one byte per token) and reuses the same
        block ids / event table, so one extra SDMA event is consumed per page
        and the single wait drains both code and scale copies.
        """
        page_size = self._index_k_blockwise_page_size
        num_pages = self._index_k_blockwise_hbw_block_ids.shape[0]
        capacity = hbm.shape[0] // page_size
        if num_pages > capacity:
            raise RuntimeError(
                f"index-K block-wise swap: page set ({num_pages}) exceeds one "
                f"HBM mirror's capacity ({capacity} pages, sized from the full "
                "DDR index-K pool); the page set must be a subset of that pool."
            )
        # Flat [slots, D] layout: block b starts at slot b*page_size, i.e.
        # byte offset b * (page_size * D * elemsize) -- exactly block_bytes.
        block_bytes = page_size * hbm.shape[1] * hbm.element_size()
        kunpeng.kupl_sdma_kv_block_swapin(
            hbm,
            index_k_ddr,
            self._index_k_blockwise_ddr_block_ids,
            self._index_k_blockwise_hbw_block_ids,
            block_bytes,
            event_tensor,
            event_num_tensor,
        )
        if scale_hbm is not None:
            if scale_ddr is None:
                raise RuntimeError(
                    "index-K fp8 block-wise swap: a compacted scale mirror was "
                    "allocated but no DDR ue8m0 scale row was supplied to "
                    "swap_index_k_layer; pass the layer's index_k_scale_buffer."
                )
            if scale_ddr.shape[0] != index_k_ddr.shape[0]:
                raise RuntimeError(
                    "index-K fp8 block-wise swap: scale row length "
                    f"{scale_ddr.shape[0]} != code slot count "
                    f"{index_k_ddr.shape[0]}; the scale mirror shares the code "
                    "pool's flat slot space."
                )
            # One ue8m0 byte per token: a page holds page_size scale bytes.
            scale_block_bytes = page_size * scale_hbm.element_size()
            kunpeng.kupl_sdma_kv_block_swapin(
                scale_hbm,
                scale_ddr,
                self._index_k_blockwise_ddr_block_ids,
                self._index_k_blockwise_hbw_block_ids,
                scale_block_bytes,
                event_tensor,
                event_num_tensor,
            )

    def _reset_index_k_pipeline(self) -> None:
        """Drop the ping-pong bookkeeping for a new forward.

        Both mirrors are free again; their SDMA events were drained by the
        layers that consumed them. Event counters are intentionally left
        alone: appending to an already-empty table is a no-op.
        """
        self._ensure_index_k_state()
        self._index_k_buffer_layers = [None, None]
        self._index_k_buffer_free = [True, True]
        self._index_k_next_buffer = 0

    def _index_k_layer_ids(self, pool) -> list:
        """This rank's FULL indexers in layer order (skip-topk has no buffer)."""
        start = getattr(pool, "start_layer", 0)
        return [
            start + offset
            for offset, buf in enumerate(pool.index_k_buffer)
            if buf is not None
        ]

    def _compute_index_k_schedule(self, forward_batch) -> None:
        """Derive the two deferred issue points from this rank's direct set.

        ``index_k_leading_direct_layers`` is the config-derived leading run
        (a prefix of the full-layer sequence); ``index_k_direct_layers`` is a
        superset holding the opt-in extra direct layers after it. The first
        copy is issued once the WHOLE leading run has finished scoring, and
        the second once the FIRST extra direct layer has finished. When there
        is no extra direct layer both copies are issued at the end of the
        leading run, which keeps the old two-ahead head start but moves it off
        the forward head. A rank without any leading direct layer gets
        ``None`` and keeps issuing both copies at forward entry.
        """
        self._ensure_index_k_state()
        pool = forward_batch.token_to_kv_pool
        direct = getattr(pool, "index_k_direct_layers", ())
        full_layers = self._index_k_layer_ids(pool)
        # The leading run is the model's config-derived prefix of full
        # indexers. Prefer the explicit set (a superset of `direct` may be
        # opt-in); fall back to a topology walk for bare test pools.
        leading_ids = getattr(pool, "index_k_leading_direct_layers", None)
        if leading_ids is not None:
            leading = [lid for lid in full_layers if lid in leading_ids]
            extra = [
                lid
                for lid in full_layers
                if lid in direct and lid not in leading_ids
            ]
        else:
            leading, extra = [], []
            prev = None
            leading_open = bool(full_layers) and full_layers[0] == 0
            for lid in full_layers:
                if (
                    leading_open
                    and lid in direct
                    and (prev is None or lid == prev + 1)
                ):
                    leading.append(lid)
                else:
                    leading_open = False
                    if lid in direct:
                        extra.append(lid)
                prev = lid
        # Defer only when an extra direct layer actually follows the leading
        # run; with no extra layer the legacy entry prefetch is strictly
        # better (it copies the first swapped layer earlier), so keep it.
        if leading and extra:
            self._index_k_warmup_after_layer = leading[-1]
            self._index_k_second_after_layer = extra[0]
        else:
            self._index_k_warmup_after_layer = None
            self._index_k_second_after_layer = None
        # Layer topology is constant per rank; log the derived schedule once
        # instead of once per decode step.
        key = (tuple(full_layers), tuple(sorted(direct)))
        if key != getattr(self, "_index_k_schedule_key", None):
            self._index_k_schedule_key = key
            logger.info(
                "index-K schedule: direct leading=%s extra=%s "
                "warmup_after=%s second_after=%s",
                leading,
                extra,
                self._index_k_warmup_after_layer,
                self._index_k_second_after_layer,
            )

    def _first_full_index_k_layers(
        self, forward_batch, count: int = 2
    ) -> list:
        """First ``count`` swapped full layers of this rank, in layer order.

        Full indexers that stay in DDR (``index_k_direct_layers``) are
        skipped: the HBM mirrors must start at the first full layer that is
        actually swapped, so their DMAs overlap the intervening compute
        instead of stalling back-to-back full layers.
        """
        pool = forward_batch.token_to_kv_pool
        start = getattr(pool, "start_layer", 0)
        layers = []
        for offset, buf in enumerate(pool.index_k_buffer):
            layer_id = start + offset
            if buf is None or self._is_direct_index_k_layer(layer_id, pool):
                continue
            layers.append(layer_id)
            if len(layers) >= count:
                break
        return layers

    def _first_full_index_k_layer(self, forward_batch) -> Optional[int]:
        """Absolute layer id of this rank's first SWAPPED full indexer."""
        layers = self._first_full_index_k_layers(forward_batch, count=1)
        return layers[0] if layers else None

    def swap_first_index_k_layers(
        self, forward_batch, count: int = 2
    ) -> None:
        """Prefetch the first ``count`` swapped full layers of a forward.

        Called at forward entry when no deferred schedule is active, or with
        ``count=1`` at the end of a leading direct run (see
        :meth:`on_layer_attention_end`). Both mirrors are free at that point,
        so issuing ``count`` copies gives the pipeline a head start; per-layer
        calls then refill whichever mirror has been consumed. This is identical
        for whole-layer and block-wise mode -- the latter still has two
        independent mirrors, it just DMAs fewer pages into each.
        """
        self._ensure_index_k_state()
        # Pure-idle forwards (batch_size == 0) never run init_forward_metadata,
        # so _idle_forward may still hold the previous step's value. Read the
        # mode directly: idle attention is a no-op and never drains the
        # prefetch events, so swapping here would leak SDMA events every step.
        if (
            not self.enable_swap_index_k_in
            or self._idle_forward
            or forward_batch.forward_mode.is_idle()
        ):
            return
        pool = forward_batch.token_to_kv_pool
        # New forward: mirrors' events were drained by their consumers. Reset
        # bookkeeping; event counters are left untouched (appending to an
        # already-empty table is a no-op).
        self._reset_index_k_pipeline()
        start = getattr(pool, "start_layer", 0)
        for layer_id in self._first_full_index_k_layers(forward_batch, count):
            self.swap_index_k_layer(
                layer_id,
                pool.index_k_buffer[layer_id - start],
                self._index_k_scale_ddr_for(pool, layer_id),
                pool=pool,
            )

    def swap_first_index_k_layer(self, forward_batch) -> None:
        """Prefetch only the first swapped full layer (legacy call sites)."""
        self.swap_first_index_k_layers(forward_batch, count=1)

    def swap_next_index_k_layer(
        self, current_layer_id: int, forward_batch
    ) -> None:
        """Refill a consumed mirror with the next not-yet-mirrored full layer.

        Called after every decoder layer's attention. Shared layers and
        direct-DDR leaders are skipped; layers already in either mirror are
        skipped so no copy is duplicated within one forward. When both mirrors
        are busy the call is a no-op -- a later layer's call retries. Both
        whole-layer and block-wise mode use this same ping-pong refill.
        """
        self._ensure_index_k_state()
        if (
            not self.enable_swap_index_k_in
            or self._idle_forward
            or forward_batch.forward_mode.is_idle()
        ):
            return
        pool = forward_batch.token_to_kv_pool
        if not any(self._index_k_buffer_free):
            return
        start = getattr(pool, "start_layer", 0)
        for layer_id in range(current_layer_id + 1, self._kv_end_layer):
            buf = pool.index_k_buffer[layer_id - start]
            if buf is None:
                continue
            if self._is_direct_index_k_layer(layer_id, pool):
                continue
            if layer_id in self._index_k_buffer_layers:
                continue
            self.swap_index_k_layer(
                layer_id,
                buf,
                self._index_k_scale_ddr_for(pool, layer_id),
                pool=pool,
            )
            return

    def on_forward_entry(self, forward_batch) -> None:
        """Forward entry: reset the ping-pong state and issue (or defer) the
        first copies.

        A rank that owns the leading direct run defers every index-K DMA until
        that run has been scored: issuing them at entry would put eight ranks
        of whole-layer copies on the DDR fabric while those direct layers are
        reading the same DDR pool, which is exactly the stall this schedule
        removes. Ranks without a leading direct run keep the legacy entry
        prefetch of two layers.
        """
        self._ensure_index_k_state()
        if not self.enable_swap_index_k_in or self._idle_forward:
            return
        self._compute_index_k_schedule(forward_batch)
        if self._index_k_warmup_after_layer is None:
            self.swap_first_index_k_layers(forward_batch, count=2)
            self._index_k_armed = True
            self._index_k_second_pending = False
            return
        self._reset_index_k_pipeline()
        self._index_k_armed = False
        self._index_k_second_pending = False

    def on_layer_attention_end(
        self, layer_id: int, forward_batch
    ) -> None:
        """Per-layer index-K prefetch driver, called after attention.

        Deferred mode timeline (GLM-5.3, extra direct = layer 6):

            L2 end -> mirror A = L10, arm, hold the second copy
            L3..L5 -> nothing (the hold keeps L14 from racing L10)
            L6 end -> release the hold, mirror B = L14
            L10 .. -> normal two-ahead refill

        Without a leading direct run this is just the legacy per-layer refill.
        """
        self._ensure_index_k_state()
        if not self.enable_swap_index_k_in or self._idle_forward:
            return
        warmup = self._index_k_warmup_after_layer
        if warmup is None:
            self.swap_next_index_k_layer(layer_id, forward_batch)
            return
        if layer_id == warmup:
            self.swap_first_index_k_layers(forward_batch, count=1)
            self._index_k_armed = True
            self._index_k_second_pending = True
        if (
            self._index_k_second_pending
            and layer_id >= self._index_k_second_after_layer
        ):
            self._index_k_second_pending = False
        if self._index_k_armed and not self._index_k_second_pending:
            self.swap_next_index_k_layer(layer_id, forward_batch)

    def wait_index_k_swap_in(
        self, layer_id: Optional[int] = None, pool=None
    ) -> None:
        """Drain the DDR→HBM copy events of ``layer_id``'s mirror.

        Must run before the pool double-writes new tokens into that mirror,
        otherwise a late whole-pool DMA could clobber the fresh rows. The
        waited mirror is marked free so the decoder can refill it with a
        later full layer's copy once this layer finishes scoring.

        ``layer_id=None`` drains every mirror (legacy callers / tests). In
        block-wise mode the same per-mirror event table carries the page DMAs,
        so the wait likewise only drains the mirror of ``layer_id`` and leaves
        the other mirror's in-flight copy alone.

        Under CP the shard copy was issued layers ahead, so this hook drains
        that copy, fences the group and gathers ``layer_id``'s window into its
        mirror instead.
        """
        if not self.enable_swap_index_k_in:
            return
        self._ensure_index_k_state()

        if pool is not None and self.index_k_cp_active_for(pool):
            buf_idx = self._index_k_buffer_for(layer_id)
            if buf_idx is None:
                # The gather is collective: every rank must enter it for the
                # same layer. A layer that was never issued would leave this
                # rank out of the fence and hang the socket group, so fail
                # loudly instead.
                raise RuntimeError(
                    f"index-K CP: layer {layer_id} has no shard prefetch in "
                    "flight; the ping-pong schedule must issue every swapped "
                    "full layer before its indexer runs."
                )
            self._gather_index_k_cp_layer(layer_id, pool, buf_idx)
            self._index_k_buffer_free[buf_idx] = True
            return

        buf_idx = self._index_k_buffer_for(layer_id)
        indices = (
            [buf_idx]
            if buf_idx is not None
            else list(range(len(self._index_k_hbm_buffers)))
        )
        for i in indices:
            event_tensor = self._index_k_swap_in_event_tensors[i]
            event_num_tensor = self._index_k_swap_in_event_num_tensors[i]
            if event_tensor is None or event_num_tensor is None:
                continue
            kunpeng.kupl_sdma_wait_all(
                event_tensor,
                event_num_tensor,
                profile_name="kupl_sdma_wait_all@index_k_swap_in_before_write",
            )
            self._index_k_buffer_free[i] = True

    def get_index_k_cache(self, layer_id: Optional[int] = None) -> torch.Tensor:
        """Return ``layer_id``'s index-K HBM mirror (swap on) or DDR.

        Does NOT wait: :meth:`wait_index_k_swap_in` already drained this
        mirror's events before the write side touched it.
        """
        if self.enable_swap_index_k_in:
            self._ensure_index_k_state()
            buf_idx = self._index_k_buffer_for(layer_id)
            if buf_idx is None:
                buf_idx = self._index_k_next_buffer  # last issued
            hbm = self._index_k_hbm_buffers[buf_idx]
            if hbm is None:
                raise RuntimeError("index-K HBM buffer not allocated.")
            return hbm
        return self._cur_index_k_ddr

    def get_index_k_scale_cache(self, layer_id: Optional[int] = None):
        """Return the per-token scale row the scorer must use for ``layer_id``.

        Block-wise steps of a scaled pool return the layer's compacted HBM
        scale mirror, which shares the remapped page table with the code
        mirror. Every other case (whole-layer swap, an event-budget fallback
        step, a code-only pool) returns ``None`` so the caller keeps indexing
        the authoritative DDR scale row -- whole-layer mirrors reuse the DDR
        flat slot space, so no compacted scale row exists or is needed.
        """
        self._ensure_index_k_state()
        if not self.index_k_blockwise_uses_scale_mirror():
            return None
        buf_idx = self._index_k_buffer_for(layer_id)
        if buf_idx is None:
            buf_idx = self._index_k_next_buffer  # last issued
        scale_hbm = self._index_k_scale_hbm_buffers[buf_idx]
        if scale_hbm is None:
            raise RuntimeError(
                "index-K scaled block-wise swap: compacted scale mirror not "
                "allocated (init_index_k_buffer must run with has_scale=True "
                "and block-wise swap enabled)."
            )
        return scale_hbm
