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

from __future__ import annotations

import ctypes
import logging
import math
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple

import torch
from torch.nn.functional import scaled_dot_product_attention

from sglang.srt.distributed import get_socket_tp_group
from sglang.srt.environ import envs
from sglang.srt.mem_cache.common import is_lc_cp_enabled
from sglang.srt.configs.model_config import get_nsa_index_topk, is_deepseek_nsa
from sglang.srt.graph import ops as kunpeng
from sglang.srt.graph._capture import is_capturing
from sglang.srt.hardware_backend.cpu_kunpeng.pp_perf import pp_span
from sglang.srt.hardware_backend.cpu_kunpeng.allocator.kunpeng_hbw_allocator import *
from sglang.srt.hardware_backend.cpu_kunpeng.index_k_cp import build_cp_layout
from sglang.srt.hardware_backend.cpu_kunpeng.index_k_shard import (
    SHARD_PAD_PAGE,
    build_shard_tables,
    get_slice_group,
    is_slice_enabled,
    shard_local_pages,
    slice_group_rank,
)
from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import KunpengSwapManager
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.dp_attention import (
    get_attention_tp_rank,
    get_attention_tp_size,
)
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.utils import get_bool_env_var
from sglang.srt.utils.common import (
    is_kunpeng_hbw_pool,
    is_kunpeng_swap_kv_blockwise,
)

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner


logger = logging.getLogger(__name__)

_DISABLE_MLA_ALL2ALL = get_bool_env_var("SGLANG_KUNPENG_DISABLE_MLA_ALL2ALL")
_USE_FAKE_INDEXER = envs.SGLANG_KUNPENG_FAKE_INDEXER.get()
# MTP sparse escape hatch (mirrors forward_mla_kunpeng.py): skips the
# indexer scoring on TARGET_VERIFY / DRAFT_EXTEND and forces the dense
# sched so the dense fallback path is fully usable (block_table built +
# dense sched extra_bytes).
_DISABLE_DSA_SPARSE_MTP = envs.SGLANG_KUNPENG_DISABLE_DSA_SPARSE_MTP.get()
# Indexer SCORING TP split escape hatch: when True the indexer scores the
# FULL row stream on every attn-TP rank (legacy) instead of its own row
# window (kutacc attention_schedule.row_start/row_rows). Orthogonal to the
# construction-time projection weight split
# (SGLANG_KUNPENG_DISABLE_INDEXER_TP_SPLIT).
_DISABLE_INDEXER_SCORE_TP_SPLIT = (
    envs.SGLANG_KUNPENG_DISABLE_INDEXER_SCORE_TP_SPLIT.get()
)


def run_sdpa_forward_mha(
    query: torch.Tensor,
    output: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    scaling=None,
    enable_gqa=False,
    layer_id=None,
):

    query = query.movedim(0, query.dim() - 2)
    key = key.movedim(0, key.dim() - 2)
    value = value.movedim(0, value.dim() - 2)

    start = 0
    for seq_idx in range(extend_seq_lens.shape[0]):
        seq_len = extend_seq_lens[seq_idx].item()
        end = start + seq_len

        per_req_query = query[:, start:end, :]
        per_req_key = key[:, start:end, :]
        per_req_value = value[:, start:end, :]

        if not (per_req_query.dtype == per_req_key.dtype == per_req_value.dtype):
            per_req_key = per_req_key.to(per_req_query.dtype)
            per_req_value = per_req_value.to(per_req_query.dtype)

        per_req_out = (
            scaled_dot_product_attention(
                per_req_query.unsqueeze(0),
                per_req_key.unsqueeze(0),
                per_req_value.unsqueeze(0),
                enable_gqa=enable_gqa,
                scale=scaling,
                is_causal=True,
            )
            .squeeze(0)
            .movedim(query.dim() - 2, 0)
        )

        output[start:end, :, :] = per_req_out
        start = end


def kutacc_mha(
    query,
    key,
    value,
    softmax_scale,
    extend_seq_lens,
    is_causal=True,
):
    """Workspace-based flash attention mirroring DeepSeek-V3-Sample prefill.

    Allocates K/V at sum_seq_len = bs * max_seq_len (per-sequence padding) and
    slices all scratch buffers from a single contiguous workspace tensor so the
    kernel's BR/BC tile over-reads stay inside the workspace instead of
    corrupting glibc heap metadata.
    """
    bs = extend_seq_lens.shape[0]
    n_token = query.shape[0]
    kv_n_token = key.shape[0]  # K/V may be TP-padded beyond actual token count
    max_seq_len = extend_seq_lens.max().item()
    num_heads = query.shape[1]
    qk_head_dim = query.shape[2]
    vo_head_dim = value.shape[2]

    thread_num = torch.ops.sgl_kernel.get_flash_attention_thread_num()
    # Query the kernel's tile sizes (BR, BC) from C++ to avoid duplicating
    # constants on the Python side. The kernel reads/writes in these tiles,
    # so Q/O must be padded by BR and scratch tensors sized accordingly.
    BR, BC = torch.ops.sgl_kernel.get_flash_attention_block_kunpeng()

    # K/V buffer sized to hold the (possibly TP-padded) K/V data, with at
    # least bs * max_seq_len slots so the kernel's BC=128 tile over-read past
    # any sequence end stays inside the buffer instead of hitting a glibc
    # chunk header.
    sum_seq_len = max(bs * max_seq_len, kv_n_token)
    para_k = kunpeng.alloc_buffer(
        sum_seq_len * num_heads * qk_head_dim, dtype=query.dtype
    )
    kunpeng.zero_(para_k)
    para_k = para_k.view(sum_seq_len, num_heads, qk_head_dim)
    kunpeng.copy_kunpeng(para_k[:kv_n_token], key)
    para_v = kunpeng.alloc_buffer(
        sum_seq_len * num_heads * vo_head_dim, dtype=value.dtype
    )
    kunpeng.zero_(para_v)
    para_v = para_v.view(sum_seq_len, num_heads, vo_head_dim)
    kunpeng.copy_kunpeng(para_v[:kv_n_token], value)

    # Q/O: pad to n_token + BR. The kernel loads Q in BR=128 tiles and writes
    # O in BR=128 tiles; without padding the last tile overflows under PyTorch's
    # caching allocator. (DeepSeek-V3-Sample uses a bump allocator so adjacent
    # tensors absorb the over-read/write; we have to pad explicitly.)
    padded_n_token = n_token + BR
    padded_q = kunpeng.alloc_buffer(
        padded_n_token * num_heads * qk_head_dim, dtype=query.dtype
    )
    kunpeng.zero_(padded_q)
    padded_q = padded_q.view(padded_n_token, num_heads, qk_head_dim)
    kunpeng.copy_kunpeng(padded_q[:n_token], query)

    # Workspace for all scratch tensors. C++ side bump-allocates contiguous
    # slices from this buffer (pack_attn_k/v/q, attn_s, out/max/base block
    # old/new), matching sample prefill_model.cpp L101-113. Any kernel
    # over-read/write past a scratch tensor lands inside the workspace.
    MAX_SEQ_LEN_SUPPORTED = envs.SGLANG_KUNPENG_MAX_SEQ_LEN.get()
    dtype_size = query.element_size()
    f32_size = 4

    def align64(x):
        return (x + 63) // 64 * 64

    ws_bytes = 0
    ws_bytes += align64(
        thread_num * MAX_SEQ_LEN_SUPPORTED * qk_head_dim * dtype_size
    )  # pack_attn_k
    ws_bytes += align64(
        thread_num * MAX_SEQ_LEN_SUPPORTED * vo_head_dim * dtype_size
    )  # pack_attn_v
    ws_bytes += align64(thread_num * BR * qk_head_dim * dtype_size)  # pack_attn_q
    ws_bytes += align64(thread_num * BC * BR * f32_size)  # attn_s
    ws_bytes += (
        align64(thread_num * BR * vo_head_dim * f32_size) * 2
    )  # out_block old/new
    ws_bytes += align64(thread_num * BR * f32_size) * 4  # max/base old/new

    workspace = kunpeng.alloc_buffer(ws_bytes)

    attn_out = kunpeng.flash_attention_with_workspace_kunpeng(
        padded_q,
        para_k,
        para_v,
        workspace,
        extend_seq_lens,
        is_causal,
        softmax_scale,
        max_seq_len,
    )

    return attn_out[:n_token]


# Shared max-sized scratch for the real indexer scoring kernel
# (paged_mqa_logits_topk_kunpeng): kutacc sizes it as n_threads * max_k_end
# * 8 bytes of per-thread score pairs (max_k_end bounded by context_len +
# speculative_num_draft_tokens) plus the staged split-KV top-k selection
# metadata for the largest served row window (sized for n_threads;
# kTokenBalance prefill calls ignore the metadata part). One buffer per
# process -- every backend instance (including the multi-step draft
# backends) shares it, and the tensor identity must stay stable so the
# graph capture can register it as a fixed input.
_INDEXER_WORKSPACE: Optional[torch.Tensor] = None

_PAGE_MASK = ~0xFFF
# mbind(2) flags: MPOL_BIND + MPOL_MF_MOVE + MPOL_MF_STRICT
_MPOL_BIND = 2
_MPOL_MF_STRICT = 1
_MPOL_MF_MOVE = 2


def _bind_to_local_numa(tensor: torch.Tensor) -> None:
    """Bind ``tensor`` to this rank's local DDR node and fault it there.

    The indexer workspace is a plain ``torch.empty`` allocation whose pages are
    first-touched by whichever thread runs the first paged scoring.  If that
    happens on a remote node (e.g. a helper thread created before the rank
    affinity was applied), every later paged call pays remote-DDR latency for
    the whole workspace.  ``mbind`` the VMA and pre-fault it from the (pinned)
    caller so placement is deterministic.
    """
    try:
        from sglang.srt.utils.numa_utils import get_current_numa_node
    except Exception:
        return
    node = get_current_numa_node()
    if node is None or node < 0:
        return
    addr = tensor.data_ptr()
    nbytes = tensor.numel() * tensor.element_size()
    start = addr & _PAGE_MASK
    end = (addr + nbytes + 0xFFF) & _PAGE_MASK
    try:
        mask = ctypes.c_ulong(1 << node)
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        rc = libc.mbind(
            ctypes.c_void_p(start),
            ctypes.c_size_t(end - start),
            _MPOL_BIND,
            ctypes.byref(mask),
            64,
            _MPOL_MF_MOVE | _MPOL_MF_STRICT,
        )
        err = ctypes.get_errno() if rc != 0 else 0
    except Exception:
        logger.debug("indexer workspace mbind failed", exc_info=True)
        return
    if rc != 0:
        logger.warning(
            "indexer workspace mbind to node %d failed: %s",
            node,
            os.strerror(err),
        )


def _get_shared_indexer_workspace(num_bytes: int) -> torch.Tensor:
    global _INDEXER_WORKSPACE
    if _INDEXER_WORKSPACE is None or _INDEXER_WORKSPACE.numel() < num_bytes:
        workspace = torch.empty(num_bytes, dtype=torch.uint8)
        _bind_to_local_numa(workspace)
        # First-touch every page from this (rank-pinned) thread so a later
        # scoring thread cannot place the workspace on a remote node.
        workspace.zero_()
        _INDEXER_WORKSPACE = workspace
        logger.info(
            "indexer workspace: %.0f MB, NUMA-bound to the local DDR node",
            num_bytes / (1 << 20),
        )
    return _INDEXER_WORKSPACE


class KunpengCpuMetadata:
    """Metadata for a single forward pass, holding pre-computed tensors reused across layers."""

    def __init__(self):
        self.block_table: Optional[torch.Tensor] = None
        self.seq_lens: Optional[torch.Tensor] = None
        self.extend_seq_lens: Optional[torch.Tensor] = None
        self.page_size: int = 0
        self.extra_bytes: int = 0
        # DSA (NSA): persistent full-batch seq lens for the fake indexer;
        # updated before all2all slicing, graph input, consumed as [:bs].
        self.full_seq_lens: Optional[torch.Tensor] = None

        # All2All group geometry, computed once per decode step in
        # _init_decode_metadata and reused by block-wise swap metadata.
        # all2all_size == 1 when all2all is disabled.
        self.all2all_size: int = 1
        self.batchsize_per_tp: int = 0
        self.token_slice_start: int = 0

        # DSA absorbed prefill: the flat row-stream length (all extend
        # rows concatenated, rounded up to the a2a multiple; >= a2a so an
        # all-padding batch still presents dummy rows).
        self.absorbed_flat_rows: Optional[int] = None
        # This rank's row window: per-row KV slots [rows, 1, topk] +
        # valid counts [rows], emitted once per step outside the capture
        # region. Stored as the EXACT views the kernel consumes (graph
        # inputs must match the consumed views).
        self.absorbed_slots: Optional[torch.Tensor] = None
        self.absorbed_topk_length: Optional[torch.Tensor] = None

        # DSA sparse slot mapping: batch rows consumed by dsa_topk_slots
        # (a2a-sliced for decode/MTP); exact-view graph input.
        self.req_pool_indices: Optional[torch.Tensor] = None

        # The topk_len the sparse sched planned with (metadata time), checked
        # against the kernel-time topk_length before every sparse kernel call:
        # a divergence leaves a phantom kv1 range on null extra_indices that
        # the release kernel dereferences. This rank's slice.
        self.sparse_sched_topk_len: Optional[torch.Tensor] = None

        # True when every req_pool_indices row of this rank's slice is 0
        # (batch padding mirror of another rank's prefill): the sparse
        # kernel segfaults on the degenerate shape, so the forward skips
        # it and returns zeros. Frozen Python branch inside the capture,
        # so it is part of the graph cache key.
        self.sparse_all_padding: bool = False

        # Real-indexer path: this rank's window into the flat row stream
        # (absorbed_row_start / absorbed_rows), used to slice the model-side
        # top-k passed via forward_extend(topk_indices=...) when the fake
        # metadata-time slots are bypassed.
        self.absorbed_row_start: int = 0
        self.absorbed_rows: int = 0

        # Real-indexer FULL-BATCH scoring view (Indexer.forward_cpu):
        # int32 (seq_lens, cur_lens, block_table) over the GLOBAL batch --
        # built once per step OUTSIDE the capture region so the indexer
        # only reads (never creates) tensors and the same buffers can be
        # registered as graph inputs later. Contract: sum(cur_lens) == the
        # q rows the model hands the indexer (guaranteed by the upstream
        # token alignment; see Indexer.forward_cpu). None when this step
        # has no indexer work (LC CP, empty batch).
        self.indexer_seq_lens: Optional[torch.Tensor] = None
        self.indexer_cur_lens: Optional[torch.Tensor] = None
        self.indexer_block_table: Optional[torch.Tensor] = None
        # Block-wise index-K swap only: the indexer page table remapped to
        # compacted HBM page ids (same tensor object registered as a graph
        # input and consumed by the scoring kernel). None when block-wise
        # index-K swap is off / on a prefill or idle step.
        self.indexer_block_table_hbm: Optional[torch.Tensor] = None
        # index-K page sharding: when the
        # pool is this rank's private 1/N shard, the scorer must scan the LOCAL
        # page table and remap the emitted ids to global in-sequence positions.
        # Both are [B, max_blocks] int32, derived from indexer_block_table every
        # decode step and registered as graph inputs next to it. None = no
        # sharding (the scorer keeps the shared-pool semantics).
        self.indexer_block_table_local: Optional[torch.Tensor] = None
        self.indexer_page_shard_pos_pages: Optional[torch.Tensor] = None
        # index-K page sharding + block-wise index-K swap: the LOCAL page table
        # remapped to compacted HBM page ids (the block-wise DDR->HBM map of a
        # shard lives in the shard's local page space). Same contract as
        # indexer_block_table_hbm: one tensor object, rebuilt per step outside
        # the capture and registered as a graph input. None when block-wise
        # swap is off / inactive this step (the whole-layer mirror keeps the
        # shard's flat slot space 1:1, so the plain local table is used).
        self.indexer_block_table_local_hbm: Optional[torch.Tensor] = None

        # Real-indexer TP-sharded SCORING window (kutacc
        # attention_schedule.row_start / row_rows) into the effective row
        # stream [0, sum(indexer_cur_lens)): each attn-TP rank scores only
        # its own rows of the FULL-batch view, on the shared-shape inputs
        # (q / weight / block_tables / seq_lens / cur_lens stay full-batch;
        # rows outside the window are neither read nor written). The values
        # are pure geometry of (token_slice_start, batchsize_per_tp,
        # seqlen_q) -- all derived from batch_size / absorbed_flat_rows,
        # which are graph cache key members, so the op scalars bake
        # correctly per cached graph. None = full stream (tp=1 window is
        # still filled when eligible; None is the escape hatch / unsupported
        # modes). Python ints consumed inside the capture -- never a graph
        # input.
        # (DRAFT_EXTEND's pre-pad / pad-restore ext lens are NOT carried
        # here: forward_cpu reads forward_batch.extend_seq_lens directly --
        # natively int32 -- and the graph runner registers that tensor
        # itself as the input anchor.)
        self.indexer_score_row_start: Optional[int] = None
        self.indexer_score_row_rows: Optional[int] = None

        # index-K page sharding allocates its selection scratch (scores,
        # histograms, ids, tie buffers) INSIDE the captured forward
        # (nsa_indexer.forward_cpu), next to the scorer output, so it becomes
        # graph-pool storage that the collective ops' shm_fn upgrades to the
        # graph SHM pool. It is deliberately NOT a metadata buffer: a buffer
        # allocated outside the capture is registered as a graph input
        # (in_pool=false), plan_memory skips it, it stays in ordinary memory
        # and every replay then falls into the collective's eager fallback,
        # which dies with "Not enough shared memory" because the graph already
        # claimed the pool. Only the two page tables below are per-step inputs.

        # Long-context decode CP metadata (sparse flash MLA over the local
        # 1/cp KV shard). Built once per decode step, reused across layers.
        # ``long_context_indices`` is a PERSISTENT fixed-shape
        # (B, seqlen_q, MAX_TOPK) buffer (MAX_TOPK derived from the model
        # context length) so the shape stays constant across steps and the
        # tensor can be a graph input; only the real prefix [0, fill_len[b, j])
        # of each row is valid per step. ``last_req_idx`` / ``last_seq_len``
        # track per-row continuation so a row is incrementally appended on a
        # normal step and fully rebuilt after a batch reshuffle.
        # ``long_context_last_pos`` (per row 0, seqlen_q == 1 path) records
        # the position of the LAST slot stored in the row, so the content
        # guard can verify that slot in O(1) against req_to_token without
        # assuming the last covered position was local (under CP it usually
        # is not -- the old guard misfired and forced a full rebuild).
        self.long_context_topk_length: Optional[torch.Tensor] = None
        self.long_context_real_topk_length: Optional[torch.Tensor] = None
        self.long_context_indices: Optional[torch.Tensor] = None
        self.long_context_fill_len: Optional[torch.Tensor] = None
        self.long_context_last_req_idx: Optional[torch.Tensor] = None
        self.long_context_last_pos: Optional[torch.Tensor] = None
        self.long_context_last_seq_len: Optional[torch.Tensor] = None
        # Block-wise KV swap only: per-step slot-remapped copy of
        # ``long_context_indices`` (DDR slot -> compacted HBM swap-buffer
        # position). PERSISTENT fixed-shape buffer with the same shape as
        # ``long_context_indices`` (a graph input), refilled every decode
        # step by _init_lc_blockwise_metadata; None when blockwise is off.
        self.long_context_hbm_indices: Optional[torch.Tensor] = None


class KunpengCpuBackend(AttentionBackend):

    def __init__(self, model_runner: ModelRunner):
        super().__init__()
        self.forward_metadata = None
        self.model_runner = model_runner

        model_config = model_runner.model_config
        self.num_q_heads = (
            model_config.num_attention_heads // get_attention_tp_size()
        )
        self.head_dim = model_config.qk_nope_head_dim + model_config.qk_rope_head_dim
        self.head_dim_v = model_config.v_head_dim
        self.kv_cache_dim = model_config.kv_lora_rank + model_config.qk_rope_head_dim
        self.decode_head_dim = model_config.kv_lora_rank + model_config.qk_rope_head_dim
        self.decode_head_dim_v = model_config.kv_lora_rank
        self.num_layers = model_runner.num_effective_layers
        self.speculative_num_draft_tokens = (
            model_runner.server_args.speculative_num_draft_tokens
            if model_runner.server_args.speculative_num_draft_tokens is not None
            else 1
        )

        # Double-buffer _decode_meta to avoid data races in Kunpeng overlap:
        # the worker thread reads from one buffer during graph.run() while
        # the main thread prepares the next buffer in init_forward_metadata().
        # When overlap is disabled, fall back to a single buffer (original
        # behavior) to avoid the extra allocation and property overhead.
        if os.environ.get("SGLANG_KUNPENG_OVERLAP", "0") == "1":
            self._decode_meta_buffers = [
                torch.ops.sgl_kernel.flash_mla_meta_create_kunpeng(),
                torch.ops.sgl_kernel.flash_mla_meta_create_kunpeng(),
            ]
            self._decode_meta_idx = 0
            self._decode_meta = self._decode_meta_buffers[0]
        else:
            self._decode_meta = torch.ops.sgl_kernel.flash_mla_meta_create_kunpeng()
            self._decode_meta_buffers = None
        self.swap_mgr = KunpengSwapManager.get_instance()

        # Long-context decode CP (decode context parallelism). When enabled,
        # every rank keeps the full batch and attends only to its local 1/cp
        # KV shard; partial attention outputs are merged via the zero-copy
        # SHM exchange (Q allgather + flash MLA direct-write into the
        # persistent regions + O/LSE pure-read exchange + online-softmax
        # reduce).
        # MTP is supported: TARGET_VERIFY / DRAFT_EXTEND run the same sparse
        # path with seqlen_q = speculative_num_draft_tokens rows per sequence.
        # Block-wise KV swap is supported for all LC modes: the DDR-space
        # indices are remapped to the compacted HBM swap buffer every step
        # (see _init_lc_blockwise_metadata).
        self._lc_enabled = is_lc_cp_enabled()
        self._lc_cp_size: int = 0
        self._lc_cp_rank: int = -1
        # Fixed top-k bound of the sparse-attention metadata (see
        # _init_long_context_metadata); 0 until the first LC decode step.
        self._lc_max_topk: int = 0

        # DSA (NSA): decode, MTP verify/draft-extend and absorbed prefill
        # all run the sparse flash MLA over the indexer-selected top-k
        # tokens (topk_indices -> slots via dsa_topk_slots_kunpeng).
        self._nsa_enabled = is_deepseek_nsa(model_config.hf_text_config)
        self._nsa_topk = (
            get_nsa_index_topk(model_config.hf_config) if self._nsa_enabled else 0
        )
        self._nsa_dense_fallback_warned = False
        self.indexer_workspace: Optional[torch.Tensor] = None
        if self._nsa_enabled and not _USE_FAKE_INDEXER:
            # Max-sized scoring scratch for the real indexer: k_end <=
            # seq_lens <= context_len (+ speculative_num_draft_tokens on
            # verify, where seq_lens carry +nv). The row window is the
            # worker-pool size n_threads -- the largest window after the
            # library's clamp, so the buffer is valid for every runtime
            # decode/verify window (wider windows fall back to
            # token-balance and need no metadata). Larger than the
            # per-step exact bound is always safe (the kernel checks a
            # lower bound). Registered as a graph fixed tensor by the
            # graph runner.
            ws_bytes = torch.ops.sgl_kernel.get_paged_mqa_logits_topk_workspace_size(
                model_config.context_len + self.speculative_num_draft_tokens,
                torch.ops.sgl_kernel.get_flash_attention_thread_num(),
            )
            self.indexer_workspace = _get_shared_indexer_workspace(ws_bytes)
        if self._nsa_enabled:
            logger.info(
                "DSA (NSA) sparse attention enabled: topk=%d "
                "(decode + MTP verify/draft-extend + absorbed prefill)",
                self._nsa_topk,
            )
        if self._lc_enabled:
            if is_kunpeng_swap_kv_blockwise():
                logger.info(
                    "Long-context decode CP enabled with block-wise KV swap"
                )
            else:
                logger.info("Long-context decode CP enabled (mixed LC/regular mode)")
            # Persistent SHM region views for the zero-copy O/LSE exchange.
            # Safe here: KunpengCommunicator (shm pool + LC alltoall init)
            # is created during distributed init, before this backend. The
            # graph runner registers these as fixed storage BEFORE capture,
            # so they must exist by construction time.
            self._lc_stage_base: Tuple[torch.Tensor, torch.Tensor] = (
                torch.ops.sgl_kernel.lc_stage_base_buffers_kunpeng()
            )
        else:
            self._lc_stage_base: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

        self.forward_metadata = KunpengCpuMetadata()

    def _switch_decode_meta(self):
        """Switch to the other _decode_meta buffer.

        Called before init_forward_metadata in the Kunpeng overlap prepare
        phase so the worker (still reading the previous buffer for the
        in-flight forward) is not affected by in-place modifications.
        """
        if self._decode_meta_buffers is None:
            return
        self._decode_meta_idx = 1 - self._decode_meta_idx
        self._decode_meta = self._decode_meta_buffers[self._decode_meta_idx]

    def __del__(self):
        if getattr(self, "_decode_meta_buffers", None) is not None:
            for buf in self._decode_meta_buffers:
                if buf is not None:
                    torch.ops.sgl_kernel.flash_mla_meta_destroy_kunpeng(buf)
        elif hasattr(self, "_decode_meta") and self._decode_meta is not None:
            torch.ops.sgl_kernel.flash_mla_meta_destroy_kunpeng(self._decode_meta)

    def _real_sequence_count(self, forward_batch: ForwardBatch, batch: int, seqlen_q: int) -> int:
        """Number of REAL sequences in this batch (the tail is DP / attn-TP padding).

        ``num_token_non_padded_cpu`` is the real token count of this DP rank's
        batch; the 920F path never rewrites it to an attn-TP-local count (see
        the ``not _is_cpu_920f`` guard in ModelRunner._forward_raw). Decode
        contributes one token per sequence, TARGET_VERIFY ``nv``. Draft-extend
        is ragged, so count the sequences that accepted anything. A missing
        field falls back to "everything is real", which only costs the skipped
        work.
        """
        mode = forward_batch.forward_mode
        if mode.is_draft_extend():
            ext = forward_batch.extend_seq_lens
            if ext is None:
                return batch
            return int((ext > 0).sum().item())
        real_tokens = getattr(forward_batch, "num_token_non_padded_cpu", None)
        if real_tokens is None:
            tensor = getattr(forward_batch, "num_token_non_padded", None)
            real_tokens = int(tensor.item()) if tensor is not None else None
        if real_tokens is None or real_tokens <= 0:
            return batch
        return min(batch, max(1, int(real_tokens) // max(int(seqlen_q), 1)))

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        # Idle forwards carry no tokens: KV swap must be skipped entirely.
        self.swap_mgr.set_idle_forward(forward_batch.forward_mode.is_idle())
        # Drop any per-step block-wise index-K page map: only decode/verify
        # build one below, so prefill / idle must not reuse the last step's.
        self.swap_mgr.reset_index_k_blockwise_map()

        # Reset metadata view fields so extend mode (which doesn't call
        # _init_decode_metadata) doesn't carry stale data from prior forwards.
        self.forward_metadata.seq_lens = None
        self.forward_metadata.extend_seq_lens = None
        self.forward_metadata.block_table = None
        self.forward_metadata.all2all_size = 1
        self.forward_metadata.batchsize_per_tp = 0
        self.forward_metadata.token_slice_start = 0
        self.forward_metadata.absorbed_flat_rows = None
        self.forward_metadata.absorbed_slots = None
        self.forward_metadata.absorbed_topk_length = None
        self.forward_metadata.req_pool_indices = None
        self.forward_metadata.absorbed_row_start = 0
        self.forward_metadata.absorbed_rows = 0
        self.forward_metadata.sparse_sched_topk_len = None
        self.forward_metadata.sparse_all_padding = False
        self.forward_metadata.indexer_seq_lens = None
        self.forward_metadata.indexer_cur_lens = None
        self.forward_metadata.indexer_block_table = None
        self.forward_metadata.indexer_block_table_hbm = None
        self.forward_metadata.indexer_block_table_local = None
        self.forward_metadata.indexer_page_shard_pos_pages = None
        self.forward_metadata.indexer_block_table_local_hbm = None
        # Distributed radix selection scratch (nsa_indexer._indexer_radix_select_buffers):
        # ONE set shared by every indexer layer of a forward, dropped here so
        # each forward -- and each capture -- allocates its own.
        self.forward_metadata._indexer_radix_select_bufs = None
        self.forward_metadata.indexer_score_row_start = None
        self.forward_metadata.indexer_score_row_rows = None
        self.forward_metadata.long_context_topk_length = None
        self.forward_metadata.long_context_real_topk_length = None
        # long_context_indices / fill_len / last_req_idx / last_seq_len are
        # PERSISTENT fixed-shape buffers (re)allocated and refilled by
        # _init_long_context_metadata every decode step; they must survive
        # across steps so the fixed (B, speculative_num_draft_tokens,
        # MAX_TOPK) shape can be reused as a graph input. They are not reset
        # here (idle/extend forwards never read them).

        if forward_batch.forward_mode.is_decode_or_idle():
            self._init_decode_metadata(
                forward_batch,
                enable_blockwise=self.swap_mgr.enable_swap_kv_blockwise,
            )
        elif (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend()
        ):
            save_seq_lens = forward_batch.seq_lens
            if forward_batch.forward_mode.is_target_verify():
                forward_batch.seq_lens = (
                    save_seq_lens + self.speculative_num_draft_tokens
                )
            self._init_decode_metadata(
                forward_batch,
                seqlen_q=self.speculative_num_draft_tokens,
                enable_blockwise=self.swap_mgr.enable_swap_kv_blockwise,
            )
            forward_batch.seq_lens = save_seq_lens
        elif (
            forward_batch.forward_mode.is_extend_without_speculative()
            and self._nsa_enabled
            and not self._lc_enabled
        ):
            # DSA absorbed prefill (the MLA_KUNPENG dispatch): flat row
            # stream -- all extend rows concatenated, decode-shaped sparse
            # call with per-row slots from metadata (fake path) or from the
            # model-side real indexer top-k (forward_extend topk_indices).
            # The indexer scores the FULL padded batch over the global
            # metadata.seq_lens / extend_seq_lens / block_table (this
            # branch leaves them unsliced); the flat consumption slices
            # per rank via absorbed_row_start.
            self._init_absorbed_prefill_metadata(forward_batch)
        elif self.swap_mgr.enable_swap_kv_blockwise:
            # Extend (prefill) with block-wise swap: compute block_table
            # covering ALL tokens (history + new). No all2all slicing.
            metadata = self.forward_metadata
            metadata.page_size = forward_batch.token_to_kv_pool.page_size
            metadata.seq_lens = forward_batch.seq_lens.to(torch.int32)
            metadata.extend_seq_lens = forward_batch.extend_seq_lens.to(torch.int32)
            metadata.all2all_size = 1
            metadata.batchsize_per_tp = metadata.seq_lens.shape[0]
            metadata.token_slice_start = 0
            self._init_block_table(
                metadata,
                forward_batch,
                forward_batch.req_pool_indices.to(torch.int32),
                metadata.seq_lens,
                enable_blockwise=True,
            )
            self._init_blockwise_swap_metadata(metadata, forward_batch)
        elif forward_batch.forward_mode.is_extend():
            # Chunked prefill: build per-request block_table covering
            # prefix pages (in cache) + current chunk pages. The paged MHA
            # kernel (MHA_KUNPENG) reads latent via this block_table.
            self._init_extend_mha_metadata(forward_batch)

        self._init_all_padding_flag(forward_batch)
        return

    def _init_all_padding_flag(self, forward_batch: ForwardBatch) -> None:
        """Per-step all-padding flag: True when every req_pool_indices row
        of this rank's slice is 0 (batch padding mirror of another rank's
        forward). Derived from tensor content but consumed inside the
        captured region (a frozen Python branch), so it joins the graph
        cache key."""
        metadata = self.forward_metadata
        rpi = forward_batch.req_pool_indices
        if rpi is None:
            return
        start = metadata.token_slice_start or 0
        btp = metadata.batchsize_per_tp or rpi.shape[0]
        rpi_slice = rpi[start : start + btp]
        metadata.sparse_all_padding = (
            rpi_slice.numel() > 0 and bool((rpi_slice == 0).all())
        )

    def _init_extend_mha_metadata(self, forward_batch: ForwardBatch):
        """Build block_table for the paged MHA extend (chunked prefill).

        seq_lens = prefix + chunk per request; block_table covers prefix
        pages and current chunk pages.
        """
        metadata = self.forward_metadata
        metadata.page_size = forward_batch.token_to_kv_pool.page_size
        seq_lens = forward_batch.seq_lens.to(torch.int32)
        metadata.seq_lens = seq_lens
        metadata.extend_seq_lens = forward_batch.extend_seq_lens.to(torch.int32)
        metadata.all2all_size = 1
        metadata.batchsize_per_tp = seq_lens.shape[0]
        metadata.token_slice_start = 0

        req_pool_indices = forward_batch.req_pool_indices.to(torch.int32)
        self._init_block_table(
            metadata,
            forward_batch,
            req_pool_indices,
            seq_lens,
            enable_blockwise=False,
        )

    def _init_absorbed_prefill_metadata(self, forward_batch: ForwardBatch) -> None:
        """Flat absorbed prefill: all extend rows form one stream (packed
        order, real rows first), rounded up to the a2a multiple; each rank
        presents its flat slice after the model's a2all. On the fake path
        per-row slots are emitted here (outside the capture region); on the
        real-indexer path only the topk_length upper bound is precomputed
        (the slots come from the model-side scoring via forward_extend's
        topk_indices, sliced by absorbed_row_start / absorbed_rows). The
        kernel runs decode-shaped (rows, 1, H, D) -- no per-seq row
        padding, no 64-head padding."""
        metadata = self.forward_metadata
        metadata.page_size = forward_batch.token_to_kv_pool.page_size
        seq_lens = forward_batch.seq_lens.to(torch.int32)
        ext = forward_batch.extend_seq_lens
        assert ext is not None and ext.shape[0] == seq_lens.shape[0], (
            "absorbed prefill requires a [bs] extend_seq_lens"
        )
        bs = seq_lens.shape[0]

        # Fake-indexer regime guard: exact only while the full attention
        # window fits in topk (checked outside the capture, so every
        # replay round is guarded). The real indexer selects the true
        # top-k and supports windows beyond index_topk.
        if _USE_FAKE_INDEXER and bs > 0:
            max_window = int(seq_lens.max())
            if max_window > self._nsa_topk:
                raise NotImplementedError(
                    f"fake CPU indexer requires the attention window "
                    f"({max_window}) <= index_topk ({self._nsa_topk}) "
                    f"in absorbed prefill; unset SGLANG_KUNPENG_FAKE_INDEXER "
                    f"to use the real indexer"
                )

        # One bucket per 64-token HiCache page: tail chunks of different real
        # lengths then share one captured shape. Keep it derived from the real
        # rows (not the padded q rows) so the indexer stream stays consistent.
        real_rows = int(ext.sum())
        a2a = 1
        if get_attention_tp_size() > 1 and not _DISABLE_MLA_ALL2ALL:
            a2a = get_socket_tp_group().world_size
        align = math.lcm(64, a2a)
        flat_rows = max(((real_rows + align - 1) // align) * align, align)
        metadata.absorbed_flat_rows = flat_rows

        # The a2all is model-side, so the seq bookkeeping stays
        # unsliced.
        metadata.seq_lens = seq_lens
        metadata.extend_seq_lens = ext
        metadata.all2all_size = 1
        metadata.batchsize_per_tp = bs
        metadata.token_slice_start = 0

        req_pool_indices = forward_batch.req_pool_indices.to(torch.int32)
        enable_blockwise = self.swap_mgr.enable_swap_kv_blockwise
        with pp_span("block_table_build"):
            self._init_block_table(
                metadata,
                forward_batch,
                req_pool_indices,
                seq_lens,
                enable_blockwise=enable_blockwise,
            )
        if enable_blockwise:
            # Block-wise swap: the remapped page table drives the swap-in
            # set and the slot mapping below.
            with pp_span("blockwise_swap"):
                self._init_blockwise_swap_metadata(metadata, forward_batch)

        # Rank row window; seqlen_q == 1 makes topk_length per row (= per
        # kernel request). The window slices are the EXACT views the
        # kernel consumes (graph inputs must match consumed views).
        if a2a > 1:
            socket_group = get_socket_tp_group()
            row_start = socket_group.rank_in_group * (flat_rows // a2a)
            rows = flat_rows // a2a
            num_heads_q = self.num_q_heads * a2a
        else:
            row_start = 0
            rows = flat_rows
            num_heads_q = self.num_q_heads
        # Real-indexer path: the model passes the FULL flat top-k (slot
        # coords) via forward_extend(topk_indices=...); record the window
        # so _forward_mla_sparse_flat can slice it.
        metadata.absorbed_row_start = row_start
        metadata.absorbed_rows = rows

        # PP-carried topk: this rank's window view must be built outside the
        # capture, otherwise slicing an input storage inside it fails with
        # "input tensor (storage=N) has no matching view".
        metadata.absorbed_carry_raw = None
        metadata.absorbed_carry_slots = None
        carry = getattr(forward_batch, "pp_topk_indices", None)
        if carry is not None and carry.numel() > 0:
            metadata.absorbed_carry_raw = carry
            if carry.shape[0] == rows:
                # Flash-comm SP: the sender already sliced topk_indices to this
                # rank's window, so the carry IS the window (rows == carry rows).
                # Use it directly to match the 1:1 unsharded slice payloads.
                metadata.absorbed_carry_slots = carry.view(
                    rows, 1, carry.shape[-1]
                )
            else:
                # Full [T_full, topk] carry: slice out this rank's window.
                if row_start + rows > carry.shape[0]:
                    raise RuntimeError(
                        f"absorbed prefill PP topk carry: rank window [{row_start}, "
                        f"{row_start + rows}) exceeds the carried topk rows "
                        f"({carry.shape[0]})"
                    )
                metadata.absorbed_carry_slots = carry[
                    row_start : row_start + rows
                ].view(rows, 1, carry.shape[-1])
            # The producer's -1 sentinel fill covers only its live window; in
            # the short final chunk of a long absorbed prefill the pad rows
            # past real_rows may carry stale heap bytes. Reset them to -1 so
            # flash_mla_sparse_decode skips them instead of dereferencing
            # garbage slot ids (which segfaults on the last chunk).
            if real_rows < row_start + rows:
                pad_from = max(real_rows - row_start, 0)
                metadata.absorbed_carry_slots[pad_from:].fill_(-1)

        if _USE_FAKE_INDEXER:
            # Per-row slots, once per step: straight from req_to_token
            # (remapped HBM page table under block-wise swap; remapped may
            # be None when block-wise swap is off -- the kernel then reads
            # req_to_token directly).
            remapped = self.swap_mgr.get_remapped_block_table()
            slots = torch.empty(flat_rows, self._nsa_topk, dtype=torch.int32)
            topk_length = torch.empty(flat_rows, dtype=torch.int32)
            torch.ops.sgl_kernel.dsa_prefill_slots_kunpeng(
                forward_batch.req_to_token_pool.req_to_token,
                req_pool_indices,
                remapped,
                seq_lens,
                ext,
                flat_rows,
                metadata.page_size,
                self._nsa_topk,
                slots,
                topk_length,
            )
            metadata.absorbed_slots = slots[row_start : row_start + rows].view(
                rows, 1, self._nsa_topk
            )
            metadata.absorbed_topk_length = topk_length[row_start : row_start + rows]
        else:
            # Real indexer: the true per-row topk_length is only known
            # after the model-side scoring (forward time); precompute the
            # per-row upper bound min(topk, seq_lens[seq(r)]) for the
            # sparse sched (>= the actual value is always safe: the kernel
            # trims the -1 padded tail). Padding rows (past real_rows)
            # carry 0: the scorer only writes rows [0, sum(extend_seq_lens))
            # (kutacc recomputes n_tokens from cur_lens), so pad-row slots
            # hold stale pool bytes -- topk=0 makes the sparse kernel skip
            # those rows instead of dereferencing garbage slots.
            topk_length = torch.zeros(flat_rows, dtype=torch.int32)
            if real_rows > 0:
                seq_of_row = torch.repeat_interleave(
                    torch.arange(bs), ext.to(torch.int64)
                )
                bound = seq_lens.to(torch.int64)[seq_of_row]
                topk_length[:real_rows] = bound.clamp_(
                    max=self._nsa_topk
                ).to(torch.int32)
            metadata.absorbed_topk_length = topk_length[row_start : row_start + rows]

        with pp_span("decode_sched"):
            metadata.extra_bytes = (
                torch.ops.sgl_kernel.flash_mla_sparse_decode_sched_kunpeng(
                    metadata.absorbed_topk_length,
                    seqlen_q=1,
                    num_heads_q=num_heads_q,
                    head_dim=self.decode_head_dim,
                    head_dim_v=self.decode_head_dim_v,
                    meta=self._decode_meta,
                )
            )

        # Real-indexer FULL-BATCH scoring view: this branch keeps the
        # GLOBAL (unsliced) seq_lens / extend_seq_lens / block_table.
        # Contract (asserted, never compensated): every q row is owned by
        # a sequence (sum(extend_seq_lens) == q rows) AND the q rows are
        # a2a-aligned (flat_rows == q rows) -- both hold by the upstream
        # token alignment. DP padding mirrors (real_rows == 0) leave the
        # view unset: the indexer returns None and the consumer's
        # sparse_all_padding path skips the kernel. Built OUTSIDE the
        # capture region; Indexer.forward_cpu only reads these.
        if self._nsa_enabled and real_rows > 0:
            # index-K page sharding is decode/verify only: the prefill scorer
            # emits kSlot coordinates over the GLOBAL page space, which a shard
            # pool cannot serve. Fail loudly instead of scanning
            # 1/N of the pool with a global page table.
            if is_slice_enabled():
                raise RuntimeError(
                    "index-K page sharding does not support prefill / extend "
                    "scoring yet: the shard pool holds only this rank's 1/N of "
                    "the pages and the prefill consumer needs global slot "
                    "coordinates. Run the sharded pool on a decode-only "
                    "instance"
                )
            metadata.indexer_seq_lens = seq_lens
            metadata.indexer_cur_lens = ext.to(torch.int32)
            metadata.indexer_block_table = metadata.block_table
            # TP-sharded SCORING window: each attn-TP rank scores its own rows of
            # the shared-shape full-batch inputs (floor of the a2a split, same as
            # the consumption above). kutacc validates the window against
            # sum(cur_lens), so only the start is baked -- see below.
            # None = full stream (escape hatch).
            if not _DISABLE_INDEXER_SCORE_TP_SPLIT:
                # The window length depends on sum(extend_seq_lens), which varies per
                # request, so a baked length goes stale on replay. Bake only the start
                # (a pure function of the key's absorbed_flat_rows) and pass -1 ("to the
                # end of the stream") so kutacc derives the length from live cur_lens.
                # The effective stream is never shorter than flat_rows - 64.
                if row_start + rows <= flat_rows - 64:
                    # Below the 64-token bucket margin: inside the live stream
                    # for every replay of this key (real > flat_rows - 64).
                    metadata.indexer_score_row_start = row_start
                    metadata.indexer_score_row_rows = rows
                elif flat_rows >= 64 * a2a:
                    # Window start is still inside the live stream (each rank
                    # owns >= 64 rows); kutacc derives the length from cur_lens.
                    metadata.indexer_score_row_start = row_start
                    metadata.indexer_score_row_rows = -1
                else:
                    # Tiny stream: a trailing rank can be past it, fall back to full stream.
                    metadata.indexer_score_row_start = 0
                    metadata.indexer_score_row_rows = -1

    def _init_decode_metadata(
        self,
        forward_batch: ForwardBatch,
        seqlen_q: int = 1,
        enable_blockwise: bool = False,
    ):
        metadata = self.forward_metadata

        metadata.page_size = forward_batch.token_to_kv_pool.page_size
        seq_lens = forward_batch.seq_lens.to(torch.int32)
        metadata.extend_seq_lens = forward_batch.extend_seq_lens
        req_pool_indices = forward_batch.req_pool_indices.to(torch.int32)

        if self._nsa_enabled:
            # DSA: update the persistent full-batch seq lens; the padded tail
            # is refilled with the fill value so padded rows stay consistent.
            # FAKE MTP chain steps: the buffer carries the step's top-k
            # window [0, base), base = seq_lens - step - 1 (the indexer
            # scores in prepare, BEFORE the core writes the step's KV row,
            # so the in-flight rows are in nobody's top-k). The cap must
            # run here, OUTSIDE the graph: the captured fake indexer op
            # consumes this buffer directly and plain tensor arithmetic
            # cannot be captured. Backends without _mtp_step_id keep the
            # raw values.
            bs = seq_lens.shape[0]
            if metadata.full_seq_lens is None:
                metadata.full_seq_lens = torch.full(
                    (max(4096, bs),), 1, dtype=torch.int32
                )
            if bs > metadata.full_seq_lens.shape[0]:
                raise RuntimeError(
                    f"DSA full_seq_lens buffer ({metadata.full_seq_lens.shape[0]})"
                    f" too small for batch {bs}; raise the initial size"
                )
            step = getattr(self, "_mtp_step_id", None)
            if _USE_FAKE_INDEXER and step is not None:
                metadata.full_seq_lens[:bs].copy_(
                    (seq_lens - (step + 1)).clamp_(min=1)
                )
            else:
                metadata.full_seq_lens[:bs].copy_(seq_lens)
            if bs < metadata.full_seq_lens.shape[0]:
                metadata.full_seq_lens[bs:].fill_(
                    self.speculative_num_draft_tokens
                )

        if self._lc_enabled:
            # Long-context decode CP: every rank keeps the FULL batch (no
            # batch slicing) and attends only to its local 1/cp KV shard via
            # the sparse flash MLA kernel. MTP modes (TARGET_VERIFY /
            # DRAFT_EXTEND) run the same sparse path with
            # seqlen_q = speculative_num_draft_tokens query rows per sequence.
            assert (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_idle()
                or forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend()
            ), (
                "long-context decode CP supports DECODE / TARGET_VERIFY / "
                "DRAFT_EXTEND only"
            )
            assert seqlen_q in (1, self.speculative_num_draft_tokens), (
                "long-context decode CP: seqlen_q must be 1 (decode) or "
                "speculative_num_draft_tokens "
                f"({self.speculative_num_draft_tokens}), got {seqlen_q}"
            )
            socket_group = get_socket_tp_group()
            cp_size = socket_group.world_size
            assert cp_size == 8 and get_attention_tp_size() == 8, (
                "long-context decode CP requires tp=8 single socket, got "
                f"cp_size={cp_size} attn_tp_size={get_attention_tp_size()}"
            )
            self._lc_cp_size = cp_size
            self._lc_cp_rank = socket_group.rank_in_group
            metadata.all2all_size = 1
            metadata.batchsize_per_tp = seq_lens.shape[0]
            metadata.token_slice_start = 0
            metadata.seq_lens = seq_lens
            if seq_lens.shape[0] == 0:
                # Idle forward: no attention work, skip sched (kernel rejects
                # batch_size == 0). Drop any stale block-wise mapping so
                # neither the swap-in nor the HBM write path acts on it (KV
                # swap is skipped entirely during idle forwards).
                metadata.extra_bytes = 0
                self.swap_mgr._blockwise_ddr_block_ids = None
                return
            with pp_span("lc_metadata_build"):
                self._init_long_context_metadata(
                    metadata,
                    forward_batch,
                    seq_lens,
                    req_pool_indices,
                    seqlen_q=seqlen_q,
                )
            with pp_span("lc_sparse_sched"):
                metadata.extra_bytes = (
                    torch.ops.sgl_kernel.flash_mla_sparse_decode_sched_kunpeng(
                        metadata.long_context_topk_length,
                        seqlen_q=seqlen_q,
                        num_heads_q=self.num_q_heads * cp_size,
                        head_dim=self.decode_head_dim,
                        head_dim_v=self.decode_head_dim_v,
                        meta=self._decode_meta,
                    )
                )
            if self.swap_mgr.enable_swap_kv_blockwise:
                # Block-wise KV swap: remap the DDR-space indices to the
                # compacted HBM swap buffer for this step (all LC modes:
                # decode seqlen_q=1, MTP seqlen_q=draft_tokens).
                with pp_span("lc_blockwise_swap"):
                    self._init_lc_blockwise_metadata(
                        metadata, forward_batch, seqlen_q=seqlen_q
                    )
            return

        if self._nsa_enabled and seq_lens.shape[0] > 0:
            # Real-indexer FULL-BATCH scoring view, built from the UNSLICED
            # batch (verify's seq_lens already carry +nv here; the local
            # seq_lens / req_pool_indices become the all2all-sliced Btp-row
            # versions below, which is why this runs BEFORE the slicing).
            # Every rank scores the full batch; consumers keep their
            # all2all slices (token_slice_start). Built OUTSIDE the capture
            # region; Indexer.forward_cpu only reads these.
            #   DECODE       one query row per padded sequence (batch_size
            #                is normalized to num_tokens, so bs == q rows);
            #   VERIFY       uniform seqlen_q rows per sequence
            #                (bs * nv == q rows, lcm-aligned upstream);
            #   DRAFT_EXTEND the PRE-PADDED block layout (bs, nv): the
            #                indexer left-pads q/weights (fill=0) before
            #                scoring so the row window stays geometric
            #                (row_start = ts * nv, same formula as verify)
            #                instead of the ragged cumsum(ext[:ts]); the
            #                live rows are right-aligned inside each nv-row
            #                block and their k_end is element-for-element
            #                identical to the ragged layout (pos =
            #                nv - ext[b] + j => k_end = seq - ext[b] + j + 1).
            #                The pad rows score as garbage (q=0 all-tie) and
            #                are restored to -1 right at the producer
            #                (fill_mtp_pad_prefix_kunpeng). The pre-pad /
            #                pad-restore read forward_batch.extend_seq_lens
            #                directly (natively int32; the graph runner
            #                registers that tensor as the input anchor).
            with pp_span("indexer_view_build"):
                metadata.indexer_seq_lens = seq_lens
                # index_share_for_mtp_iteration chain steps: the whole
                # chain shares ONE top-k over the committed prefix
                # [0, base), base = seq_lens - step - 1 -- the rows the
                # chain steps write are in nobody's top-k (mirrors the
                # fake-indexer full_seq_lens cap above). Cap the SCORING
                # view as well so a no-seed fallback step 0 that
                # re-scores produces exactly the shared window (its own
                # in-flight row is excluded); the sched-plan cap below
                # then matches the kernel on every step, seed or
                # fallback. The block table below keeps the UNCAPPED
                # lens -- every selected position (< base) stays covered.
                _share_step = getattr(self, "_mtp_step_id", None)
                if (
                    _share_step is not None
                    and getattr(self, "_mtp_topk_share", False)
                    and not forward_batch.forward_mode.is_draft_extend()
                ):
                    metadata.indexer_seq_lens = (
                        seq_lens - (_share_step + 1)
                    ).clamp_(min=1)
                # Distributed radix selection: the batch is padded to the attn-TP width, so only the first
                # real sequences carry work. Zero the SCORING view of the padded
                # ones: the kernel then scores nothing for them, their
                # slot_counts are 0, the histograms stay empty and the output
                # rows are all -1 (dsa_topk_slots_kunpeng turns those into its
                # dummy pattern), so every op of the selection chain skips them.
                if is_slice_enabled():
                    real_seqs = self._real_sequence_count(
                        forward_batch, int(seq_lens.shape[0]), seqlen_q
                    )
                    if real_seqs < int(seq_lens.shape[0]):
                        view = metadata.indexer_seq_lens.clone()
                        view[real_seqs:] = 0
                        metadata.indexer_seq_lens = view
                if forward_batch.forward_mode.is_draft_extend():
                    # The FULL extend_seq_lens (metadata's is
                    # all2all-sliced). Leave cur_lens unset (-> dense
                    # fallback) only for the DP padding mirror
                    # (extend_seq_lens all zero -- nothing to score).
                    ext = forward_batch.extend_seq_lens
                    if ext is not None and int(ext.sum()) > 0:
                        nv = self.speculative_num_draft_tokens
                        metadata.indexer_cur_lens = torch.full(
                            (seq_lens.shape[0],), nv, dtype=torch.int32
                        )
                else:
                    metadata.indexer_cur_lens = torch.full(
                        (seq_lens.shape[0],), seqlen_q, dtype=torch.int32
                    )
                metadata.indexer_block_table = (
                    torch.ops.sgl_kernel.build_block_table_kunpeng(
                        forward_batch.req_to_token_pool.req_to_token,
                        req_pool_indices,
                        seq_lens,
                        metadata.page_size,
                    )
                )
                # index-K page sharding:
                # this rank holds only 1/N of every sequence's pages, so the
                # scorer needs the LOCAL page table (phys // N of the owned
                # logical pages) plus the global logical page of each local
                # column. Derived from the SAME uncapped seq_lens as the block
                # table, so a capped scoring view (MTP share) still covers every
                # selectable position; pages past the causal window contribute
                # nothing (kutacc compares gpage * page_size against visible).
                if is_slice_enabled():
                    # T4 all-gathers the per-rank candidates on the attention-TP
                    # group, so the shard group must BE that group (same size,
                    # same rank order); anything else would need a group-aware
                    # gather.
                    if (
                        get_slice_group() != get_attention_tp_size()
                        or slice_group_rank(self.model_runner)
                        != get_attention_tp_rank()
                    ):
                        raise RuntimeError(
                            "index-K page sharding requires the shard group to "
                            "match the attention-TP group (T4 all-gathers the "
                            f"candidates on it): shard group {get_slice_group()} "
                            f"rank {slice_group_rank(self.model_runner)} vs "
                            f"attn-TP size {get_attention_tp_size()} rank "
                            f"{get_attention_tp_rank()}"
                        )
                    (
                        metadata.indexer_block_table_local,
                        metadata.indexer_page_shard_pos_pages,
                    ) = build_shard_tables(
                        metadata.indexer_block_table,
                        seq_lens,
                        get_slice_group(),
                        metadata.page_size,
                        slice_group_rank(self.model_runner),
                        # The shard's local page capacity bounds how many of a
                        # sequence's pages one rank can own (see build_shard_tables).
                        shard_local_pages(
                            forward_batch.token_to_kv_pool.size,
                            get_slice_group(),
                            metadata.page_size,
                        ),
                    )
                    # The scores / merge staging buffers of T4 are allocated
                    # inside the captured forward (nsa_indexer.forward_cpu), so
                    # they land in the graph pool and the gather runs on the
                    # graph SHM pool. See the note in KunpengCpuMetadata.
                # Block-wise index-K swap: derive the DDR page set the
                # indexer scores (block table + this step's new-token pages)
                # and publish its DDR->HBM map to the swap manager. Runs on
                # the UNSLICED batch so every rank's new-token page is covered
                # (all ranks store byte-identical index-K for the same slots).
                self._init_index_k_blockwise_map(metadata, forward_batch)

        tp_size = get_attention_tp_size()
        if tp_size > 1 and not _DISABLE_MLA_ALL2ALL:
            # All2All over per-socket sub-group (e.g. 8 ranks per socket).
            # The socket group is [0..7] / [8..15] for tp=16; for tp=8 the
            # socket group equals the full attention-tp group.
            socket_group = get_socket_tp_group()
            all2all_size = socket_group.world_size
            group_rank = socket_group.rank_in_group
            B = seq_lens.shape[0]
            batchsize_per_tp = B // all2all_size
            token_slice_start = group_rank * batchsize_per_tp
            seq_lens = seq_lens[
                token_slice_start : token_slice_start + batchsize_per_tp
            ]
            if forward_batch.forward_mode.is_draft_extend():
                # Extend mode with MLA padding: slice extend_seq_lens to match
                # the all2all group. The kernel will read the full extend_seq_lens
                # but only write the Btp tokens in this rank's all2all group.
                metadata.extend_seq_lens = metadata.extend_seq_lens[
                    token_slice_start : token_slice_start + batchsize_per_tp
                ]
            req_pool_indices = req_pool_indices[
                token_slice_start : token_slice_start + batchsize_per_tp
            ]
            # After all2all each rank sees all heads in its socket group.
            num_heads_q = self.num_q_heads * all2all_size
            metadata.all2all_size = all2all_size
            metadata.batchsize_per_tp = batchsize_per_tp
            metadata.token_slice_start = token_slice_start
        else:
            num_heads_q = self.num_q_heads
            metadata.all2all_size = 1
            metadata.batchsize_per_tp = seq_lens.shape[0]
            metadata.token_slice_start = 0

        metadata.seq_lens = seq_lens
        metadata.req_pool_indices = req_pool_indices
        # Cross-rank CP gather plan needs the all2all slice (token_slice_start
        # / batchsize_per_tp) computed above. No-op unless INDEX_K_CP=1.
        self._init_index_k_cp_plan(metadata, forward_batch)

        # Real-indexer TP-sharded SCORING window: each attn-TP rank scores
        # only its own rows of the full-batch view (rows outside the
        # window are neither read nor written; the consumers' existing
        # token_slice_start / absorbed_row_start slices of the shared-shape
        # output keep reading exactly the rows THIS rank wrote). The window
        # is pure geometry of (token_slice_start, batchsize_per_tp,
        # seqlen_q) -- all derived from batch_size, a graph cache key
        # member, so the op scalars bake correctly per cached graph. None
        # (escape hatch / unsupported mode / DP mirror) = full stream.
        # index-K sharding inverts the split: every rank scores ALL rows over
        # its own 1/N of the pages, so the window must stay open (T4 merges
        # the per-rank partial top-k lists by score).
        if (
            metadata.indexer_cur_lens is not None
            and not _DISABLE_INDEXER_SCORE_TP_SPLIT
            and not is_slice_enabled()
        ):
            metadata.indexer_score_row_start = token_slice_start * seqlen_q
            metadata.indexer_score_row_rows = batchsize_per_tp * seqlen_q

        # Sparse-vs-dense sched decision, hoisted above the block-table
        # build so the dense path can build it too (the dense paged MLA
        # kernel's block_table arg is NOT optional). The indexer view
        # availability (indexer_cur_lens, filled above from the UNSLICED
        # batch) gates the sparse path: without it (DP padding mirror /
        # missing extend lens) the consumers fall back to dense. The MTP
        # escape hatch (SGLANG_KUNPENG_DISABLE_DSA_SPARSE_MTP) forces the
        # dense sched as well -- this keeps the sched, the block_table
        # and the actually-taken forward path consistent.
        mode = forward_batch.forward_mode
        sparse_mla = (
            self._nsa_enabled
            and seq_lens.shape[0] > 0
            and metadata.indexer_cur_lens is not None
            and not _DISABLE_DSA_SPARSE_MTP
            and (
                (mode.is_decode() and seqlen_q == 1)
                or (
                    (mode.is_target_verify() or mode.is_draft_extend())
                    and seqlen_q == self.speculative_num_draft_tokens
                )
            )
        )

        # Block table: the dense paged MLA / block-wise swap paths consume
        # it (DSA sparse reads req_to_token directly); build it whenever
        # this forward will NOT take the sparse path.
        if enable_blockwise or not self._nsa_enabled or not sparse_mla:
            with pp_span("block_table_build"):
                self._init_block_table(
                    metadata,
                    forward_batch,
                    req_pool_indices,
                    seq_lens,
                    enable_blockwise=enable_blockwise,
                )

        with pp_span("decode_sched"):
            if sparse_mla:
                # Bring-up regime guard for the FAKE indexer: the fake
                # selection is exact only while the full attention window
                # fits in topk. The real indexer supports any window, so the
                # guard applies only under SGLANG_KUNPENG_FAKE_INDEXER. Runs
                # OUTSIDE the graph capture region, so every replay round is
                # guarded (not just capture).
                if _USE_FAKE_INDEXER:
                    max_window = int(seq_lens.max())
                    if max_window > self._nsa_topk:
                        raise NotImplementedError(
                            f"fake CPU indexer requires the attention window "
                            f"({max_window}) <= index_topk ({self._nsa_topk}) "
                            f"in {mode} mode; unset "
                            f"SGLANG_KUNPENG_FAKE_INDEXER to use the real "
                            f"indexer"
                        )
                # Per-seq scan bound = min(topk, window of the LAST query
                # row) == min(topk, seq_len); clamp >= 1 because the sched
                # rejects 0-length rows. Per-row lengths are trimmed by the
                # trailing -1 padding inside each indices row.
                topk_len = torch.minimum(
                    seq_lens, torch.full_like(seq_lens, self._nsa_topk)
                ).clamp_(min=1)
                # Mirror the full_seq_lens window cap above so the sched
                # plans the same window the kernel produces (otherwise
                # the sched/kernel topk consistency check trips).
                if _USE_FAKE_INDEXER:
                    step = getattr(self, "_mtp_step_id", None)
                    if step is not None:
                        topk_len = torch.minimum(
                            topk_len, seq_lens - (step + 1)
                        ).clamp_(min=1)
                elif getattr(self, "_mtp_topk_share", False):
                    # index_share_for_mtp_iteration (real indexer): every
                    # chain step consumes the draft-extend seed, whose
                    # scoring window is the committed prefix [0, base)
                    # with base = seq_lens - step - 1. Cap the sched plan
                    # to the same window or the sched/kernel topk
                    # consistency check trips on the reuse steps. Without
                    # the share each step re-scores its full window
                    # ([0, seq_lens)), so no cap is applied.
                    step = getattr(self, "_mtp_step_id", None)
                    if step is not None:
                        topk_len = torch.minimum(
                            topk_len, seq_lens - (step + 1)
                        ).clamp_(min=1)
                        # With the carry present every chain step
                        # reuses it, and the carry's DECODE padding rows
                        # are all -1 (_pad_inputs_to_size) -- the kernel
                        # maps them to the 1-entry LC dummy pattern, not
                        # min(pad_seq_lens, topk, cap). A no-seed
                        # fallback re-score instead produces full-length
                        # garbage rows for the padding rows, so the plain
                        # plan stays correct there; gate on the carry.
                        _share_carry = (
                            getattr(
                                forward_batch.spec_info,
                                "dsa_topk_indices",
                                None,
                            )
                            if forward_batch.spec_info is not None
                            else None
                        )
                        _real_bs = getattr(
                            forward_batch, "_original_batch_size", None
                        )
                        if _share_carry is not None and _real_bs is not None:
                            _g = torch.arange(
                                metadata.token_slice_start,
                                metadata.token_slice_start
                                + seq_lens.shape[0],
                                dtype=topk_len.dtype,
                            )
                            topk_len = torch.where(
                                _g >= _real_bs,
                                torch.ones_like(topk_len),
                                topk_len,
                            )
                ext = forward_batch.extend_seq_lens
                if ext is not None:
                    # Padding rows (extend_seq_lens == 0) carry the 1-entry
                    # LC dummy index pattern: their kernel-side topk_length
                    # is 1, not min(seq_lens, topk).
                    ext_slice = ext[
                        metadata.token_slice_start : metadata.token_slice_start
                        + metadata.batchsize_per_tp
                    ]
                    topk_len = torch.where(
                        ext_slice == 0, torch.ones_like(topk_len), topk_len
                    )
                metadata.sparse_sched_topk_len = topk_len
                metadata.extra_bytes = (
                    torch.ops.sgl_kernel.flash_mla_sparse_decode_sched_kunpeng(
                        topk_len,
                        seqlen_q=seqlen_q,
                        num_heads_q=num_heads_q,
                        head_dim=self.decode_head_dim,
                        head_dim_v=self.decode_head_dim_v,
                        meta=self._decode_meta,
                    )
                )
            else:
                metadata.extra_bytes = (
                    torch.ops.sgl_kernel.flash_mla_dense_decode_sched_kunpeng(
                        metadata.seq_lens,
                        seqlen_q=seqlen_q,
                        num_heads_q=num_heads_q,
                        head_dim=self.decode_head_dim,
                        head_dim_v=self.decode_head_dim_v,
                        page_block_size=metadata.page_size,
                        is_kv_packed=False,
                        meta=self._decode_meta,
                    )
                )

        if enable_blockwise:
            with pp_span("blockwise_swap"):
                self._init_blockwise_swap_metadata(metadata, forward_batch)

    def _init_long_context_metadata(
        self,
        metadata: KunpengCpuMetadata,
        forward_batch: ForwardBatch,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seqlen_q: int = 1,
    ) -> None:
        """Build sparse-attention metadata for long-context decode CP.

        KV pages are assigned to ranks round-robin: page ``p`` of a sequence
        belongs to rank ``p % cp_size`` (page granularity == the KV pool page
        size). Each rank keeps the FULL batch and attends only to its local
        pages through the sparse flash MLA kernel.

        Built once per decode step and reused across all layers:
        - ``long_context_indices``: absolute pool slots (block*page+offset)
          of the local KV tokens each query row attends, shape
          [B, speculative_num_draft_tokens, MAX_TOPK] FIXED (MAX_TOPK is
          derived from the model context length / cp_size + page slack), -1
          padded. The row count is the RUN-WIDE maximum seqlen_q (MTP);
          each step fills the first ``seqlen_q`` rows (1 for plain decode,
          speculative_num_draft_tokens for MTP modes) and the kernel is
          called with that step's seqlen_q. The shape is constant across
          steps so the tensor can be a graph input; the sparse kernel scans
          only ``topk_length`` entries per sequence and natively trims
          trailing -1 padding.
        - ``long_context_topk_length``: per-sequence local token counts
          clamped to >= 1 (the sparse sched/kernel reject 0-length rows; the
          dummy slot is masked out during the cross-rank LSE reduction).
        - ``long_context_real_topk_length``: the unclamped counts, used to
          build the per-(shard, sequence) validity mask in the reduction.

        Causal scope: the ``seqlen_q`` query rows of a sequence sit at
        positions [seq_len - seqlen_q, seq_len); row ``j`` attends the local
        slots of positions [0, seq_len - seqlen_q + j] -- INCLUSIVE, so a row
        DOES attend its own position. This matches the dense decode kernel
        (``is_causal=True`` over the full ``seq_lens``, where the current
        token's KV is already written to the pool before attention): a
        q_len==1 causal row masks nothing, and in TARGET_VERIFY row ``j``
        attends [0, base + j] with base = seq_len - seqlen_q. The sparse
        kernel applies no mask itself (kv_back_check only trims trailing -1),
        so the own-position slot must be handed to it explicitly. Rows are
        ordered so row ``j``'s valid prefix is a prefix of row ``j + 1``'s;
        trailing -1 padding then trims each row to its own length inside the
        kernel (kv_back_check), while ``topk_length`` stays per-sequence (=
        the fill of the last FILLED row, i.e. row ``seqlen_q - 1``).

        For ``seqlen_q == 1`` (plain decode) row 0 is updated incrementally:
        on a normal continuation step the slot of position ``seq_len - 1``
        (the current query token, which must attend itself) is appended when
        it lands on a local page; a row is rebuilt from req_to_token whenever
        the sequence is new or the batch reshuffled / retracted (detected via
        last_req_idx / last_seq_len plus an O(1) content guard comparing the
        row's last stored slot against req_to_token at its recorded position
        ``long_context_last_pos[b]`` -- the guard is locality-independent, so
        a normal CP step appends and continues without a rebuild). Rows whose
        seq_len is UNCHANGED from the previous step (graph-padded padding
        rows) also continue, appending nothing. For ``seqlen_q > 1`` every
        filled row is rebuilt from req_to_token each step (correctness first;
        the incremental multi-row update is deferred to the MTP driver work).
        The persistent buffers live on ``metadata`` and are reused across
        steps (and across graph captures of the same batch size).
        """
        cp_size = self._lc_cp_size
        cp_rank = self._lc_cp_rank
        page_size = metadata.page_size
        req_to_token = forward_batch.req_to_token_pool.req_to_token.to(
            torch.int32
        )
        B = seq_lens.shape[0]

        # Fixed top-k bound: the longest sequence the model can ever decode
        # under LC is context_len, of which this rank stores ~1/cp.
        if self._lc_max_topk <= 0:
            self._lc_max_topk = (
                (self.model_runner.model_config.context_len + cp_size - 1)
                // cp_size
                + page_size
            )
        max_topk = self._lc_max_topk

        indices = metadata.long_context_indices
        fill_len = metadata.long_context_fill_len
        last_req_idx = metadata.long_context_last_req_idx
        last_seq_len = metadata.long_context_last_seq_len
        last_pos = metadata.long_context_last_pos
        # The buffer row count is the RUN-WIDE maximum seqlen_q (MTP); a step
        # fills the first ``seqlen_q`` rows only, so the shape stays constant
        # across decode (seqlen_q == 1) and verify/draft-extend (seqlen_q ==
        # speculative_num_draft_tokens) steps and can be a graph input.
        buf_rows = self.speculative_num_draft_tokens
        if (
            indices is None
            or indices.shape[0] != B
            or indices.shape[1] != buf_rows
            or indices.shape[-1] != max_topk
        ):
            # (Re)allocate the fixed-shape persistent buffers; all rows are
            # rebuilt below (last_req_idx starts at -1).
            device = req_to_token.device
            indices = torch.full(
                (B, buf_rows, max_topk), -1, dtype=torch.int32, device=device
            )
            fill_len = torch.zeros(
                (B, buf_rows), dtype=torch.int32, device=device
            )
            last_req_idx = torch.full(
                (B,), -1, dtype=torch.int64, device=device
            )
            last_seq_len = torch.zeros(B, dtype=torch.int64, device=device)
            last_pos = torch.full((B,), -1, dtype=torch.int64, device=device)
            metadata.long_context_indices = indices
            metadata.long_context_fill_len = fill_len
            metadata.long_context_last_req_idx = last_req_idx
            metadata.long_context_last_seq_len = last_seq_len
            metadata.long_context_last_pos = last_pos

        if seqlen_q == 1:
            # Plain decode: a single query row per sequence. Row 0 holds the
            # local slots of [0, seq_len) (the query's own position is
            # INCLUDED), maintained incrementally (see the causal-scope note
            # in the docstring).
            #
            # The guard loop runs on ZERO-COPY numpy views of the persistent
            # CPU buffers: per-scalar torch indexing costs ~30us of dispatch
            # each (~1.6ms for B=8 rows), while numpy views share storage
            # with the torch tensors so every write below is visible to the
            # graph-input tensors without any copy-back.
            indices_np = indices.numpy()
            fill_len_np = fill_len.numpy()
            last_req_idx_np = last_req_idx.numpy()
            last_seq_len_np = last_seq_len.numpy()
            last_pos_np = last_pos.numpy()
            req_to_token_np = req_to_token.numpy()
            seq_lens_np = seq_lens.numpy()
            req_pool_indices_np = req_pool_indices.numpy()
            for b in range(B):
                seq_len = int(seq_lens_np[b])
                req_idx = int(req_pool_indices_np[b])
                # A row continues iff the same sequence occupies this row, the
                # length advanced by exactly one (append the new token) or
                # stayed unchanged (nothing to append -- graph-padded rows
                # replicate row 0 with a constant seq_len and would otherwise
                # misfire the guard every step), AND the last stored slot
                # still matches req_to_token at the position it was taken
                # from (``last_pos``, O(1)). This guards against retraction /
                # req_pool_idx reuse where the underlying slots changed but
                # the length happened to be contiguous. The check must NOT
                # reference req_to_token[seq_len - 1 - k] for the last covered
                # position: under CP that position usually sits on a FOREIGN
                # page whose slot is never stored in the row, so the old
                # seq_len - 2 comparison misfired ~7/8 of steps and forced a
                # full O(n_pages) rebuild every decode step.
                #
                # Causal scope: the row holds the local slots of positions
                # [0, seq_len) INCLUSIVE of the current query's own position
                # (seq_len - 1). The current token's KV is already written to
                # the pool before attention (dense path: is_causal=True over
                # the full seq_lens masks nothing for q_len==1), and the
                # sparse kernel applies no mask of its own, so the row must
                # cover the query's own slot too. The continuation path
                # appends exactly that slot (when local).
                last_sl = int(last_seq_len_np[b])
                advanced = last_sl == seq_len - 1
                unchanged = last_sl == seq_len
                fill = int(fill_len_np[b, 0])
                cont = (
                    int(last_req_idx_np[b]) == req_idx
                    and (advanced or unchanged)
                    and (
                        fill == 0
                        or int(indices_np[b, 0, fill - 1])
                        == int(req_to_token_np[req_idx, int(last_pos_np[b])])
                    )
                )
                if cont:
                    # Normal continuation: append the CURRENT token's slot
                    # (seq_len - 1) when the sequence advanced AND it lands
                    # on a local page (foreign pages carry -1 and are skipped
                    # by the KV write path as well). last_pos tracks the
                    # position of the last stored slot for the next step's
                    # guard; it is left untouched when the current token is
                    # foreign. An unchanged row (padding) appends nothing.
                    pos = seq_len - 1
                    if advanced and pos >= 0:
                        p = pos // page_size
                        if p % cp_size == cp_rank:
                            slot = int(req_to_token_np[req_idx, pos])
                            if slot >= 0 and fill < max_topk:
                                indices_np[b, 0, fill] = slot
                                fill_len_np[b, 0] = fill + 1
                                last_pos_np[b] = pos
                    last_seq_len_np[b] = seq_len
                else:
                    # New / reshuffled / non-contiguous sequence: rebuild the
                    # row from req_to_token over this rank's local pages in
                    # [0, seq_len) (the query's own position is INCLUDED).
                    with pp_span("lc_row_rebuild"):
                        n_local = 0
                        row_last_pos = -1
                        n_pages = (seq_len + page_size - 1) // page_size
                        for p in range(n_pages):
                            if p % cp_size != cp_rank:
                                continue
                            s = p * page_size
                            e = min(s + page_size, seq_len)
                            # Keep only REAL slots: a local page may carry -1
                            # entries (positions never written by this rank, e.g.
                            # leftover holes), which must not be counted into the
                            # fill or copied into indices (the sparse kernel would
                            # otherwise read kvcache + (-1) * head_dim out of
                            # bounds; its trailing--1 trim only handles -1s at the
                            # very end of a row).
                            for pos_i in range(s, e):
                                slot = int(req_to_token_np[req_idx, pos_i])
                                if slot >= 0:
                                    indices_np[b, 0, n_local] = slot
                                    n_local += 1
                                    row_last_pos = pos_i
                        fill_len_np[b, 0] = n_local
                        # Track the position of the last stored slot for the
                        # next step's continuation guard (row may be empty:
                        # row_last_pos stays -1 and the guard's fill_len == 0
                        # branch keeps continuation valid).
                        last_pos_np[b] = row_last_pos
                    last_req_idx_np[b] = req_idx
                    last_seq_len_np[b] = seq_len
        else:
            # seqlen_q > 1 (MTP verify/draft-extend style): every query row of
            # a sequence is rebuilt from req_to_token each step (correctness
            # first; an incremental multi-row update is deferred to the MTP
            # driver work). Row j attends the local slots of [0, base + j]
            # INCLUSIVE (base = seq_len - seqlen_q), so it DOES attend its own
            # position -- matching the dense TARGET_VERIFY path, whose
            # is_causal mask lets row j see positions [0, base + j] (the
            # current token's KV is already in the pool when attention runs).
            indices.fill_(-1)
            for b in range(B):
                seq_len = int(seq_lens[b])
                req_idx = int(req_pool_indices[b])
                base = seq_len - seqlen_q
                # Gather this rank's local slots of [0, seq_len) ONCE, in
                # position order (this is exactly the last row's content).
                spans = []
                n_pages = (seq_len + page_size - 1) // page_size
                for p in range(n_pages):
                    if p % cp_size != cp_rank:
                        continue
                    s = p * page_size
                    spans.append((s, min(s + page_size, seq_len)))
                if spans:
                    positions = torch.cat(
                        [
                            torch.arange(
                                s, e, dtype=torch.int64, device=req_to_token.device
                            )
                            for s, e in spans
                        ]
                    )
                    slots = req_to_token[req_idx, positions]
                    # Keep only REAL slots: a local page may carry -1 entries
                    # (positions never written by this rank, e.g. leftover
                    # holes), which must not be counted into any row's fill or
                    # copied into indices (the sparse kernel would otherwise
                    # scan them and its trailing--1 trim only handles -1s at
                    # the very end of a row).
                    valid = slots >= 0
                    if bool(valid.any()):
                        valid_positions = positions[valid]
                        valid_slots = slots[valid]
                        for j in range(seqlen_q):
                            # Row j attends [0, base + j] (inclusive): its
                            # fill is the number of valid local positions
                            # strictly below base + j + 1 (valid_positions is
                            # sorted ascending).
                            f = int(
                                torch.searchsorted(
                                    valid_positions, base + j + 1
                                ).item()
                            )
                            if f > 0:
                                indices[b, j, :f] = valid_slots[:f]
                            fill_len[b, j] = f
                    else:
                        fill_len[b, :seqlen_q] = 0
                else:
                    fill_len[b, :] = 0

        # Per-sequence top-k length = the fill of the last FILLED row
        # (row seqlen_q - 1; rows are ordered so the fills are non-decreasing;
        # the kernel scans the same topk_length for every row of a sequence,
        # and trailing -1 padding trims each row to its own length).
        with pp_span("lc_topk_tail"):
            real_topk_t = fill_len[:, seqlen_q - 1].clone()
            # Sparse sched/kernel require topk_length >= 1 with valid slot ids;
            # the dummy entry is masked out in the cross-rank LSE reduction.
            topk_t = torch.clamp(real_topk_t, min=1)
            dummy = real_topk_t == 0
            if bool(dummy.any()):
                indices[dummy, :seqlen_q, 0] = 0
            metadata.long_context_topk_length = topk_t
            metadata.long_context_real_topk_length = real_topk_t

    def _init_lc_blockwise_metadata(
        self,
        metadata: KunpengCpuMetadata,
        forward_batch: ForwardBatch,
        seqlen_q: int = 1,
    ) -> None:
        """Block-wise KV swap for long-context decode CP (all LC modes).

        The persistent LC indices live in DDR slot space (stable across
        steps, incrementally maintained), while the block-wise HBM swap
        buffer is compacted (max_blocks * page_size). This method derives,
        once per decode step:

        - the DDR block set: unique blocks of the valid index slots (the
          fill_len prefix of the first ``seqlen_q`` rows -- later rows are
          stale after a mode switch, e.g. verify -> decode, and must not
          contribute) plus this step's real new-token slots. Block 0 is
          ALWAYS included: empty rows carry the dummy slot 0 (topk_length is
          clamped to >= 1) and must remap to a real HBM position (its
          content is garbage but masked out by the +INF LSE in the
          cross-rank reduce). The set covers only this rank's LOCAL pages,
          i.e. ~1/cp of the dense-mode working set.
        - the DDR->HBM block map, registered with the swap manager so
          ``swap_kv_layer`` swaps exactly these blocks in via
          ``kupl_sdma_kv_block_swapin`` (mapping identical across layers).
        - a persistent slot-remapped index buffer
          (``long_context_hbm_indices``, graph input) consumed by the sparse
          flash MLA kernel, which reads the HBM swap buffer.
        - the remapped ``hbw_cache_loc`` for writing this step's new K/V
          into HBM. LC keeps the FULL batch (token_row_start = 0), so the
          write slice is all token rows. Rows OUTSIDE the real new-token
          range (padding rows of a partially-real batch) are routed to the
          reserved safe block like the dense path (they carry garbage K/V
          and their dummy locs may alias a swapped-in block, e.g. block 0
          slot 0 which real sequences attend to). Real rows with loc = -1
          (foreign pages) keep -1: the write kernel skips loc < 0 rows.

        The DDR write path (``out_cache_loc`` via set_kv_buffer_2_sdma /
        set_kv_buffer_2 on the DDR buffer) is untouched: DDR stays
        authoritative, exactly like the dense block-wise decode path.
        """
        swap_mgr = self.swap_mgr
        page_size = metadata.page_size
        indices = metadata.long_context_indices
        fill_len = metadata.long_context_fill_len
        max_blocks_on_package = swap_mgr.max_blocks_on_package
        device = indices.device

        # Valid slots: the fill_len prefix of the first seqlen_q rows (the
        # rows this step's kernel actually scans). Stale entries beyond the
        # fill, and stale rows after a mode switch, are never read.
        with pp_span("lc_block_set"):
            topk = indices.shape[-1]
            valid_mask = torch.arange(topk, device=device) < fill_len[
                :, :seqlen_q
            ].unsqueeze(-1)
            valid_slots = indices[:, :seqlen_q, :][valid_mask]
            valid_slots = valid_slots[valid_slots >= 0]

            loc = forward_batch.out_cache_loc
            # Real new-token rows of this rank. LC keeps the FULL batch
            # (token_slice_start = 0, batchsize_per_tp = B), so the existing
            # helper yields the mode-correct range for DECODE (B rows),
            # TARGET_VERIFY (B * draft_tokens rows, capped by the real token
            # count) and DRAFT_EXTEND (cumsum of the padded per-sequence
            # accepted counts).
            real_start, real_end = self._blockwise_real_new_token_range(
                forward_batch
            )
            real_loc_all = loc[real_start:real_end]
            real_loc = real_loc_all[real_loc_all >= 0]
            pool_slots = torch.cat([valid_slots, real_loc])

            blocks = torch.cat(
                [
                    pool_slots // page_size,
                    torch.zeros(1, dtype=pool_slots.dtype, device=device),
                ]
            )
            unique_blocks = torch.unique(blocks)

            num_unique = int(unique_blocks.shape[0])
            if num_unique > max_blocks_on_package:
                raise RuntimeError(
                    f"LC block-wise swap: needed {num_unique} local blocks but "
                    f"HBW buffer only holds {max_blocks_on_package}. "
                    f"Increase SGLANG_KUNPENG_SWAP_MAX_KV_BLOCKS."
                )

            ddr_block_ids = unique_blocks.to(torch.int32)
            hbw_block_ids = torch.arange(
                num_unique, dtype=torch.int32, device=device
            )
            max_ddr_block = int(unique_blocks.max().item())
            ddr_to_hbw = torch.full(
                (max_ddr_block + 1,), -1, dtype=torch.int32, device=device
            )
            ddr_to_hbw[ddr_block_ids] = hbw_block_ids

        # Slot-level remap table: DDR flat slot -> HBM flat position
        # (hbm_block * page_size + offset). Slots whose block is not in this
        # step's set remap to a negative value (never read: the kernel scans
        # only the fill_len prefix, whose slots are all in the set).
        with pp_span("lc_slot_map_build"):
            max_slot = (
                int(pool_slots.max().item())
                if pool_slots.numel() > 0
                else page_size - 1
            )
            slots_range = torch.arange(max_slot + 1, device=device)
            hbw_of_block = ddr_to_hbw[slots_range // page_size]
            slot_map = hbw_of_block * page_size + (slots_range % page_size)
            slot_map[hbw_of_block < 0] = -1

        # Remapped index buffer (persistent fixed-shape, graph input). The
        # DDR-space ``long_context_indices`` stays the source of truth for
        # the incremental row maintenance.
        with pp_span("lc_hbm_remap"):
            hbm_indices = metadata.long_context_hbm_indices
            if hbm_indices is None or hbm_indices.shape != indices.shape:
                hbm_indices = torch.full_like(indices, -1)
                metadata.long_context_hbm_indices = hbm_indices
            remapped = slot_map[indices.clamp(0, max_slot)]
            remapped[indices < 0] = -1
            hbm_indices.copy_(remapped)

        # Remapped write positions for this step's new K/V (HBM flat
        # positions). Default to the reserved safe block (never read by
        # attention); real rows get their slot-mapped position, foreign rows
        # (loc = -1) keep -1 so the write kernel skips them.
        with pp_span("lc_write_loc"):
            safe_block_pos = (max_blocks_on_package - 1) * page_size
            hbw_cache_loc = torch.full(
                (loc.shape[0],), safe_block_pos, dtype=torch.int64, device=device
            )
            real_rows = slot_map[loc[real_start:real_end].clamp(0, max_slot)].to(
                torch.int64
            )
            real_rows[loc[real_start:real_end] < 0] = -1
            hbw_cache_loc[real_start:real_end] = real_rows

        with pp_span("lc_swap_register"):
            swap_mgr.set_blockwise_block_ids(
                ddr_block_ids,
                hbw_block_ids,
                page_size,
                ddr_to_hbw,
                None,  # remapped block_table: the LC sparse kernel is index-driven
                real_loc // page_size,
                real_loc % page_size,
            )
            swap_mgr.set_blockwise_swap_cache_loc(hbw_cache_loc, 0)

    def _blockwise_token_row_slice(
        self, forward_batch: ForwardBatch
    ) -> Tuple[int, int]:
        """Return the [start, end) row range of out_cache_loc / k_nope / k_pe
        that this rank's HBM write covers for this forward step.

        The returned range must have a FIXED length for every step that shares
        a graph (same forward mode + padded token count + batch size), because
        the graph capture bakes the k_nope[start:end] slice shape in; a
        variable-length slice crashes at replay ("k_nope/k_pe and loc token
        count mismatch").

        - TARGET_VERIFY / DECODE: each sequence contributes a fixed number of
          rows (draft_token_num / 1), and the MLA all2all scatters whole
          sequences, so the rank's share is a fixed sequence-aligned range.
        - DRAFT_EXTEND: the per-sequence row counts (num_accepted_tokens) vary
          and the batch is padded to a fixed aligned token count; the real rows
          of a rank are NOT aligned with the padded per-rank shares (see
          ``_blockwise_real_new_token_range``).  The write therefore covers the
          FULL padded range (fixed length); rows that do not belong to this
          rank are routed away in :meth:`_init_blockwise_swap_metadata`.

        Returns:
            (start_row, end_row): half-open row range into the flat token
            tensors (out_cache_loc, k_nope, k_pe).
        """
        ts = self.forward_metadata.token_slice_start
        bpt = self.forward_metadata.batchsize_per_tp
        mode = forward_batch.forward_mode
        if mode.is_draft_extend() or mode == ForwardMode.EXTEND:
            # Full padded range: fixed per (mode, padded token count, bs).
            return 0, forward_batch.input_ids.shape[0]
        num = 1 if mode.is_decode() else self.speculative_num_draft_tokens
        return ts * num, (ts + bpt) * num

    def _blockwise_real_new_token_range(
        self, forward_batch: ForwardBatch
    ) -> Tuple[int, int]:
        """Return the [rs, re) flat row range of the REAL new tokens that
        belong to this rank (the rows whose K/V must be written to HBM at
        their remapped slots).

        - TARGET_VERIFY / DECODE: the rank's sequence-aligned share, capped by
          the real (unpadded) token count so padding rows of a partially-real
          rank are not treated as its own.
        - DRAFT_EXTEND: cumulative sum of the (padded) per-sequence accepted
          counts over the rank's sequences.

        Returns:
            (rs, re): half-open range into the flat (unpadded) token rows.
        """
        ts = self.forward_metadata.token_slice_start
        bpt = self.forward_metadata.batchsize_per_tp
        mode = forward_batch.forward_mode
        if mode.is_draft_extend():
            # Per-rank real rows via cumulative sum over the (padded)
            # per-sequence accepted counts; exact for both tp=1 and tp>1.
            ext = forward_batch.extend_seq_lens
            start = int(ext[:ts].sum().item()) if ts > 0 else 0
            end = int(ext[: ts + bpt].sum().item())
            return start, end
        if mode == ForwardMode.EXTEND:
            real_total = getattr(forward_batch, "num_token_non_padded", None)
            if real_total is not None:
                return 0, int(real_total.item())
            return 0, forward_batch.out_cache_loc.shape[0]
        num = 1 if mode.is_decode() else self.speculative_num_draft_tokens
        start = ts * num
        end = (ts + bpt) * num
        real_total = getattr(forward_batch, "num_token_non_padded", None)
        if real_total is not None:
            end = min(end, int(real_total.item()))
        return start, end

    def _init_index_k_blockwise_map(
        self,
        metadata: KunpengCpuMetadata,
        forward_batch: ForwardBatch,
    ) -> None:
        """Build the per-step DDR->HBM index-K page map for block-wise swap.

        The index-K pool is one flat slot space shared by every full layer, so
        the indexer block table already holds every DDR page the scorer reads
        (its padding columns resolve to page 0). Union the new-token pages
        (``out_cache_loc`` over the UNSLICED batch, ``-1`` filtered) so this
        step's HBM double-write always lands on a swapped-in page, then publish
        the compacted map to the swap manager.

        With a private index-K shard (SGLANG_KUNPENG_INDEXER_SLICE_GROUP>1) the
        DDR pool only holds this rank's 1/N of the rows, addressed by LOCAL page
        id (``phys // N``). The map is therefore built in that LOCAL page space:
        the owned columns of the LOCAL block table plus the local pages of the
        new-token slots this rank owns. The swap manager is coordinate-agnostic
        (it DMAs ``ddr_block_ids`` out of whatever buffer it is handed and both
        mirrors are sized from the shard), so nothing downstream changes.
        """
        swap_mgr = self.swap_mgr
        sharded = is_slice_enabled()
        if swap_mgr.enable_swap_index_k_cp and not sharded:
            # CP publishes its own per-rank gather plan; the whole-batch
            # block-wise map must not overwrite it. (CP is disabled on a
            # private shard, so there the block-wise map MUST be built.)
            return
        if not swap_mgr.enable_swap_index_k_blockwise:
            return
        page_size = metadata.page_size
        device = metadata.indexer_block_table.device

        new_loc = forward_batch.out_cache_loc
        new_loc = new_loc[new_loc >= 0]
        if sharded:
            group = get_slice_group()
            rank = slice_group_rank(self.model_runner)
            pos_pages = metadata.indexer_page_shard_pos_pages
            local_table = metadata.indexer_block_table_local
            if pos_pages is None or local_table is None:
                raise RuntimeError(
                    "index-K block-wise swap on a private shard needs the local "
                    "page tables; build_shard_tables must run before "
                    "_init_index_k_blockwise_map"
                )
            # Only the OWNED columns are real: a padding column carries the
            # (1 << 30) + l sentinel in pos_pages and a dummy local page 0,
            # which must never enter the swap set on its own.
            owned_cols = pos_pages < SHARD_PAD_PAGE
            table_blocks = torch.unique(local_table[owned_cols])
            if new_loc.numel():
                # Same bijection as index_k_shard_write_locs_kunpeng:
                #   owner     = (slot // page) % N
                #   local_row = (slot // (N * page)) * page + slot % page
                slots = new_loc.to(torch.int64)
                keep = (slots // page_size) % group == rank
                local_rows = (
                    (slots // (group * page_size)) * page_size + slots % page_size
                )
                new_blocks = torch.unique(
                    (local_rows[keep] // page_size).to(torch.int32)
                )
            else:
                new_blocks = torch.empty(0, dtype=torch.int32, device=device)
        else:
            table_blocks = torch.unique(metadata.indexer_block_table)
            if new_loc.numel():
                new_blocks = torch.unique((new_loc // page_size).to(torch.int32))
            else:
                new_blocks = torch.empty(0, dtype=torch.int32, device=device)
        unique_blocks = torch.unique(torch.cat([table_blocks, new_blocks]))

        num_unique = int(unique_blocks.shape[0])
        if num_unique == 0:
            # Degenerate step (all-padding batch mirror / every block table
            # row <= 0 / every out_cache_loc slot -1): nothing is scored and
            # nothing is written, so this step must not swap index-K at all.
            # Leave the map unset (it was reset at forward entry) so every
            # consumer takes the whole-layer / DDR path: `unique_blocks.max()`
            # below would raise on an empty tensor, and an empty-but-published
            # map would claim block-wise is active and then index the scorer's
            # page table with an empty DDR->HBM table.
            return
        # SDMA event budget: block-wise swap consumes one event per page (two
        # with fp8 index-K, which also DMAs the ue8m0 scale bytes) and two
        # ping-pong mirrors stay in flight. The cap from the swap manager
        # already accounts for that multiplier. Past the per-layer page cap the
        # driver cannot serve that many events (kupl_memcpy_async -> -1), so
        # this step skips the block-wise map and falls back to a whole-layer
        # swap of the same full-pool-sized mirrors. The map was reset at forward
        # entry, so leaving it unset routes every consumer to the whole-layer
        # path; the original DDR indexer table (no _hbm remap) stays in use.
        max_blocks = swap_mgr.index_k_blockwise_max_blocks()
        if not swap_mgr.index_k_blockwise_supported(num_unique):
            if not getattr(self, "_index_k_whole_layer_fallback", False):
                logger.warning(
                    "index-K block-wise swap needs %d pages (> limit %d); "
                    "falling back to whole-layer index-K swap for this step.",
                    num_unique,
                    max_blocks,
                )
            self._index_k_whole_layer_fallback = True
            return
        if getattr(self, "_index_k_whole_layer_fallback", False):
            logger.info(
                "index-K block-wise swap resumed (pages=%d <= limit %d).",
                num_unique,
                max_blocks,
            )
            self._index_k_whole_layer_fallback = False
        # Mirrors are full-pool sized, so this is an upper bound on the page
        # set. Raises clearly if init_index_k_buffer was never called.
        capacity = swap_mgr.index_k_hbm_capacity_pages(page_size)
        if num_unique > capacity:
            raise RuntimeError(
                f"index-K block-wise swap: needed {num_unique} pages but one "
                f"HBM mirror only holds {capacity} pages (sized from the full "
                "DDR index-K pool); the page set must be a subset of that pool."
            )

        ddr_block_ids = unique_blocks.to(torch.int32)
        hbw_block_ids = torch.arange(
            num_unique, dtype=torch.int32, device=device
        )
        max_ddr_block = int(unique_blocks.max().item())
        ddr_to_hbw = torch.full(
            (max_ddr_block + 1,), -1, dtype=torch.int32, device=device
        )
        ddr_to_hbw[ddr_block_ids] = hbw_block_ids
        swap_mgr.set_index_k_blockwise_map(
            ddr_block_ids, hbw_block_ids, ddr_to_hbw, page_size
        )
        # Remap the new-token write positions once per step (outside graph
        # capture) so the in-graph index-K store consumes a fixed tensor.
        if sharded:
            # The pool's store path owner-filters `loc` to the LOCAL row before
            # asking for the HBM loc, so the compacted positions are derived
            # from the local row too. Foreign / padding rows stay -1 and are
            # skipped by the store kernel.
            slots = forward_batch.out_cache_loc.to(torch.int64)
            keep = (slots >= 0) & ((slots // page_size) % group == rank)
            local_loc = torch.where(
                keep,
                (slots // (group * page_size)) * page_size + slots % page_size,
                torch.full_like(slots, -1),
            )
            swap_mgr.set_index_k_blockwise_cache_loc(
                swap_mgr.remap_index_k_slots(local_loc)
            )
            # Persistent remapped LOCAL table: the SAME object is consumed by
            # the scoring kernel and registered as a graph input. Padding
            # columns would remap to -1 (their dummy local page 0 is usually
            # not in this step's set); they are never read (the kernel rejects
            # them through pos_pages), so pin them to a safe page id.
            metadata.indexer_block_table_local_hbm = torch.where(
                owned_cols, ddr_to_hbw[local_table], 0
            )
        else:
            hbm_cache_loc = swap_mgr.remap_index_k_slots(forward_batch.out_cache_loc)
            swap_mgr.set_index_k_blockwise_cache_loc(hbm_cache_loc)
            # Persistent remapped table: the SAME object is consumed by the
            # scoring kernel and registered as a graph input.
            metadata.indexer_block_table_hbm = ddr_to_hbw[metadata.indexer_block_table]

    def _init_index_k_cp_plan(
        self,
        metadata: KunpengCpuMetadata,
        forward_batch: ForwardBatch,
    ) -> None:
        """Build this step's cross-rank gather plan.

        Prefill, full-stream scoring and LC CP keep the legacy path by
        returning without a plan. An unserviceable plan raises: a silent
        per-rank fallback would deadlock the socket barrier.
        """
        swap_mgr = self.swap_mgr
        table = metadata.indexer_block_table
        pool = forward_batch.token_to_kv_pool
        if (
            not swap_mgr.enable_swap_index_k_cp
            # Private index-K sharding: CP plans against the global block space
            # of a shared pool, which a 1/N private shard does not have (the
            # shard window is not allocated there either).
            or is_slice_enabled()
            or self._lc_enabled
            or _DISABLE_INDEXER_SCORE_TP_SPLIT
            or table is None
            or table.numel() == 0
            or forward_batch.forward_mode.is_extend_without_speculative()
        ):
            return

        page_size = metadata.page_size
        cp_blocks = swap_mgr.cp_num_blocks()
        first_buf = next(
            (buf for buf in getattr(pool, "index_k_buffer", ()) if buf is not None),
            None,
        )
        if (
            first_buf is None
            or cp_blocks <= 0
            or int(first_buf.shape[0]) != cp_blocks * page_size
        ):
            return

        batch = int(getattr(metadata, "batchsize_per_tp", 0) or 0)
        seq_lo = int(getattr(metadata, "token_slice_start", 0) or 0)
        seq_hi = min(seq_lo + batch, table.shape[0])
        if batch <= 0 or seq_hi <= seq_lo:
            return
        out_loc = forward_batch.out_cache_loc
        seqlen_q = max(1, out_loc.numel() // int(table.shape[0]))
        loc_hi = min(seq_hi * seqlen_q, out_loc.numel())
        local_loc = out_loc[seq_lo * seqlen_q : loc_hi]
        local_loc = local_loc[local_loc >= 0]

        local_blocks = torch.unique(table[seq_lo:seq_hi].to(torch.int32))
        if local_loc.numel():
            local_blocks = torch.unique(
                torch.cat([local_blocks, (local_loc // page_size).to(torch.int32)])
            )
        if local_blocks.numel() == 0:
            swap_mgr.clear_index_k_cp_plan()
            return

        extent = int(table.max().item()) + 1
        if out_loc.numel():
            extent = max(extent, int(out_loc.max().item()) // page_size + 1)
        layout = build_cp_layout(
            local_blocks,
            num_blocks=cp_blocks,
            group_size=swap_mgr.cp_group_size(),
            max_runs=swap_mgr.index_k_cp_max_runs(),
            table_extent=extent,
        )
        if not layout.ok:
            raise RuntimeError(f"index-K CP gather plan: {layout.rejected_reason}")

        swap_mgr.set_index_k_cp_plan(pool, layout, page_size)
        metadata.indexer_block_table_hbm = layout.ddr_to_local[table]
        # Compacted write positions for this step's new tokens, built outside
        # capture exactly like the block-wise hbm_cache_loc.
        swap_mgr.set_index_k_cp_cache_loc(
            swap_mgr.remap_index_k_cp_slots(forward_batch.out_cache_loc)
        )
        write_loc = (
            swap_mgr.build_cp_owner_write_loc(
                forward_batch.out_cache_loc, page_size
            )
            if swap_mgr.enable_index_k_cp_owner_write
            else None
        )
        swap_mgr.set_index_k_cp_write_loc(write_loc)

    def _init_block_table(
        self,
        metadata: KunpengCpuMetadata,
        forward_batch: ForwardBatch,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        enable_blockwise: bool = False,
    ) -> None:
        """Build block_table for all tokens covered by *req_pool_indices*.

        ``req_pool_indices`` should cover ALL requests — both history
        continuations and newly added — so the block_table spans every
        token that will reside in the KV cache for this forward step.
        ``seq_lens`` should be the total sequence lengths after new tokens
        have been appended (i.e. forward_batch.seq_lens).

        When *enable_blockwise* is True, additionally computes the set of
        DDR blocks that must be swapped in (block_table blocks + new-token
        blocks) and derives the remapped block_table.
        """
        # Single fused C++ op (see kunpeng_attention.cpp): builds the
        # (batch, max_blocks) int32 table where column j of sequence b is
        # req_to_token[req, j*page] // page for j < ceil(seq_len/page) and 0
        # beyond (seq_len <= 0 rows stay all-zero). One op call replaces the
        # whole numpy/Python pipeline -- the remaining per-step cost is just
        # the torch dispatch (~10us) plus the parallel_for fill itself.
        metadata.block_table = torch.ops.sgl_kernel.build_block_table_kunpeng(
            forward_batch.req_to_token_pool.req_to_token,
            req_pool_indices,
            seq_lens,
            metadata.page_size,
        )

        if not enable_blockwise:
            return

        # ---- block-wise: compute DDR block set and remapped block_table ----
        page_size = metadata.page_size
        device = metadata.block_table.device
        max_blocks_on_package = self.swap_mgr.max_blocks_on_package

        # The dirty-block set must cover ONLY this rank's real new tokens (the
        # blocks it will write this step), so the swap-in stays minimal.  MTP
        # batches have more than one token row per sequence and DRAFT_EXTEND
        # batches are padded, so the slice must use the real flat token rows of
        # this rank (see _blockwise_real_new_token_range) — sequence indices or
        # the padded range would select foreign/padding rows.
        rs, re = self._blockwise_real_new_token_range(forward_batch)
        cache_loc = forward_batch.out_cache_loc[rs:re]
        ddr_block_of_new_tokens = cache_loc // page_size

        unique_table_blocks = torch.unique(metadata.block_table)
        unique_dirty_blocks = torch.unique(ddr_block_of_new_tokens)
        unique_ddr_blocks = torch.unique(
            torch.cat([unique_table_blocks, unique_dirty_blocks])
        )

        num_unique = unique_ddr_blocks.shape[0]
        if num_unique > max_blocks_on_package:
            raise RuntimeError(
                f"Block-wise swap: needed {num_unique} blocks but HBW buffer "
                f"only holds {max_blocks_on_package}. "
                f"Increase SGLANG_KUNPENG_SWAP_MAX_KV_BLOCKS."
            )

        ddr_block_ids = unique_ddr_blocks.to(torch.int32)
        hbw_block_ids = torch.arange(num_unique, dtype=torch.int32, device=device)

        max_ddr_block = int(unique_ddr_blocks.max().item())
        ddr_to_hbw = torch.full(
            (max_ddr_block + 1,), -1, dtype=torch.int32, device=device
        )
        ddr_to_hbw[ddr_block_ids] = hbw_block_ids

        remapped_block_table = ddr_to_hbw[metadata.block_table]

        self.swap_mgr.set_blockwise_block_ids(
            ddr_block_ids,
            hbw_block_ids,
            page_size,
            ddr_to_hbw,
            remapped_block_table,
            ddr_block_of_new_tokens,
            cache_loc % page_size,
        )

    def _init_blockwise_swap_metadata(
        self, metadata: KunpengCpuMetadata, forward_batch: ForwardBatch
    ) -> None:
        """Finalise block-wise swap metadata: remapped cache_loc.

        The DDR block set (``ddr_block_ids`` / ``hbw_block_ids`` /
        ``ddr_to_hbw`` / ``remapped_block_table`` / ``new-token blocks``)
        has already been computed and stored in the swap manager by
        :meth:`_init_block_table` (covering this rank's REAL new tokens).
        This method derives the remapped ``hbw_cache_loc`` over the WRITE
        slice (fixed length per graph key) and publishes it, together with
        the token-row start, to the swap manager.

        Rows of the write slice that are NOT this rank's real new tokens
        (DRAFT_EXTEND foreign/padding rows, or padding rows of a partially
        padded verify/decode rank) are routed to a reserved safe block at the
        end of the HBM buffer — they carry garbage K/V and must never land on
        a position the attention reads (e.g. block-0 slot-0, which every
        sequence attends to).
        """
        page_size = metadata.page_size
        ddr_to_hbw = self.swap_mgr._blockwise_ddr_to_hbw
        ddr_block_of_new_tokens = self.swap_mgr._blockwise_ddr_new_token_blocks
        offset_in_block = self.swap_mgr._blockwise_offset_in_block

        write_start, write_end = self._blockwise_token_row_slice(forward_batch)
        real_start, real_end = self._blockwise_real_new_token_range(forward_batch)

        # hbw positions for the write slice, defaulting to the safe block.
        safe_block = self.swap_mgr.max_blocks_on_package - 1
        n_write = write_end - write_start
        hbw_cache_loc = torch.full(
            (n_write,),
            safe_block * page_size,
            dtype=torch.int64,
            device=ddr_to_hbw.device,
        )

        # Real rows of this rank lie in [max(write_start, real_start) :
        # min(write_end, real_end)]; their new-token block/offset metadata was
        # computed over the real range [real_start : real_end], so index the
        # stored arrays by (row - real_start).
        lo = max(write_start, real_start)
        hi = min(write_end, real_end)
        if lo < hi:
            seg_start = lo - real_start
            seg_end = hi - real_start
            seg = (
                ddr_to_hbw[ddr_block_of_new_tokens[seg_start:seg_end]] * page_size
                + offset_in_block[seg_start:seg_end]
            )
            hbw_cache_loc[lo - write_start : hi - write_start] = seg

        if hi < write_end:
            # Some rows are routed to the safe block: it must not collide with
            # the blocks used by the swap-in (hbw ids 0..num_unique-1).
            num_unique = self.swap_mgr._blockwise_ddr_block_ids.shape[0]
            if num_unique + 1 > self.swap_mgr.max_blocks_on_package:
                raise RuntimeError(
                    "Block-wise swap: routing padding/foreign rows needs one "
                    "reserved HBM block but the package only holds "
                    f"{self.swap_mgr.max_blocks_on_package} blocks. "
                    "Increase SGLANG_KUNPENG_SWAP_MAX_KV_BLOCKS."
                )

        self.swap_mgr.set_blockwise_swap_cache_loc(
            hbw_cache_loc,
            write_start,
        )

    def _get_kv_buffer(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        k: torch.Tensor,
        v: torch.Tensor,
        cache_loc: torch.Tensor,
    ) -> torch.Tensor:

        return self.swap_mgr.get_kv_cache()

    def _forward_extend_kutacc(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ):
        """Kutacc flash_attention prefill path with dump support."""
        # --- cache ---
        cache_loc = forward_batch.out_cache_loc

        # --- reshape to 3D ---
        q_3d = kunpeng.contiguous_kunpeng(
            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        )
        k_3d = kunpeng.contiguous_kunpeng(
            k.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
        )
        v_3d = kunpeng.contiguous_kunpeng(
            v.view(-1, layer.tp_v_head_num, layer.v_head_dim)
        )

        softmax_scale = (
            layer.scaling
            if layer.scaling is not None
            else 1.0 / math.sqrt(layer.qk_head_dim)
        )

        o_3d = kutacc_mha(
            query=q_3d,
            key=k_3d,
            value=v_3d,
            softmax_scale=softmax_scale,
            extend_seq_lens=forward_batch.extend_seq_lens,
            is_causal=True,
        )

        return o_3d.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

    def _forward_mla_paged(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ):
        """Paged MLA attention core shared by decode / MTP / EXTEND.

        q must already be 4D (bs, seqlen_q, tp_q_head_num, head_dim); shaping
        and padding are done by the callers (or by the model for MTP
        draft-extend). Returns o as 4D
        (bs, seqlen_q, tp_q_head_num, v_head_dim).
        """
        if layer.is_cross_attention:
            cache_loc = forward_batch.encoder_out_cache_loc
        else:
            cache_loc = forward_batch.out_cache_loc

        meta = self.forward_metadata
        kv_buf = self._get_kv_buffer(layer, forward_batch, k, v, cache_loc)
        kvcache_paged = kv_buf[:, 0, :].reshape(-1, meta.page_size, kv_buf.shape[-1])

        softmax_scale = (
            layer.scaling
            if layer.scaling is not None
            else 1.0 / math.sqrt(layer.qk_head_dim)
        )
        extra_buffer = (
            kunpeng.alloc_buffer(meta.extra_bytes)
            if meta.extra_bytes > 0
            else torch.empty(0, dtype=torch.uint8, device=q.device)
        )
        block_table = self.swap_mgr.get_remapped_block_table()
        if block_table is None:
            block_table = meta.block_table

        o_padded, softmax_lse = kunpeng.flash_mla_dense_decode_kunpeng(
            q,
            kvcache_paged,
            block_table,
            meta.seq_lens,
            softmax_scale,
            not layer.is_cross_attention,
            extra_buffer,
            self._decode_meta,
            layer.v_head_dim,
        )

        return o_padded

    def _forward_mla_paged_cp(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ):
        """Sparse paged MLA over the local KV shard + O/LSE exchange
        (long-context decode CP, zero-copy).

        q is 4D (B, seqlen_q, num_heads_q*cp_size, head_dim) after the Q
        allgather in the model, in lh-major head order (head g = lh*cp + s).
        The sparse flash MLA writes O/LSE DIRECTLY into this rank's
        persistent SHM region (its flat output layout then IS the staged
        (rows, cp, ...) layout the kutacc read kernel expects); empty local
        shards are marked with LSE = +INFINITY; the exchange pure-reads the
        peers' regions.

        Returns (o_rows, lse_rows) of the EXCHANGED partials:
        o_rows (B*seqlen_q*Nh_local, cp_size, v_head_dim) bf16 and
        lse_rows (B*seqlen_q*Nh_local, cp_size) fp32; the model runs the
        online-softmax reduce over the cp dimension.
        """
        assert not layer.is_cross_attention, (
            "long-context decode CP does not support cross attention"
        )
        meta = self.forward_metadata
        b, seqlen_q, nh_all = q.shape[0], q.shape[1], q.shape[2]
        kv_buf = self._get_kv_buffer(
            layer, forward_batch, k, v, forward_batch.out_cache_loc
        )
        kvcache_paged = kv_buf[:, 0, :].reshape(
            -1, meta.page_size, kv_buf.shape[-1]
        )

        softmax_scale = (
            layer.scaling
            if layer.scaling is not None
            else 1.0 / math.sqrt(layer.qk_head_dim)
        )
        extra_buffer = (
            kunpeng.alloc_buffer(meta.extra_bytes)
            if meta.extra_bytes > 0
            else torch.empty(0, dtype=torch.uint8, device=q.device)
        )

        # Persistent region views (stable SHM pointers, fetched once at
        # backend construction; sliced/viewed per step).
        o_base, lse_base = self._lc_stage_base
        o_view = o_base[: b * seqlen_q].view(b, seqlen_q, nh_all, -1)
        lse_view = lse_base[: b * seqlen_q].view(b, seqlen_q, nh_all)

        # The persistent indices buffer has speculative_num_draft_tokens rows
        # (fixed graph-input shape), but the kernel requires indices.shape[1]
        # == this step's seqlen_q; slice the filled leading rows. Decode steps
        # (seqlen_q == 1) read row 0 only.
        # Direct-write form of the graph op: o_view/lse_view (the persistent
        # SHM region views) are the kernel's output buffers.
        # With block-wise KV swap the kernel reads the compacted HBM swap
        # buffer, so the indices must be the per-step remapped copy
        # (_init_lc_blockwise_metadata); without swap they are the DDR slots.
        lc_indices = meta.long_context_indices[:, :seqlen_q, :]
        if meta.long_context_hbm_indices is not None:
            lc_indices = meta.long_context_hbm_indices[:, :seqlen_q, :]
        kunpeng.flash_mla_sparse_decode_kunpeng(
            q,
            kvcache_paged,
            lc_indices,
            meta.long_context_topk_length,
            None,  # extra_kvcache (window set; unused by LC)
            None,  # extra_indices
            None,  # extra_topk_length
            None,  # attn_sink
            o_view,
            lse_view,
            softmax_scale,
            extra_buffer,
            self._decode_meta,
        )

        # Empty local shards (per-query-row KV count 0) contribute weight 0:
        # mark their staged LSE with +INFINITY before the exchange.
        real_topk_length = meta.long_context_real_topk_length
        if seqlen_q > 1:
            # One local-KV count per sequence; expand to one per query row.
            # Use the registered graph op: a plain torch repeat_interleave
            # allocates a NEW storage mid-capture that the graph engine does
            # not track.
            real_topk_length = kunpeng.repeat_interleave_kunpeng(
                real_topk_length, seqlen_q
            )
        kunpeng.lc_mark_empty_lse_kunpeng(lse_view, real_topk_length)

        # Zero-copy exchange: pure-read of the peers' staged regions.
        socket_group = get_socket_tp_group()
        cp_size = socket_group.world_size
        d = layer.v_head_dim
        rows = b * seqlen_q * (nh_all // cp_size)
        o_out = kunpeng.alloc_buffer(
            rows * cp_size * d, dtype=torch.bfloat16
        ).view(rows, cp_size, d)
        lse_out = kunpeng.alloc_buffer(
            rows * cp_size, dtype=torch.float32
        ).view(rows, cp_size)
        kunpeng.shm_mla_o_alltoall_long_context_kunpeng(o_out, lse_out)
        return o_out, lse_out

    def _forward_extend_mla_paged(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ):
        """MLA prefill with prefix: reshape q to (bs, max_ext_len, H, D)."""
        meta = self.forward_metadata
        q_heads = q.view(-1, layer.tp_q_head_num, q.shape[-1])
        q_4d = q_heads.view(
            meta.seq_lens.shape[0],
            self.speculative_num_draft_tokens,
            layer.tp_q_head_num,
            q_heads.shape[-1],
        )
        o_4d = self._forward_mla_paged(q_4d, k, v, layer, forward_batch)
        return o_4d.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def forward_extend_native(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ):

        if layer.qk_head_dim != layer.v_head_dim:
            o = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
        else:
            o = torch.empty_like(q)

        if layer.is_cross_attention:
            cache_loc = forward_batch.encoder_out_cache_loc
        else:
            cache_loc = forward_batch.out_cache_loc

        use_gqa = layer.tp_q_head_num != layer.tp_k_head_num

        q_ = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        o_ = o.view(-1, layer.tp_q_head_num, layer.v_head_dim)

        causal = True
        if layer.is_cross_attention or layer.attn_type == AttentionType.ENCODER_ONLY:
            causal = False

        k_ = k.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
        v_ = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)

        run_sdpa_forward_mha(
            q_,
            o_,
            k_,
            v_,
            forward_batch.extend_seq_lens,
            scaling=layer.scaling,
            enable_gqa=use_gqa,
            layer_id=layer.layer_id,
        )

        return o

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ):
        """Run forward on an attention layer.

        Kunpeng-specific dispatch, replacing the base-class default:

        - IDLE: no-op, matching base behaviour.
        - DECODE (single token per sequence): forward_decode.
        - MTP speculative modes: forward_target_verify (TARGET_VERIFY) and
          forward_draft_extend (DRAFT_EXTEND); both run the paged MLA path.
        - EXTEND: forward_extend.
        - Any other mode (MIXED, DRAFT_EXTEND_V2, PREBUILT, SPLIT_PREFILL,
          DLLM_EXTEND): raise, since it is not supported by this backend.
        """
        if forward_batch.forward_mode.is_idle():
            return q.new_empty(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
        elif forward_batch.forward_mode.is_decode():
            return self.forward_decode(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache=save_kv_cache,
                **kwargs,
            )
        elif forward_batch.forward_mode.is_target_verify():
            return self.forward_target_verify(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache=save_kv_cache,
                **kwargs,
            )
        elif forward_batch.forward_mode.is_draft_extend():
            return self.forward_draft_extend(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache=save_kv_cache,
                **kwargs,
            )
        elif forward_batch.forward_mode == ForwardMode.EXTEND:
            return self.forward_extend(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache=save_kv_cache,
                **kwargs,
            )
        else:
            raise ValueError(
                f"Unsupported forward mode {forward_batch.forward_mode} for "
                "Kunpeng CPU attention backend"
            )

    def forward_target_verify(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = False,
        topk_indices: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """MTP target-verify forward via the sparse (DSA) or paged MLA path.

        q has a fixed shape (sum_seq_len == bs * speculative_num_draft_tokens);
        it is reshaped here to (bs, speculative_num_draft_tokens, H, D).
        With DSA topk_indices (full-batch [B, n, topk] from the indexer) the
        sparse flash MLA kernel runs over the selected tokens; without it the
        dense paged MLA path (one-time warning).
        """
        self.swap_mgr.get_kv_cache()

        meta = self.forward_metadata
        q_heads = q.view(-1, layer.tp_q_head_num, q.shape[-1])
        q_4d = q_heads.view(
            meta.seq_lens.shape[0],
            self.speculative_num_draft_tokens,
            layer.tp_q_head_num,
            q_heads.shape[-1],
        )
        if self._lc_enabled:
            # Long-context decode CP: sparse paged MLA over the local KV
            # shard, then the zero-copy O/LSE exchange (flash MLA direct-write
            # into the persistent SHM regions + pure-read of the peers').
            # The model runs the online-softmax reduce over the cp dimension.
            return self._forward_mla_paged_cp(q_4d, k, v, layer, forward_batch)
        if topk_indices is not None:
            # DSA (NSA): sparse flash MLA over the indexer-selected tokens
            # (n query rows per sequence, causal windows encoded in the
            # per-row indices).
            return self._forward_mla_sparse_paged(
                q_4d, k, v, layer, forward_batch, topk_indices, attn_sink=sinks
            )
        if self._nsa_enabled and not self._nsa_dense_fallback_warned:
            logger.warning(
                "DSA model TARGET_VERIFY WITHOUT topk_indices (indexer not "
                "available?); falling back to dense paged MLA"
            )
            self._nsa_dense_fallback_warned = True
        return self._forward_mla_paged(q_4d, k, v, layer, forward_batch)

    def forward_draft_extend(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = False,
        topk_indices: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """MTP draft-extend forward via the sparse (DSA) or paged MLA path.

        q is already left-padded by the model (forward_absorb_core_kunpeng) to
        (bs, speculative_num_draft_tokens, H, D); the unpad happens there too,
        so this only runs the attention kernel. Padding rows carry the LC
        dummy index pattern; their outputs are discarded by the unpad.
        """
        self.swap_mgr.get_kv_cache()

        if self._lc_enabled:
            # Long-context decode CP: sparse paged MLA + zero-copy exchange;
            # the model runs the online-softmax reduce over the cp dimension.
            return self._forward_mla_paged_cp(q, k, v, layer, forward_batch)
        if topk_indices is not None:
            # DSA (NSA): sparse flash MLA over the indexer-selected tokens
            # (live rows right-aligned over the left padding).
            return self._forward_mla_sparse_paged(
                q, k, v, layer, forward_batch, topk_indices, attn_sink=sinks
            )
        if self._nsa_enabled and not self._nsa_dense_fallback_warned:
            logger.warning(
                "DSA model DRAFT_EXTEND WITHOUT topk_indices (indexer not "
                "available?); falling back to dense paged MLA"
            )
            self._nsa_dense_fallback_warned = True
        return self._forward_mla_paged(q, k, v, layer, forward_batch)

    def forward_extend(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=False,
        topk_indices: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
    ):

        self.swap_mgr.get_kv_cache()

        if q.dim() == 4:
            # DSA absorbed prefill: q is the flat (rows, 1, H, D) form.
            # Per-row slots come from metadata on the fake path; on the
            # real-indexer path the model passes the FULL flat top-k
            # (slot coords, [flat_rows, topk]) via topk_indices.
            if (
                forward_batch.forward_mode.is_extend_without_speculative()
                and self._nsa_enabled
                and not self._lc_enabled
            ):
                return self._forward_mla_sparse_flat(
                    q, k, v, layer, forward_batch, attn_sink=sinks,
                    topk_indices=topk_indices,
                )
            if topk_indices is not None:
                return self._forward_mla_sparse_paged(
                    q, k, v, layer, forward_batch, topk_indices, attn_sink=sinks
                )
            if self._nsa_enabled and not self._nsa_dense_fallback_warned:
                logger.warning(
                    "DSA model EXTEND WITHOUT topk_indices (indexer not "
                    "available?); falling back to dense paged MLA"
                )
                self._nsa_dense_fallback_warned = True
            return self._forward_mla_paged(q, k, v, layer, forward_batch)

        use_gqa = layer.tp_q_head_num != layer.tp_k_head_num
        is_cross_attn = layer.is_cross_attention
        is_encoder_only = layer.attn_type == AttentionType.ENCODER_ONLY
        head_dim_match = (
            layer.qk_head_dim == self.head_dim and layer.v_head_dim == self.head_dim_v
        )

        use_kutacc = (
            head_dim_match and not use_gqa and not is_cross_attn and not is_encoder_only
        )

        if use_kutacc:
            return self._forward_extend_kutacc(q, k, v, layer, forward_batch)
        else:
            return self.forward_extend_native(q, k, v, layer, forward_batch)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = False,
        topk_indices: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
    ):

        q_head_dim = q.shape[-1]
        q = q.reshape(-1, layer.tp_q_head_num * q_head_dim)
        q_ = q.view(-1, layer.tp_q_head_num, q_head_dim)

        if self._lc_enabled:
            # Long-context decode CP: sparse flash MLA over the local KV shard
            # + zero-copy O/LSE exchange; the model runs the online-softmax
            # reduce over the cp dimension.
            o_rows, lse_rows = self._forward_mla_paged_cp(
                q_.unsqueeze(1), k, v, layer, forward_batch
            )
            return o_rows, lse_rows

        if topk_indices is not None:
            o_4d = self._forward_mla_sparse_paged(
                q_.unsqueeze(1), k, v, layer, forward_batch, topk_indices,
                attn_sink=sinks,
            )
            return o_4d.view(q_.shape[0], -1)

        if self._nsa_enabled and not self._nsa_dense_fallback_warned:
            logger.warning(
                "DSA model decoding WITHOUT topk_indices (indexer not "
                "available?); falling back to dense paged MLA"
            )
            self._nsa_dense_fallback_warned = True

        o_4d = self._forward_mla_paged(q_.unsqueeze(1), k, v, layer, forward_batch)

        return o_4d.view(q_.shape[0], -1)

    def _forward_mla_sparse_flat(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        attn_sink: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
    ):
        """Flat absorbed prefill: decode-shaped (rows, 1, H, D) sparse
        call on this rank's slice of the flat row stream. Slots /
        topk_length come from metadata (fake path) or from the model-side
        real-indexer top-k (topk_indices: the FULL flat [flat_rows, topk]
        slot-coordinate output, sliced by absorbed_row_start / absorbed_rows).
        Returns o as (rows, 1, H, v_head_dim)."""
        meta = self.forward_metadata
        kv_buf = self._get_kv_buffer(
            layer, forward_batch, k, v, forward_batch.out_cache_loc
        )
        kvcache_paged = kv_buf[:, 0, :].reshape(-1, meta.page_size, kv_buf.shape[-1])

        b, sq, nh, _ = q.shape
        # All-padding slice: skip the kernel (segfaults on the degenerate
        # shape); the flag is part of the graph cache key.
        if meta.sparse_all_padding:
            o = kunpeng.alloc_buffer(
                b * sq * nh * layer.v_head_dim, dtype=torch.bfloat16
            ).view(b, sq, nh, layer.v_head_dim)
            kunpeng.zero_(o)
            return o

        if topk_indices is not None:
            if (
                getattr(meta, "absorbed_carry_slots", None) is not None
                and topk_indices is meta.absorbed_carry_raw
            ):
                # PP-carried topk: the window view was built before this capture
                # and registered as a graph input (input storages may not get new
                # views while capturing), so consume it as-is.
                slots = meta.absorbed_carry_slots
            else:
                # Real indexer: slice this rank's window out of the full flat
                # top-k (slot coords; -1 padded rows are trimmed by the kernel).
                r0, rows = meta.absorbed_row_start, meta.absorbed_rows
                slots = topk_indices[r0 : r0 + rows].view(
                    rows, 1, topk_indices.shape[-1]
                )
            topk_length = meta.absorbed_topk_length
        else:
            slots = meta.absorbed_slots
            topk_length = meta.absorbed_topk_length

        softmax_scale = (
            layer.scaling
            if layer.scaling is not None
            else 1.0 / math.sqrt(layer.qk_head_dim)
        )
        extra_buffer = (
            kunpeng.alloc_buffer(meta.extra_bytes)
            if meta.extra_bytes > 0
            else torch.empty(0, dtype=torch.uint8, device=q.device)
        )
        o = kunpeng.alloc_buffer(
            b * sq * nh * layer.v_head_dim, dtype=torch.bfloat16
        ).view(b, sq, nh, layer.v_head_dim)
        lse = kunpeng.alloc_buffer(b * sq * nh, dtype=torch.float32).view(b, sq, nh)
        kunpeng.flash_mla_sparse_decode_kunpeng(
            q,
            kvcache_paged,
            slots,
            topk_length,
            None,  # extra_kvcache (window set; indexer covers the window)
            None,  # extra_indices
            None,  # extra_topk_length
            attn_sink,
            o,
            lse,
            softmax_scale,
            extra_buffer,
            self._decode_meta,
        )
        return o

    def _forward_mla_sparse_paged(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        topk_indices: torch.Tensor,
        attn_sink: Optional[torch.Tensor] = None,
    ):
        """DSA (NSA) sparse attention via the sparse flash MLA kernel.

        q is 4D (Btp, seqlen_q, H, D): decode passes (Btp, 1, H, D) -- after
        the decode all2all H covers all heads of the socket group and Btp is
        this rank's batch slice; TARGET_VERIFY / DRAFT_EXTEND pass (Btp,
        speculative_num_draft_tokens, H, D) (draft-extend rows include the
        model's left padding).
        topk_indices is the FULL-batch indexer output ([B, topk] token
        positions for decode, [B, seqlen_q, topk] for the MTP modes; -1
        padding); metadata.token_slice_start selects this rank's sequence
        rows (0 without the all2all). attn_sink ([H] fp32, optional) is the
        per-head attention sink, matching the sparse prefill op's semantics.
        Returns o as 4D (Btp, seqlen_q, H, v_head_dim).
        """
        meta = self.forward_metadata
        kv_buf = self._get_kv_buffer(
            layer, forward_batch, k, v, forward_batch.out_cache_loc
        )
        kvcache_paged = kv_buf[:, 0, :].reshape(-1, meta.page_size, kv_buf.shape[-1])

        # topk positions -> flat KV slots, straight from req_to_token
        # (remapped HBM page table under block-wise swap).
        slots, topk_length = kunpeng.dsa_topk_slots_kunpeng(
            forward_batch.req_to_token_pool.req_to_token,
            meta.req_pool_indices,
            self.swap_mgr.get_remapped_block_table(),
            topk_indices,
            meta.seq_lens,
            meta.page_size,
            meta.token_slice_start,
        )

        b, sq, nh, _ = q.shape
        # All-padding slice (batch padding mirror): no real work -- the
        # outputs are dropped by the gather-side unpad -- and the kernel
        # segfaults on the degenerate shape. The flag is part of the graph
        # cache key; zero_ is a registered op, so replays re-zero.
        if meta.sparse_all_padding:
            o = kunpeng.alloc_buffer(
                b * sq * nh * layer.v_head_dim, dtype=torch.bfloat16
            ).view(b, sq, nh, layer.v_head_dim)
            kunpeng.zero_(o)
            return o
        sched_topk = meta.sparse_sched_topk_len
        # Not checked while capturing: registered ops do not execute at
        # capture time, so topk_length is dsa_topk_slots' shape-only
        # uninitialized output buffer and the comparison reads garbage.
        if (
            sched_topk is not None
            and not is_capturing()
            and not torch.equal(sched_topk, topk_length.to(sched_topk.dtype))
        ):
            # The sched planned tile ranges from its metadata-time topk_len
            # while the kernel reads the forward-time topk_length; a
            # mismatch leaves a phantom kv1 range on null extra_indices that
            # the release kernel dereferences. Fail loudly instead.
            raise RuntimeError(
                f"sparse sched/kernel topk mismatch rank="
                f"{get_socket_tp_group().rank_in_group} "
                f"mode={forward_batch.forward_mode.name} "
                f"sched={sched_topk.tolist()} kernel={topk_length.tolist()}"
            )
        softmax_scale = (
            layer.scaling
            if layer.scaling is not None
            else 1.0 / math.sqrt(layer.qk_head_dim)
        )
        extra_buffer = (
            kunpeng.alloc_buffer(meta.extra_bytes)
            if meta.extra_bytes > 0
            else torch.empty(0, dtype=torch.uint8, device=q.device)
        )
        o = kunpeng.alloc_buffer(
            b * sq * nh * layer.v_head_dim, dtype=torch.bfloat16
        ).view(b, sq, nh, layer.v_head_dim)
        lse = kunpeng.alloc_buffer(b * sq * nh, dtype=torch.float32).view(b, sq, nh)
        kunpeng.flash_mla_sparse_decode_kunpeng(
            q,
            kvcache_paged,
            slots,
            topk_length,
            None,  # extra_kvcache (window set; indexer covers the window)
            None,  # extra_indices
            None,  # extra_topk_length
            attn_sink,
            o,
            lse,
            softmax_scale,
            extra_buffer,
            self._decode_meta,
        )
        return o

    def support_triton(self):
        return False

    def get_cuda_graph_seq_len_fill_value(self):
        # 多节点prepare_mlp_sync会调用到；verify/draft-extend batch 每 seq 有
        # speculative_num_draft_tokens 行，seq_len 填充值需与其一致
        return self.speculative_num_draft_tokens
