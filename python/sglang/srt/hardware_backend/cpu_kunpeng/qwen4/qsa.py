"""Qwen4 CPU sparse attention, with explicit state and workspace ownership.

The model owns projection, main-Q RoPE and the DDR K/V pool.  This module owns
only QSA index preparation/selection and its small pending-key state.  Index
scoring uses the existing KuTACC BF16 SME wrapper, with one synthetic sequence
per query so visibility is floor((logical_position + 1) / compress_ratio).
"""

from __future__ import annotations

from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import native_path
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import os
import torch
from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import load_library, register_dispatch
from sglang.srt.graph import is_capturing, ops, register_op

Allocator = Callable[[tuple[int, ...], torch.dtype], torch.Tensor]


@lru_cache(None)
def register() -> None:
    # C++ KernelRegistrar installs the dispatch functions in the common
    # GraphOpRegistry.  These Python adapters record the direct-write calls;
    # every mutated tensor remains an explicit graph input, with no boxed op.
    for name in (
        "qwen4_put_real",
        "qwen4_qsa_project_window",
        "qwen4_qsa_prepare_window",
        "qwen4_topk_window",
        "qwen4_qsa_prepare",
        "qwen4_qsa_expand",
        "qwen4_qsa_attention_window",
        "qwen4_qsa_attention",
        "qwen4_qsa_attention_sme_qk",
        "qwen4_qsa_commit",
        "qwen4_qsa_snapshot",
    ):
        register_op(name, lambda *args: [], getattr(torch.ops.sgl_kernel, name))
    write = getattr(torch.ops.sgl_kernel, "qwen4_qsa_write_kv", None)
    if write is not None:
        register_op("qwen4_qsa_write_kv", lambda *args: [], write)


def _zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    return torch.zeros(shape, dtype=dtype, device="cpu")


@dataclass
class QSAState:
    raw: torch.Tensor
    rope: torch.Tensor
    lengths: torch.Tensor
    raw_checkpoints: torch.Tensor
    rope_checkpoints: torch.Tensor
    checkpoint_lengths: torch.Tensor

    @classmethod
    def allocate(
        cls,
        num_slots: int,
        *,
        ratio: int = 4,
        index_dim: int = 128,
        max_verify_steps: int = 4,
        allocator: Allocator = _zeros,
    ) -> "QSAState":
        # allocator belongs to the caller's existing HBW pool.  Checkpoints
        # include slot zero = pre-verify, then every processed input step.
        result = cls(
            allocator((num_slots, ratio, index_dim), torch.bfloat16),
            allocator((num_slots, ratio, 3), torch.int64),
            allocator((num_slots,), torch.int32),
            allocator((num_slots, max_verify_steps + 1, ratio, index_dim), torch.bfloat16),
            allocator((num_slots, max_verify_steps + 1, ratio, 3), torch.int64),
            allocator((num_slots, max_verify_steps + 1), torch.int32),
        )
        result.raw.zero_()
        result.rope.zero_()
        result.lengths.zero_()
        result.checkpoint_lengths.fill_(-1)
        return result

    def reset(self, state_slots: torch.Tensor) -> None:
        """Release/reuse a request slot; prefix hits must restore its state."""
        self.raw[state_slots] = 0
        self.rope[state_slots] = 0
        self.lengths[state_slots] = 0

    def commit(self, state_slots: torch.Tensor, processed_input_counts: torch.Tensor) -> None:
        """Commit 0..4 processed verifier inputs, including intermediate steps.

        This count is not the unadjusted number of accepted draft tokens:
        the caller must use the same processed-input convention as its KV and
        GDN commit.  Compressed entries beyond the committed logical length
        may remain as stale bytes; causal selection never reads them, and a
        subsequent completed group overwrites its mapped slot.
        """
        register()
        ops.qwen4_qsa_commit(
            state_slots,
            processed_input_counts,
            self.raw,
            self.rope,
            self.lengths,
            self.raw_checkpoints,
            self.rope_checkpoints,
            self.checkpoint_lengths,
        )

    def snapshot(self, state_slots: torch.Tensor) -> None:
        """Save the pre-chain state without allocations, for unconditional rollback.

        Draft KV is speculative until the Target hidden is available. The
        worker restores this snapshot even after an otherwise successful
        chain, then DRAFT_EXTEND rebuilds accepted rows with Target hidden.
        """
        register()
        ops.qwen4_qsa_snapshot(
            state_slots,
            self.raw,
            self.rope,
            self.lengths,
            self.raw_checkpoints,
            self.rope_checkpoints,
            self.checkpoint_lengths,
        )


@dataclass
class QSAWorkspace:
    query: torch.Tensor
    synthetic_tables: torch.Tensor
    compressed_lengths: torch.Tensor
    one: torch.Tensor
    head_weights: torch.Tensor
    block_indices: torch.Tensor
    selected_slots: torch.Tensor
    selected_counts: torch.Tensor
    index_scratch: torch.Tensor
    attention_scratch: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(
        cls,
        max_rows: int,
        max_context: int,
        *,
        index_heads: int = 4,
        index_dim: int = 128,
        local_q_heads: int = 1,
        value_dim: int = 256,
        ratio: int = 4,
        token_budget: int = 2048,
        page_size: int = 32,
        workers: int = 32,
        allocator: Allocator = _zeros,
        scratch_allocator: Allocator = _zeros,
    ) -> "QSAWorkspace":
        max_blocks = (max_context + ratio - 1) // ratio
        max_pages = (max_blocks + page_size - 1) // page_size
        head_weights = allocator((max_rows, index_heads), torch.bfloat16)
        head_weights.fill_(1)
        one = allocator((max_rows,), torch.int32)
        one.fill_(1)
        return cls(
            allocator((max_rows, index_heads, index_dim), torch.bfloat16),
            scratch_allocator((max_rows, max_pages), torch.int32),
            allocator((max_rows,), torch.int32),
            one,
            head_weights,
            allocator((max_rows, token_budget // ratio), torch.int32),
            allocator((max_rows, token_budget + ratio - 1), torch.int32),
            allocator((max_rows,), torch.int32),
            scratch_allocator(
                (
                    torch.ops.sgl_kernel.get_paged_mqa_logits_topk_workspace_size(
                        max_pages * page_size, workers
                    ),
                ),
                torch.uint8,
            ),
            allocator((workers, value_dim), torch.float32),
            allocator((max_rows, local_q_heads, value_dim), torch.bfloat16),
        )


@lru_cache(None)
def _register_window(path):
    lib = load_library(path)
    register_dispatch("q4_qsa_projection_window", lib.q4_qsa_project_dispatch)
    register_op("q4_qsa_projection_window", lambda *args: [])
    return lib


def index_projection(module, source, panels, layout, rank, world, workspace):
    from .linear import qsa_projection

    key = (4096, 2048, 1024)
    if (
        is_capturing()
        and world == 16
        and 0 <= rank < 16
        and not layout["verify"]
        and layout["req"].numel() == 1
        and layout["prefix"].numel() == 1
        and workspace.block_indices.shape[1] == 512
        and isinstance(source, tuple)
        and panels is not None
        and key in panels
        and tuple(source[0].shape) == (4096, 2048)
        and tuple(module.weight.shape) == (640, 2048)
        and tuple(getattr(module, "_cpu920f_w8a8_pack_plan", ()) or ()) == (40, 1024)
        and module.bias is None
        and not getattr(module, "gather_output", False)
    ):
        from sglang.srt.layers.quantization.modelslim.schemes.cpu920f_w8a8_dynamic import (
            CPU920FModelSlimW8A8Dynamic,
            validate_prequantized_activation,
            validate_readable_weight_scale,
        )

        if type(getattr(module, "scheme", None)) is CPU920FModelSlimW8A8Dynamic:
            register()
            _, sx = validate_prequantized_activation(source, 2048)
            sw = validate_readable_weight_scale(module, 640)
            scratch = ops.alloc_buffer(2 * 4096 * 640 + 1024, dtype=torch.bfloat16)
            out = ops.alloc_buffer(4096 * 640, dtype=torch.bfloat16).view(4096, 640)
            import os

            path = native_path()
            if path and layout["prefix"].dtype == torch.int32:
                mode = int(os.environ.get("KUTACC_Q4_QSA_PROJ_WINDOW_MODE", "0"))
                if 1 <= mode <= 6:
                    _register_window(path)
                    ops.q4_qsa_projection_window(
                        panels[key], module.weight, sw, sx, layout["prefix"], out, scratch, rank * 256, mode
                    )
                    return out
            ops.qwen4_qsa_project_window(
                panels[key], module.weight, sw, sx, layout["prefix"], out, scratch, rank * 256
            )
            return out
    return qsa_projection(module, source, panels)


def qsa_forward(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    index_qk: torch.Tensor,
    index_q_norm_weight: torch.Tensor,
    index_k_norm_weight: torch.Tensor,
    *,
    query_start_loc: torch.Tensor,
    req_indices: torch.Tensor,
    state_slots: torch.Tensor,
    prefix_lens: torch.Tensor,
    rope_positions: torch.Tensor,
    compressed_cache: torch.Tensor,
    compressed_page_tables: torch.Tensor,
    req_to_token: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    rope_axis_map: torch.Tensor,
    state: QSAState,
    workspace: QSAWorkspace,
    verify: bool = False,
    checkpoint_offset: int = 0,
    eps: float = 1e-6,
    ratio: int = 4,
    read_snapshot: bool = False,
    attention_tp_rank: int = 0,
    attention_tp_size: int = 1,
    target_verify: bool = False,
    draft_bucket: bool = False,
    tail=None,
) -> torch.Tensor:
    """Apply QSA to already-normalized/rotated main-Q and stored main-K/V.

    Metadata: query_start_loc I32[B+1], req_indices and state_slots I32[B],
    prefix_lens I32[B] (-1 only for scheduler padding), rope_positions
    I64[T,3].  Main pools are BF16[physical_slots,local_kv_heads,256].
    Index cache is BF16[physical_pages,page_size,128], with a separate
    I32[request_pool,max_pages] logical-to-physical compressed-page table.
    req_to_token is the ordinary I32 request-to-main-KV physical-slot table.
    Gemma weights are the raw checkpoint values (the native op adds one).
    For sequential Draft steps, set verify=True and checkpoint_offset to
    0, 1, 2... so later calls append checkpoints instead of replacing step zero.

    The caller registers state/cache buffers as fixed resources. Workspace
    tensors can be adopted by the existing graph planner or allocated from
    the backend's fixed workspace. There is no persistent per-layer HBW
    mirror. The optional EXTEND read snapshot uses graph-owned temporary
    storage, refreshed after producers on every replay and reusable after
    its last consumer.
    """
    rows = q.shape[0]
    register()
    pages = compressed_page_tables.shape[1]
    if rows > workspace.query.shape[0] or pages != workspace.synthetic_tables.shape[1]:
        raise ValueError("QSA metadata exceeds its declared workspace capacity")
    iq = workspace.query[:rows]
    tables = workspace.synthetic_tables[:rows]
    lengths = workspace.compressed_lengths[:rows]
    indices = workspace.block_indices[:rows]
    selected = workspace.selected_slots[:rows]
    counts = workspace.selected_counts[:rows]
    output = workspace.output[:rows]
    full_verify = (
        verify
        and target_verify
        and rows == workspace.attention_scratch.shape[0]
        and rows == 2 * attention_tp_size
    )
    shard_index = (
        tail is None
        and is_capturing()
        and attention_tp_size == 16
        and (rows > 128 or full_verify)
        and rows % attention_tp_size == 0
    )
    score_rows = rows // attention_tp_size if shard_index else -1
    score_start = attention_tp_rank * score_rows if shard_index else 0
    draft_window = (
        not target_verify and tail is None and (verify or draft_bucket)
        and os.getenv("SGLANG_KUNPENG_QWEN4_DRAFT_INDEX_TP") == "1"
    )
    if (
        ((target_verify and verify and os.getenv("SGLANG_KUNPENG_QWEN4_QSA_INDEX_TP") == "1")
         or draft_window)
        and not shard_index
        and is_capturing()
        and 0 < rows <= workspace.attention_scratch.shape[0]
        and (rows > 1 or (draft_window and verify and not target_verify
                          and os.getenv("SGLANG_KUNPENG_QWEN4_QSA_LOCAL_OUTPUT") == "1"))
        and 1 < attention_tp_size
        and 0 <= attention_tp_rank < attention_tp_size
    ):
        # The rank-major gather must end on a complete query window.
        # Surplus ranks repeat a valid window, discarded after the gather.
        window = (rows + attention_tp_size - 1) // attention_tp_size
        if rows % window == 0:
            shard_index = True
            score_rows = window
            score_start = (attention_tp_rank * window) % rows
    # Match index_projection and the native paired-row contract. A
    # storage tail is a second segment, even in a single-request batch.
    sliced = (
        shard_index and rows == 4096 and not verify and ratio == 4
        and indices.shape[1] == 512 and req_indices.numel() == 1
    )
    prepare_op = ops.qwen4_qsa_prepare_window if sliced else ops.qwen4_qsa_prepare
    extra_prepare = (score_start,) if sliced else ()
    prepare_op(
        index_qk,
        index_q_norm_weight,
        index_k_norm_weight,
        query_start_loc,
        req_indices,
        state_slots,
        prefix_lens,
        rope_positions,
        compressed_page_tables,
        compressed_cache,
        state.raw,
        state.rope,
        state.lengths,
        state.raw_checkpoints,
        state.rope_checkpoints,
        state.checkpoint_lengths,
        iq,
        tables,
        lengths,
        cos_sin_cache,
        rope_axis_map,
        eps,
        ratio,
        rope_axis_map.numel() * 2,
        verify,
        checkpoint_offset,
        *extra_prepare,
    )
    if tail is not None:
        # prepare consumed the original qsl/prefix and published every KV,
        # compressed key and partial group. Only narrow its read-side outputs.
        q, iq = tail.select(q), tail.select(iq)
        tables = tail.select(tables)
        lengths = ops.tensor_binary(tail.select(lengths), tail.active, 1)
        rows = tail.take.numel()
        query_start_loc, prefix_lens = tail.qsl, tail.prefix
        req_indices = req_indices[:rows]
        indices, selected = indices[:rows], selected[:rows]
        counts, output = counts[:rows], output[:rows]
    key_read, value_read, index_read = k_cache, v_cache, compressed_cache
    # SME packs K into private scratch itself. Keep only high-reuse V and IK snapshots.
    padded_keys = (k_cache.shape[0] + 1023) // 1024 * 1024
    sme_scratch_bytes = 1536 * padded_keys + 98368
    read_snapshot = (
        read_snapshot and rows > 128 and is_capturing() and sme_scratch_bytes <= 32 * 1024 * 1024
    )
    if read_snapshot:
        # These are regular graph intermediates, not persistent model buffers.
        # Finalize owns their HBW placement and reuses storage after last use.
        value_read = ops.alloc_buffer(v_cache.numel(), dtype=v_cache.dtype).view(v_cache.shape)
        index_read = ops.alloc_buffer(compressed_cache.numel(), dtype=compressed_cache.dtype).view(
            compressed_cache.shape
        )
        ops.copy_kunpeng(value_read, v_cache)
        ops.copy_kunpeng(index_read, compressed_cache)
    # The index projection is replicated. Share the selected positions only.
    # Keep split-KV, page order and TopK within each scored query unchanged.
    topk_op = ops.qwen4_topk_window if shard_index else ops.paged_mqa_logits_topk_kunpeng
    # The paired KuTACC implementation needs no extra per-window panel arena.
    # The queried workspace covers both token balance and split-KV metadata.
    local_output = (
        shard_index
        and is_capturing()
        and rows <= workspace.attention_scratch.shape[0]
        and 0 < score_rows <= rows
        and (target_verify or verify or draft_bucket)
        and os.getenv("SGLANG_KUNPENG_QWEN4_QSA_LOCAL_OUTPUT") == "1"
    )
    score_stride = 1
    if local_output:
        # Each synthetic sequence has one query. Retain its original logical
        # prefix, page map and position. Only rebase the view of the query axis.
        windows = rows // score_rows
        if rows % score_rows == 0 and attention_tp_size % windows == 0:
            score_stride = attention_tp_size // windows
        score_group, unused_lane = divmod(attention_tp_rank, score_stride)
        score_start = (score_group * score_rows) % rows
        segment = slice(score_start, score_start + score_rows)
        # Allocate graph-owned output directly, never promote fixed storage
        # to shared memory. The subsequent gather owns this storage's last use.
        local_indices = ops.alloc_buffer(
            score_rows * indices.shape[1], dtype=indices.dtype, alignment=64
        ).view(score_rows, indices.shape[1])
        # Only ranked windows wholly beyond the consumed prefix are discarded.
        # Keep the fixed collective, dtype, and every rank's KV preparation.
        if unused_lane or score_group * score_rows >= rows:
            ops.zero_(local_indices)
        else:
            topk_op(
                iq[segment],
                index_read,
                workspace.head_weights[segment],
                tables[segment],
                lengths[segment],
                workspace.one[segment],
                local_indices,
                workspace.index_scratch,
                indices.shape[1],
                1,
                1,
                0,
                score_rows,
            )
    else:
        topk_op(
            iq,
            index_read,
            workspace.head_weights[:rows],
            tables,
            lengths,
            workspace.one[:rows],
            indices,
            workspace.index_scratch,
            indices.shape[1],
            1,
            1 if rows <= workspace.attention_scratch.shape[0] else 0,
            score_start,
            score_rows,
        )
    if shard_index:
        if not local_output:
            # Never promote the fixed workspace to shared memory.
            local_indices = ops.contiguous_kunpeng(indices[score_start : score_start + score_rows])
        gathered = ops.shm_batched_allgather_kunpeng(
            local_indices.view(torch.bfloat16).view(1, -1), attention_tp_size
        )
        if score_stride > 1 and rows > score_rows:
            # The first rank of each group owns the next contiguous window.
            windows = gathered.view(torch.int32).view(attention_tp_size, -1)
            indices = ops.contiguous_kunpeng(windows[::score_stride]).view(rows, indices.shape[1])
        else:
            indices = gathered.view(torch.int32).view(-1, indices.shape[1])[:rows]
    paired = sliced
    ops.qwen4_qsa_expand(
        indices,
        query_start_loc,
        req_indices,
        prefix_lens,
        req_to_token,
        selected,
        counts,
        ratio,
        paired,
    )
    use_sme_qk = (
        is_capturing()
        and read_snapshot
        and rows > 128
        and tuple(q.shape[1:]) == (1, 256)
        and tuple(key_read.shape[1:]) == (1, 256)
        and tuple(value_read.shape[1:]) == (1, 256)
        and tuple(workspace.attention_scratch.shape) == (32, 256)
        and q.is_contiguous()
        and key_read.is_contiguous()
        and value_read.is_contiguous()
        and output.is_contiguous()
        and 0 < key_read.shape[0]
        and sme_scratch_bytes <= 32 * 1024 * 1024
    )
    if use_sme_qk:
        scratch = ops.alloc_buffer(sme_scratch_bytes, dtype=torch.uint8, alignment=64)
        ops.qwen4_qsa_attention_sme_qk(
            q,
            key_read,
            value_read,
            selected,
            counts,
            output,
            scratch,
            q.shape[-1] ** -0.5,
        )
    else:
        scratch = workspace.attention_scratch
        # Graph-private scratch for underoccupied speculative rows, never a persistent KV copy.
        if (
            is_capturing()
            and (
                verify
                or (draft_bucket and tail is None
                    and os.getenv("SGLANG_KUNPENG_QWEN4_DRAFT_COLUMNS") == "1")
            )
            and 0 < rows <= workspace.attention_scratch.shape[0] // 2
            # Two workers per query give each worker half of V but each
            # must still visit all slots. Let DIRECT own the entire row.
            and not (
                scratch.shape[0] // rows == 2
                and os.getenv("SGLANG_KUNPENG_QWEN4_QSA_DIRECT") == "2"
                and os.getenv("SGLANG_KUNPENG_QWEN4_QSA_TWO") == "1"
            )
            and tuple(q.shape[1:]) == (1, 256)
            and tuple(key_read.shape[1:]) == (1, 256)
            and key_read.shape == value_read.shape
        ):
            words = scratch.numel() + rows * (2 * selected.shape[1] + 1)
            if target_verify:
                from os import getenv

                if getenv("SGLANG_KUNPENG_QWEN4_QSA_COEFF") == "1":
                    # One FP32 maximum per worker. Only request this extension
                    # if the matching native QSA update is installed.
                    if hasattr(torch.ops.sgl_kernel, "qwen4_qsa_write_kv"):
                        words += scratch.shape[0]
            scratch = ops.alloc_buffer(words, dtype=torch.float32, alignment=64)
        # Only graph prefill gets a per-call HBW mirror. Keep the DDR cache
        # authoritative and let finalize reuse this storage between layers.
        if (
            is_capturing()
            and not verify
            and rows > 128
            and not read_snapshot
            and tuple(q.shape[1:]) == (1, 256)
            and tuple(key_read.shape[1:]) == (1, 256)
            and key_read.shape == value_read.shape
            and key_read.is_contiguous()
            and value_read.is_contiguous()
        ):
            pages64 = (key_read.shape[0] + 63) // 64
            # FP32 accumulators, BF16 K+V, then two I32 arrays for page selection.
            words = scratch.numel() + min(272 * 1024, max(16384, pages64 * 64)) * 256 + 2 * pages64
            scratch = ops.alloc_buffer(words, dtype=torch.float32, alignment=64)
        # Retain the original TopK order. Only its already-computed logical
        # indices are additionally consumed by the native attention kernel.
        use_window = sliced or (
            is_capturing() and not verify and not read_snapshot and rows > 128
            and req_indices.numel() == 1 and ratio == 4 and indices.shape[1] == 512
            and os.environ.get("SGLANG_KUNPENG_QWEN4_QSA_WAVE") == "1"
        )
        attn_op = ops.qwen4_qsa_attention_window if use_window else ops.qwen4_qsa_attention
        attn_op(
            q,
            key_read,
            value_read,
            selected,
            counts,
            output,
            scratch,
            q.shape[-1] ** -0.5,
            *((indices, paired) if use_window else ()),
        )
    return output
