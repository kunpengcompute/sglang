"""Kunpeng GQA/GDN metadata and persistent resources for the common graph runner."""
import logging
import os
import time

import torch
from sglang.srt.graph import is_capturing, ops
from sglang.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.backend import (
    QwenAttention, QwenGDNKernel, cast, contiguous, conv_decode, conv_prefill, gating,
    scatter, select, native_rope_cache, gqa_swap_manager,
)
from sglang.srt.hardware_backend.cpu_kunpeng.qwen import prefill_graph
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.capabilities import get_capabilities
from sglang.srt.utils.common import (
    is_kunpeng_extend_pad,
    kunpeng_extend_pad_step,
)


def padding_enabled() -> bool:
    return is_kunpeng_extend_pad()


def padded_tokens(tokens: int, cap: int = None) -> int:
    """Round ``tokens`` up to the EXTEND padding bucket.

    Step mode (``SGLANG_KUNPENG_EXTEND_PAD_STEP``) rounds to a multiple of
    that many tokens (step 75 -> 75, 150, 225); otherwise the historical
    power-of-two bucket is used. ``SGLANG_KUNPENG_EXTEND_PAD_MIN_TOKENS``
    optionally sets its smallest bucket. Counts above ``cap`` stay unchanged.
    """
    if not padding_enabled() or tokens <= 0:
        return tokens
    step = kunpeng_extend_pad_step()
    if step > 0:
        padded = (tokens + step - 1) // step * step
    else:
        minimum = int(os.environ.get("SGLANG_KUNPENG_EXTEND_PAD_MIN_TOKENS", "1"))
        if minimum <= 0 or minimum & (minimum - 1):
            raise ValueError("EXTEND_PAD_MIN_TOKENS must be a positive power of two")
        padded = max(minimum, 1 << (tokens - 1).bit_length())
    if cap is not None and padded > cap:
        return tokens
    return padded


def extend_pad_cap() -> int:
    """Largest token count a prefill graph of this backend can capture.

    The padding mechanism itself is model agnostic; only this ceiling is
    supplied by the model's declared prefill capability.
    """
    return get_capabilities().prefill_max_tokens


def pad_extend_tokens(fb, cap: int = None) -> None:
    """Grow an EXTEND batch's token rows to their padding bucket.

    The prefill graph is keyed by the exact token-row count, so without this
    every distinct prefill length captures its own graph. The bucket policy is
    either the step mode (``SGLANG_KUNPENG_EXTEND_PAD_STEP``) or the legacy
    power-of-two mode; see :func:`padded_tokens`.

    Only the token-shaped inputs are extended; request metadata
    (req_pool_indices/seq_lens/extend_*, mamba query_start_loc) keeps the real
    request count and the live token count travels in num_token_non_padded.

    Must be idempotent: every EXTEND metadata init calls it (an eager retry, a
    spec pass consuming the same batch, a graph replay after the eager entry),
    and an already-padded batch reports a row count above the live count.

    ForwardBatch.prepare_mlp_sync_batch also grows EXTEND token lists
    (bucketed/tp-aligned), but the CPU prefill graph is gated off whenever
    that method runs. Should the two ever coexist, the live-count check below
    keeps this pass a no-op on an upstream-padded batch instead of padding
    twice and overwriting num_token_non_padded with the larger upstream count.
    """
    if fb.forward_mode.name != "EXTEND" or not padding_enabled():
        return
    counts = fb.extend_seq_lens
    if counts is None or counts.numel() == 0:
        return
    real = int(fb.input_ids.shape[0])
    live = int(counts.sum())
    # sum(extend_seq_lens) is the live token count; input_ids carries it
    # exactly until someone pads the rows. A row count above the live count
    # means an upstream pass already padded this batch to a fixed shape, and a
    # count below it means inconsistent metadata; either way, do not bucket
    # again.
    if real != live:
        return
    padded = padded_tokens(real, cap=cap)
    # Exact-bucket and padded requests must expose the same Draft input
    # signature. Otherwise e.g. warming 128 rows still misses on 100 -> 128.
    fb.num_token_non_padded_cpu = live
    fb.num_token_non_padded = torch.tensor([live], dtype=torch.int32)
    if padded <= real:
        return
    extra = padded - real

    # Pure graph inputs; no kernel reads them for the padding rows.
    fb.input_ids = torch.cat([fb.input_ids, fb.input_ids.new_zeros(extra)])
    fb.positions = torch.cat([fb.positions, fb.positions.new_zeros(extra)])

    # Other per-token tensors are read by row (RoPE tables, multimodal
    # embeddings) or bound as dynamic graph inputs, so they must carry the same
    # row count as input_ids. Only live-sized ones grow: an upstream pass (the
    # target prefill handing its already-padded mm embeddings to the draft) may
    # have grown them to this bucket already.
    if fb.mrope_positions is not None and fb.mrope_positions.shape[1] == real:
        fb.mrope_positions = torch.cat(
            [
                fb.mrope_positions,
                fb.mrope_positions.new_zeros((fb.mrope_positions.shape[0], extra)),
            ],
            dim=1,
        )
    for name in ("input_embeds", "mm_input_embeds"):
        embeds = getattr(fb, name, None)
        if embeds is not None and embeds.shape[0] == real:
            setattr(
                fb,
                name,
                torch.cat([embeds, embeds.new_zeros((extra, embeds.shape[1]))]),
            )

    # Padding rows carry the -1 skip sentinel: set_kv_buffer_kunpeng stores
    # every row whose slot is non-negative, so repeating the last live slot
    # would let the padding rows' k/v overwrite that token's cache entry. -1
    # stays invisible to the validators (only the live prefix of
    # out_cache_loc is range/uniqueness-checked) and to the request's KV
    # release path, which reads the schedule batch's original tensor, never
    # this padded copy.
    fb.out_cache_loc = torch.cat(
        [fb.out_cache_loc, fb.out_cache_loc.new_full((extra,), -1)]
    )

    fb.extend_num_tokens = padded


logger = logging.getLogger(__name__)

if (
    os.environ.get("SGLANG_KUNPENG_EXTEND_POWER_2_PADDING", "0") == "1"
    and kunpeng_extend_pad_step() > 0
):
    logger.warning(
        "[Kunpeng ExtendPad] both power-of-two padding and step padding are "
        "enabled (SGLANG_KUNPENG_EXTEND_PAD_STEP=%d); step mode takes "
        "precedence and the power-of-two bucket is ignored.",
        kunpeng_extend_pad_step(),
    )


_GDN_PROBE_ENABLED = None


def _gdn_probe_enabled():
    # Phase 0 GDN attribution probe (env SGLANG_KUNPENG_GDN_PROBE=1, default
    # off): four-segment wall-clock timing around the per-layer GDN chain.
    # Image-request language prefills run eager (M-RoPE prefill positions are
    # excluded from graphs by design), so steady-state Python timing is
    # visible there. Pure time.perf_counter reads -- no torch ops, nothing
    # recorded into captured graphs, zero behavior change when disabled.
    global _GDN_PROBE_ENABLED
    if _GDN_PROBE_ENABLED is None:
        _GDN_PROBE_ENABLED = os.environ.get("SGLANG_KUNPENG_GDN_PROBE", "0") == "1"
    return _GDN_PROBE_ENABLED


def _logical_lm_head_mm(x, head, bias=None):
    """Logical-weight LM-head mm, valid for every M (bf16_lm_head's M1 contract)."""
    if bias is not None:
        raise ValueError("LM head expects bias=None")
    return ops.tensor_mm(x, head.weight)

class KunpengGQABackend(QwenAttention):
    def init_forward_metadata(self, fb):
        self.forward_metadata = None
        # Runs before the GDN half builds its metadata (HybridLinearAttnBackend
        # inits full then linear) and is also the whole backend for Qwen models
        # without linear layers. The attached MTP draft's EXTEND batch runs on
        # TorchNativeAttnBackend, which calls the same pad_extend_tokens, so the
        # target prefill and the draft prefill-extend land in one bucket.
        pad_extend_tokens(fb, cap=extend_pad_cap())
    def forward_extend(self, q, k, v, layer, fb, save_kv_cache=True, **kwargs):
        if fb.forward_mode.is_target_verify():
            # Verify reuses the extend entry point; the Qwen verify attention
            # (row-wise GQA over the speculative lengths) is the same path the
            # torch-native backend takes.
            return self.forward_verify(q, k, v, layer, fb, save_kv_cache)
        return prefill_graph.forward_attention(q, k, v, layer, fb, save_kv_cache)

class KunpengGDNBackend(GDNAttnBackend):
    def __init__(self, runner):
        super().__init__(runner)
        self.kernel_dispatcher.decode_kernel = QwenGDNKernel()
        self.kernel_dispatcher.extend_kernel = self.kernel_dispatcher.decode_kernel
        self.kernel_dispatcher.supports_packed_decode = False

    def _state(self, layer, fb):
        cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        return cache.conv[0], cache.temporal, self.forward_metadata.mamba_cache_indices, self.forward_metadata.query_start_loc

    def _split(self, layer, x):
        q, k, v = x.split((layer.q_dim, layer.k_dim, layer.v_dim), -1)
        return (q.view(1, x.shape[0], layer.num_q_heads, layer.head_q_dim),
                k.view(1, x.shape[0], layer.num_k_heads, layer.head_k_dim),
                v.view(1, x.shape[0], layer.num_v_heads, layer.head_v_dim))

    def forward_decode(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
        conv, state, indices, qsl = self._state(layer, forward_batch)
        x = conv_decode(mixed_qkv, conv, layer.conv_weights, layer.bias, layer.activation,
                        conv_state_indices=indices)
        q, k, v = self._split(layer, x)
        output = self.kernel_dispatcher.decode(q, k, v, a, b, A_log=layer.A_log, dt_bias=layer.dt_bias,
                                               ssm_states=state, cache_indices=indices, query_start_loc=qsl, post_conv_base=x)
        self._track_mamba_state_decode(forward_batch, conv, state, indices)
        return output

    def _forward_extend_multi_checkpoints(
        self, layer, fb, mixed_qkv, a, b, conv, state, indices, qsl
    ):
        initial = ops.tensor_scalar(fb.extend_prefix_lens, 0., 2)
        x = conv_prefill(mixed_qkv.transpose(0,1), layer.conv_weights, layer.bias, layer.activation,
                         conv, initial, indices, qsl, fb.extend_seq_lens_cpu).transpose(0,1)
        q, k, v = self._split(layer, x)
        g, beta = gating(layer.A_log, a, b, layer.dt_bias)
        plan = getattr(fb, "kunpeng_checkpoint_plan", None)
        if (
            plan is not None
            and mixed_qkv.is_contiguous()
            and prefill_graph.gdn_supported(q, k, v)
        ):
            # Conv snapshots, recurrence tracking and the post-chunk checkpoint
            # states all live in one record-only primitive, in eager as well.
            prefill_graph.register()
            q, k, v = contiguous(q), contiguous(k), contiguous(v)
            g, beta = contiguous(cast(g, torch.float32)), contiguous(
                cast(beta, torch.float32)
            )
            state_rows = select(state, indices)
            # QwenGDNKernel owns TL-vs-native selection for both normal and
            # multi-checkpoint extend; this layer supplies the plan and state.
            kernel = self.kernel_dispatcher.extend_kernel
            tilelang_multi = False
            if is_capturing():
                tilelang_multi = bool(kernel.prepare_multi_checkpoint(
                    q, k, v, g, beta, state_rows, qsl, plan.track_states,
                ))
            else:
                output = kernel.extend_multi_checkpoint(
                    q, k, v, g, beta, state_rows, qsl, plan.track_states,
                    plan.offsets, plan.tokens,
                )
                if output is not None:
                    # Conv snapshots are graph-plan/model integration, not
                    # part of the TileLang recurrence.
                    width = int(conv.shape[-1])
                    valid = plan.conv_start >= 0
                    if bool(valid.any()):
                        positions = (
                            plan.conv_start[valid].to(torch.int64).unsqueeze(1)
                            + torch.arange(
                                width, device=plan.conv_start.device,
                                dtype=torch.int64,
                            )
                        )
                        conv[plan.dst[valid].to(torch.int64)] = (
                            mixed_qkv[positions].transpose(1, 2)
                        )
                    scatter(state, indices, state_rows)
                    scatter(state, plan.dst, plan.track_states)
                    return output
            workspace = ops.alloc_buffer(
                prefill_graph.multi_checkpoint_workspace_numel(
                    q.shape[1], qsl.numel() - 1
                ),
                dtype=torch.float32,
            )
            output = ops.qwen_gdn_prefill_multi_checkpoint(
                q, k, v, g, beta, state_rows, qsl, workspace,
                mixed_qkv, conv, plan.dst, plan.conv_start, plan.track_states,
                plan.offsets, plan.tokens, prefill_graph.CHECKPOINT_GRAPH_GRAIN,
                # Keep the public graph-op name; tag the trace with the inner
                # implementation so profiles can separate TL from native.
                profile_name=(
                    "qwen_gdn_prefill_multi_checkpoint"
                    f"{'_tilelang' if tilelang_multi else ''}"
                    f"@M{q.shape[1]}"
                    f"xS{qsl.numel() - 1}"
                    f"xHQ{q.shape[2]}xHV{v.shape[2]}"
                    f"xDK{q.shape[3]}xDV{v.shape[3]}"
                ),
            )
            # Capture returns O plus the TileLang scratch outputs; eager
            # returns only O.  The caller needs the fresh output tensor.
            if isinstance(output, tuple):
                output = output[0]
            scatter(state, indices, state_rows)
            # Padding rows land in the reserved dummy slot.
            scatter(state, plan.dst, plan.track_states)
            return output
        return self._forward_extend_multi_checkpoints_eager(
            fb, mixed_qkv, conv, state, indices, qsl, q, k, v, g, beta
        )

    def _forward_extend_multi_checkpoints_eager(
        self, fb, mixed_qkv, conv, state, indices, qsl, q, k, v, g, beta
    ):
        offsets = fb.mamba_checkpoint_offsets.to(torch.int64)
        tokens = fb.mamba_checkpoint_tokens.to(torch.int64)
        dst_indices = fb.mamba_checkpoint_indices
        checkpoint_ids = torch.arange(tokens.numel(), device=tokens.device)
        row_ids = torch.searchsorted(offsets[1:], checkpoint_ids, right=True)

        conv_width = conv.shape[-1]
        starts = qsl.to(torch.int64)[row_ids] + tokens - conv_width
        positions = starts.unsqueeze(1) + torch.arange(
            conv_width, device=tokens.device, dtype=torch.int64
        )
        conv[dst_indices] = mixed_qkv[positions].transpose(1, 2)

        extend_lens = fb.extend_seq_lens.to(torch.int64)[row_ids]
        internal_mask = tokens < extend_lens
        internal_rows = internal_mask.nonzero(as_tuple=True)[0]
        h_track_buf = None
        internal_offsets = None
        internal_tokens = None
        if internal_rows.numel() > 0:
            internal_tokens = tokens[internal_rows].to(torch.int32)
            counts = torch.bincount(
                row_ids[internal_rows], minlength=offsets.numel() - 1
            ).to(torch.int32)
            internal_offsets = torch.cat(
                [
                    torch.zeros(1, dtype=torch.int32, device=tokens.device),
                    counts.cumsum(0).to(torch.int32),
                ]
            )
            h_track_buf = self._track_state_buffer(
                internal_rows.numel(), state.shape[1:]
            )

        output, updated, _ = self.kernel_dispatcher.extend(
            q, k, v, g, beta,
            ssm_states=state,
            cache_indices=indices,
            query_start_loc=qsl,
            track_state=h_track_buf,
            track_offsets=internal_offsets,
            track_tokens=internal_tokens,
        )
        scatter(state, indices, updated)

        if internal_rows.numel() > 0:
            state[dst_indices[internal_rows]] = h_track_buf.to(
                state.dtype, copy=False
            )
        final_rows = (~internal_mask).nonzero(as_tuple=True)[0]
        if final_rows.numel() > 0:
            state[dst_indices[final_rows]] = updated[
                row_ids[final_rows]
            ].to(state.dtype, copy=False)
        return output

    def forward_extend(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
        if forward_batch.forward_mode.is_target_verify():
            # Speculative verify has a different contract (per-step conv
            # checkpoints + the GDN verify recurrence, no extend metadata);
            # the base class already routes it to the Qwen native kernel.
            return super().forward_extend(layer, forward_batch, mixed_qkv, a, b, **kwargs)
        fb=forward_batch
        conv, state, indices, qsl = self._state(layer, fb)
        metadata = self.forward_metadata
        prefill_graph.validate_extend_metadata(qsl, indices, state.shape[0])
        if fb.mamba_checkpoint_offsets is not None:
            return self._forward_extend_multi_checkpoints(
                layer, fb, mixed_qkv, a, b, conv, state, indices, qsl
            )
        if metadata.has_mamba_track_mask:
            mixed_qkv_to_track = mixed_qkv.transpose(0, 1)[
                :, metadata.track_conv_indices
            ].transpose(0, 1)
            conv[metadata.conv_states_mask_indices] = mixed_qkv_to_track
        initial = ops.tensor_scalar(fb.extend_prefix_lens, 0., 2)
        probe = _gdn_probe_enabled()
        marks = [time.perf_counter()] if probe else None
        x = conv_prefill(mixed_qkv.transpose(0,1), layer.conv_weights, layer.bias, layer.activation,
                         conv, initial, indices, qsl, fb.extend_seq_lens_cpu, metadata_validated=True).transpose(0,1)
        if probe:
            marks.append(time.perf_counter())
        q, k, v = self._split(layer, x)
        g, beta = gating(layer.A_log, a, b, layer.dt_bias)
        if probe:
            marks.append(time.perf_counter())
        h_track_buf = None
        if metadata.has_mamba_track_mask and metadata.track_ssm_h_src.numel() > 0:
            h_track_buf = self._track_state_buffer(indices.shape[0], state.shape[1:])
        output, updated, _ = self.kernel_dispatcher.extend(
            q, k, v, g, beta,
            ssm_states=state,
            cache_indices=indices,
            query_start_loc=qsl,
            track_state=h_track_buf,
            track_chunk_idx=metadata.track_chunk_idx if h_track_buf is not None else None,
        )
        if probe:
            marks.append(time.perf_counter())
        scatter(state, indices, updated)
        if metadata.has_mamba_track_mask:
            self._track_mamba_state_extend(
                fb, None, state, metadata, h_track_buf=h_track_buf
            )
        if probe:
            marks.append(time.perf_counter())
            # mixed_qkv.shape[0] is plain tensor metadata: capture-safe (no
            # view of a graph input is created), unlike indexing qsl.
            print(
                f"[kunpeng-gdn-probe] layer={getattr(layer, 'layer_id', -1)} "
                f"m={mixed_qkv.shape[0]} seqs={qsl.numel() - 1} "
                f"conv={1e3 * (marks[1] - marks[0]):.3f}ms "
                f"gate={1e3 * (marks[2] - marks[1]):.3f}ms "
                f"scan={1e3 * (marks[3] - marks[2]):.3f}ms "
                f"scatter={1e3 * (marks[4] - marks[3]):.3f}ms",
                flush=True,
            )
        return output

class KunpengHybridBackend(HybridLinearAttnBackend):
    _kunpeng_explicit_graph = True
    forward_metadata = None
    # Verify slices registered index tables inside the graph; secondary views of
    # input storages must register as aliases during capture.
    capture_options = {"allow_input_aliases": True}

    def __init__(self, runner, full):
        self.runner=runner
        super().__init__(full, KunpengGDNBackend(runner), runner.mambaish_config.full_attention_layer_ids)
        resource_factory = getattr(runner.model, "get_kunpeng_prefill_resources", None)
        self.workspace = resource_factory() if resource_factory is not None else prefill_graph.resources()
        from sglang.srt.hardware_backend.cpu_kunpeng.bf16_lm_head import prepare
        if runner.pp_group.is_last_rank and not getattr(runner.model.lm_head, "_qwen4_fixed_pack", False):
            prepare(runner.model.lm_head, runner.kunpeng_runner.weight_hbw_pool)
        for module in runner.model.modules():
            conv = getattr(module, 'conv1d', None)
            attention = getattr(module, 'attn', None)
            if conv is not None and hasattr(attention, 'conv_weights'):
                attention.conv_weights = conv.weight.view(attention.conv_weights.shape)
            if hasattr(module,'q_norm') and getattr(module,'rotary_emb',None) is not None and not getattr(module, '_kunpeng_owns_rope', False):
                native_rope_cache(module)
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen.graph_provider import (
            reserve_vision_collectives,
        )
        reserve_vision_collectives(runner)
        # New backend resources exist before the first capture; refresh the common collector once.
        runner.kunpeng_runner.init_graph_capture()

    def init_forward_metadata(self, fb):
        super().init_forward_metadata(fb)
        metadata = self.linear_attn_backend.forward_metadata
        metadata.mamba_cache_indices = metadata.mamba_cache_indices.to(torch.int32)
        # The full-attention half already padded the batch; this pass is a no-op
        # there and only matters when the full backend is not a Kunpeng one.
        pad_extend_tokens(fb, cap=extend_pad_cap())

        fb.kunpeng_checkpoint_plan = None
        if getattr(fb, "mamba_checkpoint_offsets", None) is not None:
            cache = self.runner.req_to_token_pool.mamba_pool.mamba_cache
            # Only a fixed-shape replay has padded rows that need a parking slot.
            dummy = (
                self._dummy_checkpoint_slot()
                if prefill_graph.capture_enabled()
                else None
            )
            fb.kunpeng_checkpoint_plan = prefill_graph.prepare_checkpoint_plan(
                fb,
                metadata.query_start_loc,
                cache.conv[0].shape[-1],
                dummy,
                # cache.temporal is layer-major, so only the trailing dims are
                # the per-slot state that checkpoint rows snapshot.
                cache.temporal.shape[2:],
            )

    def _dummy_checkpoint_slot(self):
        # Static-shape replay scatters padded checkpoint rows somewhere harmless.
        # Slot 0 is the pool's permanently reserved padding row: it is never in
        # free_slots and never enters the radix tree, so the idle pool accounting
        # keeps balancing instead of reporting a one-slot leak.
        return 0

    def graph_unsupported_reason(self, fb, kwargs):
        # The per-step (non-fused) MTP verify fallback gathers and scatters the
        # recurrent conv/SSM state with plain ATen, which an explicit graph
        # cannot record; keep TARGET_VERIFY eager while the fused verify is off.
        if fb.forward_mode.is_target_verify():
            from sglang.srt.hardware_backend.cpu_kunpeng.qwen.speculative import (
                verify_fused_enabled,
            )

            if not verify_fused_enabled():
                return "verify_fused_disabled"
        return None

    def get_graph_inputs(self, fb):
        fb.input_ids=fb.input_ids.to(torch.int64)
        values=[fb.input_ids,fb.positions,fb.input_embeds,fb.mm_input_embeds,
                fb.mrope_positions,getattr(fb, "input_deepstack_embeds", None),
                fb.req_pool_indices,fb.seq_lens,fb.out_cache_loc,
                self.linear_attn_backend.forward_metadata.mamba_cache_indices,
                self.linear_attn_backend.forward_metadata.query_start_loc]
        if fb.forward_mode.is_extend():
            values.extend([fb.extend_seq_lens,fb.extend_prefix_lens,fb.extend_start_loc])
            plan = getattr(fb, "kunpeng_checkpoint_plan", None)
            if plan is not None:
                # Padded checkpoint metadata: shapes are fixed by the graph key,
                # values are bound per batch.
                values.extend([plan.offsets, plan.tokens, plan.dst, plan.conv_start])
        if fb.forward_mode.is_target_verify():
            # Verify row metadata is rebuilt outside the graph once per verify
            # and shared by every layer, so it is bound as a dynamic input.
            values.extend([getattr(fb.spec_info, "_kunpeng_verify_requests", None),
                           getattr(fb.spec_info, "_kunpeng_verify_lengths", None),
                           self.linear_attn_backend.verify_intermediate_state_indices])
        result=[];seen=set()
        for tensor in values:
            if tensor is not None and tensor.untyped_storage().data_ptr() not in seen:
                seen.add(tensor.untyped_storage().data_ptr());result.append(tensor)
        return result

    def get_graph_fixed_tensors(self, fb):
        pool=getattr(self.runner.token_to_kv_pool,'full_kv_pool',self.runner.token_to_kv_pool)
        state=self.runner.req_to_token_pool.mamba_pool.mamba_cache
        values=list(pool.k_buffer)+list(pool.v_buffer)+list(state.conv)+[state.temporal,
                    self.runner.req_to_token_pool.req_to_token]+list(self.workspace)
        if fb.forward_mode.is_target_verify() and hasattr(
            state, "intermediate_conv_window"
        ):
            # Speculative verify writes per-step conv/SSM checkpoints into these
            # persistent buffers; the index table that drives them is a dynamic
            # input (see get_graph_inputs).
            values.extend(state.intermediate_conv_window)
            values.append(state.intermediate_ssm)
        if fb.next_token_logits_buffer is not None:values.append(fb.next_token_logits_buffer)
        plan = getattr(fb, "kunpeng_checkpoint_plan", None)
        if plan is not None:
            # Tracking writes into a persistent buffer shared by all GDN layers.
            values.append(plan.track_states)
        swap = gqa_swap_manager()
        if swap is not None:
            values.extend(swap.gqa_kv_fixed_tensors(self.runner.token_to_kv_pool))
        return values

class KunpengVisionHybridBackend(HybridLinearAttnBackend):
    """Vision-enabled (non-explicit) Kunpeng runtime.

    The upstream rebuild routes the explicit runtime's GDN layers through
    KunpengGDNBackend, whose calling conventions match the rebuilt qwen
    backend ops. The non-explicit runtime used to dispatch the generic
    GDNAttnBackend forward with those ops swapped in, but the rebuild
    renamed conv_prefill's parameters, so the generic caller's keyword
    arguments no longer bind ("conv_prefill() got an unexpected keyword
    argument 'conv_states'"). Pair the same kunpeng GDN backend here
    WITHOUT the _kunpeng_explicit_graph marker, so the common graph runner
    keeps the graph-provider path (image decode graph admission). Rope
    caches and the prefill workspace come from the graph provider's bind,
    configure_modules wires the int8 consumers and dense projection hooks,
    and the unified loader's weight_loader copy semantics keep the
    build-time conv_weights view valid. The LM head, however, has no role
    declaration and no loader-side prepack, so this backend prepares it
    exactly like the explicit runtime (see _prepare_lm_head).
    """

    def __init__(self, runner, full):
        super().__init__(
            full,
            KunpengGDNBackend(runner),
            runner.mambaish_config.full_attention_layer_ids,
        )
        self._prepare_lm_head(runner)

    def _prepare_lm_head(self, runner):
        """Pack the LM head and route logits away from the raw-weight branch.

        The rebuild deleted logits_processor's _kunpeng_lm_head_role branch
        (old graph runner -> prepare_model_lm_head -> try_linear, with a
        logical-weight matmul fallback) and left exactly two wirings of the
        packed BF16 kernels: the explicit text-only wrapper sets
        lm_head._cpu_lm_head_apply, and the explicit backend packs the head
        in KunpengHybridBackend.__init__. Neither runs for the vision-
        enabled runtime, so every request fell into _compute_lm_head's
        generic _is_cpu_920f branch, which feeds the RAW lm_head.weight to
        bf16_packed_gemm_kunpeng. That kernel reads its B operand in
        bf16_gemm_pack tiles - every other packed-B caller prepacks first
        (bf16_lm_head.prepare/prepare_weight, prepare_dense, unquant.py's
        _kunpeng_bf16_weight_packed gate) - so logits were silently wrong
        for text AND image requests, and each M=1 decode/logits step was
        padded to 64 GEMM rows. Restore the explicit runtime's pairing:
        pack the head once (this backend is built after load_model, when
        weights are loaded) and route logits through bf16_lm_head.linear.
        If packing declines (non-32-task plan, HBW pool exhausted or
        disabled), keep the logical-weight mm for every M instead - the
        same M1 contract bf16_lm_head.linear itself uses.
        """
        head = getattr(runner.model, "lm_head", None)
        if head is None or not hasattr(head, "weight"):
            return
        from sglang.srt.hardware_backend.cpu_kunpeng.bf16_lm_head import (
            linear as packed_linear,
            prepare,
        )

        try:
            prepare(head, getattr(runner.kunpeng_runner, "weight_hbw_pool", None))
            head._cpu_lm_head_apply = packed_linear
        except Exception as exc:  # Any decline keeps logits correct.
            logger.warning(
                "Kunpeng vision runtime: packed LM head unavailable (%r); "
                "using the logical-weight mm for logits",
                exc,
            )
            head._cpu_lm_head_apply = _logical_lm_head_mm

    def init_forward_metadata(self, fb):
        # Same int32 contract as the explicit wrapper: the kunpeng GDN ops
        # take int32 cache indices.
        super().init_forward_metadata(fb)
        metadata = self.linear_attn_backend.forward_metadata
        metadata.mamba_cache_indices = metadata.mamba_cache_indices.to(torch.int32)
