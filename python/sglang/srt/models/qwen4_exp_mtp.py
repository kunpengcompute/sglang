"""Qwen4's one-layer BF16 MTP model with HC-width hidden handoff."""

from __future__ import annotations

from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import native_path
import os
from copy import copy, deepcopy
from functools import lru_cache

import torch
from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import load_library, register_dispatch
from sglang.srt.graph import is_capturing, ops
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.backend import configure_modules
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.linear import declare_projection
from sglang.srt.hardware_backend.cpu_kunpeng.qwen4 import draft_tail
from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.layers import (
    GroupedGemmaNorm,
    linear,
    lm_head_linear,
)
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.models.qwen4_exp import (
    Q4_LAYOUT_ON_BIND,
    Qwen4ExpModel,
    empty_logits,
    load_qwen4_weights,
    move_resources,
    prepare_layout,
)
from torch import nn


@lru_cache(None)
def _register_mtp_pair(path):
    from sglang.srt.graph import register_op

    lib = load_library(path)
    register_dispatch("q4_mtp_pair", lib.q4_mtp_pair_dispatch)
    register_op("q4_mtp_pair", lambda h, *args: [(tuple(h.shape), h.dtype)])
    return lib


def _mtp_pair(h, e, fb):
    path = native_path()
    if path and is_capturing():
        mode = fb.forward_mode
        tile = os.environ.get("KUTACC_Q4_PAIR_TILE", "512")
        if ((mode.is_decode() or mode.is_draft_extend())
                and tile in ("256", "512", "1024")
                and 0 < h.shape[0] and h.ndim == 3 and tuple(h.shape[1:]) == (4, 2048)
                and tuple(e.shape) == (h.shape[0], 2048)
                and h.device.type == e.device.type == "cpu"
                and h.dtype == e.dtype == torch.bfloat16
                and h.is_contiguous() and e.is_contiguous()):
            _register_mtp_pair(path)
            return ops.q4_mtp_pair(h, e.unsqueeze(1), int(tile))
    return ops.tensor_binary(h, e.unsqueeze(1), 0)


class Qwen4ExpForCausalLMMTP(nn.Module):
    @staticmethod
    def get_mha_pool_factory(runner):
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.shared_kv import (
            shared_mha_factory,
        )

        return shared_mha_factory(runner)

    _kunpeng_explicit_graph = True
    _kunpeng_graph_use_hbw = True
    _kunpeng_replicated_token_rows = True
    from sglang.srt.hardware_backend.cpu_kunpeng.qwen4 import (
        bind_graph_args as _bind_args,
        prepare_text_positions as _text_positions,
        reduction_key as _reduction_key,
    )
    kunpeng_replay_key = staticmethod(_reduction_key)
    bind_graph_args = staticmethod(_bind_args)
    prepare_spec_positions = staticmethod(_text_positions)
    layout_on_bind = Q4_LAYOUT_ON_BIND
    capture_options = {"allow_input_aliases": True}
    packed_modules_mapping = {}

    def __init__(
        self,
        config,
        quant_config=None,
        prefix="",
        shared_embed_tokens=None,
        shared_lm_head=None,
        resources=None,
    ):
        super().__init__()
        config = deepcopy(getattr(config, "text_config", config))
        config.num_hidden_layers = 1
        config.layer_types = ["full_attention"]
        config.full_attention_interval = 1
        config.ple_layer_ids = []
        self.config = config
        self._q4_local_bridge = True
        self._draft_opts = os.getenv("SGLANG_KUNPENG_QWEN4_MTP_OPT", "")
        if set(self._draft_opts) - set("12"):
            raise ValueError("Unknown Qwen4 MTP option")
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.quant_config = None
        self.input_embeds_hidden_size = self.hidden_size * self.hc_count
        self.pre_fc_norm_embedding = GroupedGemmaNorm(
            self.hidden_size, self.hidden_size, config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = GroupedGemmaNorm(
            self.input_embeds_hidden_size, self.input_embeds_hidden_size, config.rms_norm_eps
        )
        self.fc_embedding = ReplicatedLinear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
            quant_config=None,
            params_dtype=torch.bfloat16,
        )
        self.fc_hidden = ReplicatedLinear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
            quant_config=None,
            params_dtype=torch.bfloat16,
        )
        for m in (self.fc_embedding, self.fc_hidden):
            declare_projection(m, "qwen4.mtp_fc")
            m._qwen4_fixed_pack = True
        self.model = Qwen4ExpModel(
            config,
            None,
            prefix="mtp",
            shared_embed_tokens=shared_embed_tokens,
            resources=resources,
            is_nextn=True,
        )
        self.lm_head = (
            shared_lm_head
            if shared_lm_head is not None
            else ParallelLMHead(
                config.vocab_size,
                self.hidden_size,
                quant_config=None,
                prefix="lm_head",
                params_dtype=torch.bfloat16,
            )
        )
        declare_projection(self.lm_head, "qwen4.lm_head")
        self.lm_head._qwen4_fixed_pack = True
        self.lm_head._cpu_lm_head_apply = lm_head_linear
        self.logits_processor = LogitsProcessor(config)
        configure_modules(self)

    @property
    def start_layer(self):
        return 0

    @property
    def end_layer(self):
        return 1

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head

    def set_eagle3_layers_to_capture(self, *args, **kwargs):
        pass

    def prepare_forward_batch(self, fb):
        prepare_layout(fb)

    def get_kunpeng_graph_inputs(self, fb):
        spec = fb.spec_info
        values = [
            fb.input_ids,
            fb.positions,
            fb.out_cache_loc,
            fb.mm_input_embeds,
            spec.hidden_states,
            getattr(spec, "select_index", None),
            fb.extend_seq_lens,
        ]
        values.extend(fb._qwen4_layout[n] for n in ("qsl", "req", "prefix", "rope"))
        fb._q4_tail = draft_tail.plan(self.model, fb, self._draft_opts)
        if fb._q4_tail is not None:
            values.extend(fb._q4_tail[:5])
        seen = set()
        result = []
        for tensor in values:
            if isinstance(tensor, torch.Tensor):
                key = tensor.untyped_storage().data_ptr()
                if key not in seen:
                    seen.add(key)
                    result.append(tensor)
        return result

    def get_kunpeng_graph_fixed_tensors(self, fb=None):
        values = list(self.buffers())
        if fb is not None:
            pool = getattr(fb.token_to_kv_pool, "full_kv_pool", fb.token_to_kv_pool)
            values.extend(pool.k_buffer)
            values.extend(pool.v_buffer)
            values.append(fb.req_to_token_pool.req_to_token)
            if fb.next_token_logits_buffer is not None:
                values.append(fb.next_token_logits_buffer)
        seen = set()
        result = []
        for tensor in values:
            key = tensor.untyped_storage().data_ptr()
            if key not in seen:
                seen.add(key)
                result.append(tensor)
        return result

    @staticmethod
    def create_draft_buckets(runner):
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.draft_bucket import (
            DraftBuckets,
        )

        return DraftBuckets.from_args(runner.server_args)

    def get_kunpeng_graph_cache_signature(self, fb):
        return (
            draft_tail.local_input(fb),
            int(getattr(fb, "_q4_step_shard", 0)),
            int(getattr(fb, "_q4_prob_shard", 0)),
            int(getattr(fb, "_qwen4_draft_step", -1)),
            getattr(fb, "_warm_bucket", False),
            fb.extend_seq_lens is not None,
            None if fb._q4_tail is None else (
                fb._q4_tail.take.numel(), fb._q4_tail.shard
            ),
        )

    def move_kunpeng_resources(self, pool):
        move_resources(self, pool)

    def _qsa_states(self):
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.qsa import QSAState

        for layer in self.model.layers:
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                yield QSAState(
                    **{name: getattr(attn, "qsa_" + name) for name in vars(attn._qsa_state)}
                )

    _q4_page_tail = True

    def begin_speculative_draft_chain(self, req_pool_indices):
        # The same tensors must be restored even on exceptions. Hold them
        # only for this worker's single non-overlapped chain, never across batches.
        slots = req_pool_indices.to(torch.int32).contiguous()
        states = tuple(self._qsa_states())
        for state in states:
            state.snapshot(slots)
        self._q4_snapshot = (slots, states)

    def prepare_speculative_draft_step(self, forward_batch, step):
        forward_batch._qwen4_draft_step = int(step)
        self._qwen4_active_draft_fb = forward_batch

    def end_speculative_draft_chain(self, req_pool_indices):
        slots, states = self._q4_snapshot
        self._q4_snapshot = None
        counts = torch.zeros_like(slots)
        for state in states:
            state.commit(slots, counts)
        fb = getattr(self, "_qwen4_active_draft_fb", None)
        if fb is not None:
            fb._qwen4_draft_step = -1
            if hasattr(fb, "_qwen4_layout"):
                fb._qwen4_layout["verify"] = False

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        if input_ids.numel() == 0:
            result = empty_logits(self, input_ids)
            self.model.last_hc_hidden_states = result.hidden_states
            return result
        if input_embeds is not None:
            raise ValueError("Qwen4 MTP consumes spec_info.hidden_states, not input_embeds")
        if not is_capturing():
            prepare_layout(forward_batch)
        embedding = forward_batch.mm_input_embeds
        if embedding is None:
            embedding = self.model.embed_tokens(input_ids)
        hidden = forward_batch.spec_info.hidden_states
        if hidden.shape[-1] != self.input_embeds_hidden_size:
            raise ValueError("Qwen4 MTP requires the complete HC residual width")
        tail = getattr(forward_batch, "_q4_tail", None) if is_capturing() else None
        compact = draft_tail.local_input(forward_batch)
        if compact:
            if (forward_batch.forward_mode.name != "EXTEND" or forward_batch.batch_size != 1
                    or hidden.shape[0] * 16 != input_ids.numel() or not draft_tail.local_bridge.get()):
                raise RuntimeError("Invalid Qwen4 local HC handoff")
            if tail is None or not tail.shard:
                # A late graph decline needs dense rows in original token order.
                if is_capturing():
                    mixer = self.model.layers[0].attn_hyper_connection
                    hidden = mixer.full_rows(ops.contiguous_kunpeng(hidden))
                else:
                    from sglang.srt.distributed import get_tp_group

                    full = get_tp_group().all_gather(hidden, dim=0)
                    hidden = full.view(16, *hidden.shape).transpose(0, 1).reshape(-1, hidden.shape[1])
        if tail is not None and tail.shard:
            # Vocab embedding has already reduced across ranks. Keep all HC
            # channels of the same token together through pre-FC normalization.
            mixer = self.model.layers[0].attn_hyper_connection
            embedding = mixer.local_rows(embedding)
            if not compact:
                hidden = mixer.local_rows(hidden)
        e = linear(self.pre_fc_norm_embedding(embedding), self.fc_embedding)
        h = self.pre_fc_norm_hidden(hidden).view(-1, self.hidden_size)
        h = linear(h, self.fc_hidden).view(-1, self.hc_count, self.hidden_size)
        fused = _mtp_pair(h, e, forward_batch).view(-1, self.input_embeds_hidden_size)
        if tail is None:
            hidden = self.model(
                input_ids, positions, forward_batch, input_embeds=fused, draft_tail=True
            )
        else:
            hidden = draft_tail.finish(self.model, fused, forward_batch, tail)
            # LogitsProcessor still calls last_tokens on the compact tensor.
            forward_batch = copy(forward_batch)
            forward_batch.extend_seq_lens = tail.ones
            forward_batch.extend_seq_lens_cpu = [1] * hidden.shape[0]
        shard = getattr(forward_batch, "_q4_step_shard", 0)
        if shard:
            from sglang.srt.layers.dp_attention import get_attention_tp_size
            from sglang.srt.layers.logits_processor import LogitsProcessorOutput, _enable_shm_fence
            tp = get_attention_tp_size()
            local = self.logits_processor._compute_lm_head(hidden, self.lm_head)
            if local.shape != (input_ids.numel(), shard) or shard * tp != self.config.vocab_size:
                raise RuntimeError("Unexpected Qwen4 Draft vocabulary partition")
            compact = ops.qwen4_vocab_lanes(local)
            if _enable_shm_fence:
                ops.shm_fence_kunpeng(tp)
            result = LogitsProcessorOutput(
                next_token_logits=ops.shm_batched_allgather_kunpeng(compact, tp)
            )
        elif (getattr(forward_batch, "_q4_prob_shard", 0)
              and getattr(forward_batch, "_warm_bucket", False)
              and forward_batch.forward_mode.name == "DRAFT_EXTEND"
              and not forward_batch.return_logprob and is_capturing()):
            from sglang.srt.layers.dp_attention import get_attention_tp_size
            from sglang.srt.layers.logits_processor import LogitsProcessorOutput, _enable_shm_fence

            tp = get_attention_tp_size()
            shard = forward_batch._q4_prob_shard
            pruned = ops.last_tokens(hidden, forward_batch.extend_seq_lens)
            local = self.logits_processor._compute_lm_head(pruned, self.lm_head)
            if local.shape != (forward_batch.batch_size, shard) or tp * shard != self.config.vocab_size:
                raise RuntimeError("Unexpected Draft Extend vocabulary partition")
            compact = ops.qwen4_vocab_lanes(local)
            if _enable_shm_fence:
                ops.shm_fence_kunpeng(tp)
            lanes = ops.shm_batched_allgather_kunpeng(compact, tp)
            terms = ops.qwen4_draft_terms(local, lanes)
            if _enable_shm_fence:
                ops.shm_fence_kunpeng(tp)
            result = LogitsProcessorOutput(
                next_token_logits=ops.shm_batched_allgather_kunpeng(terms, tp)
            )
        else:
            result = self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)
        result.hidden_states = self.model.last_hc_hidden_states
        return result

    def commit_speculative_states(self, slots, steps):
        for layer in self.model.layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn.commit(slots, steps)

    def load_weights(self, weights):
        def relevant():
            for name, tensor in weights:
                if name.startswith("mtp."):
                    suffix = name[4:]
                    yield (
                        (
                            "model." + suffix
                            if suffix.startswith(("layers.", "hyper_connection_mixer."))
                            else suffix
                        ),
                        tensor,
                    )
                elif name == "model.language_model.embed_tokens.weight":
                    yield "model.embed_tokens.weight", tensor
                elif name == "lm_head.weight":
                    yield name, tensor

        return load_qwen4_weights(self, relevant())


EntryClass = [Qwen4ExpForCausalLMMTP]
