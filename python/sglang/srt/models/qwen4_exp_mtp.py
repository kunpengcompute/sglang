"""Qwen4's one-layer BF16 MTP model with HC-width hidden handoff."""

from __future__ import annotations

from copy import deepcopy

import torch
from sglang.srt.graph import is_capturing, ops
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.backend import configure_modules
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.linear import declare_projection
from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.layers import (
    GroupedGemmaNorm,
    linear,
    lm_head_linear,
)
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpModel,
    empty_logits,
    load_qwen4_weights,
    move_resources,
    prepare_layout,
)
from torch import nn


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
            int(getattr(fb, "_qwen4_draft_step", -1)),
            getattr(fb, "_warm_bucket", False),
            fb.extend_seq_lens is not None,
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

    def begin_speculative_draft_chain(self, req_pool_indices):
        slots = req_pool_indices.to(torch.int32).contiguous()
        for state in self._qsa_states():
            state.snapshot(slots)

    def prepare_speculative_draft_step(self, forward_batch, step):
        forward_batch._qwen4_draft_step = int(step)
        self._qwen4_active_draft_fb = forward_batch

    def end_speculative_draft_chain(self, req_pool_indices):
        slots = req_pool_indices.to(torch.int32).contiguous()
        counts = torch.zeros_like(slots)
        for state in self._qsa_states():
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
        e = linear(self.pre_fc_norm_embedding(embedding), self.fc_embedding)
        h = self.pre_fc_norm_hidden(hidden).view(-1, self.hidden_size)
        h = linear(h, self.fc_hidden).view(-1, self.hc_count, self.hidden_size)
        fused = ops.tensor_binary(h, e.unsqueeze(1), 0).view(-1, self.input_embeds_hidden_size)
        hidden = self.model(
            input_ids, positions, forward_batch, input_embeds=fused, draft_tail=True
        )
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
