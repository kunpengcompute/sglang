"""Qwen4 text inference on Kunpeng; shares SGLang pools, graph and collectives."""

from __future__ import annotations

import os
import re
from typing import Iterable, Tuple

import torch
from sglang.srt.distributed import get_pp_group
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.graph import is_capturing, ops
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.backend import (
    allreduce,
    cast,
    configure_modules,
    contiguous,
)
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.linear import declare_projection
from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.layers import (
    GroupedGemmaNorm,
    HyperConnection,
    PLELayer,
    linear,
    lm_head_linear,
)
from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.qsa import (
    QSAState,
    QSAWorkspace,
    qsa_forward,
)
from sglang.srt.layers.dp_attention import get_attention_tp_rank, get_attention_tp_size
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.model_capabilities import ModelCapabilities
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
from sglang.srt.utils.hf_transformers_utils import get_rope_config
from torch import nn


class Qwen4Indexer(nn.Module):
    def __init__(self, config, quant_config, prefix):
        super().__init__()
        self.index_qk_proj = ReplicatedLinear(
            config.hidden_size,
            (config.indexer_n_heads + 1) * config.indexer_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=prefix + ".index_qk_proj",
        )
        declare_projection(self.index_qk_proj, "qwen4.indexer")
        self.index_qk_proj._qwen4_fixed_pack = True
        self.q_layernorm = GroupedGemmaNorm(
            config.indexer_head_dim, config.indexer_head_dim, config.rms_norm_eps
        )
        self.k_layernorm = GroupedGemmaNorm(
            config.indexer_head_dim, config.indexer_head_dim, config.rms_norm_eps
        )


class Qwen4Attention(nn.Module):
    _kunpeng_owns_rope = True

    def __init__(self, config, layer_id, quant_config, prefix, resources, is_nextn=False):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.resources = resources
        self.attn_tp_rank = get_attention_tp_rank()
        self.attn_tp_size = get_attention_tp_size()
        self.head_dim = config.head_dim
        self.total_num_heads = getattr(
            config, "original_num_attention_heads", config.num_attention_heads
        )
        self.total_num_kv_heads = getattr(
            config, "original_total_num_kv_heads", config.num_key_value_heads
        )
        self.num_heads = self.total_num_heads // self.attn_tp_size
        self.num_kv_heads = max(1, self.total_num_kv_heads // self.attn_tp_size)
        self.q_proj = ColumnParallelLinear(
            config.hidden_size,
            self.total_num_heads * self.head_dim * 2,
            bias=False,
            quant_config=quant_config,
            prefix=prefix + ".q_proj",
            tp_rank=self.attn_tp_rank,
            tp_size=self.attn_tp_size,
        )
        kv_tp = min(self.total_num_kv_heads, self.attn_tp_size)
        kv_rank = self.attn_tp_rank // (self.attn_tp_size // kv_tp)
        self.k_proj = ColumnParallelLinear(
            config.hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=prefix + ".k_proj",
            tp_rank=kv_rank,
            tp_size=kv_tp,
        )
        self.v_proj = ColumnParallelLinear(
            config.hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=prefix + ".v_proj",
            tp_rank=kv_rank,
            tp_size=kv_tp,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=prefix + ".o_proj",
            tp_rank=self.attn_tp_rank,
            tp_size=self.attn_tp_size,
            input_is_parallel=True,
            reduce_results=False,
        )
        for m in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            declare_projection(m, "qwen4.qsa")
            m._qwen4_fixed_pack = True
        self.q_norm = GroupedGemmaNorm(self.head_dim, self.head_dim, config.rms_norm_eps)
        self.k_norm = GroupedGemmaNorm(self.head_dim, self.head_dim, config.rms_norm_eps)
        theta, scaling = get_rope_config(config)
        if scaling and not ("rope_type" in scaling or "type" in scaling):
            scaling = None
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            max_position=resources.max_context,
            rope_scaling=scaling,
            base=theta,
            partial_rotary_factor=config.partial_rotary_factor,
            is_neox_style=True,
            dtype=torch.float32,
        )
        self.indexer = Qwen4Indexer(config, quant_config, prefix + ".indexer")
        state = QSAState.allocate(resources.slots)
        for name, value in vars(state).items():
            self.register_buffer("qsa_" + name, value, persistent=False)
        self._qsa_state = state
        pages = (resources.max_context + 127) // 128
        self.register_buffer(
            "compressed_cache",
            torch.zeros(resources.slots * pages, 32, 128, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "compressed_page_tables",
            torch.arange(resources.slots * pages, dtype=torch.int32).view(resources.slots, pages),
            persistent=False,
        )
        self._qwen4_ddr_resources = ("compressed_cache", "compressed_page_tables")
        self.register_buffer("rope_axis_map", self._make_axis_map(), persistent=False)
        self.register_buffer(
            "index_rope_cache", self.rotary_emb.cos_sin_cache.float().contiguous(), persistent=False
        )

    def _make_axis_map(self):
        sections = getattr(self.rotary_emb, "mrope_section", None) or (32, 0, 0)
        half = self.rotary_emb.rotary_dim // 2
        axes = torch.zeros(half, dtype=torch.int32)
        if getattr(self.rotary_emb, "mrope_interleaved", False):
            for i in range(half):
                if i % 3 == 1 and i < int(sections[1]) * 3:
                    axes[i] = 1
                if i % 3 == 2 and i < int(sections[2]) * 3:
                    axes[i] = 2
        else:
            axes[int(sections[0]) : int(sections[0]) + int(sections[1])] = 1
            axes[int(sections[0]) + int(sections[1]) :] = 2
        return axes

    def forward(self, hidden, positions, fb):
        M = hidden.shape[0]
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.linear import (
            shared_activation,
        )

        source = shared_activation(
            hidden, self.q_proj, self.k_proj, self.v_proj, self.indexer.index_qk_proj
        )
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.linear import qsa_projection

        panels = {} if is_capturing() and fb.forward_mode.is_extend() and M > 128 else None
        qg = qsa_projection(self.q_proj, source, panels).view(M, self.num_heads, self.head_dim * 2)
        paired = (
            is_capturing()
            and M > 1
            and self.num_heads == 1
            and self.head_dim == 256
            and qg.dtype == torch.bfloat16
            and qg.is_contiguous()
        )
        if not paired:
            q = contiguous(qg[:, :, : self.head_dim])
            gate = contiguous(qg[:, :, self.head_dim :])
        k = qsa_projection(self.k_proj, source, panels).view(M, self.num_kv_heads, self.head_dim)
        v = qsa_projection(self.v_proj, source, panels).view(M, self.num_kv_heads, self.head_dim)
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.layers import register

        register()
        if paired:
            q, gate = ops.qwen4_qsa_norm_gate(
                qg.view(M, 512), self.q_norm.weight, float(self.config.rms_norm_eps)
            )
            q = q.view(M, 1, 256)
        else:
            q = ops.qwen4_hc_norm(
                q.view(-1, self.head_dim),
                self.q_norm.weight,
                self.head_dim,
                float(self.config.rms_norm_eps),
            ).view(M, self.num_heads, self.head_dim)
        k = ops.qwen4_hc_norm(
            k.view(-1, self.head_dim),
            self.k_norm.weight,
            self.head_dim,
            float(self.config.rms_norm_eps),
        ).view(M, self.num_kv_heads, self.head_dim)
        ops.qwen4_rope_(q, k, self.index_rope_cache, fb._qwen4_layout["rope"], self.rope_axis_map)
        pool = fb.token_to_kv_pool
        kb = pool.get_key_buffer(self.layer_id)
        vb = pool.get_value_buffer(self.layer_id)
        loc = cast(fb.out_cache_loc, torch.int64)
        if getattr(fb, "_warm_bucket", False):
            from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.qsa import (
                register as qsa_register,
            )

            qsa_register()
            ops.qwen4_put_real(kb, loc, k, fb._qwen4_layout["qsl"])
            ops.qwen4_put_real(vb, loc, v, fb._qwen4_layout["qsl"])
        else:
            ops.tensor_scatter(kb, loc, k)
            ops.tensor_scatter(vb, loc, v)
        layout = fb._qwen4_layout
        # Buffers may be relocated by the owning HBW pool after construction.
        state = QSAState(**{name: getattr(self, "qsa_" + name) for name in vars(self._qsa_state)})
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.qsa import index_projection

        index = index_projection(
            self.indexer.index_qk_proj,
            source,
            panels,
            layout,
            self.attn_tp_rank,
            self.attn_tp_size,
            self.resources.workspace,
        )
        output = qsa_forward(
            q,
            kb,
            vb,
            index,
            self.indexer.q_layernorm.weight,
            self.indexer.k_layernorm.weight,
            query_start_loc=layout["qsl"],
            req_indices=layout["req"],
            state_slots=layout["req"],
            prefix_lens=layout["prefix"],
            rope_positions=layout["rope"],
            compressed_cache=self.compressed_cache,
            compressed_page_tables=self.compressed_page_tables,
            req_to_token=fb.req_to_token_pool.req_to_token,
            cos_sin_cache=self.index_rope_cache,
            rope_axis_map=self.rope_axis_map,
            state=state,
            workspace=self.resources.workspace,
            verify=layout["verify"],
            checkpoint_offset=layout["checkpoint_offset"],
            eps=self.config.rms_norm_eps,
            read_snapshot=self.resources.qsa_prefill_read_snapshot
            and fb.forward_mode.name == "EXTEND",
            attention_tp_rank=self.attn_tp_rank,
            attention_tp_size=self.attn_tp_size,
            target_verify=fb.forward_mode.is_target_verify(),
        )
        output = ops.qwen4_sigmul(contiguous(output.view(M, -1)), contiguous(gate.view(M, -1)))
        return allreduce(linear(output, self.o_proj))

    def commit(self, slots, steps):
        state = QSAState(**{name: getattr(self, "qsa_" + name) for name in vars(self._qsa_state)})
        state.commit(slots, steps + 1)


class Qwen4Resources(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.max_context = int(os.environ.get("SGLANG_KUNPENG_MAX_SEQ_LEN", "17408"))
        self.slots = int(os.environ.get("SGLANG_KUNPENG_MAX_REQS", "8")) + 1
        self.register_buffer(
            "hc_bridge",
            torch.zeros(4096, config.hidden_size * config.hc_count, dtype=torch.bfloat16),
            persistent=False,
        )
        # The linked draft and target share Qwen4Resources. The compact
        # result must not overwrite the full-width target residual.
        self.register_buffer(
            "draft_bridge",
            torch.zeros(self.slots, config.hidden_size * config.hc_count, dtype=torch.bfloat16),
            persistent=False,
        )
        self._qwen4_ddr_resources = ("hc_bridge", "draft_bridge")
        self.qsa_prefill_read_snapshot = (
            os.environ.get("SGLANG_KUNPENG_QWEN4_PREFILL_READ_SNAPSHOT", "0") == "1"
        )
        if self.max_context > 32768:
            # Fixed metadata grows with maximum context in Target and Draft.
            self._qwen4_ddr_resources += ("workspace_synthetic_tables", "workspace_index_scratch")
        self.workspace = QSAWorkspace.allocate(4096, self.max_context, local_q_heads=1)
        for name, value in vars(self.workspace).items():
            self.register_buffer("workspace_" + name, value, persistent=False)

    def refresh(self):
        self.workspace = QSAWorkspace(
            **{name: getattr(self, "workspace_" + name) for name in vars(self.workspace)}
        )


class Qwen4GDN(Qwen3_5GatedDeltaNet):
    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__(config, layer_id, quant_config, prefix=prefix)
        self.norm.output_gate_type = getattr(config, "output_gate_type", "silu")

    def forward(self, hidden_states, forward_batch):
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen import (
            q4_gdn_active,
            q4_gdn_verify,
        )

        verify = q4_gdn_verify.set(forward_batch.forward_mode.is_target_verify())
        token = q4_gdn_active.set(self)
        try:
            return super().forward(hidden_states, forward_batch)
        finally:
            q4_gdn_active.reset(token)
            q4_gdn_verify.reset(verify)

    def _forward_input_proj(self, hidden_states):
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.linear import (
            shared_activation,
        )

        pair = shared_activation(hidden_states, self.in_proj_qkvz, self.in_proj_ba)
        if isinstance(pair, tuple):
            return self.in_proj_qkvz(pair)[0], self.in_proj_ba(pair)[0]
        return super()._forward_input_proj(hidden_states)


class Qwen4DecoderLayer(nn.Module):
    def __init__(self, config, layer_id, quant_config, prefix, resources, is_nextn=False):
        super().__init__()
        self.layer_id = layer_id
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.moe import Qwen4MoE

        if config.layers_block_type[layer_id] == "linear_attention":
            self.linear_attn = Qwen4GDN(
                config, layer_id, quant_config, prefix=prefix + ".linear_attn"
            )
        else:
            self.self_attn = Qwen4Attention(
                config, layer_id, quant_config, prefix + ".self_attn", resources, is_nextn
            )
        self.mlp = Qwen4MoE(config, layer_id, quant_config, prefix + ".mlp", is_nextn=is_nextn)
        self.attn_hyper_connection = HyperConnection(config)
        self.mlp_hyper_connection = HyperConnection(config)
        self.ple = (
            PLELayer(config, layer_id, quant_config, prefix + ".ple")
            if layer_id + 1 in config.ple_layer_ids
            else None
        )

    def forward(self, residual, ids, positions, fb, local=False):
        if local and self.ple is not None:
            residual = self.attn_hyper_connection.full_rows(residual)
        if self.ple is not None:
            residual = self.ple(
                residual,
                ids,
                (
                    fb._qwen4_layout["qsl"],
                    fb._qwen4_layout["req"],
                    fb._qwen4_layout["prefix"],
                    fb._qwen4_layout["verify"],
                ),
            )
        if local and self.ple is not None:
            residual = self.attn_hyper_connection.local_rows(residual)
        branch, saved = self.attn_hyper_connection.mix(residual, local)
        branch = (
            self.linear_attn(branch, fb)
            if hasattr(self, "linear_attn")
            else self.self_attn(branch, positions, fb)
        )
        if hasattr(self, "linear_attn"):
            branch = allreduce(branch)
        residual = self.attn_hyper_connection.combine(branch, saved)
        branch, saved = self.mlp_hyper_connection.mix(residual, local)
        return self.mlp_hyper_connection.combine(
            self.mlp(
                branch,
                fb,
                router_rows=saved[3] if len(saved) == 4 and saved[2] == "local" else None,
            ),
            saved,
        )


class Qwen4ExpModel(nn.Module):
    def __init__(
        self,
        config,
        quant_config=None,
        prefix="model",
        shared_embed_tokens=None,
        resources=None,
        is_nextn=False,
    ):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self._start_layer = 0
        self._end_layer = config.num_hidden_layers
        self.embed_tokens = (
            shared_embed_tokens
            if shared_embed_tokens is not None
            else VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                org_num_embeddings=config.vocab_size,
                params_dtype=torch.bfloat16,
            )
        )
        self.resources = resources if resources is not None else Qwen4Resources(config)
        self.layers = nn.ModuleList(
            [
                Qwen4DecoderLayer(
                    config, i, quant_config, f"{prefix}.layers.{i}", self.resources, is_nextn
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.hyper_connection_mixer = HyperConnection(config, use_combine=False)
        self.last_hc_hidden_states = None
        configure_modules(self)

    def get_input_embeddings(self):
        return self.embed_tokens

    @property
    def start_layer(self):
        return self._start_layer

    @property
    def end_layer(self):
        return self._end_layer

    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        self.resources.refresh()
        hidden = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        mixer = self.hyper_connection_mixer
        local = (
            input_embeds is None
            and is_capturing()
            and mixer.hc_tp_size == 16
            and hidden.shape[0] % mixer.hc_tp_size == 0
            and (
                (hidden.shape[0] >= 2048 and forward_batch.forward_mode.name == "EXTEND")
                or (
                    forward_batch.forward_mode.is_target_verify()
                    and hidden.shape[0] // mixer.hc_tp_size >= 2
                )
            )
        )
        # Keep the original dense residual up to the last PLE consumer.
        # Only the Target has downstream blocks to amortize the layout change.
        first_local = 1 + max(
            (i for i, layer in enumerate(self.layers) if layer.ple is not None), default=-1
        )
        local = local and first_local < len(self.layers) - 1
        if local and first_local == 0:
            hidden = mixer.local_rows(hidden)
        implicit_first = (
            local
            and first_local == 0
            and self.layers
            and self.layers[0].ple is None
            and mixer.hc == 4
        )
        if not implicit_first and hidden.shape[-1] == self.hidden_size:
            from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.layers import register

            register()
            hidden = ops.qwen4_hc_expand4(contiguous(hidden))
        if hidden.shape[0] == 0:
            self.last_hc_hidden_states = hidden
            return hidden[:, : self.hidden_size]
        for i, layer in enumerate(self.layers):
            if local and first_local > 0 and i == first_local:
                hidden = mixer.local_rows(hidden)
            hidden = layer(hidden, input_ids, positions, forward_batch, local and i >= first_local)
        if local:
            hidden = mixer.full_rows(hidden)
        tail_offsets = None
        bridge_source = hidden
        if kwargs.get("draft_tail", False):
            if forward_batch.extend_seq_lens is not None and (
                hidden.shape[0] != forward_batch.extend_seq_lens.numel()
                or getattr(forward_batch, "_warm_bucket", False)
            ):
                qsl = forward_batch._qwen4_layout["qsl"]
                if (
                    forward_batch.forward_mode.name == "EXTEND"
                    and hidden.is_contiguous()
                    and getattr(forward_batch, "padded_static_len", -1) == -1
                    and getattr(forward_batch, "extend_num_tokens", None) == hidden.shape[0]
                    and qsl.numel() == forward_batch.extend_seq_lens.numel() + 1
                    and qsl.numel() - 1 <= self.resources.draft_bridge.shape[0]
                ):
                    tail_offsets = qsl
                else:
                    bridge_source = ops.last_tokens(hidden, forward_batch.extend_seq_lens)
        owner = self.resources.hc_bridge
        if (
            kwargs.get("draft_tail", False)
            and bridge_source.shape[0] <= self.resources.draft_bridge.shape[0]
        ):
            owner = self.resources.draft_bridge
        if tail_offsets is not None:
            bridge = self.resources.draft_bridge[: tail_offsets.numel() - 1]
            ops.qwen4_tail_into(hidden, tail_offsets, bridge)
        else:
            bridge = owner[: bridge_source.shape[0]]
            ops.copy_kunpeng(bridge, bridge_source)
        self.last_hc_hidden_states = bridge
        return self.hyper_connection_mixer.mix(hidden)[0]


class Qwen4ExpForConditionalGeneration(nn.Module):
    @staticmethod
    def get_mha_pool_factory(runner):
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.shared_kv import (
            shared_mha_factory,
        )

        return shared_mha_factory(runner)

    _kunpeng_explicit_graph = True
    _kunpeng_graph_use_hbw = True
    _kunpeng_replicated_token_rows = True
    packed_modules_mapping = {
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    supported_lora_modules = []
    hf_to_sglang_mapper = None

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.config = config
        self.text_config = getattr(config, "text_config", config)
        self.pp_group = get_pp_group()
        self.quant_config = quant_config
        if self.pp_group.world_size != 1 or get_attention_tp_size() != 16:
            raise ValueError("Qwen4 on Kunpeng requires PP1 and TP16")
        if os.getenv("SGLANG_KUNPENG_QWEN4") != "1":
            raise ValueError("Select config.qwen4.single.sh for the Qwen4 text backend")
        self.model = Qwen4ExpModel(self.text_config, quant_config, prefix="model")
        self.lm_head = ParallelLMHead(
            self.text_config.vocab_size,
            self.text_config.hidden_size,
            quant_config=None,
            prefix="lm_head",
            params_dtype=torch.bfloat16,
        )
        declare_projection(self.lm_head, "qwen4.lm_head")
        self.lm_head._qwen4_fixed_pack = True
        self.lm_head._cpu_lm_head_apply = lm_head_linear
        self.logits_processor = LogitsProcessor(self.text_config)
        self.runtime_capabilities = ModelCapabilities(
            {"language": True, "vision": False, "mtp": True}
        )
        from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

        self.mtp = Qwen4ExpForCausalLMMTP(
            config,
            None,
            shared_embed_tokens=self.model.embed_tokens,
            shared_lm_head=self.lm_head,
            resources=self.model.resources,
        )
        self.mtp._runtime_component = "mtp"
        self.mtp._runtime_capabilities = self.runtime_capabilities
        configure_modules(self)

    @property
    def start_layer(self):
        return 0

    @property
    def end_layer(self):
        return self.text_config.num_hidden_layers

    def get_hidden_dim(self, module_name, layer_idx=0):
        c = self.text_config
        H = c.hidden_size
        Q = getattr(c, "original_num_attention_heads", c.num_attention_heads)
        K = getattr(c, "original_total_num_kv_heads", c.num_key_value_heads)
        D = c.head_dim
        values = {
            "q_proj": (H, 2 * Q * D),
            "k_proj": (H, K * D),
            "v_proj": (H, K * D),
            "qkv_proj": (H, (2 * Q + 2 * K) * D),
            "o_proj": (Q * D, H),
            "in_proj_qkvz": (
                H,
                2 * c.linear_num_key_heads * c.linear_key_head_dim
                + 2 * c.linear_num_value_heads * c.linear_value_head_dim,
            ),
            "in_proj_ba": (H, 2 * c.linear_num_value_heads),
            "out_proj": (c.linear_num_value_heads * c.linear_value_head_dim, H),
            "gate_up_proj": (H, 2 * c.shared_expert_intermediate_size),
            "down_proj": (c.shared_expert_intermediate_size, H),
            "gate_up_proj_moe": (H, 2 * c.moe_intermediate_size),
            "down_proj_moe": (c.moe_intermediate_size, H),
            "embed_tokens": (c.vocab_size, H),
            "lm_head": (H, c.vocab_size),
        }
        if module_name not in values:
            raise NotImplementedError(module_name)
        return values[module_name]

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_eagle3_layers_to_capture(self, *args, **kwargs):
        pass

    def prepare_forward_batch(self, fb):
        prepare_layout(fb)

    def get_kunpeng_graph_inputs(self, fb):
        return [fb._qwen4_layout[name] for name in ("qsl", "req", "prefix", "rope")]

    def get_kunpeng_graph_fixed_tensors(self, fb=None):
        return list(self.buffers())

    def get_kunpeng_prefill_resources(self):
        return ()

    def move_kunpeng_resources(self, pool):
        move_resources(self, pool)

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, get_embedding=False, **kwargs):
        if input_ids.numel() == 0:
            result = empty_logits(self, input_ids)
            self.model.last_hc_hidden_states = result.hidden_states
            return result
        if not is_capturing():
            prepare_layout(forward_batch)
        hidden = self.model(input_ids, positions, forward_batch)
        out = self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)
        hc = self.model.last_hc_hidden_states
        capture = forward_batch.capture_hidden_mode
        if capture is not None and capture.need_capture():
            if capture.is_full():
                out.hidden_states = hc
            elif getattr(forward_batch, "extend_seq_lens", None) is not None:
                out.hidden_states = ops.last_tokens(hc, forward_batch.extend_seq_lens)
            else:
                out.hidden_states = hc
        return out

    def commit_speculative_states(self, slots, steps):
        slots = slots.to(torch.int32).contiguous()
        steps = steps.to(torch.int32).contiguous()
        # Only combine the already selected snapshots. Keep all four tentative steps.
        # Read live module buffers here so resource relocation never leaves a stale pointer.
        live, snapshots, ples = [], [], []
        for layer in self.model.layers:
            if layer.ple is not None:
                ples.append(layer.ple)
            attention = getattr(layer, "self_attn", None)
            if attention is not None:
                b = attention._buffers
                live.extend((b["qsa_raw"], b["qsa_rope"], b["qsa_lengths"]))
                snapshots.extend(
                    (
                        b["qsa_raw_checkpoints"],
                        b["qsa_rope_checkpoints"],
                        b["qsa_checkpoint_lengths"],
                    )
                )
        triples = len(live) // 3
        for ple in ples:
            live.extend((ple.ple_embedding.history, ple.conv_state))
            snapshots.extend((ple.ple_embedding.history_checkpoints, ple.conv_checkpoints))
        torch.ops.sgl_kernel.qwen4_commit_selected(slots, steps + 1, live, snapshots, triples)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        loaded = load_qwen4_weights(self, weights)
        for component in ("language", "mtp"):
            self.runtime_capabilities.loaded_validated(component)
        return loaded

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        c = getattr(config, "text_config", config)
        return ModelConfigForExpertLocation(
            num_layers=c.num_hidden_layers, num_logical_experts=c.num_experts, num_groups=None
        )


def empty_logits(root, input_ids):
    """DP1-only empty batch: every TP rank is empty, so no collective is due."""
    config = getattr(root, "text_config", root.config)
    return LogitsProcessorOutput(
        next_token_logits=input_ids.new_empty((0, config.vocab_size), dtype=torch.bfloat16),
        hidden_states=root.model.resources.hc_bridge[:0],
    )


def move_resources(root, pool):
    """Move model-owned fixed buffers into the existing pool, preserving aliases."""
    from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.linear import prepare_dense

    head = getattr(root, "lm_head", None)
    if head is not None:
        prepare_dense(head)
    owners = getattr(root, "_qwen4_hbw_resource_storage", [])
    moved = {}
    base = pool._base_addr
    end = base + pool.pool_size
    for module in root.modules():
        if isinstance(module, Qwen4GDN):
            # Derive only from loaded weights, before fixed addresses are bound.
            # Regenerate on each resource preparation, never at graph replay.
            for name, t in (
                (
                    "q4_conv_f32",
                    module.conv1d.weight.detach()
                    .float()
                    .reshape(module.conv1d.weight.shape[0], -1),
                ),
                ("q4_decay", -module.A_log.detach().float().exp()),
                ("q4_dt_f32", module.dt_bias.detach().float().clone()),
            ):
                module.register_buffer(name, t.contiguous(), persistent=False)
    # Finish allocating every derived tensor before the first source is
    # freed. An address reused by a later layer is not a tied weight.
    for module in root.modules():
        keep_ddr = set(getattr(module, "_qwen4_ddr_resources", ()))
        for name, tensor in list(module._buffers.items()):
            if tensor is None or name in keep_ddr or tensor.numel() == 0:
                continue
            if tensor.device.type != "cpu":
                raise ValueError("Qwen4 CPU resource on non-CPU device")
            address = tensor.untyped_storage().data_ptr()
            size = tensor.untyped_storage().nbytes()
            if base <= address and address + size <= end:
                continue
            key = (address, size)
            if key not in moved:
                source = torch.empty(0, dtype=torch.uint8).set_(
                    tensor.untyped_storage(), 0, (size,), (1,)
                )
                dest = pool.alloc((size,), torch.uint8, auto_free=False)
                dest.copy_(source)
                owners.append(dest)
                moved[key] = dest
            module._buffers[name] = torch.empty(0, dtype=tensor.dtype).set_(
                moved[key].untyped_storage(),
                tensor.storage_offset(),
                tensor.size(),
                tensor.stride(),
            )
    root._qwen4_hbw_resource_storage = owners
    for module in root.modules():
        if isinstance(module, Qwen4Resources):
            module.refresh()
        if isinstance(module, Qwen4Attention):
            module._qsa_state = QSAState(
                **{name: getattr(module, "qsa_" + name) for name in vars(module._qsa_state)}
            )


def prepare_layout(fb):
    rows = fb.input_ids.numel()
    req = fb.req_pool_indices.to(torch.int32).contiguous()
    B = req.numel()
    mode = fb.forward_mode
    target_verify = mode.is_target_verify()
    draft_step = int(getattr(fb, "_qwen4_draft_step", -1))
    if mode.is_draft_extend_v2():
        raise ValueError("Qwen4 requires the non-overlapped MTP worker")
    verify = target_verify or draft_step >= 0
    pos = getattr(fb, "mrope_positions", None)
    if pos is None:
        pos = fb.positions
    # Small CPU batches pay more for separate eager indexing, casts and
    # masking than for reading their metadata once. Keep graph inputs distinct.
    if (verify or mode.is_decode() or mode.name == "DRAFT_EXTEND") and (
        0 < B <= rows <= 128
        and pos.device.type == "cpu"
        and pos.dtype in (torch.int32, torch.int64)
        and pos.shape in ((rows,), (3, rows))
        and (
            fb.seq_lens is None
            or (
                fb.seq_lens.device.type == "cpu"
                and fb.seq_lens.ndim == 1
                and fb.seq_lens.numel() >= B
            )
        )
    ):
        if mode.is_decode_or_idle() or target_verify:
            offsets = [i * (rows // B) for i in range(B + 1)]
        else:
            offsets = fb.extend_start_loc.tolist() + [rows]
        positions = (pos if pos.ndim == 1 else pos[0]).tolist()
        lengths = None if fb.seq_lens is None else fb.seq_lens.tolist()
        # A masked slot still needs a valid start, as in the reference.
        starts = [positions[j] for j in offsets[:-1]]
        if lengths is not None:
            starts = [s if lengths[i] > 0 else -1 for i, s in enumerate(starts)]
        qsl = torch.tensor(offsets, dtype=torch.int32, device="cpu")
        prefix = torch.tensor(starts, dtype=torch.int32, device="cpu")
        rope = (pos.t() if pos.ndim == 2 else pos[:, None].expand(-1, 3)).clone(
            memory_format=torch.contiguous_format
        )
        for i, start in enumerate(starts):
            if start < 0:
                rope[offsets[i] : offsets[i + 1]].zero_()
    else:
        if mode.is_decode_or_idle() or target_verify:
            qsl = torch.arange(B + 1, dtype=torch.int32) * (rows // max(B, 1))
        else:
            qsl = torch.cat(
                [fb.extend_start_loc.to(torch.int32), torch.tensor([rows], dtype=torch.int32)]
            )
        rope = (pos.t() if pos.ndim == 2 else pos[:, None].expand(-1, 3)).clone(
            memory_format=torch.contiguous_format
        )
        if pos.ndim == 2:
            onepos = pos[0]
        else:
            onepos = pos
        prefix = (
            onepos[qsl[:-1].long()].to(torch.int32).contiguous()
            if rows
            else torch.zeros(B, dtype=torch.int32)
        )
        if fb.seq_lens is not None:
            prefix.masked_fill_(fb.seq_lens[:B] <= 0, -1)
        for b in range(B):
            if int(prefix[b]) < 0:
                rope[int(qsl[b]) : int(qsl[b + 1])].zero_()
    fb._qwen4_layout = {
        "qsl": qsl,
        "req": req,
        "prefix": prefix,
        "rope": rope,
        "verify": verify,
        "checkpoint_offset": max(0, draft_step),
    }


def load_qwen4_weights(root, weights):
    params = dict(root.named_parameters(remove_duplicate=False))
    buffers = dict(root.named_buffers(remove_duplicate=False))
    loaded = set()
    mapping = (
        ("gate_up_proj.", "gate_proj.", 0),
        ("gate_up_proj.", "up_proj.", 1),
        ("in_proj_qkvz.", "in_proj_qkv.", (0, 1, 2)),
        ("in_proj_qkvz.", "in_proj_z.", 3),
        ("in_proj_ba.", "in_proj_b.", 0),
        ("in_proj_ba.", "in_proj_a.", 1),
    )
    for raw, value in weights:
        if raw.startswith("model.visual.") or "rotary_emb.inv_freq" in raw:
            continue
        name = raw.replace("model.language_model.", "model.", 1)
        if name.startswith("mtp."):
            if not hasattr(root, "mtp"):
                continue
            if name.startswith("mtp.layers.") or name.startswith("mtp.hyper_connection_mixer."):
                name = name.replace("mtp.", "mtp.model.", 1)
        layer = re.search(r"(?P<stem>(?:mtp\.model|model)\.layers\.\d+)\.mlp\.", name)
        if layer:
            module = root.get_submodule(layer.group("stem") + ".mlp")
            if module.weight_loader(raw, value):
                loaded.add(name)
                continue
        shard = re.search(r"(.*ple\.ple_embedding)\.ngram_embedding\.shard_(\d+)\.weight$", name)
        if shard:
            root.get_submodule(shard.group(1)).load_shard(int(shard.group(2)), value)
            loaded.add(name)
            continue
        found = False
        for dst, src, part in mapping:
            if src in name:
                target = name.replace(src, dst)
                if target in params:
                    p = params[target]
                    p.weight_loader(p, value, part)
                    loaded.add(target)
                    found = True
                    break
        if found:
            continue
        target = params.get(name, buffers.get(name))
        if target is None:
            raise ValueError(f"Unmapped Qwen4 text weight: {raw} -> {name}")
        loader = getattr(target, "weight_loader", default_weight_loader)
        loader(target, value)
        loaded.add(name)
    for model in (getattr(root, "model", None), getattr(getattr(root, "mtp", None), "model", None)):
        if model is not None:
            for layer in model.layers:
                layer.mlp.post_load()
    return loaded


EntryClass = [Qwen4ExpForConditionalGeneration]
