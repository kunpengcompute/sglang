"""Qwen4 text inference on Kunpeng; shares SGLang pools, graph and collectives."""

from __future__ import annotations

from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import native_path
import os
import re
from functools import lru_cache
from typing import Iterable, Tuple

import torch
from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import load_library, register_dispatch
from sglang.srt.distributed import get_pp_group
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.graph import is_capturing, ops
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.backend import (
    cast,
    configure_modules,
    contiguous,
)
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.linear import declare_projection
from sglang.srt.hardware_backend.cpu_kunpeng.qwen4 import reduce_chunk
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
        # The runner extends RoPE after fixed buffers move to HBW. Do it
        # before index_rope_cache takes a reference so both consumers share it.
        from sglang.srt.server_args import get_global_server_args
        from sglang.srt.utils.common import reserve_rope_cache_for_long_sequences

        args = get_global_server_args()
        if args.context_length:
            reserve_rope_cache_for_long_sequences(self, args, config)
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

    def forward(self, hidden, positions, fb, *, tail=None):
        M = (hidden[0] if type(hidden) is tuple else hidden).shape[0]
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.linear import (
            shared_activation,
        )

        source = hidden if type(hidden) is tuple else shared_activation(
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
        elif (
            is_capturing()
            and (
                (fb.forward_mode.is_target_verify()
                 and os.getenv("SGLANG_KUNPENG_QWEN4_QSA_KV") == "1")
                or (
                    fb.forward_mode.is_decode()
                    and getattr(fb, "_qwen4_draft_step", -1) >= 0
                    and os.getenv("SGLANG_KUNPENG_QWEN4_DRAFT_KV") == "1"
                )
            )
            and 0 < M <= self.resources.workspace.attention_scratch.shape[0]
            and hasattr(torch.ops.sgl_kernel, "qwen4_qsa_write_kv")
            and kb.dtype == vb.dtype == k.dtype == v.dtype == torch.bfloat16
            and loc.dtype == torch.int64
            and loc.shape == (M,)
            and kb.shape == vb.shape
            and k.shape == v.shape
            and k.shape[1:] == kb.shape[1:]
            and all(x.is_contiguous() for x in (kb, vb, loc, k, v))
        ):
            from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.qsa import (
                register as qsa_register,
            )

            qsa_register()
            ops.qwen4_qsa_write_kv(kb, vb, loc, k, v)
        else:
            ops.tensor_scatter(kb, loc, k)
            ops.tensor_scatter(vb, loc, v)
        layout = fb._qwen4_layout
        # Buffers may be relocated by the owning HBW pool after construction.
        state = QSAState(**{name: getattr(self, "qsa_" + name) for name in vars(self._qsa_state)})
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.qsa import index_projection

        # A window projection does not populate all query rows in token order.
        index = qsa_projection(self.indexer.index_qk_proj, source, panels) if tail is not None else index_projection(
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
            draft_bucket=(fb.forward_mode.name == "DRAFT_EXTEND" and getattr(fb, "_warm_bucket", False)),
            tail=tail,
        )
        if tail is not None:
            gate = tail.select(gate)
            M = gate.shape[0]
        output = ops.qwen4_sigmul(contiguous(output.view(M, -1)), contiguous(gate.view(M, -1)))
        return reduce_chunk(linear(output, self.o_proj), fb)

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
            self._qwen4_ddr_resources += ("workspace_synthetic_tables",)
        self.workspace = QSAWorkspace.allocate(4096, self.max_context, local_q_heads=1)
        for name, value in vars(self.workspace).items():
            self.register_buffer("workspace_" + name, value, persistent=False)

    def refresh(self):
        self.workspace = QSAWorkspace(
            **{name: getattr(self, "workspace_" + name) for name in vars(self.workspace)}
        )


def _aq_enabled(layer, residual, fb):
    mode = os.environ.get("KUTACC_Q4_AQ_MODE", "0")
    if not (
        mode in ("1", "2", "3") and is_capturing() and not layer.mlp.is_nextn
        and fb.forward_mode.name == "EXTEND" and type(residual) is not tuple
        and layer.attn_hyper_connection.hc_tp_size == 16
        and layer.attn_hyper_connection.hidden == 2048
        and residual.dtype == torch.bfloat16 and residual.shape[0] >= 64
    ):
        return False
    if hasattr(layer, "linear_attn"):
        attn = layer.linear_attn
        projections = (attn.in_proj_qkvz, attn.in_proj_ba)
        if mode == "2":
            return False
    else:
        attn = layer.self_attn
        projections = (attn.q_proj, attn.k_proj, attn.v_proj, attn.indexer.index_qk_proj)
        if mode == "1":
            return False
    return all(
        getattr(op, "_cpu920f_w8a8_packed", False) and op.weight.shape[1] == 2048
        for op in projections
    )


def _aq_gather(mixer, local):
    from sglang.srt.layers.quantization.modelslim.schemes.cpu920f_w8a8_dynamic import (
        quantize_zero_safe,
    )

    lm, h = local.shape
    size = mixer.hc_tp_size
    m = lm * size
    q, scale = quantize_zero_safe(local)
    # Each row belongs to one rank before gathering. Neither view casts the
    # values. The two halves of each original F32 scale travel together.
    raw_q = ops.shm_batched_allgather_kunpeng(q.view(torch.bfloat16), size).view(m, h // 2)
    raw_s = ops.shm_batched_allgather_kunpeng(
        scale.view(lm, 1).view(torch.bfloat16), size
    ).view(m, 2)
    return raw_q.view(torch.int8), raw_s.view(torch.float32).view(m)


@lru_cache(None)
def _register_ba2(path):

    from sglang.srt.graph import register_op

    lib = load_library(path)
    register_dispatch("q4_ba2_split", lib.q4_ba2_split_dispatch)
    register_op("q4_ba2_split", lambda q, *args: [
        ((q.shape[0], *tail), torch.bfloat16, 64)
        for tail in ((512,), (2, 128), (2,), (2,))
    ])
    return lib


def _joint_qkvz_ba(pair, proj, ba):
    path = native_path()
    if not (path and is_capturing() and type(pair) is tuple
            and os.environ.get("KUTACC_Q4_BA2_MODE", "0") == "3"
            and 2048 <= pair[0].shape[0] <= 4096
            and getattr(ba, "_cpu920f_ba_logical_n", None) == 4):
        return None
    from sglang.srt.layers.quantization.modelslim.schemes.cpu920f_w8a8_dynamic import (
        validate_prequantized_activation,
    )

    scales = _q4_joint_scales(proj, ba)
    if scales is None:
        return None
    sw, sb = scales
    q, sx = validate_prequantized_activation(pair, 2048)
    _register_ba2(path)
    # The only workspace is the shared packed input. No inter-worker K reduction.
    packed = ops.alloc_buffer(q.shape[0] * 2048, dtype=torch.int8)
    from sglang.srt.hardware_backend.cpu_kunpeng.qwen.layout import Q4BA2Tail

    qkv, z, b, a = ops.q4_ba2_split(q, proj.weight, ba.weight, sx, sw, sb, packed, 3)
    return qkv, Q4BA2Tail(z, b, a)


@lru_cache(None)
def _register_ba4(path):

    from sglang.srt.graph import register_op

    lib = load_library(path)
    register_dispatch("q4_ba4", lib.q4_ba4_dispatch)
    register_op("q4_ba4", lambda q, *args: [
        ((q.shape[0], n), torch.bfloat16, 64) for n in (768, 4)
    ])
    return lib


def _verify_qkvz_ba(x, proj, ba):
    path = native_path()
    if not (path and is_capturing() and isinstance(x, torch.Tensor)
            and x.ndim == 2 and 0 < x.shape[0] <= 32 and x.shape[1] == 2048
            and x.device.type == "cpu" and x.dtype == torch.bfloat16 and x.is_contiguous()
            and getattr(ba, "_cpu920f_ba_logical_n", None) == 4):
        return None
    from sglang.srt.hardware_backend.cpu_kunpeng.qwen import q4_gdn_verify

    if not q4_gdn_verify.get():
        return None
    scales = _q4_joint_scales(proj, ba)
    if scales is None:
        return None
    sw, sb = scales
    _register_ba4(path)
    m = x.shape[0]
    # INT8 input and its packed copy, padded BF16 partials, FP32 scales.
    partial = 32 * m * 64 + 32 * ((4 * m + 31) // 32) * 32
    work = ops.alloc_buffer(m * (1024 + 1) + partial // 2, dtype=torch.float32)
    qkvz, compact = ops.q4_ba4(x, proj.weight, ba.weight, sw, sb, work)
    return qkvz, compact


@lru_cache(None)
def _register_hc18(path):

    from sglang.srt.graph import register_op

    lib = load_library(path)
    register_dispatch("q4_hc18", lib.q4_hc_gdn_dispatch)
    register_op("q4_hc18", lambda q, *args: [
        ((q.shape[0], n), torch.bfloat16, 64) for n in (8192, 8192, 2048, 768, 4)
    ])
    return lib


def _q4_joint_scales(proj, ba):
    from sglang.srt.layers.quantization.modelslim.schemes.cpu920f_w8a8_dynamic import (
        validate_readable_weight_scale,
    )

    for module, n, plan in ((proj, 768, (48, 1024)), (ba, 32, (32, 64))):
        if not (getattr(module, "_cpu920f_w8a8_packed", False)
                and getattr(module, "_cpu920f_w8a8_pack_plan", None) == plan
                and not getattr(module, "gather_output", False)
                and tuple(module.weight.shape) == (n, 2048)
                and module.weight.is_contiguous() and module.weight.device.type == "cpu"
                and module.weight.dtype == torch.int8 and getattr(module, "bias", None) is None):
            return None
    sw = validate_readable_weight_scale(proj, 768)
    sb = validate_readable_weight_scale(ba, 32)
    return sw, sb


class _HC18Projection:
    """The sole input of the next GDN, created and consumed on the same graph edge."""

    __slots__ = ("owner", "mixed", "qkvz", "ba")

    def __init__(self, owner, mixed, qkvz, ba):
        self.owner, self.mixed, self.qkvz, self.ba = owner, mixed, qkvz, ba


class Qwen4GDN(Qwen3_5GatedDeltaNet):
    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__(config, layer_id, quant_config, prefix=prefix)
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.ba import compact_ba

        self.in_proj_ba.compact_projection = compact_ba
        self.norm.output_gate_type = getattr(config, "output_gate_type", "silu")
        # The inherited GDN otherwise uses qwen.linear for its BF16 output.
        # Select the Q4 projection hooks before prepacking. Both paths invoke
        # the same public prepack operation with batch_size=1.
        if (native_path()
                and os.environ.get("KUTACC_Q4_GOUT_MODE", "1") in ("1", "2", "3")
                and getattr(self.out_proj, "_cpu_projection_role", None) == "gdn.out"
                and self.out_proj.weight.dtype == torch.bfloat16):
            self.out_proj._qwen4_fixed_pack = True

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

    def _hc18(self, args, norm, down, up):
        path = native_path()
        proj, ba = self.in_proj_qkvz, self.in_proj_ba
        if not (path and is_capturing() and native_path()
                and len(args) == 4 and 1 <= args[0].shape[0] <= 4
                and all(v.device.type == "cpu" for v in args)
                and getattr(ba, "_cpu920f_ba_logical_n", None) == 4):
            return None
        scales = _q4_joint_scales(proj, ba)
        if scales is None:
            return None
        sw, sb = scales
        _register_hc18(path)
        m = args[0].shape[0]
        hc = m * (8 * 8192 + 5 * 256) + 1024
        partial = 32 * m * 64 + 32 * ((4 * m + 31) // 32) * 32
        work = ops.alloc_buffer((hc + partial) // 2 + m * (1024 + 1), dtype=torch.float32)
        y, z, mixed, qkvz, compact = ops.q4_hc18(
            *args, norm.weight, down.weight, up.weight, proj.weight, ba.weight,
            sw, sb, work, float(norm.eps),
        )
        return y, z, _HC18Projection(self, mixed, qkvz, compact)

    def _forward_input_proj(self, hidden_states):
        if type(hidden_states) is _HC18Projection:
            from sglang.srt.hardware_backend.cpu_kunpeng.qwen import q4_gdn_verify

            if not (hidden_states.owner is self and is_capturing() and q4_gdn_verify.get()):
                raise RuntimeError("unexpected HC18 projection consumer")
            return hidden_states.qkvz, hidden_states.ba

        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.linear import (
            shared_activation,
        )

        verify = _verify_qkvz_ba(hidden_states, self.in_proj_qkvz, self.in_proj_ba)
        if verify is not None:
            return verify
        pair = hidden_states if type(hidden_states) is tuple else shared_activation(
            hidden_states, self.in_proj_qkvz, self.in_proj_ba
        )
        if isinstance(pair, tuple):
            joint = _joint_qkvz_ba(pair, self.in_proj_qkvz, self.in_proj_ba)
            if joint is not None:
                return joint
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

    def forward(self, residual, ids, positions, fb, local=False, *, next_hc=None, next_gdn=None):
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
                storage_tail=hasattr(fb, "_q4_prefill_live"),
            )
        if local and self.ple is not None:
            residual = self.attn_hyper_connection.local_rows(residual)
        if local and _aq_enabled(self, residual, fb):
            mixed, saved = self.attn_hyper_connection.mix(residual, local, defer_gather=True)
            branch = _aq_gather(self.attn_hyper_connection, mixed)
        else:
            branch, saved = self.attn_hyper_connection.mix(residual, local)
        branch = (
            self.linear_attn(branch, fb)
            if hasattr(self, "linear_attn")
            else self.self_attn(branch, positions, fb)
        )
        if hasattr(self, "linear_attn"):
            branch = reduce_chunk(branch, fb)
        # Do not precompute across a PLE, a layout change, or the final bridge.
        fuse = is_capturing() and fb.forward_mode.is_target_verify() and native_path()
        next_norm = next_hc.hc_norm if fuse and next_hc is not None else None
        residual = self.attn_hyper_connection.combine(
            branch, saved, next_norm=self.mlp_hyper_connection.hc_norm if fuse else None,
            next_mixer=self.mlp_hyper_connection if fuse else None,
        )
        source = residual[0] if isinstance(residual, tuple) else residual
        if local and self.mlp.can_gather_quantized(source, fb):
            # Keep the interleaved rows through per-token quantization.
            branch, saved = self.mlp_hyper_connection.mix(residual, local, defer_gather=True)
            return self.mlp_hyper_connection.combine(
                self.mlp(branch, fb, gather_quantized=True), saved, next_norm=next_norm,
                next_mixer=next_hc if fuse else None,
            )
        branch, saved = self.mlp_hyper_connection.mix(residual, local)
        return self.mlp_hyper_connection.combine(
            self.mlp(
                branch,
                fb,
                router_rows=saved[3] if len(saved) == 4 and saved[2] == "local" else None,
            ),
            saved,
            next_norm=next_norm,
            next_mixer=next_hc if fuse else None,
            next_gdn=next_gdn if fuse and not local else None,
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
            next_hc = next_gdn = None
            if (
                is_capturing() and forward_batch.forward_mode.is_target_verify()
                and native_path() and i + 1 < len(self.layers)
                and (not local or i + 1 != first_local) and self.layers[i + 1].ple is None
            ):
                next_hc = self.layers[i + 1].attn_hyper_connection
                if not local and native_path():
                    candidate = getattr(self.layers[i + 1], "linear_attn", None)
                    if type(candidate) is Qwen4GDN:
                        next_gdn = candidate
            hidden = layer(
                hidden, input_ids, positions, forward_batch, local and i >= first_local,
                next_hc=next_hc, next_gdn=next_gdn,
            )
        local_hc = hidden if local and kwargs.get("local_bridge", False) else None
        if local_hc is not None and mixer.block_inject_weight is None:
            # The last mixer would immediately undo the interleaving.
            bridge = self.resources.hc_bridge[: local_hc.shape[0]]
            ops.copy_kunpeng(bridge, local_hc)
            self.last_hc_hidden_states = bridge
            return mixer.mix(local_hc, final_shard=True)[0]
        if local:
            hidden = mixer.full_rows(hidden)
        tail_offsets = None
        bridge_source = local_hc if local_hc is not None else hidden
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


Q4_CPU_FUSED = os.getenv("SGLANG_KUNPENG_QWEN4_CPU_FUSED") == "1"
Q4_LAYOUT_ON_BIND = os.getenv("SGLANG_KUNPENG_QWEN4_LAYOUT") == "1"


class Qwen4ExpForConditionalGeneration(nn.Module):
    @staticmethod
    def init_local_receiver(scheduler):
        from dataclasses import replace

        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.scheduler import IdleGen2, LocalInbox

        receiver = scheduler.request_receiver
        if os.getenv("SGLANG_KUNPENG_QWEN4_POLL") != "1":
            return receiver, None
        inbox = LocalInbox(scheduler, native_path())
        idle = IdleGen2() if os.getenv("SGLANG_Q4_IDLE_GEN2") == "1" else None
        return replace(receiver, local_inbox=inbox), idle

    @staticmethod
    def commit_recurrent_states(*states):
        return torch.ops.q4_gcommit.selected(*states)

    @staticmethod
    def specialize_spec_worker(worker_cls):
        from sglang.srt.utils import is_cpu_920f

        if os.getenv("SGLANG_KUNPENG_QWEN4") == "1" and is_cpu_920f():
            from sglang.srt.speculative.eagle_worker import EAGLEWorker

            if worker_cls is EAGLEWorker:
                from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.eagle import Qwen4EagleWorker

                return Qwen4EagleWorker
        return worker_cls

    @staticmethod
    def get_mamba_pool_type(device, extra_buffer):
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.state_pool import pool_type
        return pool_type(device, extra_buffer)

    def create_mamba_radix_cache(self, params, args, group, rank, draft_worker):
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.radix_cache import Qwen4ChunkRadix
        from sglang.srt.mem_cache.mamba_radix_cache import MambaRadixCache

        if os.getenv("QWEN_PREFIX_CACHE") != "1" or params.disable:
            return MambaRadixCache(params)
        return Qwen4ChunkRadix(params, args, group, rank, self, draft_worker)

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
    # QSA consumes qsl/req/prefix/rope. No Qwen4 layer calls rowwise_gqa.
    # Fix the graph input set for the worker's lifetime.
    _kunpeng_skip_gqa_rows = os.getenv("SGLANG_KUNPENG_QWEN4_SKIP_GQA_ROWS") == "1"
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

    def _use_local_bridge(self, fb):
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4 import draft_tail

        return (
            draft_tail.local_bridge.get()
            and not hasattr(fb, "_q4_prefill_live")
            and fb.forward_mode.name == "EXTEND" and fb.batch_size == 1
            and fb.capture_hidden_mode is not None and fb.capture_hidden_mode.is_full()
            and fb.input_ids.numel() >= 2048 and fb.input_ids.numel() % 16 == 0
            and fb.mm_input_embeds is None and getattr(fb, "input_embeds", None) is None
            and not fb.return_logprob and fb.padded_static_len == -1
            and fb.extend_seq_lens is not None and fb.extend_seq_lens.numel() == 1
        )

    def get_kunpeng_graph_cache_signature(self, fb):
        if fb.forward_mode.is_target_verify():
            return int(getattr(fb.spec_info, "_q4_vocab_shard", 0))
        if hasattr(fb, "_q4_prefill_live"):
            return -2
        return -1 if self._use_local_bridge(fb) else 0

    def get_kunpeng_graph_inputs(self, fb):
        return [fb._qwen4_layout[name] for name in ("qsl", "req", "prefix", "rope")]

    def get_kunpeng_graph_fixed_tensors(self, fb=None):
        return list(self.buffers())

    def get_kunpeng_prefill_resources(self):
        return ()

    def move_kunpeng_resources(self, pool):
        self.__dict__.pop("_q4_commit_table", None)
        self._joint17_data = None
        move_resources(self, pool)

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, get_embedding=False, **kwargs):
        if input_ids.numel() == 0:
            result = empty_logits(self, input_ids)
            self.model.last_hc_hidden_states = result.hidden_states
            return result
        if not is_capturing():
            prepare_layout(forward_batch)
        signature = self.get_kunpeng_graph_cache_signature(forward_batch)
        hidden = self.model(input_ids, positions, forward_batch, local_bridge=signature == -1)
        shard = max(0, signature)
        if shard:
            from sglang.srt.layers.logits_processor import _enable_shm_fence
            tp = get_attention_tp_size()
            local = self.logits_processor._compute_lm_head(hidden, self.lm_head)
            if local.shape != (input_ids.numel(), shard) or shard * tp != self.text_config.vocab_size:
                raise RuntimeError("Unaligned vocab shard for greedy MTP")
            compact = ops.qwen4_vocab_lanes(local)
            if _enable_shm_fence:
                ops.shm_fence_kunpeng(tp)
            lanes = ops.shm_batched_allgather_kunpeng(compact, tp)
            out = LogitsProcessorOutput(next_token_logits=lanes)
        else:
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

    def _q4_commit_bindings(self):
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
        return live, snapshots, triples

    def _q4_current_bindings(self, live, snapshots, triples):
        # Check the registered buffers, not data_ptr(): a set_() on the same
        # Tensor is already visible to the native op. Replaced Tensors, layers
        # or dictionaries must never route a commit to the old storage.
        q, p = 0, triples * 3
        for layer in self.model.layers:
            modules = layer._modules
            attn = modules.get("self_attn")
            if attn is not None:
                b = attn._buffers
                if (q >= triples * 3 or b["qsa_raw"] is not live[q]
                        or b["qsa_rope"] is not live[q + 1]
                        or b["qsa_lengths"] is not live[q + 2]
                        or b["qsa_raw_checkpoints"] is not snapshots[q]
                        or b["qsa_rope_checkpoints"] is not snapshots[q + 1]
                        or b["qsa_checkpoint_lengths"] is not snapshots[q + 2]):
                    return False
                q += 3
            ple = modules.get("ple")
            if ple is not None:
                e = ple._modules["ple_embedding"]._buffers
                if (p >= len(live) or e["history"] is not live[p]
                        or ple._buffers["conv_state"] is not live[p + 1]
                        or e["history_checkpoints"] is not snapshots[p]
                        or ple._buffers["conv_checkpoints"] is not snapshots[p + 1]):
                    return False
                p += 2
        return q == triples * 3 and p == len(live)


    def _joint17_commit(self, backend, req, steps, tracks, tsteps):
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen import enabled

        if not enabled() or type(backend).__name__ != "KunpengHybridBackend":
            return False
        linear = backend.linear_attn_backend
        g = linear.req_to_token_pool.get_speculative_mamba2_params_all_layers()
        if g.temporal.device.type != "cpu":
            return False
        data = self.__dict__.get("_joint17_data")
        if data is None:
            live, snaps, triples = self._q4_commit_bindings()
            op = torch.ops.qwen4_verify_commit.selected
        else:
            op, live, snaps, triples = data
            # Reuse the two lists, never a stale tensor. The layer order and
            # live buffer identities are taken from this invocation.
            i, j = 0, 3 * triples
            for layer in self.model.layers:
                modules = layer._modules
                attn = modules.get("self_attn")
                if attn is not None:
                    if i >= 3 * triples:
                        self._joint17_data = None
                        return False
                    b = attn._buffers
                    live[i], live[i+1], live[i+2] = b["qsa_raw"], b["qsa_rope"], b["qsa_lengths"]
                    snaps[i], snaps[i+1], snaps[i+2] = (
                        b["qsa_raw_checkpoints"], b["qsa_rope_checkpoints"], b["qsa_checkpoint_lengths"]
                    )
                    i += 3
                ple = modules.get("ple")
                if ple is not None:
                    if j >= len(live):
                        self._joint17_data = None
                        return False
                    ngram = ple._modules["ple_embedding"]._buffers
                    live[j], live[j+1] = ngram["history"], ple._buffers["conv_state"]
                    snaps[j], snaps[j+1] = ngram["history_checkpoints"], ple._buffers["conv_checkpoints"]
                    j += 2
            if i != 3 * triples or j != len(live):
                self._joint17_data = None
                return False
        ok = op(
            g.temporal, g.conv[0], g.intermediate_ssm, g.intermediate_conv_window[0],
            linear.forward_metadata.mamba_cache_indices, steps, tracks, tsteps,
            req, live, snaps, triples,
        )
        if data is None and ok:
            self._joint17_data = (op, live, snaps, triples)
        return ok

    def commit_speculative_states(self, slots, steps):
        slots = slots.to(torch.int32).contiguous()
        steps = steps.to(torch.int32).contiguous()
        if os.getenv("SGLANG_KUNPENG_QWEN4_COMMIT_TABLE") == "1":
            table = self.__dict__.get("_q4_commit_table")
            if table is None or not self._q4_current_bindings(*table):
                self._q4_commit_table = table = self._q4_commit_bindings()
            live, snapshots, triples = table
        else:
            live, snapshots, triples = self._q4_commit_bindings()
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
            scratch = module.workspace.index_scratch
            assert base <= scratch.data_ptr() and scratch.data_ptr()+scratch.nbytes <= end

        if isinstance(module, Qwen4Attention):
            module._qsa_state = QSAState(
                **{name: getattr(module, "qsa_" + name) for name in vars(module._qsa_state)}
            )


def prepare_layout(fb):
    rows = fb.input_ids.numel()
    slots = fb.req_pool_indices
    B = slots.numel()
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
        if Q4_LAYOUT_ON_BIND:
            build = getattr(torch.ops.sgl_kernel, "qwen4_build_layout", None)
            uniform = mode.is_decode_or_idle() or target_verify
            starts = None if uniform else fb.extend_start_loc
            if (
                build is not None
                and (fb.seq_lens is None or fb.seq_lens.dtype in (torch.int32, torch.int64))
                and (
                    (uniform and rows % B == 0)
                    or (
                        not uniform
                        and starts is not None
                        and starts.device.type == "cpu"
                        and starts.shape == (B,)
                        and starts.dtype in (torch.int32, torch.int64)
                    )
                )
            ):
                if (Q4_CPU_FUSED and slots.device.type == "cpu" and slots.ndim == 1
                        and slots.dtype in (torch.int32, torch.int64) and slots.stride(0) == 1
                        and not slots.is_neg()):
                    qsl, prefix, rope, req = torch.ops.sgl_kernel.qwen4_layout_req(
                        pos, fb.seq_lens, starts, rows, slots
                    )
                else:
                    req = slots.to(torch.int32).contiguous()
                    qsl, prefix, rope = build(pos, fb.seq_lens, starts, rows, B)
                fb._qwen4_layout = dict(
                    qsl=qsl, req=req, prefix=prefix, rope=rope,
                    verify=verify, checkpoint_offset=max(0, draft_step),
                )
                return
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
    req = slots.to(torch.int32).contiguous()
    fb._qwen4_layout = {
        "qsl": qsl,
        "req": req,
        "prefix": prefix,
        "rope": rope,
        "verify": verify,
        "checkpoint_offset": max(0, draft_step),
    }
    if hasattr(fb, "_q4_prefill_live"):
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.prefill_bucket import add_inactive_tail
        add_inactive_tail(fb)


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
