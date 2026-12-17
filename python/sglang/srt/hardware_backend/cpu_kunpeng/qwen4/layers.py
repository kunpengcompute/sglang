"""Qwen4 HC/PLE model semantics over explicit public CPU GraphOps."""

from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from math import isqrt

import torch
from sglang.srt.graph import is_capturing, ops, register_op
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.backend import cast, contiguous
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.linear import declare_projection
from sglang.srt.layers.dp_attention import get_attention_tp_rank, get_attention_tp_size
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from torch import nn

_libraries = []


@lru_cache(None)
def register():
    from sgl_kernel import common_ops, graph_cpp

    lib = ctypes.CDLL(common_ops.__file__)
    shapes = {
        "qwen4_initial_norm": lambda x, w, eps: [((x.shape[0], 4 * x.shape[1]), x.dtype)],
        "qwen4_initial_combine": lambda x, b, g: [((x.shape[0], 4 * x.shape[1]), x.dtype)],
        "qwen4_tail_into": lambda x, qsl, out: [],
        "qwen4_silu_pack": lambda x, scale, tk: [(tuple(x.shape), x.dtype)] * 2,
        "qwen4_silu": lambda x, scale: [(tuple(x.shape), torch.bfloat16)],
        "qwen4_sigmul": lambda x, gate: [(tuple(x.shape), torch.bfloat16)],
        "qwen4_join": lambda hist, x: [
            ((1, x.shape[0], hist.shape[2] + x.shape[1]), torch.bfloat16)
        ],
        "qwen4_ssq_sum": lambda x: [((x.shape[0], 1), torch.float32)],
        "qwen4_verify_norm": lambda x, g, w, v, eps: [(tuple(x.shape), torch.bfloat16)],
        "qwen4_hc_expand4": lambda x: [((x.shape[0], 4 * x.shape[1]), x.dtype)],
        "qwen4_rope_": lambda *args: [],
        "qwen4_qsa_norm_gate": lambda x, w, e: [((x.shape[0], x.shape[1] // 2), x.dtype)] * 2,
        "qwen4_hc_norm": lambda x, w, g, e: [(tuple(x.shape), x.dtype)],
        "qwen4_hc_mix": lambda x, g, h: [((x.shape[0], x.shape[1] // h), x.dtype)],
        "qwen4_hc_combine": lambda r, n, b, w, h: [(tuple(r.shape), r.dtype)],
        "qwen4_hc_prepare_gate": lambda n, w, h: [((n.shape[0], h), n.dtype)],
        "qwen4_hc_combine_prepared": lambda r, b, g, h: [(tuple(r.shape), r.dtype)],
        "qwen4_ple_gate": lambda k, q, v, h: [(tuple(k.shape), k.dtype)],
        "qwen4_ple_hash": lambda ids, q, s, p, h, c, m, z, f, e, v: [
            ((ids.numel(), z.numel()), torch.int64)
        ],
        "qwen4_ple_conv_add": lambda x, g, w, q, s, p, a, c, r, d, v: [(tuple(x.shape), x.dtype)],
        "qwen4_ple_conv": lambda x, g, w, q, s, p, a, c, d, v: [(tuple(x.shape), x.dtype)],
    }
    for name, shape in shapes.items():
        info = graph_cpp.OpInfo()
        info.dispatch_fn = ctypes.cast(
            getattr(lib, name.rstrip("_") + "_dispatch"), ctypes.c_void_p
        ).value
        graph_cpp.GraphOpRegistry.instance().register_op(name, info)
        register_op(name, shape, getattr(torch.ops.sgl_kernel, name))
    _libraries.append(lib)


def linear(hidden, module):
    value = module(hidden)
    return value[0] if isinstance(value, tuple) else value


class GroupedGemmaNorm(nn.Module):
    def __init__(self, width, group, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width, dtype=torch.bfloat16))
        self.group = group
        self.eps = eps

    def forward(self, x):
        register()
        return ops.qwen4_hc_norm(contiguous(x), self.weight, self.group, float(self.eps))


class HyperConnection(nn.Module):
    def __init__(self, config, use_combine=True):
        super().__init__()
        self.hc = config.hc_count
        self.hidden = config.hidden_size
        self.hc_tp_rank = get_attention_tp_rank()
        self.hc_tp_size = get_attention_tp_size()
        self.hc_norm = GroupedGemmaNorm(self.hc * self.hidden, self.hidden, config.rms_norm_eps)
        self.input_mix_weight_down = ReplicatedLinear(
            self.hc * self.hidden,
            config.hc_lowrank,
            bias=False,
            quant_config=None,
            params_dtype=torch.bfloat16,
        )
        self.input_mix_weight_up = ReplicatedLinear(
            config.hc_lowrank,
            self.hc * self.hidden,
            bias=False,
            quant_config=None,
            params_dtype=torch.bfloat16,
        )
        for module in (self.input_mix_weight_down, self.input_mix_weight_up):
            declare_projection(module, "qwen4.hc")
            module._qwen4_fixed_pack = True
        self.block_inject_weight = (
            nn.Linear(self.hc * self.hidden, self.hc, bias=False, dtype=torch.bfloat16)
            if use_combine
            else None
        )

    def local_rows(self, full):
        return contiguous(full[self.hc_tp_rank :: self.hc_tp_size])

    def full_rows(self, local):
        # Batched gather interleaves TP ranks within each local row.
        return ops.shm_batched_allgather_kunpeng(local, self.hc_tp_size).view(
            local.shape[0] * self.hc_tp_size, local.shape[1]
        )

    def mix(self, residual, local=False):
        register()
        rows = residual.shape[0]
        shard = (
            not local
            and is_capturing()
            and self.hc_tp_size == 16
            and rows > 128
            and rows % self.hc_tp_size == 0
        )
        mix_residual = residual
        if shard:
            mix_residual = residual[self.hc_tp_rank :: self.hc_tp_size]
        initial = local and self.hc == 4 and residual.shape[1] == self.hidden
        normalized = (
            ops.qwen4_initial_norm(mix_residual, self.hc_norm.weight, float(self.hc_norm.eps))
            if initial
            else self.hc_norm(mix_residual)
        )
        if (
            not local
            and not shard
            and self.hc_tp_size == 16
            and rows > 128
            and rows % self.hc_tp_size == 0
        ):
            local_rows = rows // self.hc_tp_size
            first = self.hc_tp_rank * local_rows
            local_logits = linear(
                normalized[first : first + local_rows], self.input_mix_weight_down
            )
            logits = ops.shm_batched_allgather_kunpeng(
                local_logits.view(1, -1), self.hc_tp_size
            ).view(rows, local_logits.shape[-1])
        else:
            logits = linear(normalized, self.input_mix_weight_down)
        up = self.input_mix_weight_up
        plan = getattr(up, "_qwen4_dense_pack_plan", None)
        if plan and not plan["small_output"] and logits.dtype == torch.bfloat16:
            from .linear import apply_dense

            activated, packed = ops.qwen4_silu_pack(logits, 1.0 / self.hc, plan["tile_k"])
            logits = apply_dense(up, activated, packed=packed)
        else:
            logits = (
                ops.qwen4_silu(logits, 1.0 / self.hc)
                if logits.dtype == torch.bfloat16
                else ops.tensor_unary(ops.tensor_scalar(logits, 1.0 / self.hc, 1), 5)
            )
            logits = linear(logits, up)
        mixed = ops.qwen4_hc_mix(normalized, logits, self.hc)
        if local:
            gates = ops.qwen4_hc_prepare_gate(normalized, self.block_inject_weight.weight, self.hc)
            return self.full_rows(mixed), (residual, gates, "local", mixed)
        if shard:
            gates = None
            if self.block_inject_weight is not None:
                gates = ops.qwen4_hc_prepare_gate(
                    normalized, self.block_inject_weight.weight, self.hc
                )
                gates = ops.shm_batched_allgather_kunpeng(gates, self.hc_tp_size).view(
                    rows, self.hc
                )
            return self.full_rows(mixed), (residual, gates, "prepared_gate", mixed)
        return mixed, (residual, normalized)

    def combine(self, branch, saved):
        if len(saved) == 4 and saved[2] == "local":
            if saved[0].shape[1] == self.hidden and self.hc == 4:
                return ops.qwen4_initial_combine(saved[0], self.local_rows(branch), saved[1])
            return ops.qwen4_hc_combine_prepared(
                saved[0], self.local_rows(branch), saved[1], self.hc
            )
        if len(saved) == 4 and saved[2] == "prepared_gate":
            return ops.qwen4_hc_combine_prepared(saved[0], branch, saved[1], self.hc)
        return ops.qwen4_hc_combine(
            saved[0], saved[1], branch, self.block_inject_weight.weight, self.hc
        )


class BatchMetadata(nn.Module):
    """Shape constants are fixed; all per-request values remain graph inputs."""

    def __init__(self, max_rows=4096, max_requests=128):
        super().__init__()
        self.register_buffer(
            "row_constants", torch.arange(max_rows + 1, dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "req_constants", torch.arange(max_requests + 1, dtype=torch.int32), persistent=False
        )

    def forward(self, fb, rows):
        slots = cast(fb.req_pool_indices, torch.int32)
        B = slots.numel()
        mode = fb.forward_mode
        verify = mode.is_target_verify()
        if mode.is_decode_or_idle() or verify:
            steps = rows // B
            qsl = ops.tensor_scalar(self.req_constants[: B + 1], steps, 1)
            prefix = ops.tensor_scalar(cast(fb.seq_lens, torch.int32), -steps, 0)
        else:
            qsl = ops.cat_kunpeng(
                cast(fb.extend_start_loc, torch.int32), self.row_constants[rows : rows + 1], 0
            )
            prefix = cast(fb.extend_prefix_lens, torch.int32)
        return qsl, slots, prefix, verify


class NGramEmbedding(nn.Module):
    def __init__(self, config, layer_index=0):
        super().__init__()
        self.config = config
        self.ngram_size = config.ngram_size
        self.heads = (config.ngram_size - 1) * config.heads_per_ngram
        self.dim = config.ple_embed_dim // self.heads
        # The checkpoint carries these exact values; initialize only for shape.
        self.register_buffer("layer_multipliers", torch.ones(self.ngram_size, dtype=torch.int64))
        self.register_buffer("ngram_heads_vocab_sizes", torch.ones(self.heads, dtype=torch.int64))
        self.register_buffer("ngram_heads_offsets", torch.zeros(self.heads, dtype=torch.int64))
        vocab = int(config.ngram_vocab_size_base) - 1
        total = 0
        for _ in range(self.heads):
            vocab += 1
            while any(vocab % d == 0 for d in range(2, isqrt(vocab) + 1)):
                vocab += 1
            total += vocab
        align = config.make_ngram_vocab_size_divisible_by
        total = ((total + align - 1) // align) * align
        self.table_rows = total
        self.shard_parts = int(getattr(config, "split_ngram_parts", 1))
        self.ngram_embedding = VocabParallelEmbedding(total, self.dim, params_dtype=torch.bfloat16)
        self.ngram_embedding._qwen4_ple_ddr = True
        self.ngram_embedding._kunpeng_weight_memory_tier = "ddr"
        self.max_slots = int(os.environ.get("SGLANG_KUNPENG_MAX_REQS", "8")) + 1
        self.register_buffer(
            "history", torch.zeros(self.max_slots, 2, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "history_checkpoints",
            torch.zeros(self.max_slots, 5, 2, dtype=torch.int64),
            persistent=False,
        )

    def forward(self, ids, qsl, slots, prefix, verify):
        register()
        hashed = ops.qwen4_ple_hash(
            ids,
            qsl,
            slots,
            prefix,
            self.history,
            self.history_checkpoints,
            self.layer_multipliers,
            self.ngram_heads_vocab_sizes,
            self.ngram_heads_offsets,
            int(self.config.eos_token_id),
            verify,
        )
        # Lookup emits [M * heads, dim]. Reduce after grouping the heads so
        # the eager SHM row count stays M, within the shared max-token budget.
        table = self.ngram_embedding
        shard = table.shard_indices
        local = table.quant_method.embedding(
            table,
            hashed.reshape(-1),
            org_vocab_start=shard.org_vocab_start_index,
            org_vocab_end=shard.org_vocab_end_index,
            num_org_vocab_padding=shard.num_org_vocab_padding,
            added_vocab_start=shard.added_vocab_start_index,
            added_vocab_end=shard.added_vocab_end_index,
        ).view(ids.numel(), -1)
        ops.shm_allreduce_kunpeng(local)
        return local

    def load_shard(self, index, weight):
        # Exported contiguous pieces intersect this rank's existing vocab shard.
        shard_rows = (self.table_rows + self.shard_parts - 1) // self.shard_parts
        start = index * shard_rows
        end = start + weight.shape[0]
        target = self.ngram_embedding.weight
        local_start = self.ngram_embedding.shard_indices.org_vocab_start_index
        local_end = self.ngram_embedding.shard_indices.org_vocab_end_index
        lo = max(start, local_start)
        hi = min(end, local_end)
        if hi > lo:
            target.data[lo - local_start : hi - local_start].copy_(weight[lo - start : hi - start])

    def commit(self, slots, steps):
        for slot, step in zip(slots.tolist(), steps.tolist()):
            if slot >= 0 and step >= 0:
                self.history[slot].copy_(self.history_checkpoints[slot, step + 1])


class PLELayer(nn.Module):
    def __init__(self, config, layer_id, quant_config=None, prefix=""):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        H = config.hidden_size
        self.width = H * config.hc_count
        self.hc = config.hc_count
        self.ple_embedding = NGramEmbedding(config)
        self.key_proj = ReplicatedLinear(
            config.ple_embed_dim,
            self.width,
            bias=False,
            quant_config=None,
            params_dtype=torch.bfloat16,
        )
        self.value_proj = ReplicatedLinear(
            config.ple_embed_dim, H, bias=False, quant_config=None, params_dtype=torch.bfloat16
        )
        for m in (self.key_proj, self.value_proj):
            declare_projection(m, "qwen4.ple")
            m._qwen4_fixed_pack = True
        self.norm_key = GroupedGemmaNorm(self.width, H, config.rms_norm_eps)
        self.norm_query = GroupedGemmaNorm(self.width, H, config.rms_norm_eps)
        self.norm_conv = GroupedGemmaNorm(self.width, H, config.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            self.width,
            self.width,
            config.ple_conv_kernel_size,
            groups=self.width,
            bias=False,
            dtype=torch.bfloat16,
        )
        self.dilation = config.ngram_size
        hist = (config.ple_conv_kernel_size - 1) * self.dilation
        slots = self.ple_embedding.max_slots
        self.register_buffer(
            "conv_state",
            torch.zeros(slots, self.width, hist, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "conv_checkpoints",
            torch.zeros(slots, 5, self.width, hist, dtype=torch.bfloat16),
            persistent=False,
        )

    def forward(self, residual, ids, metadata):
        qsl, slots, prefix, verify = metadata
        embedding = self.ple_embedding(ids, qsl, slots, prefix, verify)
        from .linear import apply_dense

        kp = getattr(self.key_proj, "_qwen4_dense_pack_plan", None)
        vp = getattr(self.value_proj, "_qwen4_dense_pack_plan", None)
        if (
            kp
            and vp
            and not kp["small_output"]
            and not vp["small_output"]
            and kp["tile_k"] == vp["tile_k"]
            and kp["k"] == vp["k"]
        ):
            packed = ops.bf16_gemm_pack_kunpeng(embedding, embedding.shape[0], kp["tile_k"])
            key = self.norm_key(apply_dense(self.key_proj, embedding, packed=packed))
            value = apply_dense(self.value_proj, embedding, packed=packed)
        else:
            key = self.norm_key(linear(embedding, self.key_proj))
            value = linear(embedding, self.value_proj)
        query = self.norm_query(residual)
        gated = ops.qwen4_ple_gate(key, query, value, self.hc)
        conv_input = self.norm_conv(gated)
        return ops.qwen4_ple_conv_add(
            conv_input,
            gated,
            self.conv1d.weight,
            qsl,
            slots,
            prefix,
            self.conv_state,
            self.conv_checkpoints,
            residual,
            self.dilation,
            verify,
        )

    def commit(self, slots, steps):
        self.ple_embedding.commit(slots, steps)
        for slot, step in zip(slots.tolist(), steps.tolist()):
            if slot >= 0 and step >= 0:
                self.conv_state[slot].copy_(self.conv_checkpoints[slot, step + 1])


def lm_head_linear(hidden, head, bias=None):
    from sglang.srt.hardware_backend.cpu_kunpeng.qwen4.linear import apply_dense

    return apply_dense(head, hidden, bias)
