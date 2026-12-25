"""Qwen4 HC/PLE model semantics over explicit public CPU GraphOps."""

from __future__ import annotations

from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import native_path
import ctypes
import os
from functools import lru_cache
from math import isqrt

import torch
from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import load_library, register_dispatch
from sglang.srt.graph import is_capturing, ops, register_op
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.backend import cast, contiguous
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.linear import declare_projection
from sglang.srt.layers.dp_attention import get_attention_tp_rank, get_attention_tp_size
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from torch import nn

_libraries = []


def _check_compute_team(lib):
    """Check the linked SDK, not a separately loaded copy or an environment hint."""
    # Linux/AArch64 C++ ABI for the public int64_t kutacc::get_thread_num().
    # The tiling table and CPU920F weight pack both require 32 tile tasks.
    try:
        get_workers = lib._ZN6kutacc14get_thread_numEv
    except AttributeError as exc:
        raise RuntimeError("Missing kutacc::get_thread_num() in the loaded Qwen4 SDK") from exc
    get_workers.argtypes = []
    get_workers.restype = ctypes.c_int64
    workers = get_workers()
    if workers != 32:
        raise RuntimeError(
            f"Qwen4 packed GEMM needs 32 compute workers, got {workers} from KuTACC. "
            "Check the linked library, KUPL_EXECUTOR_COUNT and the SDK build option "
            "KUTACC_ASYNC_LAUNCH (synchronous KuPL build requires --async_launch=off)."
        )


@lru_cache(None)
def register():
    from sgl_kernel import common_ops, graph_cpp

    lib = ctypes.CDLL(common_ops.__file__)
    _check_compute_team(lib)
    shapes = {
        "qwen4_vocab_lanes": lambda x: [((x.shape[0], 64), x.dtype)],
        "qwen4_draft_terms": lambda x, lanes: [
            ((x.shape[0], ((x.shape[1] // 32 + 1) * 2 + 31) // 32 * 32), x.dtype)
        ],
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
    overrides = _hc7_overrides()
    for name, shape in shapes.items():
        info = graph_cpp.OpInfo()
        info.dispatch_fn = ctypes.cast(
            overrides.get(name, getattr(lib, name.rstrip("_") + "_dispatch")), ctypes.c_void_p
        ).value
        graph_cpp.GraphOpRegistry.instance().register_op(name, info)
        register_op(name, shape, getattr(torch.ops.sgl_kernel, name))
    _libraries.append(lib)


@lru_cache(None)
def _residual_module(path):
    lib = load_library(path)
    _libraries.append(lib)
    return lib


def _hc7_overrides():
    path = native_path()
    if not path:
        return {}
    mapping = {}
    for op, key in (("mix", "mix"), ("combine_prepared", "prepared")):
        if os.environ.get(f"KUTACC_Q4_HC7_{key.upper()}") == "6":
            mapping[f"qwen4_hc_{op}"] = getattr(_residual_module(path), f"q4_hc7_{key}_dispatch")
    return mapping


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


@lru_cache(None)
def _register_hc3_mix(path):
    lib = load_library(path)
    register_dispatch("q4_hc3_mix", lib.q4_hc_mix_dispatch)
    register_op("q4_hc3_mix", lambda x, d, u, tmp, mode: [((x.shape[0], 2048), x.dtype, 64)])
    _libraries.append(lib)


@lru_cache(None)
def _register_hc13(path):
    lib = load_library(path)
    register_dispatch("q4_hc13", lib.q4_hc_down_dispatch)
    register_op("q4_hc13", lambda x, d, tmp, mode: [((x.shape[0], 256), x.dtype, 64)])
    _libraries.append(lib)


@lru_cache(None)
def _register_hc14(path):
    lib = load_library(path)
    register_dispatch("q4_hc14", lib.q4_hc_up_dispatch)
    register_op("q4_hc14", lambda x, d, u, tmp, mode: [((x.shape[0], 2048), x.dtype, 64)])
    _libraries.append(lib)


def _hc13_mix(model, normalized):
    path = native_path()
    if not path or not is_capturing():
        return None
    mode = int(os.environ.get("KUTACC_Q4_HC13_MODE", "0"))
    down, up = model.input_mix_weight_down, model.input_mix_weight_up
    d = getattr(down, "_qwen4_dense_pack_plan", None)
    u = getattr(up, "_qwen4_dense_pack_plan", None)
    m, h = normalized.shape
    if not (
        mode == 4 and model.hc == 4 and 64 <= m <= 512 and h == 8192
        and d and u and not d["small_output"] and not u["small_output"]
        and (d["n"], d["k"], d["tile_n"], d["tile_k"]) == (256, 8192, 32, 2048)
        and (u["n"], u["k"], u["tile_n"], u["tile_k"]) == (8192, 256, 256, 256)
        and normalized.dtype == torch.bfloat16 and normalized.is_contiguous()
        and all(getattr(layer, "_qwen4_dense_output_dtype", torch.bfloat16) == torch.bfloat16
                and layer.bias is None and layer.weight.is_contiguous()
                and layer.weight.dtype == torch.bfloat16 for layer in (down, up))
    ):
        return None
    from .linear import apply_dense

    _register_hc13(path)
    tmp = ops.alloc_buffer(m * (2 * h + 4 * 256), dtype=torch.bfloat16)
    packed = ops.q4_hc13(normalized, down.weight, tmp, mode)
    up_path = native_path()
    up_mode = os.environ.get("KUTACC_Q4_HC14_MODE", "0")
    if up_path and up_mode == "3" and 256 <= m <= 512:
        _register_hc14(up_path)
        # Each worker owns a private 64-row, four-branch slab.
        scratch = ops.alloc_buffer(32 * 64 * 4 * 128, dtype=torch.bfloat16)
        mixed = ops.q4_hc14(normalized, packed, up.weight, scratch, 3)
        return mixed
    # With packed= present, apply_dense uses the first tensor only for shape.
    logits = apply_dense(up, packed, packed=packed)
    return ops.qwen4_hc_mix(normalized, logits, model.hc)


def _small_mix_weights(model, normalized, max_rows):
    down, up = model.input_mix_weight_down, model.input_mix_weight_up
    d = getattr(down, "_qwen4_dense_pack_plan", {})
    u = getattr(up, "_qwen4_dense_pack_plan", {})
    m, h = normalized.shape
    n = d.get("n", 0)
    limit = int(os.environ.get("KUTACC_Q4_HC3_LIMIT", "32"))
    mode = int(os.environ.get("KUTACC_Q4_HC3_MODE", "17"))
    if not (
        0 < m <= min(limit, max_rows)
        and mode == 17 and model.hc == 4
        and (h, n) == (8192, 256)
        and (d.get("k"), d.get("tile_n"), d.get("tile_k")) == (h, n // 8, h // 4)
        and (u.get("k"), u.get("n"), u.get("tile_n"), u.get("tile_k")) == (n, h, h // 32, n)
        and normalized.is_contiguous()
        and normalized.dtype == torch.bfloat16
        and all(getattr(layer, "_qwen4_dense_output_dtype", torch.bfloat16) == torch.bfloat16
                and layer.bias is None and layer.weight.is_contiguous()
                and layer.weight.dtype == torch.bfloat16 for layer in (down, up))
    ):
        return None
    return down, up, m, h, n


def _hc3_mix(model, normalized):
    path = native_path()
    if not path or not is_capturing():
        return None
    weights = _small_mix_weights(model, normalized, 32)
    if weights is None:
        return None
    down, up, m, h, n = weights
    _register_hc3_mix(path)
    work = m * (8 * h + 5 * n) + 1024
    tmp = ops.alloc_buffer(work, dtype=torch.bfloat16)
    return ops.q4_hc3_mix(normalized, down.weight, up.weight, tmp, 17)


@lru_cache(None)
def _register_hc10(path):
    import os

    lib = load_library(path)
    register_dispatch("q4_hc10", lib.q4_hc_norm_dispatch)
    register_op("q4_hc10", lambda x, *args: [(tuple(x.shape), x.dtype), (tuple(x.shape), x.dtype)])
    return lib


@lru_cache(None)
def _register_hc16(path):
    lib = load_library(path)
    register_dispatch("q4_hc16", lib.q4_hc_local_dispatch)
    register_op("q4_hc16", lambda x, *args: [
        (tuple(x.shape), x.dtype, 64),
        (tuple(x.shape), x.dtype, 64),
        ((x.shape[0], 2048), x.dtype, 64),
    ])
    return lib


def _hc16_join(model, norm, args, pre, extra, next_gdn=None):
    path = native_path()
    if not (path and model is not None and model.hc_norm is norm
            and native_path()):
        return None
    weights = _small_mix_weights(model, args[0], 4)
    if weights is None:
        return None
    down, up, m, h, n = weights
    if tuple(down.weight.shape) != (n, h) or tuple(up.weight.shape) != (h, n):
        return None
    if not pre and not extra and next_gdn is not None:
        joint = next_gdn._hc18(args, norm, down, up)
        if joint is not None:
            return joint
    _register_hc16(path)
    tmp = ops.alloc_buffer(m * (8 * h + 5 * n) + 1024, dtype=torch.bfloat16)
    rank = extra[0] if extra else 0
    y, z, mixed = ops.q4_hc16(
        *args, norm.weight, down.weight, up.weight, tmp, pre, float(norm.eps), rank
    )
    return y, z, mixed


def _hc10_join(layer, branch, saved, next_norm, next_mixer=None, next_gdn=None):
    path = native_path()
    if not path or next_norm is None or not is_capturing():
        return None
    if os.environ.get("KUTACC_Q4_HC10_MODE") != "5":
        return None
    r, x = saved[:2]
    m = r.shape[0]
    pre = len(saved) == 4 and saved[2] == "local"
    if not (
        (pre or len(saved) == 2)
        and 1 <= m <= 32
        and layer.hc == 4 and layer.hidden == next_norm.group == 2048
        and tuple(r.shape) == (m, 8192)
        and tuple(x.shape) == (m, 4 if pre else 8192)
        and tuple(next_norm.weight.shape) == (8192,)
        and tuple(branch.shape) == (m * layer.hc_tp_size if pre else m, 2048)
        and all(t.dtype == torch.bfloat16 and t.is_contiguous()
                for t in (r, x, next_norm.weight, branch))
    ):
        return None
    stride = pre and os.environ.get("KUTACC_Q4_HC10_STRIDE") == "1" and 1 <= layer.hc_tp_size <= 1024
    extra = (int(layer.hc_tp_rank),) if stride else ()
    if pre:
        if os.environ.get("KUTACC_Q4_HC10_PREPARED", "1") != "1":
            return None
        args = (r, x, branch if stride else layer.local_rows(branch))
    else:
        w = layer.block_inject_weight.weight
        if w.dtype != torch.bfloat16 or not w.is_contiguous() or tuple(w.shape) != (4, 8192):
            return None
        args = (r, x, branch, w)
    if m <= 4:
        fused = _hc16_join(next_mixer, next_norm, args, pre, extra, next_gdn)
        if fused is not None:
            return fused
    _register_hc10(path)
    y, z = ops.q4_hc10(*args, next_norm.weight, pre, float(next_norm.eps), *extra)
    return y, z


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

    def mix(self, residual, local=False, *, defer_gather=False, final_shard=False):
        register()
        ready = None
        mixed = None
        if isinstance(residual, tuple):
            if len(residual) == 3:
                residual, ready, mixed = residual
            else:
                residual, ready = residual
        rows = residual.shape[0]
        shard = final_shard or (
            not local
            and is_capturing()
            and self.hc_tp_size == 16
            and rows > 128
            and rows % self.hc_tp_size == 0
        )
        mix_residual = residual
        if shard and not final_shard:
            mix_residual = residual[self.hc_tp_rank :: self.hc_tp_size]
        initial = local and self.hc == 4 and residual.shape[1] == self.hidden
        normalized = ready if ready is not None else (
            ops.qwen4_initial_norm(mix_residual, self.hc_norm.weight, float(self.hc_norm.eps))
            if initial
            else self.hc_norm(mix_residual)
        )
        if mixed is None:
            mixed = _hc3_mix(self, normalized)
        if mixed is None and (local or shard):
            mixed = _hc13_mix(self, normalized)
        if mixed is None:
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
            # Preserve saved[3] and the local router. Delay only the gate dot
            # when HC16 can read the strided branch itself. The normalized
            # input remains a live graph tensor until combine().
            defer_gate = (
                is_capturing() and not defer_gather and 0 < rows <= 4
                and self.hc_tp_size == 16 and self.hc == 4 and self.hidden == 2048
                and tuple(residual.shape) == tuple(normalized.shape) == (rows, 8192)
                and os.environ.get("KUTACC_Q4_HC22") == "1"
                and os.environ.get("KUTACC_Q4_HC10_MODE") == "5"
                and os.environ.get("KUTACC_Q4_HC10_STRIDE") == "1"
                and native_path()
            )
            gate_input = normalized if defer_gate else ops.qwen4_hc_prepare_gate(
                normalized, self.block_inject_weight.weight, self.hc
            )
            return (mixed if defer_gather else self.full_rows(mixed)), (residual, gate_input, "local", mixed)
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

    def combine(self, branch, saved, *, next_norm=None, next_mixer=None, next_gdn=None):
        if len(saved) == 4 and saved[2] == "local" and saved[1].shape[1] == 8192:
            r, x, _, mixed = saved
            w = self.block_inject_weight.weight
            if (next_norm is not None and next_mixer is not None
                    and tuple(branch.shape) == (r.shape[0] * self.hc_tp_size, self.hidden)
                    and tuple(w.shape) == (4, 8192)
                    and tuple(next_norm.weight.shape) == (8192,)
                    and all(t.is_contiguous() and t.dtype == torch.bfloat16
                            for t in (x, branch, w, next_norm.weight))):
                pair = _hc16_join(next_mixer, next_norm, (r, x, branch, w),
                                  False, (int(self.hc_tp_rank),))
                if pair is not None:
                    return pair
            # Last layer or unavailable projection plan. Restore the old ABI.
            saved = (r, ops.qwen4_hc_prepare_gate(x, w, self.hc), "local", mixed)
        if next_norm is not None:
            pair = _hc10_join(self, branch, saved, next_norm, next_mixer, next_gdn)
            if pair is not None:
                return pair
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


@lru_cache(None)
def _register_pc(path):
    lib = load_library(path)
    register_dispatch("q4_pc", lib.q4_pc_dispatch)
    register_op("q4_pc", lambda x, *args: [(tuple(x.shape), x.dtype)])
    return lib


def _pc_conv(x, g, w, qsl, slots, prefix, state, cp, residual, dilation, verify):
    args = (x, g, w, qsl, slots, prefix, state, cp, residual, dilation, verify)
    path = native_path()
    if not (
        path and is_capturing() and not verify and dilation == 3
        and x.dim() == 2 and x.shape[1] == 8192 and x.shape[0] >= 64
        and slots.numel() == 1 and qsl.numel() == 2
        and os.environ.get("KUTACC_Q4_PC_MODE") == "3"
    ):
        return ops.qwen4_ple_conv_add(*args)
    _register_pc(path)
    y = ops.q4_pc(*args)
    return y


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


def _ple_rows(layer, embedding, residual, kp, vp, verify):
    if os.environ.get("KUTACC_Q4_PLE_ROWS") != "1" or verify or not is_capturing():
        return None
    from sglang.srt.distributed import get_tensor_model_parallel_world_size
    from .linear import apply_dense

    size = get_attention_tp_size()
    rank = get_attention_tp_rank()
    rows = embedding.shape[0]
    if not (
        size == 16 == get_tensor_model_parallel_world_size()
        and 0 <= rank < size
        # qwen4_hc_norm changes from scalar FMA to ordered SVE above 128 rows.
        and rows // size > 128
        and rows % (size * 64) == 0
        and layer.hc == 4
        and embedding.dtype == residual.dtype == torch.bfloat16
        and tuple(embedding.shape) == (rows, 2048)
        and tuple(residual.shape) == (rows, 8192)
        and embedding.is_contiguous()
        and residual.is_contiguous()
        and kp and vp
        and not kp["small_output"] and not vp["small_output"]
        and kp["tile_k"] == vp["tile_k"] == kp["k"] == vp["k"] == 2048
        and kp["n"] == 8192 and vp["n"] == 2048
        and kp["tile_n"] == 256 and vp["tile_n"] == 64
        and layer.key_proj.bias is None and layer.value_proj.bias is None
    ):
        return None
    # Each rank works on complete contiguous rows. Both original and local
    # GEMMs must use only complete 64-row groups (896-wide BF16 rounding).
    count = rows // size
    first = rank * count
    stop = first + count
    def gather(x):
        out = ops.alloc_buffer(rows * x.shape[1], dtype=x.dtype).view(rows, x.shape[1])
        ops.shm_allgather_kunpeng(x, out)
        return out

    def project(x, r):
        a = ops.bf16_gemm_pack_kunpeng(x, x.shape[0], kp["tile_k"])
        k = apply_dense(layer.key_proj, x, packed=a)
        key = layer.norm_key(k)
        v = apply_dense(layer.value_proj, x, packed=a)
        q = layer.norm_query(r)
        return ops.qwen4_ple_gate(key, q, v, layer.hc), k, v

    local, k, v = project(embedding[first:stop], residual[first:stop])
    result = gather(local)
    return result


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
        self.midpoint_stride = 0
        if os.environ.get("QWEN_PREFIX_CACHE") == "1":
            from sglang.srt.server_args import get_global_server_args
            args = get_global_server_args()
            self.midpoint_stride = args.mamba_checkpoint_stride_pages * args.page_size
            assert args.chunked_prefill_size == 2 * self.midpoint_stride
            # Single request, no overlap. Captured copy has a fixed destination.
            self.register_buffer("midpoint_input", torch.empty(
                (hist, self.width), dtype=torch.bfloat16), persistent=False)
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

    def forward(self, residual, ids, metadata, *, storage_tail=False):
        qsl, slots, prefix, verify = metadata
        embedding = self.ple_embedding(ids, qsl, slots, prefix, verify)
        from .linear import apply_dense

        kp = getattr(self.key_proj, "_qwen4_dense_pack_plan", None)
        vp = getattr(self.value_proj, "_qwen4_dense_pack_plan", None)
        gated = _ple_rows(self, embedding, residual, kp, vp, verify)
        if gated is None:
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
        step = self.midpoint_stride
        if step and not verify and conv_input.shape[0] > step:
            # The storage-only segment does not own a request or a checkpoint.
            # The preceding 2048 bucket guarantees the live sequence covers step.
            assert slots.numel() == 1 + int(storage_tail)
            assert qsl.numel() == slots.numel() + 1
            rows = self.midpoint_input.shape[0]
            ops.copy_kunpeng(self.midpoint_input, conv_input[step-rows:step])
        return _pc_conv(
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
