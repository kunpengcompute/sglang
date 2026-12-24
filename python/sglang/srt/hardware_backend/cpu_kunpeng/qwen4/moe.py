"""Qwen4 single-node EP experts using existing SME GEMMs and SHM reduction.

All slots are owned experts. Draft weights stay BF16.
"""

from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import native_path
import ctypes
import re
from functools import lru_cache

import torch
from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import load_library, register_dispatch
from sglang.srt.graph import is_capturing, ops, register_op
from torch import nn

_libraries = []


def _gate_sigmoid(gate, verify, m):
    import os

    table = native_path()
    if (table and verify and 0 < m <= 128 and gate.dtype == torch.bfloat16
            and gate.shape == (m, 1) and gate.device.type == "cpu" and gate.is_contiguous()):
        _register_q4_moe_sigmoid(table)
        return ops.q4_moe_sigmoid(gate)
    return ops.tensor_unary(gate, 4)


@lru_cache(None)
def _q4_shared_expert_library(path):
    lib = load_library(path)
    lib.q4_shared_expert_supported.restype = ctypes.c_int
    if not lib.q4_shared_expert_supported():
        return None
    register_dispatch("q4_shared_expert", lib.q4_shared_expert_dispatch)
    register_op("q4_shared_expert", lambda q, gu, down, *args: [
        ((q.shape[0], down.shape[0]), torch.bfloat16)
    ])
    return lib


def _q4_shared_expert(mlp, pair, forward_batch):
    import os

    path = native_path()
    if not (path and is_capturing() and forward_batch is not None
            and forward_batch.forward_mode.is_target_verify()
            and os.environ.get("KUTACC_Q4_SMALL") == "5"):
        return None
    gu, down = mlp.gate_up_proj, mlp.down_proj
    if any(not getattr(layer, "_cpu920f_w8a8_packed", False)
           or getattr(layer, "bias", None) is not None for layer in (gu, down)):
        return None
    q, sx = pair
    m, k = q.shape
    n, hidden = gu.weight.shape
    on, width = down.weight.shape
    tn, tk = gu._cpu920f_w8a8_pack_plan
    otn, otk = down._cpu920f_w8a8_pack_plan
    if not (0 < m <= 32 and hidden == k and on == k and width * 2 == n
            and n > 0 and n % 64 == 0 and tn >= 32 and tn % 4 == 0
            and n % tn == 0 and 0 < tk <= 1024 and tk % 4 == 0 and k % tk == 0
            and k // tk > 4 and (n // tn) * (k // tk) == 32
            and otk == width <= 1024 and otn >= 32 and otn % 4 == 0 and on == otn * 32
            and gu.weight.dtype == down.weight.dtype == torch.int8
            and gu.weight.is_contiguous() and down.weight.is_contiguous()):
        return None
    if _q4_shared_expert_library(path) is None:
        return None
    from sglang.srt.layers.quantization.modelslim.schemes.cpu920f_w8a8_dynamic import (
        validate_prequantized_activation, validate_readable_weight_scale,
    )
    q, sx = validate_prequantized_activation(pair, k)
    gs = validate_readable_weight_scale(gu, n)
    ds = validate_readable_weight_scale(down, on)
    # Keep all scratch storage owned by the graph. The split-K scratch retains
    # its SDK tail; single-K Down keeps its sentinel, which is never written.
    sizes = (m*k, m*width, m*width, 2*m*n, 2*(m*n*(k//tk)+1024), 2, 4*m)
    words = sum((size + 63) // 64 * 16 for size in sizes)
    work = _buffer((words,), torch.float32)
    return ops.q4_shared_expert(q, gu.weight, down.weight, sx, gs, ds, work,
                           int(tn), int(tk), int(otn))


@lru_cache(None)
def _q4_rq_library(path):
    lib = load_library(path)
    register_dispatch("q4_rq", lib.q4_rq_dispatch)
    register_op("q4_rq", lambda logits, x, *args: [(tuple(x.shape), torch.int8), ((x.shape[0],), torch.float32)])
    return lib


@lru_cache(None)
def _q4_mmsg_library(path):
    lib = load_library(path)
    for name in ("q4_mmsg_send", "q4_mmsg_recv"):
        register_dispatch(name, getattr(lib, name + "_dispatch"))
    register_op("q4_mmsg_send", lambda p, s, g: [((p.shape[0], 36), torch.bfloat16, 64)])
    register_op("q4_mmsg_recv", lambda x: [
        ((x.shape[0], 8), torch.int32, 64),
        ((x.shape[0], 8), torch.float32, 64),
        ((x.shape[0],), torch.float32, 64),
        ((x.shape[0], 1), torch.bfloat16, 64),
    ])
    return lib


def _route_message(payload, scale, gate, size):
    import os

    path = native_path()
    lm = payload.shape[0]
    if not (
        path and is_capturing() and size == 16 and 64 <= lm <= 4096
        and tuple(payload.shape) == (lm, 16) and payload.dtype == torch.int32
        and scale.numel() == lm and scale.dtype == torch.float32
        and gate.numel() == lm and gate.dtype == torch.bfloat16
        and all(t.device.type == "cpu" and t.is_contiguous() for t in (payload, scale, gate))
    ):
        return None
    _q4_mmsg_library(path)
    message = ops.q4_mmsg_send(payload, scale, gate)
    full = ops.shm_batched_allgather_kunpeng(message.view(1, -1), size).view(lm * size, 36)
    return ops.q4_mmsg_recv(full)


@lru_cache(None)
def _q4_rqg_library(path):
    lib = load_library(path)
    register_dispatch("q4_rqg", lib.q4_rqg_dispatch)
    register_op("q4_rqg", lambda logits, x, *args: [(tuple(x.shape), torch.int8), ((x.shape[0],), torch.float32), ((x.shape[0], 1), torch.bfloat16)])
    return lib


def _route_quant(layer, fb, x, logits, ids, weights, token_ids, offsets, positions):
    import os

    path = native_path()
    if not (
        path and os.environ.get("KUTACC_Q4_RQ_MODE") == "4"
        and is_capturing() and not layer.is_nextn
        and fb is not None and fb.forward_mode.is_target_verify()
        and layer.topk == 8 and 0 < layer.owned <= 18
        and 0 <= layer.first_expert <= 256 - layer.owned
        and x.ndim == 2 and 1 <= x.shape[0] <= 32 and x.shape[1] == 2048
        and tuple(logits.shape) == (x.shape[0], 256)
        and x.device.type == logits.device.type == "cpu"
        and x.dtype == logits.dtype == torch.bfloat16
        and x.is_contiguous() and logits.is_contiguous()
    ):
        return None
    # Only a Verify graph with spare RQ workers can issue the gate concurrently.
    if 2 * x.shape[0] <= 32 and layer.shared_expert is not None:
        gate = layer.shared_expert_gate
        plan = getattr(gate, "_qwen4_dense_pack_plan", None) or {}
        weight = getattr(gate, "weight", None)
        if (plan.get("small_output") and plan.get("n") == 1 and plan.get("k") == x.shape[1]
                and getattr(gate, "_qwen4_dense_output_dtype", torch.bfloat16) == torch.bfloat16
                and getattr(gate, "bias", None) is None
                and weight is not None and tuple(weight.shape) == (1, x.shape[1])
                and weight.device.type == "cpu" and weight.dtype == torch.bfloat16
                and weight.is_contiguous()):
            _q4_rqg_library(path)
            return ops.q4_rqg(
                logits, x, ids, weights, token_ids, offsets, positions, weight,
                layer.first_expert, layer.owned, layer.renormalize,
            )
    _q4_rq_library(path)
    return ops.q4_rq(
        logits, x, ids, weights, token_ids, offsets, positions,
        layer.first_expert, layer.owned, layer.renormalize,
    )


@lru_cache(None)
def _q4_router_library(path):
    lib = load_library(path)
    register_dispatch("q4_router", lib.q4_router_dispatch)
    register_op("q4_router", lambda x, *args: [((x.shape[0], 256), x.dtype, 64)])
    return lib


def _project_router(gate, x):
    import os

    path = native_path()
    mode = os.environ.get("KUTACC_Q4_ROUTER_MODE", "1")
    plan = getattr(gate, "_qwen4_dense_pack_plan", {})
    if not (path and mode in ("1", "2", "3") and is_capturing()
            and x.ndim == 2 and 0 < x.shape[0] <= 32 and x.shape[1] == 2048
            and x.device.type == gate.weight.device.type == "cpu"
            and x.dtype == gate.weight.dtype == torch.bfloat16
            and x.is_contiguous() and gate.weight.is_contiguous()
            and getattr(gate, "_qwen4_dense_output_dtype", torch.bfloat16) == torch.bfloat16
            and gate.bias is None and tuple(gate.weight.shape) == (256, 2048)
            and isinstance(plan, dict)
            and tuple(plan.get(k) for k in ("n", "k", "tile_n", "tile_k")) == (256, 2048, 32, 512)):
        return None
    _q4_router_library(path)
    m = x.shape[0]
    tmp = ops.alloc_buffer(32 * m * (32 if mode == "1" else 544), dtype=torch.bfloat16)
    return ops.q4_router(x, gate.weight, tmp, int(mode), profile_name=f"q4_router@M{m}xN256xK2048")


@lru_cache(None)
def register():
    from sgl_kernel import common_ops

    lib = ctypes.CDLL(common_ops.__file__)
    for name, symbol in (
        ("qwen4_moe_route", "qwen4_moe_route_dispatch"),
        ("qwen4_moe_route_payload", "qwen4_moe_route_payload_dispatch"),
        ("qwen4_moe_shared_add", "qwen4_moe_shared_add_dispatch"),
        ("qwen4_moe_assign", "qwen4_moe_assign_dispatch"),
        ("qwen4_moe_reduce", "qwen4_moe_reduce_dispatch"),
        ("qwen4_moe_bf16", "qwen4_moe_bf16_dispatch"),
    ):
        register_dispatch(name, getattr(lib, symbol))
        eager = getattr(torch.ops.sgl_kernel, name)
        register_op(name, lambda *args: [], eager)
    _libraries.append(lib)


@lru_cache(None)
def _register_moe_merge(path):


    lib = load_library(path)
    register_dispatch("q4_moe_merge", lib.q4_moe_merge_dispatch)
    register_op("q4_moe_merge", lambda *args: [])
    _libraries.append(lib)


@lru_cache(None)
def _register_q4_moe_sigmoid(path):
    from sglang.srt.graph import register_op


    lib = load_library(path)
    register_dispatch("q4_moe_sigmoid", lib.q4_moe_sigmoid_dispatch)
    register_op("q4_moe_sigmoid", lambda gate: [(tuple(gate.shape), gate.dtype)])
    return lib


def _buffer(shape, dtype):
    import math

    return ops.alloc_buffer(math.prod(shape), dtype=dtype).view(shape)


@lru_cache(None)
def _q4_dmoe_library(path):
    lib = load_library(path)
    register_dispatch("q4_dmoe", lib.q4_dmoe_dispatch)
    register_op("q4_dmoe", lambda *args: [])
    return lib


def _draft_experts(x, experts, token_ids, offsets, rows, topk):
    import os
    path = native_path()
    mode = os.environ.get("KUTACC_Q4_DMOE_MODE", "1")
    if not (path and mode in ("1", "2") and is_capturing()
            and x.ndim == 2 and 0 < x.shape[0] <= 32 and x.shape[1] == 2048
            and x.is_contiguous() and x.dtype == torch.bfloat16 and x.device.type == "cpu"
            and 0 < topk <= 8 and offsets.numel() in (17, 19)
            and tuple(experts.w13_weight.shape) == (offsets.numel() - 1, 1024, 2048)
            and tuple(experts.w2_weight.shape) == (offsets.numel() - 1, 2048, 512)):
        return False
    _q4_dmoe_library(path)
    active = _buffer((x.shape[0] * topk, 512), torch.bfloat16)
    ops.q4_dmoe(x, experts.w13_weight, experts.w2_weight, token_ids, offsets, rows, active, int(mode))
    return True


class Qwen4MoE(nn.Module):
    def __init__(self, config, layer_id, quant_config=None, prefix="", is_nextn=False):
        super().__init__()
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen.linear import (
            declare_projection,
        )
        from sglang.srt.layers.dp_attention import (
            get_attention_tp_rank,
            get_attention_tp_size,
        )
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.models.qwen2_moe import Qwen2MoeMLP

        self.rank, self.world = get_attention_tp_rank(), get_attention_tp_size()
        if self.world != 16 or int(config.num_experts) != 256:
            raise ValueError("Initial Qwen4 EP baseline requires TP16/EP16 and 256 experts")
        self.hidden, self.intermediate = int(config.hidden_size), int(config.moe_intermediate_size)
        self.topk = int(config.num_experts_per_tok)
        self.owned = int(config.num_experts) // self.world
        self.slots = self.owned
        self.first_expert = self.rank * self.owned
        self.renormalize = bool(getattr(config, "norm_topk_prob", True))
        self.is_nextn = bool(is_nextn)
        self.prefix = prefix
        self.layer_id = layer_id
        self.gate = ReplicatedLinear(
            self.hidden,
            int(config.num_experts),
            bias=False,
            quant_config=None,
            prefix=prefix + ".gate",
        )
        declare_projection(self.gate, "qwen4.router")
        self.gate._qwen4_fixed_pack = True
        self.experts = nn.Module()
        dtype = torch.bfloat16 if self.is_nextn else torch.int8
        self.experts.register_parameter(
            "w13_weight",
            nn.Parameter(
                torch.zeros(self.slots, 2 * self.intermediate, self.hidden, dtype=dtype),
                requires_grad=False,
            ),
        )
        self.experts.register_parameter(
            "w2_weight",
            nn.Parameter(
                torch.zeros(self.slots, self.hidden, self.intermediate, dtype=dtype),
                requires_grad=False,
            ),
        )
        if not self.is_nextn:
            for suffix, width in (("w13", 2 * self.intermediate), ("w2", self.hidden)):
                # Store the readable tail in the parameter itself so relocation
                # preserves it; the kernel sees contiguous [slots,width] first.
                self.experts.register_parameter(
                    suffix + "_weight_scale",
                    nn.Parameter(
                        torch.ones(self.slots * width + 16, dtype=torch.float32),
                        requires_grad=False,
                    ),
                )
                self.experts.register_parameter(
                    suffix + "_weight_offset",
                    nn.Parameter(
                        torch.zeros(self.slots * width, dtype=torch.float32), requires_grad=False
                    ),
                )
        shared_i = int(getattr(config, "shared_expert_intermediate_size", 0))
        self.shared_expert = (
            Qwen2MoeMLP(
                hidden_size=self.hidden,
                intermediate_size=shared_i,
                hidden_act=config.hidden_act,
                quant_config=None if is_nextn else quant_config,
                reduce_results=False,
                prefix=prefix + ".shared_expert",
                tp_rank=self.rank,
                tp_size=self.world,
            )
            if shared_i
            else None
        )
        self.shared_expert_gate = (
            ReplicatedLinear(
                self.hidden, 1, bias=False, quant_config=None, prefix=prefix + ".shared_expert_gate"
            )
            if shared_i
            else None
        )
        if self.shared_expert is not None:
            for role in ("gate_up_proj", "down_proj"):
                module = getattr(self.shared_expert, role)
                declare_projection(module, "qwen4.shared." + role)
                module._qwen4_fixed_pack = True
            declare_projection(self.shared_expert_gate, "qwen4.shared.gate")
            self.shared_expert_gate._qwen4_fixed_pack = True
        self._loaded = set()
        self._prepared = False

    def weight_loader(self, name, tensor):
        match = re.search(
            r"(?:^|\.)experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_offset)$",
            name,
        )
        if match is None:
            return False
        expert, role, field = match.groups()
        expert = int(expert)
        if not self.first_expert <= expert < self.first_expert + self.owned:
            return True
        local = expert - self.first_expert
        target = "w2" if role == "down_proj" else "w13"
        offset = self.intermediate if role == "up_proj" else 0
        width = self.hidden if role == "down_proj" else self.intermediate
        if field == "weight":
            dest = getattr(self.experts, target + "_weight")[local]
            if target == "w13":
                dest = dest[offset : offset + width]
            expected = torch.bfloat16 if self.is_nextn else torch.int8
            if tensor.dtype != expected or tuple(tensor.shape) != tuple(dest.shape):
                raise ValueError(
                    f"Qwen4 expert payload mismatch: {name} {tensor.dtype} {tensor.shape}"
                )
            dest.data.copy_(tensor)
        else:
            if self.is_nextn:
                raise ValueError("BF16 Draft expert must not consume target quant scales")
            stride = self.hidden if target == "w2" else 2 * self.intermediate
            param = getattr(self.experts, target + "_" + field)
            dest = param[local * stride + offset : local * stride + offset + width]
            if tensor.dtype != torch.float32 or tensor.numel() != width:
                raise ValueError(f"Qwen4 per-channel quant payload mismatch: {name}")
            dest.data.copy_(tensor.reshape(-1))
        self._loaded.add((local, role, field))
        return True

    load_weight = weight_loader

    def post_load(self):
        if self._prepared:
            return
        fields = ("weight",) if self.is_nextn else ("weight", "weight_scale", "weight_offset")
        missing = [
            (e, r, f)
            for e in range(self.owned)
            for r in ("gate_proj", "up_proj", "down_proj")
            for f in fields
            if (e, r, f) not in self._loaded
        ]
        if missing:
            raise ValueError(f"Unloaded Qwen4 experts, layer {self.layer_id}: {missing[:6]}")
        for role in ("w13", "w2"):
            weight = getattr(self.experts, role + "_weight")
            ne, n, k = weight.shape
            if self.is_nextn:
                tn, tk = n // 32, k
            else:
                scale = getattr(self.experts, role + "_weight_scale")
                offset = getattr(self.experts, role + "_weight_offset")
                if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
                    raise ValueError("MoE weight scales must be finite and positive")
                if not bool(torch.isfinite(offset).all()) or bool(torch.count_nonzero(offset)):
                    raise ValueError("SME symmetric MoE cannot consume nonzero weight offset")
                _, tn, tk = map(int, torch.ops.sgl_kernel.igemm_find_optimal_tiling_plan(1, n, k))
            packed = torch.empty_like(weight)
            for e in range(ne):
                op = (
                    torch.ops.sgl_kernel.bf16_gemm_pack_kunpeng
                    if self.is_nextn
                    else torch.ops.sgl_kernel.s8_gemm_pack_kunpeng
                )
                op(weight[e], packed[e], tn, tk)
            weight.data = packed
        self._prepared = True

    def can_gather_quantized(self, residual, batch):
        import os

        return (
            os.environ.get("SGLANG_KUNPENG_QWEN4_MOE_TRANSPORT") == "1"
            and is_capturing()
            and not self.is_nextn
            and self.world == 16
            and self.hidden % 2 == 0
            and residual.dtype == torch.bfloat16
            and residual.shape[0] * self.world > 128
            and batch.forward_mode.name == "EXTEND"
            and self.shared_expert is not None
            and getattr(self.shared_expert.gate_up_proj, "_cpu920f_w8a8_packed", False)
            and getattr(self.shared_expert_gate, "_qwen4_dense_output_dtype", torch.bfloat16) == torch.bfloat16
        )

    def _transport(self, local, payload):
        from sglang.srt.layers.quantization.modelslim.schemes.cpu920f_w8a8_dynamic import (
            quantize_zero_safe,
        )

        lm, h = local.shape
        m = lm * self.world
        q, scale = quantize_zero_safe(local)
        gate, _ = self.shared_expert_gate(local)
        # Each AllGather concatenates rank within local row. Transport only
        # raw BF16 views, with no FP32 downcast or second quantization.
        q = ops.shm_batched_allgather_kunpeng(q.view(torch.bfloat16), self.world)
        q = q.view(torch.int8).view(m, h)
        transferred = _route_message(payload, scale, gate, self.world)
        if transferred is not None:
            ids, weights, scales, gates = transferred
            return ids, (q, scales), gates, weights
        # Two BF16 halves of scale and two copies of the gate preserve the
        # I32 row alignment of [expert ids, FP32 probability bits].
        extra = ops.cat_kunpeng(
            scale.view(lm, 1).view(torch.bfloat16), ops.cat_kunpeng(gate, gate, 1), 1
        )
        message = ops.cat_kunpeng(payload.view(torch.bfloat16), extra, 1)
        full = ops.shm_batched_allgather_kunpeng(message, self.world).view(m, 4 * self.topk + 4)
        meta = full[:, :-4].view(torch.int32)
        scales = ops.contiguous_kunpeng(full[:, -4:-2].view(torch.float32)).view(m)
        gates = ops.contiguous_kunpeng(full[:, -2:-1])
        return meta, (q, scales), gates, None

    def _int8(self, x, token_ids, offsets, prequantized=None):
        from sglang.srt.layers.quantization.modelslim.schemes.cpu920f_w8a8_dynamic import (
            quantize_zero_safe,
        )

        q, scale = quantize_zero_safe(x) if prequantized is None else prequantized
        m, h = q.shape
        cap = m * self.topk
        gu = _buffer((cap, 2 * self.intermediate), torch.bfloat16)
        import os

        tilebuf = int(os.environ.get("KUTACC_FUSEDMOE_TILEBUF", "2048"))
        _, _, gk = map(
            int,
            torch.ops.sgl_kernel.igemm_find_optimal_tiling_plan(tilebuf, 2 * self.intermediate, h),
        )
        _, _, dk = map(
            int, torch.ops.sgl_kernel.igemm_find_optimal_tiling_plan(tilebuf, h, self.intermediate)
        )
        gx = _buffer((tilebuf * h,), torch.int8)
        gy = _buffer((tilebuf * 2 * self.intermediate * (h // gk) // 2,), torch.float32)
        gs = _buffer((tilebuf * 4,), torch.float32)
        ops.igemm_fusedmoe_gateup_kunpeng(
            q,
            scale,
            self.experts.w13_weight,
            self.experts.w13_weight_scale,
            token_ids,
            offsets,
            gu,
            gx,
            gy,
            gs,
        )
        aq = _buffer((cap, self.intermediate), torch.int8)
        ass = _buffer((cap, 1), torch.float32)
        ops.moe_silu_mul_quant_kunpeng(gu, aq, ass, offsets)
        out = _buffer((cap, h), torch.bfloat16)
        dx = _buffer((tilebuf * self.intermediate,), torch.int8)
        dy = _buffer((tilebuf * h * (self.intermediate // dk) // 2,), torch.float32)
        ds = _buffer((tilebuf * 4,), torch.float32)
        ops.igemm_fusedmoe_down_kunpeng(
            aq,
            self.experts.w2_weight,
            ass,
            self.experts.w2_weight_scale,
            token_ids,
            offsets,
            out,
            dx,
            dy,
            ds,
        )
        return out, (q, scale)

    def forward(self, hidden_states, forward_batch=None, *args, router_rows=None, gather_quantized=False, **kwargs):
        if not self._prepared:
            raise RuntimeError("Qwen4 expert weights must be prepared before forward")
        register()
        m, h = hidden_states.shape
        shard_route = is_capturing() and self.world == 16 and m > 128 and m % self.world == 0
        router_input = hidden_states
        prequantized = None
        early_gate = None
        if gather_quantized:
            if not self.can_gather_quantized(hidden_states, forward_batch):
                raise RuntimeError("Invalid Qwen4 MoE transport dispatch")
            m = m * self.world
            shard_route = True
        elif shard_route:
            from sglang.srt.layers.dp_attention import get_attention_tp_rank

            # HC already owns the interleaved rows used to produce this gather.
            # Keep the existing fallback for other callers and layouts.
            if (
                m == 4096
                and router_rows is not None
                and router_rows.shape == (m // self.world, h)
                and router_rows.dtype == hidden_states.dtype
                and router_rows.is_contiguous()
                and self.rank == get_attention_tp_rank()
            ):
                router_input = router_rows
            else:
                router_input = ops.contiguous_kunpeng(hidden_states[self.rank :: self.world])
        logits = None if self.is_nextn or shard_route else _project_router(self.gate, router_input)
        if logits is None:
            logits, _ = self.gate(router_input)
        token_ids = _buffer((m * self.topk,), torch.int32)
        offsets = _buffer((self.slots + 1,), torch.int32)
        positions = _buffer((m, self.topk), torch.int32)
        if shard_route:
            local_m = m // self.world
            # Each row is ids followed by raw F32 weight bits. The native
            # producer writes the final transport layout directly; no local
            # assignment arrays are produced and discarded before gathering.
            payload = _buffer((local_m, 2 * self.topk), torch.int32)
            ops.qwen4_moe_route_payload(logits, payload, self.renormalize)
            weights = None
            if gather_quantized:
                full, prequantized, gate, weights = self._transport(hidden_states, payload)
            else:
                full = ops.shm_batched_allgather_kunpeng(payload.view(torch.bfloat16), self.world)
                full = full.view(torch.int32).view(m, 2 * self.topk)
            # Consumers accept the read-only row stride of this single
            # gathered storage. Dtype views perform no numeric conversion.
            if weights is None:
                ids = full[:, : self.topk]
                weights = ops.contiguous_kunpeng(full[:, self.topk :].view(torch.float32))
            else:
                ids = full
            ops.qwen4_moe_assign(ids, token_ids, offsets, positions, self.first_expert, self.owned)
        else:
            ids = _buffer((m, self.topk), torch.int32)
            weights = _buffer((m, self.topk), torch.float32)
            prequantized = _route_quant(
                self, forward_batch, hidden_states, logits, ids, weights, token_ids, offsets, positions
            )
            if prequantized is not None and len(prequantized) == 3:
                q, scale, early_gate = prequantized
                prequantized = (q, scale)
            if prequantized is None:
                ops.qwen4_moe_route(
                    logits,
                    ids,
                    weights,
                    token_ids,
                    offsets,
                    positions,
                    self.first_expert,
                    self.owned,
                    self.renormalize,
                )
        if self.is_nextn:
            rows = _buffer((m * self.topk, h), torch.bfloat16)
            if not _draft_experts(hidden_states, self.experts, token_ids, offsets, rows, self.topk):
                gathered = _buffer((m, h), torch.bfloat16)
                packed = _buffer((m * max(h, self.intermediate),), torch.bfloat16)
                gu = _buffer((m, 2 * self.intermediate), torch.bfloat16)
                act = _buffer((m, self.intermediate), torch.bfloat16)
                ops.qwen4_moe_bf16(
                    hidden_states,
                    self.experts.w13_weight,
                    self.experts.w2_weight,
                    token_ids,
                    offsets,
                    rows,
                    gathered,
                    packed,
                    gu,
                    act,
                )
        else:
            rows, pair = self._int8(hidden_states, token_ids, offsets, prequantized)
        import os

        # The input rows stay live until the shared contribution is ready.
        # Use contiguous route weights with the original plugin ABI.
        # Compute on every rank, including those with zero local assignments.
        merge = (
            is_capturing()
            and self.shared_expert is not None
            and (m > 128 or (
                os.environ.get("KUTACC_Q4_MERGE_VERIFY") == "1"
                and not self.is_nextn and m > 0 and forward_batch is not None
                and forward_batch.forward_mode.is_target_verify()
            ))
            and weights.is_contiguous()
            and 0 < self.topk <= 8
            and native_path()
        )
        if not merge:
            local = _buffer((m, h), torch.bfloat16)
            ops.qwen4_moe_reduce(rows, positions, weights, local)
        if self.shared_expert is not None:
            if self.is_nextn:
                # The ordinary BF16 MLP uses F.silu, which is not an explicit
                # GraphOp. Keep its BF16 rounding while declaring the complete
                # shared-expert activation to the existing graph planner.
                from sglang.srt.hardware_backend.cpu_kunpeng.qwen.backend import (
                    contiguous,
                )

                gateup, _ = self.shared_expert.gate_up_proj(hidden_states)
                width = gateup.shape[-1] // 2
                activated = ops.tensor_binary(
                    ops.tensor_unary(contiguous(gateup[:, :width]), 5),
                    contiguous(gateup[:, width:]),
                    1,
                )
                shared, _ = self.shared_expert.down_proj(activated)
            else:
                packed = getattr(self.shared_expert.gate_up_proj, "_cpu920f_w8a8_packed", False)
                shared = _q4_shared_expert(self.shared_expert, pair, forward_batch) if packed else None
                if shared is None:
                    shared = self.shared_expert(pair if packed else hidden_states)
            if early_gate is not None:
                gate = early_gate
            elif not gather_quantized:
                gate, _ = self.shared_expert_gate(hidden_states)
            # Verification owns one row per candidate, including partial batches.
            verify = (
                not self.is_nextn
                and forward_batch is not None
                and forward_batch.forward_mode.is_target_verify()
            )
            if merge:
                _register_moe_merge(merge)
                # Keep the reference sigmoid and its exact BF16 rounding.
                sigmoid_gate = _gate_sigmoid(gate, verify, m)
                local = _buffer((m, h), torch.bfloat16)
                ops.q4_moe_merge(rows, positions, weights, shared, sigmoid_gate, local)
            elif is_capturing() and (m > 128 or verify or self.is_nextn):
                # Preserve the old BF16 sigmoid exactly; its result is only
                # [M,1]. Fuse the two full-width stores with their original
                # intermediate BF16 rounding boundary in the native consumer.
                sigmoid_gate = _gate_sigmoid(gate, verify, m)
                combined = _buffer((m, h), torch.bfloat16)
                ops.qwen4_moe_shared_add(local, shared, sigmoid_gate, combined)
                local = combined
            else:
                # Other small batches and eager calls retain their existing path.
                shared = ops.tensor_binary(shared, ops.tensor_unary(gate, 4), 1)
                local = ops.tensor_binary(local, shared, 0)
        from sglang.srt.hardware_backend.cpu_kunpeng.qwen4 import reduce_chunk
        return reduce_chunk(local, forward_batch)
