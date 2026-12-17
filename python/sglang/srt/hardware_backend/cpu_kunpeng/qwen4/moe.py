"""Qwen4 single-node EP experts using existing SME GEMMs and SHM reduction.

The 16 base experts are authoritative; two reserved slots are not routed until
an explicit, synchronized replica map is implemented. Draft weights stay BF16.
"""

import ctypes
import re
from functools import lru_cache

import torch
from sglang.srt.graph import is_capturing, ops, register_op
from torch import nn

_libraries = []


@lru_cache(None)
def register():
    from sgl_kernel import common_ops, graph_cpp

    lib = ctypes.CDLL(common_ops.__file__)
    for name, symbol in (
        ("qwen4_moe_route", "qwen4_moe_route_dispatch"),
        ("qwen4_moe_route_payload", "qwen4_moe_route_payload_dispatch"),
        ("qwen4_moe_shared_add", "qwen4_moe_shared_add_dispatch"),
        ("qwen4_moe_assign", "qwen4_moe_assign_dispatch"),
        ("qwen4_moe_reduce", "qwen4_moe_reduce_dispatch"),
        ("qwen4_moe_bf16", "qwen4_moe_bf16_dispatch"),
    ):
        info = graph_cpp.OpInfo()
        info.dispatch_fn = ctypes.cast(getattr(lib, symbol), ctypes.c_void_p).value
        graph_cpp.GraphOpRegistry.instance().register_op(name, info)
        eager = getattr(torch.ops.sgl_kernel, name)
        register_op(name, lambda *args: [], eager)
    _libraries.append(lib)


def _buffer(shape, dtype):
    import math

    return ops.alloc_buffer(math.prod(shape), dtype=dtype).view(shape)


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
        self.owned, self.slots = 16, 18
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

    def _int8(self, x, token_ids, offsets):
        from sglang.srt.layers.quantization.modelslim.schemes.cpu920f_w8a8_dynamic import (
            quantize_zero_safe,
        )

        m, h = x.shape
        cap = m * self.topk
        q, scale = quantize_zero_safe(x)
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

    def forward(self, hidden_states, forward_batch=None, *args, router_rows=None, **kwargs):
        if not self._prepared:
            raise RuntimeError("Qwen4 expert weights must be prepared before forward")
        register()
        m, h = hidden_states.shape
        shard_route = is_capturing() and self.world == 16 and m > 128 and m % self.world == 0
        router_input = hidden_states
        if shard_route:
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
            full = ops.shm_batched_allgather_kunpeng(payload.view(torch.bfloat16), self.world)
            full = full.view(torch.int32).view(m, 2 * self.topk)
            # Consumers accept the read-only row stride of this single
            # gathered storage. Dtype views perform no numeric conversion.
            ids = full[:, : self.topk]
            weights = ops.contiguous_kunpeng(full[:, self.topk :].view(torch.float32))
            ops.qwen4_moe_assign(ids, token_ids, offsets, positions, self.first_expert, self.owned)
        else:
            ids = _buffer((m, self.topk), torch.int32)
            weights = _buffer((m, self.topk), torch.float32)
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
            rows, pair = self._int8(hidden_states, token_ids, offsets)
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
                shared = self.shared_expert(pair if packed else hidden_states)
            gate, _ = self.shared_expert_gate(hidden_states)
            # Verification owns one row per candidate, including partial batches.
            verify = (
                not self.is_nextn
                and forward_batch is not None
                and forward_batch.forward_mode.is_target_verify()
            )
            if is_capturing() and (m > 128 or verify or self.is_nextn):
                # Preserve the old BF16 sigmoid exactly; its result is only
                # [M,1]. Fuse the two full-width stores with their original
                # intermediate BF16 rounding boundary in the native consumer.
                sigmoid_gate = ops.tensor_unary(gate, 4)
                combined = _buffer((m, h), torch.bfloat16)
                ops.qwen4_moe_shared_add(local, shared, sigmoid_gate, combined)
                local = combined
            else:
                # Other small batches and eager calls retain their existing path.
                shared = ops.tensor_binary(shared, ops.tensor_unary(gate, 4), 1)
                local = ops.tensor_binary(local, shared, 0)
        ops.shm_allreduce_kunpeng(local)
        return local
