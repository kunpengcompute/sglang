"""Qwen4 BF16 projection hooks using the existing packed-GEMM graph ops.

The public tiling table is keyed by (N, K), with tile_m=M.  Consequently a
weight prepared once uses the same N/K packing for prefill, verify and Draft;
there is no separate Qwen4 GEMM executor or shape-dependent weight cache.
"""

from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import native_path
import torch
from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import load_library, register_dispatch
from sglang.srt.graph import ops, register_op


def _register_small_output():
    def infer(x, weight):
        return [((x.shape[0], weight.shape[0]), torch.bfloat16, 64)]

    def infer_f32(x, weight):
        return [((x.shape[0], weight.shape[0]), torch.float32, 64)]

    def eager(x, weight):
        out = torch.empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)
        torch.ops.sgl_kernel.qwen4_small_output_gemm(x, weight, out)
        return out

    def eager_f32(x, weight):
        out = torch.empty((x.shape[0], weight.shape[0]), dtype=torch.float32)
        torch.ops.sgl_kernel.qwen4_small_output_gemm_f32(x, weight, out)
        return out

    register_op("qwen4_small_output_gemm", infer, eager)
    register_op("qwen4_small_output_gemm_f32", infer_f32, eager_f32)


_register_small_output()


def prepare_dense(module):
    """Prepare once after loading, before the existing HBW relocation.

    Keep the Parameter object and its loader/placement attributes.  Only its
    bytes are prepacked by the existing public op.  A second module sharing
    that Parameter reuses its plan instead of packing already-packed bytes.
    """
    weight = module.weight
    if weight.dtype != torch.bfloat16 or weight.ndim != 2:
        raise ValueError("Qwen4 BF16 projection requires a two-dimensional BF16 weight")
    plan = getattr(weight, "_qwen4_dense_pack_plan", None)
    if plan is None:
        n, k = map(int, weight.shape)
        if n < 32:
            plan = dict(n=n, k=k, small_output=True)
        else:
            _, tn, tk = torch.ops.sgl_kernel.bgemm_find_optimal_tiling_plan(1, n, k)
            torch.ops.sgl_kernel.bf16_gemm_prepack_kunpeng(weight, 1)
            plan = dict(n=n, k=k, small_output=False, tile_n=int(tn), tile_k=int(tk))
        weight._qwen4_dense_pack_plan = plan
    module._qwen4_dense_pack_plan = plan


from functools import lru_cache


@lru_cache(None)
def _q4_gout_library(path):
    lib = load_library(path)
    register_dispatch("q4_gout", lib.q4_gout_dispatch)
    register_op("q4_gout", lambda x, *args: [((x.shape[0], 2048), x.dtype, 64)])
    return lib


def _gdn_output(x, module, plan):
    import os
    from ..qwen import q4_gdn_verify
    from sglang.srt.graph import is_capturing

    path = native_path()
    mode = os.environ.get("KUTACC_Q4_GOUT_MODE", "1")
    if not (path and mode in ("1", "2", "3") and q4_gdn_verify.get() and is_capturing()
            and tuple(plan.get(k) for k in ("n", "k", "tile_n", "tile_k")) == (2048, 256, 64, 256)
            and x.device.type == module.weight.device.type == "cpu"
            and x.dtype == module.weight.dtype == torch.bfloat16
            and tuple(module.weight.shape) == (2048, 256)
            and x.is_contiguous() and module.weight.is_contiguous()):
        return None
    _q4_gout_library(path)
    m = x.shape[0]
    tmp = ops.alloc_buffer(1 if mode == "1" else 32 * m * 256, dtype=x.dtype)
    return ops.q4_gout(x, module.weight, tmp, int(mode), profile_name=f"q4_gout@M{m}xN2048xK256")


def shared_activation(x, *projections):
    """CPU920F symmetric per-token quantization is independent of weight tiling."""
    if (
        x.ndim == 2
        and x.shape[0]
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and all(
            getattr(op, "_cpu920f_w8a8_packed", False) and op.weight.shape[1] == x.shape[1]
            for op in projections
        )
    ):
        from sglang.srt.layers.quantization.modelslim.schemes.cpu920f_w8a8_dynamic import (
            quantize_zero_safe,
        )

        return tuple(quantize_zero_safe(x))
    return x


def apply_dense(module, x, bias=None, *, packed=None):
    if bias is not None:
        raise ValueError("Qwen4 explicit BF16 projection expects bias=False")
    plan = module._qwen4_dense_pack_plan
    flat = x.reshape(-1, x.shape[-1])
    m, k = flat.shape
    if k != plan["k"]:
        raise ValueError("Qwen4 projection input does not match its loaded weight")
    output_dtype = getattr(module, "_qwen4_dense_output_dtype", torch.bfloat16)
    if (k == 256 and plan["n"] == 2048 and packed is None and 0 < m <= 32
            and output_dtype == torch.bfloat16):
        out = _gdn_output(flat, module, plan)
        if out is not None:
            return out.view(*x.shape[:-1], plan["n"])
    if plan["small_output"]:
        op = (
            ops.qwen4_small_output_gemm_f32
            if output_dtype == torch.float32
            else ops.qwen4_small_output_gemm
        )
        out = op(
            flat, module.weight, profile_name=f"qwen4_small_output_gemm@M{m}xN{plan['n']}xK{k}"
        )
    else:
        if packed is None:
            packed = ops.bf16_gemm_pack_kunpeng(flat, m, plan["tile_k"])
        blocks = k // plan["tile_k"]
        scratch = ops.alloc_buffer(
            blocks * m * plan["n"] + 1024 if blocks > 1 else 1, dtype=output_dtype
        )
        op = (
            ops.bf16_packed_gemm_f32_kunpeng
            if output_dtype == torch.float32
            else ops.bf16_packed_gemm_kunpeng
        )
        out = op(
            packed,
            module.weight,
            scratch,
            32,
            profile_name=f"bf16_packed_gemm_kunpeng@M{m}xN{plan['n']}xK{k}",
        )
    return out.view(*x.shape[:-1], plan["n"])


def qsa_projection(module, source, panels):
    """One invocation-local A panel per K tiling, never cache across layers.

    Only enabled for the original, bias-free ModelSlim column projections.
    Packed columns retain independent scales, reduction buffers and dimensions.
    """
    if panels is not None and isinstance(source, tuple):
        from sglang.srt.layers.quantization.modelslim.schemes.cpu920f_w8a8_dynamic import (
            CPU920FModelSlimW8A8Dynamic,
            validate_prequantized_activation,
            validate_readable_weight_scale,
        )

        if (
            type(getattr(module, "scheme", None)) is CPU920FModelSlimW8A8Dynamic
            and module.bias is None
            and not getattr(module, "gather_output", False)
        ):
            n, k = module.weight.shape
            tn, tk = module._cpu920f_w8a8_pack_plan
            q, sx = validate_prequantized_activation(source, k)
            m = q.shape[0]
            if m > 128 and m % 16 == 0 and tk % 4 == 0 and k % tk == 0 and n % tn == 0:
                key = (m, k, tk)
                if key not in panels:
                    panels[key] = ops.s8_gemm_pack_kunpeng(q, m, tk)
                sw = validate_readable_weight_scale(module, n)
                blocks = k // tk
                tmp = ops.alloc_buffer(
                    blocks * n * m + 1024 if blocks > 1 else 1, dtype=torch.bfloat16
                )
                return ops.s8_s8_packed_gemm_bf16_dq_kunpeng(
                    panels[key], module.weight, sw, sx, tmp, m, tn, tk
                )
    return module(source)[0]
