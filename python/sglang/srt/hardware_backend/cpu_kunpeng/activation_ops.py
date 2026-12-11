"""Opt-in generic Kunpeng activation adapters for the common graph executor."""

import ctypes
import logging
from functools import lru_cache

import torch

_libraries = []


def _sigmoid_mul_bf16_shape(attn, gate):
    if not (
        isinstance(attn, torch.Tensor)
        and isinstance(gate, torch.Tensor)
        and attn.device.type == gate.device.type == "cpu"
        and attn.dtype == gate.dtype == torch.bfloat16
        and attn.ndim == gate.ndim == 2
        and attn.shape == gate.shape
        and attn.shape[0] > 0
        and attn.shape[1] > 0
        and attn.is_contiguous()
        and gate.is_contiguous()
    ):
        raise ValueError("sigmoid_mul_bf16 requires equal nonempty dense CPU BF16 matrices")
    return [(tuple(attn.shape), attn.dtype)]


def _sigmoid_mul_bf16_eager(attn, gate):
    _sigmoid_mul_bf16_shape(attn, gate)
    return torch.ops.sgl_kernel.sigmoid_mul_bf16_kunpeng(attn, gate)


@lru_cache()
def register_sigmoid_mul_bf16():
    """Register once before capture. Models explicitly select this operation."""
    from sgl_kernel import common_ops, graph_cpp
    from sglang.srt.graph import register_op

    bridge = ctypes.CDLL(common_ops.__file__)
    info = graph_cpp.OpInfo()
    info.dispatch_fn = ctypes.cast(
        bridge.kunpeng_graph_sigmoid_mul_bf16_dispatch, ctypes.c_void_p
    ).value
    graph_cpp.GraphOpRegistry.instance().register_op("sigmoid_mul_bf16_kunpeng", info)
    register_op(
        "sigmoid_mul_bf16_kunpeng",
        _sigmoid_mul_bf16_shape,
        _sigmoid_mul_bf16_eager,
    )
    _libraries.append(bridge)
    return bridge


def _sigmoid_mul_quant_shape(attn, gate):
    if not (
        isinstance(attn, torch.Tensor)
        and isinstance(gate, torch.Tensor)
        and attn.device.type == gate.device.type == "cpu"
        and attn.dtype == gate.dtype == torch.bfloat16
        and attn.ndim == gate.ndim == 2
        and attn.shape == gate.shape
        and attn.shape[0] > 0
        and attn.shape[1] > 0
        and attn.is_contiguous()
        and gate.is_contiguous()
    ):
        raise ValueError(
            "sigmoid_mul_quant requires equal nonempty dense CPU BF16 matrices"
        )
    return [
        (tuple(attn.shape), torch.int8),      # q_out: per-row symmetric INT8
        ((attn.shape[0], 1), torch.float32),  # scale: FP32 row scale [M,1]
    ]


def _sigmoid_mul_quant_eager(attn, gate):
    # Pure-ATen eager path, bitwise-equal to the triton-cpu AOT kernel
    # (verified over 84 geometry cases).
    # The C++ fallback kernel was removed; eager (non-graph) execution runs
    # this reference, replay runs the triton artifact via the gems plan.
    _sigmoid_mul_quant_shape(attn, gate)
    sig = torch.sigmoid(gate)
    tmp = attn * sig
    t32 = tmp.float()
    mx = t32.abs().amax(dim=1)
    scale = torch.where(mx == 0, torch.ones_like(mx), mx / 127.0)
    scale = torch.where(scale == 0, torch.full_like(scale, 1.40129846e-45), scale)
    inv = 1.0 / scale
    v_div = torch.clamp(t32 / scale.unsqueeze(1), -127.0, 127.0)
    v_mul = t32 * inv.unsqueeze(1)
    v = torch.where(torch.isfinite(inv).unsqueeze(1), v_mul, v_div)
    r = torch.round(v.half().float())
    return r.to(torch.int8), scale.unsqueeze(1)


@lru_cache()
def register_sigmoid_mul_quant():
    """Fused sigmoid(gate) x attn_output -> per-row INT8 quant graph op.

    Replaces tensor_unary(kind=4) + tensor_binary(kind=1) + the consumer
    quant_kunpeng node with one dispatch.  Replay runs the triton-cpu
    AOT artifact via the gems plan cache (triton-only; no C++ fallback
    kernel).  Eager execution uses the pure-ATen reference, bitwise-equal
    to the kernel.  The consumer linear receives the (I8, F32 scale) tuple
    via the scheme's prequantized activation path.
    """
    from sgl_kernel import common_ops, graph_cpp
    from sglang.srt.graph import register_op

    bridge = ctypes.CDLL(common_ops.__file__)
    info = graph_cpp.OpInfo()
    try:
        info.dispatch_fn = ctypes.cast(
            bridge.kunpeng_graph_sigmoid_mul_quant_dispatch, ctypes.c_void_p
        ).value
    except AttributeError:
        # Older sgl_kernel DSO without this symbol: skip registration with a
        # warning instead of aborting the whole qwen graph-op chain.
        logging.warning(
            "kunpeng_graph_sigmoid_mul_quant_dispatch not found in sgl_kernel; "
            "sigmoid_mul_quant fusion disabled (DSO/graph-op version mismatch)"
        )
        return
    graph_cpp.GraphOpRegistry.instance().register_op("sigmoid_mul_quant_kunpeng", info)
    register_op(
        "sigmoid_mul_quant_kunpeng",
        _sigmoid_mul_quant_shape,
        _sigmoid_mul_quant_eager,
    )
    _libraries.append(bridge)
    return bridge
