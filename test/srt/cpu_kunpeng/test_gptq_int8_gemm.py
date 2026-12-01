# Copyright 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""GPTQ-Int8 linear correctness test (Kunpeng 920F).

Run (the KUPL variables must be set before Python starts; without the
executor the Kutacc kernels silently do nothing).  In a plain login shell the
weight pack may not run either, so give the test the CPU set the server uses:

    taskset -c 0-16,21-36 \\
    KUPL_EXECUTOR_BACKEND=pthread KUPL_EXECUTOR_COUNT=32 KUTACC_ASYNC_LAUNCH=0 \\
    TORCH_USE_KUPL=1 SGLANG_KUNPENG_TORCH_NUM_THREADS=32 \\
    SGLANG_USE_CPU_920F=1 python test/srt/cpu_kunpeng/test_gptq_int8_gemm.py

GPTQ-Int8 on 920F runs the Kutacc int8 GEMM (s8_s8_gemm_bf16_dq_kunpeng, the
library's W8A8 kernel): the per-K-group scales are folded into one scale per
output channel at load time, the activations are quantized per token, and the
GEMM packs the activations itself.  A synthetic symmetric GPTQ-Int8 checkpoint
(group_size=128, desc_act=False) goes through the same functions the model
calls and is compared against exact numpy references:

1. the per-channel requantization, against its reference and against an
   independent bound (a requantized weight is the original on a coarser grid);
2. the Kutacc int8 GEMM at decode and prefill shapes, the activation
   quantization included;
3. GPTQLinearCPUMethod end to end: which implementation the layer is prepared
   for, and every fallback (disabled, unsupported checkpoint, failing kernel).

All inputs and references are produced in numpy, and bf16 tensors are created
/ read back by reinterpreting bits.  No torch compute op is involved in the
references, so the test stays valid even where the KUPL-patched torch silently
skips parallel_for (which used to turn torch.randn into zeros and made this
test compare garbage).
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

from sglang.srt.utils import is_cpu_920f

GROUP_SIZE = 128

SHAPES = [
    (4096, 1024),  # qkv_proj
    (6144, 1024),  # gate_up_proj
    (1024, 3072),  # down_proj
    (1024, 2048),  # o_proj
]

MS = [1, 7, 64, 512]


def _f32_to_bf16_tensor(x: np.ndarray) -> torch.Tensor:
    """float32 numpy -> bf16 tensor by bit reinterpretation (no torch compute)."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    # round-to-nearest-even on the truncated bf16 mantissa
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    return torch.from_numpy(rounded.astype(np.int16)).view(torch.bfloat16)


def _bf16_tensor_to_f32(t: torch.Tensor) -> np.ndarray:
    """bf16 tensor -> float32 numpy by bit reinterpretation (no torch compute)."""
    bits = t.contiguous().view(torch.int16).numpy().astype(np.uint16).astype(np.uint32) << 16
    return bits.view(np.float32)


def _quant_act_np(x: np.ndarray):
    """Per-token int8 quantization reference: scale = max_abs / 127."""
    max_abs = np.abs(x).max(axis=1)
    scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(x / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale


def _make_gptq_int8(n: int, k: int):
    """Return (weight_int8[K,N], group_scale[G,N], dequant[N,K]) for sym GPTQ."""
    rng = np.random.default_rng(n * 131 + k)
    weight = (rng.standard_normal((n, k)) * 0.02).astype(np.float32)
    groups = k // GROUP_SIZE

    w_t = np.ascontiguousarray(weight.T)  # [K, N]
    scale = np.empty((groups, n), dtype=np.float32)
    q = np.empty((k, n), dtype=np.int8)
    for g in range(groups):
        chunk = w_t[g * GROUP_SIZE : (g + 1) * GROUP_SIZE]
        max_abs = np.abs(chunk).max(axis=0)
        s = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
        scale[g] = s
        q[g * GROUP_SIZE : (g + 1) * GROUP_SIZE] = np.clip(
            np.rint(chunk / s), -127, 127
        ).astype(np.int8)

    dequant = (q.astype(np.float32) * np.repeat(scale, GROUP_SIZE, axis=0)).T
    return q, scale, np.ascontiguousarray(dequant)


def _requant_ref(q: np.ndarray, scale: np.ndarray):
    """Per-channel requantization reference: channel scale = max group scale."""
    channel = scale.max(axis=0)
    ratio = scale / np.where(channel > 0, channel, 1.0)
    requant = np.rint(q.astype(np.float32) * np.repeat(ratio, GROUP_SIZE, axis=0))
    requant = np.clip(requant, -127, 127).astype(np.int8)
    return np.ascontiguousarray(requant.T), channel


def _packed_checkpoint(weight_int8: np.ndarray, group_scale: np.ndarray, group_size: int):
    """qweight / qzeros / scales the way a v1 GPTQ checkpoint stores them."""
    k, n = weight_int8.shape
    codes = (weight_int8.astype(np.int32) + 128).astype(np.uint32)
    qweight = np.zeros((k // 4, n), dtype=np.int32)
    for i in range(4):
        qweight |= (codes[i::4, :] << np.uint32(8 * i)).astype(np.int32)
    # A symmetric v1 checkpoint stores zero as 127 in every byte.
    qzeros = np.full((k // group_size, n // 4), 0x7F7F7F7F, dtype=np.int32)
    parameter = lambda data: torch.nn.Parameter(  # noqa: E731
        torch.from_numpy(data), requires_grad=False
    )
    return (
        parameter(qweight),
        parameter(qzeros),
        parameter(group_scale.copy()),
        parameter(np.zeros(0, dtype=np.int32)),
    )


def _check_requant() -> None:
    """The per-channel requantization matches its reference and its own bound."""
    from sglang.srt.layers.quantization.gptq_cpu import _requant_group_to_channel

    weight_int8, group_scale, _ = _make_gptq_int8(1024, 2048)
    weight, channel, rel_error = _requant_group_to_channel(
        torch.from_numpy(weight_int8), torch.from_numpy(group_scale), GROUP_SIZE
    )
    weight, channel = weight.numpy(), channel.numpy()
    reference, channel_reference = _requant_ref(weight_int8, group_scale)
    np.testing.assert_array_equal(channel, channel_reference)
    np.testing.assert_array_equal(weight, reference)
    # Independent of the formula: a requantized weight is the original one on
    # the channel's coarser grid, so it is off by at most half a step there
    # (plus one step for a -128 clipped to -127).
    original = weight_int8.astype(np.float32) * np.repeat(group_scale, GROUP_SIZE, axis=0)
    step = np.abs(weight.astype(np.float32) * channel[:, None] - original.T).max(axis=1)
    assert np.all(step <= 1.5 * channel + 1e-12), (
        f"requantized weights are off by more than half a step: {step.max():.4g}"
    )
    # The number the load log prints must be the error the weight really has.
    residual = weight.astype(np.float32) * channel[:, None] - original.T
    measured = float(
        np.sqrt((residual**2).sum() / max((original**2).sum(), 1e-30))
    )
    assert abs(measured - rel_error) <= 1e-6 + 1e-3 * measured, (
        f"reported relative error {rel_error:.6g} != measured {measured:.6g}"
    )
    print(
        f"  requantization: matches the reference, max {step.max():.4g} of a step, "
        f"relative error {100 * rel_error:.3f}%"
    )


def _check_quant(kunpeng) -> bool:
    """quant_kunpeng must have run and use scale = max_abs / 127."""
    rng = np.random.default_rng(0)
    x = _f32_to_bf16_tensor((rng.standard_normal((8, 4096)) * 0.5).astype(np.float32))
    act_int8, act_scale = kunpeng.quant_kunpeng(x)
    ref_q, ref_s = _quant_act_np(_bf16_tensor_to_f32(x))
    got = act_int8.numpy()
    worst = int(np.abs(got.astype(np.int16) - ref_q.astype(np.int16)).max())
    # The kernel multiplies by 1 / scale, which rounds some values to the
    # neighbouring integer.
    if worst > 1 or not np.allclose(act_scale.numpy(), ref_s, rtol=1e-5, atol=0.0):
        print("FAIL: quant_kunpeng does not match max_abs / 127")
        return False
    print(f"  quant_kunpeng: matches max_abs / 127, max code difference {worst}")
    return True


def _check_kutacc(m: int, n: int, k: int, kunpeng) -> None:
    from sglang.srt.layers.quantization.gptq_cpu import (
        _apply_kutacc_int8,
        _prepare_kutacc_int8,
    )

    weight_int8, group_scale, _ = _make_gptq_int8(n, k)
    weight_ref, channel_ref = _requant_ref(weight_int8, group_scale)

    layer = SimpleNamespace()
    _prepare_kutacc_int8(
        layer, torch.from_numpy(weight_int8), torch.from_numpy(group_scale), GROUP_SIZE
    )

    # The scale equals the reference and keeps its readable tail.  (That the
    # pack really ran is checked inside _prepare_kutacc_int8 by a probe row.)
    np.testing.assert_array_equal(layer.weight_scale.numpy(), channel_ref)
    assert layer._gptq_scale_storage.untyped_storage().nbytes() == (n + 16) * 4

    rng = np.random.default_rng(m * 37 + n * 131 + k)
    x = _f32_to_bf16_tensor((rng.standard_normal((m, k)) * 0.5).astype(np.float32))

    # Biased layers never reach this operator (the load-time selection keeps
    # them on bf16), so a bias is rejected instead of mutating the output.
    try:
        _apply_kutacc_int8(layer, x, torch.zeros(n, dtype=torch.bfloat16))
    except AssertionError:
        pass
    else:
        raise AssertionError("the int8 path accepted a bias")

    out = _apply_kutacc_int8(layer, x)

    # Exact int8 math in f32, on the activations the kernel really received.
    act_int8, act_scale = kunpeng.quant_kunpeng(x)
    act = act_int8.numpy().astype(np.float32) * act_scale.numpy()[:, None]
    ref = act @ (weight_ref.astype(np.float32) * channel_ref[:, None]).T

    # The fused MLP activation hands the GEMM its own (int8, scale) pair;
    # that must be the same computation as quantizing x inside the GEMM.
    pair_out = _apply_kutacc_int8(layer, (act_int8, act_scale))
    np.testing.assert_array_equal(
        _bf16_tensor_to_f32(pair_out), _bf16_tensor_to_f32(out)
    )

    # The kernel rounds its K-block partials to bf16.
    diff = np.abs(_bf16_tensor_to_f32(out) - ref)
    tol = 0.02 * np.abs(ref).max()
    tile_n, tile_k = layer.gptq_int8_tile
    print(
        f"  M={m:4d} N={n:4d} K={k:4d} "
        f"tile_n={tile_n} tile_k={tile_k} max_abs={diff.max():.4g} tol={tol:.4g}"
    )
    assert np.isfinite(_bf16_tensor_to_f32(out)).all(), f"non-finite output M={m} N={n} K={k}"
    assert diff.max() <= tol, f"Kutacc int8 GEMM mismatch: M={m} N={n} K={k}"


def _check_method() -> None:
    """GPTQLinearCPUMethod from a packed checkpoint to the output."""
    import sglang.srt.layers.quantization.gptq_cpu as gptq_cpu
    from sglang.srt.layers.quantization.gptq import GPTQConfig

    n, k = 256, 512
    weight_int8, group_scale, dequant = _make_gptq_int8(n, k)
    qweight, qzeros, scales, g_idx = _packed_checkpoint(weight_int8, group_scale, GROUP_SIZE)
    rng = np.random.default_rng(11)
    x = _f32_to_bf16_tensor((rng.standard_normal((5, k)) * 0.5).astype(np.float32))
    ref_q, ref_s = _quant_act_np(_bf16_tensor_to_f32(x))
    act = ref_q.astype(np.float32) * ref_s[:, None]
    weight_ref, channel_ref = _requant_ref(weight_int8, group_scale)
    kutacc_ref = act @ (weight_ref.astype(np.float32) * channel_ref[:, None]).T

    def make_method(bits=8, desc_act=False):
        return gptq_cpu.GPTQLinearCPUMethod(
            GPTQConfig(
                weight_bits=bits,
                group_size=GROUP_SIZE,
                desc_act=desc_act,
                lm_head_quantized=False,
                dynamic={},
            )
        )

    def make_layer():
        return SimpleNamespace(qweight=qweight, qzeros=qzeros, scales=scales, g_idx=g_idx)

    saved = os.environ.get("SGLANG_GPTQ_NATIVE_INT8")
    try:
        for mode in ("1", "kutacc"):
            os.environ["SGLANG_GPTQ_NATIVE_INT8"] = mode
            layer = make_layer()
            assert make_method()._try_prepare_native_int8(layer), (
                f"{mode}: no int8 kernel took the layer"
            )
            assert layer._gptq_native_int8 == "kutacc", (
                f"{mode}: the layer was prepared for {layer._gptq_native_int8}"
            )
            assert not hasattr(layer, "qweight"), "the packed parameters were kept"
            method = make_method()
            out = _bf16_tensor_to_f32(method.apply(layer, x))
            assert tuple(out.shape) == (5, n)
            rel = (np.abs(out - kutacc_ref) / np.maximum(np.abs(kutacc_ref), 1e-3)).max()
            assert rel < 8e-2, f"{mode}: mismatch against the reference, rel={rel:.4g}"
            # A 3-D input keeps its leading shape.
            assert tuple(method.apply(layer, x.view(1, 5, k)).shape) == (1, 5, n)
            print(f"  SGLANG_GPTQ_NATIVE_INT8={mode}: layer on kutacc, max_rel={rel:.4g}")

        # The fused MLP activation fuses only when both projections are on
        # the native int8 kernel; anything else keeps the bf16 SiLU-mul.
        producer, consumer = make_method(), make_method()
        assert producer.get_fused_mlp_activation(object()) is None
        assert producer._try_prepare_native_int8(make_layer())
        producer._native_int8 = consumer._native_int8 = True
        fused = producer.get_fused_mlp_activation(consumer)
        gateup = _f32_to_bf16_tensor(
            (rng.standard_normal((5, 2 * k)) * 0.5).astype(np.float32)
        )
        q, scale = fused(gateup.clone())
        gate = _bf16_tensor_to_f32(gateup)[:, :k]
        up = _bf16_tensor_to_f32(gateup)[:, k:]
        expect = gate / (1.0 + np.exp(-gate)) * up
        got = q.numpy().astype(np.float32) * scale.numpy().ravel()[:, None]
        rel = np.abs(got - expect).max() / np.abs(expect).max()
        assert rel < 2e-2, f"fused activation mismatch, rel={rel:.4g}"
        producer._native_int8 = False
        bf16 = fused(gateup.clone())
        assert bf16.dtype == torch.bfloat16 and tuple(bf16.shape) == (5, k)
        print(f"  fused MLP activation: int8 pair, max_rel={rel:.4g}")

        os.environ["SGLANG_GPTQ_NATIVE_INT8"] = "0"
        layer = make_layer()
        assert make_method()._try_prepare_native_int8(layer) is False
        assert hasattr(layer, "qweight"), "SGLANG_GPTQ_NATIVE_INT8=0 must keep the checkpoint"
        # Unset runs the Kutacc GEMM; other checkpoints never reach a kernel.
        os.environ.pop("SGLANG_GPTQ_NATIVE_INT8")
        assert make_method()._try_prepare_native_int8(make_layer()) is True
        assert make_method(bits=4)._try_prepare_native_int8(make_layer()) is False

        # A kernel that fails its load-time check leaves the layer on bf16
        # instead of serving it.
        real_prepare = gptq_cpu._prepare_kutacc_int8
        try:
            gptq_cpu._prepare_kutacc_int8 = lambda *args: (_ for _ in ()).throw(
                RuntimeError("forced failure")
            )
            layer = make_layer()
            assert make_method()._try_prepare_native_int8(layer) is False
            assert hasattr(layer, "qweight"), "a rejected layer must keep its checkpoint"
        finally:
            gptq_cpu._prepare_kutacc_int8 = real_prepare
        print("  a failing int8 kernel leaves the layer on bf16")
    finally:
        if saved is None:
            os.environ.pop("SGLANG_GPTQ_NATIVE_INT8", None)
        else:
            os.environ["SGLANG_GPTQ_NATIVE_INT8"] = saved


def main() -> int:
    if not is_cpu_920f():
        print("SKIP: requires SGLANG_USE_CPU_920F=1 on aarch64 and the Kunpeng sgl-kernel build")
        return 0
    import sgl_kernel  # noqa: F401  # populates torch.ops.sgl_kernel

    from sglang.srt.graph import ops as kunpeng

    print("=== per-channel requantization ===")
    _check_requant()

    print("=== Kutacc int8 GEMM, per-channel requantized GPTQ weights ===")
    if not _check_quant(kunpeng):
        return 1
    failed = False
    for n, k in SHAPES:
        try:
            for m in MS:
                _check_kutacc(m, n, k, kunpeng)
        except Exception as exc:
            # One shape the kernel cannot serve must not hide the other shapes.
            failed = True
            print(f"FAIL: Kutacc int8 GEMM N={n} K={k}: {exc}")
    if failed:
        print(
            "HINT: in a plain shell the weight pack may not run at all (the KUPL "
            "executor is not sized like the server's). Retry with the taskset "
            "command in the module docstring."
        )

    print("=== GPTQLinearCPUMethod: kernel selection and fallbacks ===")
    _check_method()
    if failed:
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
