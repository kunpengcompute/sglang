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
3. GPTQLinearCPUMethod end to end: native execution and load-time rejection
   of unsupported checkpoints or kernels (this test build is int8-only).

All inputs and references are produced in numpy, and bf16 tensors are created
/ read back by reinterpreting bits.  No torch compute op is involved in the
references, so the test stays valid even where the KUPL-patched torch silently
skips parallel_for (which used to turn torch.randn into zeros and made this
test compare garbage).
"""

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
    """Return (weight_int8[K,N], group_scale[G,N]) for symmetric GPTQ."""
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

    return q, scale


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

    weight_int8, group_scale = _make_gptq_int8(1024, 2048)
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

    weight_int8, group_scale = _make_gptq_int8(n, k)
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
    """GPTQLinearCPUMethod runs int8-only and rejects unsupported layers."""
    import sglang.srt.layers.quantization.gptq_cpu as gptq_cpu
    from sglang.srt.layers.quantization.gptq import GPTQConfig

    n, k = 256, 512
    weight_int8, group_scale = _make_gptq_int8(n, k)
    qweight, qzeros, scales, g_idx = _packed_checkpoint(
        weight_int8, group_scale, GROUP_SIZE
    )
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
        return SimpleNamespace(
            qweight=qweight, qzeros=qzeros, scales=scales, g_idx=g_idx
        )

    def expect_load_error(method, layer):
        try:
            method.process_weights_after_loading(layer)
        except RuntimeError as exc:
            assert "native Kutacc preparation failed" in str(exc)
        else:
            raise AssertionError("an unsupported layer entered the int8-only path")

    layer = make_layer()
    method = make_method()
    method.process_weights_after_loading(layer)
    assert layer._gptq_native_int8 == "kutacc"
    assert not hasattr(layer, "qweight"), "packed parameters must be released"
    out = _bf16_tensor_to_f32(method.apply(layer, x))
    assert tuple(out.shape) == (5, n)
    rel = (np.abs(out - kutacc_ref) / np.maximum(np.abs(kutacc_ref), 1e-3)).max()
    assert rel < 8e-2, f"native int8 mismatch against the reference, rel={rel:.4g}"
    assert tuple(method.apply(layer, x.view(1, 5, k)).shape) == (1, 5, n)
    print(f"  native int8 layer: max_rel={rel:.4g}")

    # The fused MLP activation fuses only for the native int8 pair ABI.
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

    for bits in (3, 4):
        try:
            make_method(bits=bits).create_weights(
                object(), 96, [128], 96, 128, torch.bfloat16
            )
        except ValueError as exc:
            assert "only 8-bit GPTQ" in str(exc)
        else:
            raise AssertionError(f"{bits}-bit GPTQ entered the int8-only path")
    print("  non-8-bit GPTQ: rejected before weight allocation")

    real_prepare = gptq_cpu._prepare_kutacc_int8
    try:
        gptq_cpu._prepare_kutacc_int8 = lambda *args: (_ for _ in ()).throw(
            RuntimeError("forced failure")
        )
        expect_load_error(make_method(), make_layer())
    finally:
        gptq_cpu._prepare_kutacc_int8 = real_prepare
    print("  a failing int8 kernel is rejected at load time")

    layer = make_layer()
    layer.bias = torch.nn.Parameter(
        torch.zeros(n, dtype=torch.bfloat16), requires_grad=False
    )
    expect_load_error(make_method(), layer)
    print("  biased GPTQ projection: rejected at load time")


def _check_dynamic_config() -> None:
    """Non-AMX layers honor GPTQ's dynamic skip and per-module overrides."""
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.quantization.gptq_cpu import (
        CPUGPTQConfig,
        GPTQLinearCPUMethod,
    )
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    config = CPUGPTQConfig(
        weight_bits=8,
        group_size=GROUP_SIZE,
        desc_act=False,
        lm_head_quantized=False,
        dynamic={
            "-:.*\\.skip": {},
            "+:.*\\.qkv_proj": {"bits": 4, "group_size": 64, "desc_act": True},
        },
    )
    layer = LinearBase(128, 128)
    skipped = config.get_quant_method(layer, "model.layers.0.skip")
    assert isinstance(skipped, UnquantizedLinearMethod)
    overridden = config.get_quant_method(layer, "model.layers.0.qkv_proj")
    assert isinstance(overridden, GPTQLinearCPUMethod)
    assert overridden.quant_config.weight_bits == 4
    assert overridden.quant_config.group_size == 64
    assert overridden.quant_config.desc_act is True
    assert config.weight_bits == 8 and config.group_size == GROUP_SIZE
    assert config.desc_act is False
    print("  dynamic GPTQ config: negative skip and positive override passed")


def _check_hbw_scale_storage() -> None:
    """Scale moves retain the N+16 backing for GPTQ and ModelSlim layouts."""
    from sglang.srt.hardware_backend.cpu_kunpeng.graph_runner.kunpeng_graph_runner import (
        KunpengGraphRunner,
    )

    class CopyPool:
        def move_to_hbw(self, tensor, label=None):
            moved = torch.empty_like(tensor)
            moved.copy_(tensor)
            return moved

    n = 17
    for storage_name, logical_shape in (
        ("_gptq_scale_storage", (n,)),
        ("_cpu920f_w8a8_scale_storage", (n, 1)),
    ):
        width = logical_shape[1] if len(logical_shape) == 2 else 1
        storage = torch.arange((n + 16) * width, dtype=torch.float32).reshape(
            n + 16, *logical_shape[1:]
        )
        layer = SimpleNamespace()
        setattr(layer, storage_name, storage)
        layer.weight_scale = torch.nn.Parameter(
            storage[:n], requires_grad=False
        )
        model = SimpleNamespace(get_submodule=lambda _name: layer)
        runner = SimpleNamespace(
            weight_hbw_pool=CopyPool(),
            model_runner=SimpleNamespace(model=model),
            _int8_scale_backing_hbw_count=0,
            _int8_scale_backing_hbw_bytes=0,
        )
        logical = KunpengGraphRunner._move_parameter_to_hbw(
            runner, "model.layers.0.qkv_proj.weight_scale", layer.weight_scale
        )
        moved_storage = getattr(layer, storage_name)
        assert logical.data_ptr() == moved_storage.data_ptr()
        assert logical.untyped_storage().nbytes() == (n + 16) * width * 4
        assert torch.equal(moved_storage, storage)
    print("  HBW scale moves: GPTQ and ModelSlim physical tails passed")


def _check_int8_norm_consumer() -> None:
    """Native GPTQ projections mark their preceding norms as int8 producers."""
    from sglang.srt.hardware_backend.cpu_kunpeng.attention.kunpeng_dense_backend import (
        KunpengDenseGQABackend,
    )

    decoder = SimpleNamespace(
        input_layernorm=SimpleNamespace(),
        qkv_proj=SimpleNamespace(gptq_int8_tile=(16, 128)),
        post_attention_layernorm=SimpleNamespace(),
        mlp=SimpleNamespace(
            gate_up_proj=SimpleNamespace(gptq_int8_tile=(16, 128))
        ),
    )
    model = SimpleNamespace(modules=lambda: [decoder])
    KunpengDenseGQABackend._wire_int8_norm_consumers(
        object(), SimpleNamespace(model=model)
    )
    assert decoder.input_layernorm._kunpeng_int8_consumer is True
    assert decoder.post_attention_layernorm._kunpeng_int8_consumer is True
    print("  GPTQ norm consumers: fused int8 output wiring passed")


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

    print("=== GPTQLinearCPUMethod: native execution and load-time validation ===")
    _check_method()
    _check_dynamic_config()
    _check_hbw_scale_storage()
    _check_int8_norm_consumer()
    if failed:
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
