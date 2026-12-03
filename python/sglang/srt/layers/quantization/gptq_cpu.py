from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, List, Optional

import numpy as np
import torch

from sglang.srt.layers.moe import (
    MoeRunnerConfig,
)
from sglang.srt.layers.parameter import (
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
    PackedColumnParameter,
    PackedvLLMParameter,
    RowvLLMParameter,
)
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        StandardDispatchOutput,
    )

from sglang.srt.layers.amx_utils import (
    CPUQuantMethod,
    _amx_process_weight_after_loading,
)
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu_920f,
    set_weight_attrs,
)

from .gptq import GPTQConfig, GPTQLinearMethod, unpack_from_int32

logger = logging.getLogger(__name__)
_native_int8_logged = False
_requant_logged_shapes = set()


def _bf16_bits_to_f32(t):
    """bf16 tensor -> float32 numpy by bit reinterpretation (no torch compute)."""
    bits = t.contiguous().view(torch.int16).numpy().astype(np.uint32) << 16
    return bits.view(np.float32)


def _requant_group_to_channel(weight_int8, group_scale, group_size):
    """Fold GPTQ's per-group scales into one scale per output channel.

    ``weight_int8`` is [K, N] with [K / group_size, N] scales; the result is
    ([N, K] int8, [N] f32 scales, relative weight error), the operand layout
    of the Kutacc int8 GEMM.  The channel scale is the largest group scale,
    so only a -128 code is clipped (to -127); the other groups are re-rounded
    on a coarser grid.

    numpy on purpose: torch parallel loops are silently skipped by a 920F
    shell without the KUPL executor, and the test must run the same code as
    the server.
    """
    q = weight_int8.numpy()
    scale = group_scale.detach().float().numpy()
    channel = scale.max(axis=0)
    ratio = scale / np.where(channel > 0, channel, 1.0)
    requant = np.rint(q.astype(np.float32) * np.repeat(ratio, group_size, axis=0))
    np.clip(requant, -127, 127, out=requant)
    weight = np.ascontiguousarray(requant.T).astype(np.int8)
    original = q.astype(np.float32) * np.repeat(scale, group_size, axis=0)
    error = weight.T.astype(np.float32) * channel - original
    rel_error = float(np.sqrt((error**2).sum() / max((original**2).sum(), 1e-30)))
    return torch.from_numpy(weight), torch.from_numpy(channel.copy()), rel_error


def _prepare_kutacc_int8(layer, weight_int8, group_scale, group_size) -> None:
    """Turn an unpacked GPTQ weight into the operands of the Kutacc int8 GEMM.

    ``weight_int8`` is [K, N] with [K / group_size, N] scales.  The layer
    receives ``weight_int8`` [N, K] in the kernel's packed layout,
    ``weight_scale`` [N] and ``gptq_int8_tile`` (tile_n, tile_k).  Raises
    RuntimeError, leaving the layer untouched, when the shape has no valid
    tiling plan or the int8 GEMM fails its probe row.
    """
    weight, channel_scale, rel_error = _requant_group_to_channel(
        weight_int8, group_scale, group_size
    )
    n, k = weight.shape
    # The plan depends on N and K only, so M=1 here serves every forward.
    _, tile_n, tile_k = torch.ops.sgl_kernel.igemm_find_optimal_tiling_plan(1, n, k)
    packed = torch.empty_like(weight)
    torch.ops.sgl_kernel.s8_gemm_pack_kunpeng(weight, packed, tile_n, tile_k)

    # The kernel's dequant path reads 16 scales at a time, so an N that is
    # not a multiple of 16 reads past its last scale: own a readable tail.
    scale_storage = torch.ones((n + 16,), dtype=torch.float32)
    scale_storage[:n].copy_(channel_scale)

    # Kutacc kernels return without an error when their executor is missing,
    # and a pack or GEMM that did not run would serve noise silently.  One
    # probe row through the real forward settles it before the layer commits.
    operands = SimpleNamespace(
        weight_int8=packed,
        weight_scale=scale_storage[:n],
        gptq_int8_tile=(tile_n, tile_k),
    )
    out = _apply_kutacc_int8(operands, torch.ones((1, k), dtype=torch.bfloat16))
    # Ones quantize to exactly 127 and their activation scale cancels, so
    # y[n] = channel_scale[n] * sum_k weight[n, k].  The output is bf16.
    out = _bf16_bits_to_f32(out)
    expected = channel_scale.numpy() * weight.numpy().sum(axis=1)
    # The bf16 output and K-block partials stay far below 1%; values the
    # kernels did not write are off by the full magnitude.  A NaN has to be
    # tested for itself: it would pass the comparison below.
    error = np.abs(out - expected).max()
    if not np.isfinite(out).all() or error > 0.05 * np.abs(expected).max():
        raise RuntimeError(
            "the Kutacc int8 GEMM did not reproduce a probe row "
            "(the weight pack or the GEMM did not execute)"
        )

    layer.weight_int8 = torch.nn.Parameter(packed, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale_storage[:n], requires_grad=False)
    # Keeps the 16-scale tail alive for as long as the layer lives.
    layer._gptq_scale_storage = scale_storage
    layer.gptq_int8_tile = (tile_n, tile_k)

    global _requant_logged_shapes
    if (n, k) not in _requant_logged_shapes:
        _requant_logged_shapes.add((n, k))
        logger.info(
            "GPTQ-Int8: N=%d K=%d requantized to per-channel int8 "
            "(tile_n=%d, tile_k=%d): relative weight error %.3f%%",
            n,
            k,
            tile_n,
            tile_k,
            100.0 * rel_error,
        )


def _apply_kutacc_int8(layer, x, bias=None):
    """y = x @ W^T with per-token int8 activations on the Kutacc int8 GEMM.

    Same call sequence as the 920F branch of W8A8Int8LinearMethod.apply:
    dynamic activation quantization, then the GEMM that packs the
    activations on the fly.  ``x`` may also be the ``(int8, f32 scale)`` pair
    the fused SiLU-mul activation produces, which skips the quantization.
    """
    # Only bias-free layers are converted (see _try_prepare_native_int8): an
    # in-place add on the GEMM output would not replay from a captured graph,
    # and the bf16 weight no longer exists once the layer is on int8.
    assert bias is None, "the native int8 GPTQ path does not support bias"
    from sglang.srt.graph import ops as kunpeng

    n, k = layer.weight_int8.shape
    if isinstance(x, tuple):
        act_int8, act_scale = x
        if (
            act_int8.dtype != torch.int8
            or act_int8.dim() != 2
            or act_int8.shape[1] != k
        ):
            raise ValueError(
                f"the fused int8 activation must be INT8 [M, {k}], got "
                f"{act_int8.dtype} {tuple(act_int8.shape)}"
            )
        m = act_int8.shape[0]
        out_shape = (m, n)
        if m == 0:
            return act_int8.new_empty(out_shape, dtype=torch.bfloat16)
    else:
        out_shape = (*x.shape[:-1], n)
        flat = x.reshape(-1, x.shape[-1])
        m = flat.shape[0]
        if m == 0:
            return x.new_empty(out_shape)
        if flat.dtype != torch.bfloat16:
            flat = flat.to(torch.bfloat16)
        act_int8, act_scale = kunpeng.quant_kunpeng(flat.contiguous())
    tile_n, tile_k = layer.gptq_int8_tile
    blocks_in_k = k // tile_k
    # Without a K split the kernel does not read the workspace; 1 is the
    # nonempty sentinel the other callers of this GEMM give it under capture.
    workspace = kunpeng.alloc_buffer(
        blocks_in_k * n * m + 1024 if blocks_in_k > 1 else 1, dtype=torch.bfloat16
    )
    # Scratch buffer the GEMM packs the activations into.
    input_ptr = kunpeng.alloc_buffer(m * k, dtype=torch.int8)
    output = kunpeng.s8_s8_gemm_bf16_dq_kunpeng(
        act_int8,
        input_ptr.view(m, k),
        layer.weight_int8,
        act_scale.view(-1),
        layer.weight_scale.view(-1),
        workspace,
        m,
        tile_n,
        tile_k,
        profile_name=f"s8_s8_gemm_bf16_dq_kunpeng@M{m}xN{n}xK{k}"
        f"T{m}x{tile_n}x{tile_k}",
    )
    # The int8 path is only selected for bias-free layers (see
    # _try_prepare_native_int8), so `bias` is always None here.
    expected_dtype = torch.bfloat16 if isinstance(x, tuple) else x.dtype
    if output.dtype != expected_dtype:
        output = output.to(expected_dtype)
    return output.view(*out_shape)


def _bf16_silu_mul(gateup):
    """``SiluAndMul`` for the fused-activation fallback (same CPU choices)."""
    if is_cpu_920f() or cpu_has_amx_support():
        return torch.ops.sgl_kernel.silu_and_mul_cpu(gateup)
    half = gateup.shape[-1] // 2
    return torch.nn.functional.silu(gateup[..., :half]) * gateup[..., half:]


class CPUGPTQConfig(GPTQConfig):
    """CPU Config class for AWQ, inherit from AWQConfig"""

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.half, torch.bfloat16]

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[LinearMethodBase]:
        # Delay the import to avoid circular dependency
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, FusedMoE):
            if not cpu_has_amx_support():
                raise NotImplementedError(
                    "GPTQ MoE is only supported on CPUs with Intel AMX; "
                    "use gptq_marlin or another MoE-capable quantization."
                )
            return GPTQMoEIntelAMXMethod(self)

        if isinstance(layer, LinearBase):
            if cpu_has_amx_support():
                return GPTQLinearIntelAMXMethod(self)
            # CPUs without AMX (e.g. Kunpeng 920F) dequantize once after
            # loading or use the native int8 kernel. Keep GPTQ's per-module
            # dynamic skip/override semantics on this path as well.
            from sglang.srt.layers.quantization.utils import (
                get_linear_quant_method,
            )

            return get_linear_quant_method(
                self, layer, prefix, GPTQLinearCPUMethod
            )


class GPTQLinearIntelAMXMethod(LinearMethodBase):
    """Linear method for GPTQ on Intel CPU with AMX."""

    def __init__(self, quant_config: GPTQConfig):
        self.quant_config = quant_config
        # GPTQ v1 and v2 format deals with zero points differently
        self.use_v2_format = quant_config.checkpoint_format == "gptq_v2"

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del output_size  # Unused.
        weight_loader = extra_weight_attrs.get("weight_loader")
        if input_size_per_partition % self.quant_config.group_size != 0:
            raise ValueError(
                "The input size is not aligned with the quantized "
                "weight shape. This can be caused by too large "
                "tensor parallel size."
            )
        output_size_per_partition = sum(output_partition_sizes)
        if output_size_per_partition % self.quant_config.pack_factor.numerator != 0:
            raise ValueError(
                "The output size is not aligned with the quantized "
                "weight shape. This can be caused by too large "
                "tensor parallel size."
            )

        if self.quant_config.desc_act and not (
            self.quant_config.true_sequential and self.quant_config.static_groups
        ):
            raise ValueError(
                "Currently, desc_act (True) is only supported with sequential and static group on CPU with AMX."
            )
        if self.quant_config.weight_bits != 4:
            raise ValueError("Currently, only 4bits is supported on CPU with AMX.")
        if self.use_v2_format:
            raise ValueError("Currently, gptq_v2 is not supported on CPU with AMX.")

        if self.quant_config.group_size != -1:
            group_size = self.quant_config.group_size
        else:
            group_size = input_size

        scale_and_zero_size = input_size_per_partition // group_size
        scale_and_zero_input_dim = 0

        qweight = PackedvLLMParameter(
            data=torch.empty(
                input_size_per_partition // self.quant_config.pack_factor,
                output_size_per_partition,
                dtype=torch.int32,
            ),
            input_dim=0,
            output_dim=1,
            packed_dim=0,
            packed_factor=self.quant_config.pack_factor,
            weight_loader=weight_loader,
        )

        g_idx = RowvLLMParameter(
            data=torch.tensor(
                [
                    i // self.quant_config.group_size
                    for i in range(input_size_per_partition)
                ],
                dtype=torch.int32,
            ),
            input_dim=0,
            weight_loader=weight_loader,
        )
        qzeros_args = {
            "data": torch.empty(
                scale_and_zero_size,
                output_size_per_partition // self.quant_config.pack_factor,
                dtype=torch.int32,
            ),
            "weight_loader": weight_loader,
        }
        weight_scale_args = {
            "data": torch.empty(
                scale_and_zero_size,
                output_size_per_partition,
                dtype=params_dtype,
            ),
            "weight_loader": weight_loader,
        }
        if scale_and_zero_input_dim is None:
            scales = ChannelQuantScaleParameter(output_dim=1, **weight_scale_args)
            qzeros = PackedColumnParameter(
                output_dim=1,
                packed_dim=1,
                packed_factor=self.quant_config.pack_factor,
                **qzeros_args,
            )

        else:
            scales = GroupQuantScaleParameter(
                output_dim=1, input_dim=0, **weight_scale_args
            )
            qzeros = PackedvLLMParameter(
                input_dim=0,
                output_dim=1,
                packed_dim=1,
                packed_factor=self.quant_config.pack_factor,
                **qzeros_args,
            )

        layer.register_parameter("qweight", qweight)
        layer.register_parameter("g_idx", g_idx)
        layer.register_parameter("qzeros", qzeros)
        layer.register_parameter("scales", scales)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        _amx_process_weight_after_loading(
            layer, ["qweight", "qzeros", "scales"], None, "gptq"
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return torch.ops.sgl_kernel.int4_scaled_mm_cpu(
            x,
            layer.qweight,
            layer.qzeros,
            layer.scales,
            bias,
        )


class GPTQLinearCPUMethod(GPTQLinearMethod):
    """Int8-only GPTQ linear for Kunpeng 920F.

    The packed checkpoint is loaded exactly like the generic GPTQ path, then
    converted to the native Kutacc int8 operands. Unsupported layers fail at
    load time instead of falling back to dequantized BF16 weights.
    """

    # Set once the layer's weights are ready; the fused MLP activation reads
    # it to decide whether the int8 pair ABI applies (see apply()).
    _native_int8 = False

    def get_fused_mlp_activation(self, consumer_method):
        """Fused SiLU-mul + per-token int8 quant for the MLP gate/up output.

        Only the native int8 pair ABI fuses: the activation hands the W8A8
        down projection its ``(int8, f32 scale)`` operands directly, so no
        bf16 intermediate and no separate quantization kernel. Unsupported
        activation layouts keep the plain BF16 activation.
        """
        if not isinstance(consumer_method, GPTQLinearCPUMethod):
            return None

        def fused_activation(gateup):
            # The kernel is row-major [M, 2K] only; a fused activation that
            # does not fit that contract (e.g. a 3-D MLP input) stays bf16.
            if (
                self._native_int8
                and consumer_method._native_int8
                and gateup.dim() == 2
                and gateup.is_contiguous()
            ):
                from sglang.srt.graph import ops

                return ops.silu_mul_quant_kunpeng(gateup)
            return _bf16_silu_mul(gateup)

        return fused_activation

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if self.quant_config.weight_bits != 8:
            raise ValueError(
                "GPTQLinearCPUMethod supports only 8-bit GPTQ weights on Kunpeng"
            )
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        # The fused linear weight loaders read ``param.pack_factor`` while the
        # packed parameter classes only expose ``packed_factor``. Mirror the
        # NPU GPTQ method so QKV/merged column loading can divide the shards.
        set_weight_attrs(layer.qzeros, {"pack_factor": self.quant_config.pack_factor})
        set_weight_attrs(layer.qweight, {"pack_factor": self.quant_config.pack_factor})
        # g_idx has no output_dim and is identical across TP shards.
        set_weight_attrs(layer.g_idx, {"ignore_warning": True})

    def _is_symmetric_zero_point(self, layer: torch.nn.Module, n: int) -> bool:
        # The packing below (four int8 zeros per int32, 8-bit unpack) only
        # holds for 8-bit checkpoints; other widths never take this path.
        if self.quant_config.weight_bits != 8:
            return False
        qzeros = layer.qzeros.data
        if qzeros.dim() != 2 or qzeros.shape[1] * 4 != n:
            return False
        zeros = unpack_from_int32(qzeros, 8, packed_dim=1).to(torch.int32)
        if not self.use_v2_format:
            zeros += 1
        return bool(torch.all(zeros == 0).item())

    def _try_prepare_native_int8(self, layer: torch.nn.Module) -> bool:
        """Convert the loaded GPTQ checkpoint into native int8 GEMM operands.

        Only 8-bit symmetric GPTQ (desc_act=False) is supported. The layer
        uses the library W8A8 kernel on per-channel requantized weights and
        materializes no BF16 weight of its own.
        """
        if not is_cpu_920f():
            return False
        # The int8 path has no bias epilogue (an in-place add on the GEMM
        # output would not replay from a captured graph).
        if getattr(layer, "bias", None) is not None:
            return False
        qcfg = self.quant_config
        if qcfg.weight_bits != 8 or qcfg.desc_act:
            return False
        qweight = layer.qweight.data
        if qweight.dim() != 2 or qweight.dtype != torch.int32:
            return False
        k = qweight.shape[0] * 4
        n = qweight.shape[1]
        group_size = qcfg.group_size
        if group_size == -1:
            group_size = k
        if group_size <= 0 or k % group_size != 0:
            return False
        scales = layer.scales.data
        if tuple(scales.shape) != (k // group_size, n):
            return False
        if not self._is_symmetric_zero_point(layer, n):
            return False

        weight_int8 = unpack_from_int32(qweight, 8, packed_dim=0)
        if tuple(weight_int8.shape) != (k, n):
            return False

        global _native_int8_logged
        try:
            _prepare_kutacc_int8(layer, weight_int8, scales, int(group_size))
        except Exception as exc:
            # No valid tiling plan, a failed probe, or an invalid operand is
            # reported here; process_weights_after_loading turns it into a
            # load-time error because this path is intentionally int8-only.
            logger.warning(
                "GPTQ-Int8: N=%d K=%d cannot use the Kutacc int8 GEMM (%s: %s)",
                n,
                k,
                type(exc).__name__,
                exc,
            )
            return False
        if not _native_int8_logged:
            _native_int8_logged = True
            logger.warning(
                "GPTQ-Int8: running projections on the Kutacc int8 GEMM with "
                "per-channel requantized weights; the per-group GPTQ scales are "
                "folded at load time, which changes the numerics (about 1% "
                "relative weight error)."
            )
        layer._gptq_native_int8 = "kutacc"
        del layer.qweight, layer.qzeros, layer.scales, layer.g_idx
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self._native_int8 = self._try_prepare_native_int8(layer)
        if not self._native_int8:
            raise RuntimeError(
                "GPTQ-Int8 native Kutacc preparation failed; "
                "the BF16 fallback is disabled for this Qwen3-only build"
            )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return _apply_kutacc_int8(layer, x, bias)


class GPTQMoEIntelAMXMethod(FusedMoEMethodBase):
    """MoE method for GPTQ on Intel CPU with AMX."""

    def __init__(self, quant_config: GPTQConfig):
        super().__init__()
        self.quant_config = quant_config
        self.use_v2_format = quant_config.checkpoint_format == "gptq_v2"
        self.moe_runner_config: Optional[MoeRunnerConfig] = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if self.quant_config.desc_act and not (
            self.quant_config.true_sequential and self.quant_config.static_groups
        ):
            raise ValueError(
                "Currently, desc_act (True) is only supported with sequential and static group on CPU with AMX."
            )
        if self.quant_config.weight_bits != 4:
            raise ValueError("Currently, only 4bits is supported on CPU with AMX.")
        if self.use_v2_format:
            raise ValueError("Currently, gptq_v2 is not supported on CPU with AMX.")
        # Delay the import to avoid circular dependency
        from sglang.srt.layers.linear import set_weight_attrs
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        if self.quant_config.group_size != -1:
            scales_size13 = hidden_size // self.quant_config.group_size
            w2_scales_size = intermediate_size_per_partition
            scales_size2 = w2_scales_size // self.quant_config.group_size
            strategy = FusedMoeWeightScaleSupported.GROUP.value
        else:
            scales_size13 = 1
            scales_size2 = 1
            strategy = FusedMoeWeightScaleSupported.CHANNEL.value

        extra_weight_attrs.update({"quant_method": strategy, "is_transposed": True})
        # Fused gate_up_proj (column parallel)
        w13_qweight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size // self.quant_config.pack_factor,
                2 * intermediate_size_per_partition,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_qweight", w13_qweight)
        set_weight_attrs(w13_qweight, extra_weight_attrs)
        # down_proj (row parallel)
        w2_qweight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                intermediate_size_per_partition // self.quant_config.pack_factor,
                hidden_size,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_qweight", w2_qweight)
        set_weight_attrs(w2_qweight, extra_weight_attrs)
        # up_proj scales
        w13_scales = torch.nn.Parameter(
            torch.empty(
                num_experts,
                scales_size13,
                2 * intermediate_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_scales", w13_scales)
        set_weight_attrs(w13_scales, extra_weight_attrs)
        # down_proj scales
        w2_scales = torch.nn.Parameter(
            torch.empty(num_experts, scales_size2, hidden_size, dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("w2_scales", w2_scales)
        set_weight_attrs(w2_scales, extra_weight_attrs)
        # dont shard the w2 scales when running act order
        set_weight_attrs(w2_scales, {"load_full_w2": self.quant_config.desc_act})
        # up_proj scales
        w13_qzeros = torch.nn.Parameter(
            torch.empty(
                num_experts,
                scales_size13,
                2 * intermediate_size_per_partition // self.quant_config.pack_factor,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_qzeros", w13_qzeros)
        set_weight_attrs(w13_qzeros, extra_weight_attrs)
        # down_proj scales
        w2_qzeros = torch.nn.Parameter(
            torch.empty(
                num_experts,
                scales_size2,
                hidden_size // self.quant_config.pack_factor,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_qzeros", w2_qzeros)
        set_weight_attrs(w2_qzeros, extra_weight_attrs)
        # dont shard the w2 scales when running act order
        set_weight_attrs(w2_qzeros, {"load_full_w2": self.quant_config.desc_act})
        w13_g_idx = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_g_idx", w13_g_idx)
        set_weight_attrs(w13_g_idx, extra_weight_attrs)
        w2_g_idx = torch.nn.Parameter(
            torch.empty(
                num_experts,
                intermediate_size_per_partition,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_g_idx", w2_g_idx)
        set_weight_attrs(w2_g_idx, extra_weight_attrs)

    def create_moe_runner(
        self,
        layer: torch.nn.Module,
        moe_runner_config: MoeRunnerConfig,
        **extra_weight_attrs,
    ):
        self.moe_runner_config = moe_runner_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        _amx_process_weight_after_loading(
            layer, ["w13_qweight", "w13_qzeros", "w13_scales"], None, "gptq"
        )
        _amx_process_weight_after_loading(
            layer, ["w2_qweight", "w2_qzeros", "w2_scales"], None, "gptq"
        )

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> torch.Tensor:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        assert (
            self.moe_runner_config.activation == "silu"
        ), "Only SiLU activation is supported."

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        topk_weights, topk_ids, _ = topk_output
        output = torch.ops.sgl_kernel.fused_experts_cpu(
            x,
            layer.w13_qweight,
            layer.w2_qweight,
            topk_weights,
            topk_ids,
            False,  # inplace See [Note] inplace should be False in fused_experts.
            CPUQuantMethod.INT4_W4A8,
            layer.w13_scales,  # w1_scale
            layer.w2_scales,  # w2_scale
            layer.w13_qzeros,
            layer.w2_qzeros,
            None,  # block_size
            True,  # is_vnni
        )
        return StandardCombineInput(hidden_states=output)
