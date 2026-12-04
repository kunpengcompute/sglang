"""Graph provider for dense GQA models (Qwen3) on the Kunpeng CPU backend.

Unlike the Qwen3.5 explicit runtime, dense Qwen3 still executes its norms,
projections and RoPE through ATen. The common graph runner therefore captures
the model through ``AutomaticTorchCapture`` (the same path the vision-enabled
Qwen3.5 runtime uses) while the attention kernels keep their registered
GraphOps. Attention shapes come from the layer, so decode and prefill share
one provider.
"""

import contextlib

import torch

from sglang.srt.graph.torch_capture import (
    AutomaticTorchCapture,
    register_native_shape,
)
from sglang.srt.hardware_backend.cpu_kunpeng.qwen import prefill_graph
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.capabilities import (
    get_capabilities,
)
from sglang.srt.hardware_backend.cpu_kunpeng.qwen.graph_provider import (
    QwenHybridGraphProvider,
)

_ACTIVATION_SHAPE_REGISTERED = False


def _register_activation_shape():
    global _ACTIVATION_SHAPE_REGISTERED
    if _ACTIVATION_SHAPE_REGISTERED:
        return
    # Qwen2MLP reaches the CPU activation kernel directly; the boxed ATen
    # replay path accepts the op but still needs its output contract.
    register_native_shape(
        torch.ops.sgl_kernel.silu_and_mul_cpu.default,
        lambda x: x.new_empty(tuple(x.shape[:-1]) + (x.shape[-1] // 2,)),
    )
    _ACTIVATION_SHAPE_REGISTERED = True


class KunpengDenseGraphProvider(QwenHybridGraphProvider):
    def __init__(self, runner):
        super().__init__(runner)
        # Dense GQA attention geometry, for the shared prefill workspace.
        self.prefill_heads = 2
        self.prefill_dim = 256
        for module in runner.model.modules():
            attn = getattr(module, "attn", None)
            if attn is not None and hasattr(attn, "qk_head_dim"):
                self.prefill_heads = attn.tp_q_head_num
                self.prefill_dim = attn.qk_head_dim
                break

    def prefill_resources(self):
        return prefill_graph.resources(self.prefill_heads, self.prefill_dim)

    def unsupported_reason(self, fb, kwargs):
        if kwargs.get("pp_proxy_tensors") is not None:
            return "pp_proxy_tensors"
        if kwargs.get("get_embedding", False):
            return "get_embedding"
        if fb.return_logprob:
            return "return_logprob"
        if fb.forward_mode.name == "EXTEND":
            return prefill_graph.unsupported_reason(fb)
        if not fb.forward_mode.is_decode():
            # Target verify stays eager until its row metadata is bound.
            return "forward_mode"
        if fb.contains_image_inputs():
            return "image_inputs"
        return get_capabilities().decode_unsupported_reason(
            fb.batch_size, fb.input_ids.numel()
        )

    @contextlib.contextmanager
    def capture_context(self):
        _register_activation_shape()
        decompositions = {
            ("sgl_kernel::bgemm_find_optimal_tiling_plan", ""):
                lambda M, N, K: torch.ops.sgl_kernel.bgemm_find_optimal_tiling_plan(
                    M, N, K
                ),
        }
        self.context = AutomaticTorchCapture(decompositions)
        with self.context:
            yield self.context
