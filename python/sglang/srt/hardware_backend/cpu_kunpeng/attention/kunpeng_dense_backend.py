"""Kunpeng CPU attention backend for dense GQA models (Qwen3 and friends).

``KunpengGQABackend``/``QwenAttention`` own the Kunpeng row-wise GQA decode and
the shared prefill kernel. Their kernels were originally specialised for the
Qwen3.5 geometry (2 query heads / 1 KV head / head_dim 256); the decode and
prefill paths now derive heads, KV heads and head_dim from the layer, and the
dense GQA SVE kernel serves the Qwen3 shape (16 / 8 / 128) without expanding
the KV cache.

Graph capture stays disabled for this model family: the capture-time adapters
(``qwen_gqa_rows`` and the fixed input binding) still assume the Qwen3.5 shape.
"""

import logging

import torch

from sglang.srt.hardware_backend.cpu_kunpeng.attention.kunpeng_hybrid_backend import (
    KunpengGQABackend,
)
from sglang.srt.hardware_backend.cpu_kunpeng.qwen import prefill_graph
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

logger = logging.getLogger(__name__)


class KunpengDenseGQABackend(KunpengGQABackend, AttentionBackend):
    def __init__(self, model_runner):
        super().__init__()
        self.device = model_runner.device
        self.forward_metadata = None
        self._prepare_lm_head(model_runner)
        self._wire_int8_norm_consumers(model_runner)
        logger.info(
            "Using Kunpeng dense GQA attention backend (decode + prefill kernels)."
        )

    def _wire_int8_norm_consumers(self, runner):
        """Let the layer norms emit int8 directly for int8-only consumers.

        The 920F communicator fuses residual-add + RMSNorm + per-token int8
        quant when the norm carries ``_kunpeng_int8_consumer``; the following
        GEMM then skips its own ``quant_kunpeng`` pass. The flag is wired here
        (after weights load, before the first forward) because the dense Qwen3
        path does not go through the Qwen3.5 ``configure_modules`` hook.
        """
        model = getattr(runner, "model", None)
        if model is None:
            return
        from sglang.srt.layers.quantization.modelslim.schemes.cpu920f_w8a8_dynamic import (
            CPU920FModelSlimW8A8Dynamic,
        )

        def is_int8_consumer(linear):
            if linear is None:
                return False
            if isinstance(getattr(linear, "scheme", None), CPU920FModelSlimW8A8Dynamic):
                return True
            # GPTQ-CPU keeps its prepared int8 tiling on the quant method.
            return (
                getattr(getattr(linear, "quant_method", None), "gptq_int8_tile", None)
                is not None
            )

        for module in model.modules():
            norm = getattr(module, "input_layernorm", None)
            if norm is not None and is_int8_consumer(
                getattr(module, "qkv_proj", None)
            ):
                norm._kunpeng_int8_consumer = True
            post = getattr(module, "post_attention_layernorm", None)
            if post is not None and is_int8_consumer(
                getattr(getattr(module, "mlp", None), "gate_up_proj", None)
            ):
                post._kunpeng_int8_consumer = True

    def _prepare_lm_head(self, runner):
        """Give the dense LM head a packed-B copy, once, after weights load.

        ``LogitsProcessor._compute_lm_head`` has no dense-specific LM head: its
        generic 920F branch feeds the *logical* weight to
        ``bf16_packed_gemm_kunpeng``, whose B operand must already be in
        ``bf16_gemm_pack`` tiles, so such logits are silently wrong. Qwen3 keeps
        ``_cpu_lm_head_bypass_packed`` to stay on a plain matmul, which reads the
        whole vocab*hidden matrix from DDR on every step.

        Pack into an independent buffer instead (the logical weight must stay
        intact: Qwen3 ties it to the input embedding) and route logits through
        ``bf16_lm_head.linear``. The tiling is cached per {N, K}, so every M -
        including the M1 of plain decode - reuses the same packed layout.
        """
        head = getattr(runner.model, "lm_head", None)
        weight = getattr(head, "weight", None)
        if (
            weight is None
            or weight.dim() != 2
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
            or getattr(head, "_cpu_lm_head_apply", None) is not None
        ):
            return
        pool = getattr(getattr(runner, "kunpeng_runner", None), "weight_hbw_pool", None)
        if pool is None:
            logger.info(
                "Kunpeng dense: no HBW weight pool; keeping the logical-weight "
                "LM head mm"
            )
            return
        from sglang.srt.hardware_backend.cpu_kunpeng.bf16_lm_head import (
            linear as packed_linear,
            prepare,
        )

        try:
            prepare(head, pool)
        except Exception as exc:  # A declined plan keeps the bypassed matmul.
            logger.warning(
                "Kunpeng dense: packed LM head unavailable (%r); keeping the "
                "logical-weight LM head mm",
                exc,
            )
            return
        head._kunpeng_lm_head_packed_any_m = True
        head._cpu_lm_head_apply = packed_linear
        logger.info(
            "Kunpeng dense: packed BF16 LM head %s in HBW", tuple(weight.shape)
        )

    def forward_extend(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs
    ):
        if forward_batch.forward_mode.is_target_verify():
            return self.forward_verify(q, k, v, layer, forward_batch, save_kv_cache)
        # Dense Qwen3 runs the shared prefill kernel eagerly; graph capture is
        # declined below until its shape adapters support this geometry.
        return prefill_graph.forward_attention(
            q, k, v, layer, forward_batch, save_kv_cache
        )

    def get_kunpeng_graph_provider(self, runner):
        from sglang.srt.hardware_backend.cpu_kunpeng.attention.dense_graph_provider import (
            KunpengDenseGraphProvider,
        )

        return KunpengDenseGraphProvider(runner)

    def support_triton(self):
        return False

    def get_cuda_graph_seq_len_fill_value(self):
        return 0

    def get_cpu_graph_seq_len_fill_value(self):
        return 1
