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
        logger.info(
            "Using Kunpeng dense GQA attention backend (decode + prefill kernels)."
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
