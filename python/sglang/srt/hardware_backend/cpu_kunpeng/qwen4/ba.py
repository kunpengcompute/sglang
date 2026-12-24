"""Narrow output for the padded Qwen4 B/A projection."""
import os
from functools import lru_cache

import torch

from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import (
    load_library, native_path, register_dispatch,
)

@lru_cache(None)
def _register_ba(path):

    from sglang.srt.graph import register_op

    lib = load_library(path)
    register_dispatch("q4_ba", lib.q4_ba_dispatch)
    register_op("q4_ba", lambda x, w, sx, sw, tmp, mode: [((x.shape[0], 4), torch.bfloat16, 64)])
    return lib


def compact_ba(layer, x, bias):
    path = native_path()
    if not path or bias is not None or type(x) is not tuple:
        return None
    from sglang.srt.graph import is_capturing, ops
    from sglang.srt.layers.quantization.modelslim.schemes.cpu920f_w8a8_dynamic import validate_prequantized_activation, validate_readable_weight_scale

    if not (
        is_capturing() and getattr(layer, "_cpu920f_w8a8_packed", False)
        and layer._cpu920f_ba_logical_n == 4 and layer._cpu920f_w8a8_pack_plan == (32, 64)
        and tuple(layer.weight.shape) == (32, 2048) and layer.weight.dtype == torch.int8
        and layer.weight.is_contiguous() and layer.weight.device.type == "cpu"
    ):
        return None
    q, sx = validate_prequantized_activation(x, 2048)
    sw = validate_readable_weight_scale(layer, 32)
    m = q.shape[0]
    mode = int(os.environ.get("KUTACC_Q4_BA_MODE", "1"))
    if not 0 < m <= 4096 or mode not in (0, 1, 2, 3, 4):
        return None
    _register_ba(path)
    size = m * 2080 + 1024 if mode == 0 else (1 if mode == 1 else m * 128)
    tmp = ops.alloc_buffer(size, dtype=torch.bfloat16)
    return ops.q4_ba(q, layer.weight, sx, sw, tmp, mode,
                     profile_name=f"q4_ba@M{m}xN4xK2048")
