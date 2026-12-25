"""Explicit prefill primitives, with one backend-owned shared Attention workspace."""
import os
from functools import lru_cache
import torch
from sglang.srt.graph import ops
from sglang.srt.utils.common import is_kunpeng_extend_pad


def conv_prefill(x, weight, bias, activation, state, initial, indices, qsl, seq_lens_cpu, *, metadata_validated=False, bucketed=False):
    from . import prefill_graph
    if (
        indices.numel() == 1
        and x.shape[1] > 128
        # conv_c1 takes its conv-state tail from the buffer END; with bucket
        # padding those rows are padding rows, and a capture-time Python
        # branch cannot follow the replayed live boundary. Route single
        # requests through the segmented kernel, which reads the live
        # boundaries from qsl at execution time.
        and not bucketed and not is_kunpeng_extend_pad()
    ):
        return prefill_graph.conv_c1(x, weight, bias, activation, state, initial, indices)
    return prefill_graph.conv_segmented(x, weight, bias, activation, state, initial, indices, qsl,
                                        metadata_validated=metadata_validated)

def gating(A_log, a, b, dt_bias, beta=1., threshold=20.):
    from .backend import cast
    from . import q4_gdn_active
    layer=q4_gdn_active.get()
    left=getattr(layer,"q4_decay",None)
    dt=getattr(layer,"q4_dt_f32",None)
    if left is None:
        left = ops.tensor_scalar(ops.tensor_unary(cast(A_log, torch.float32), 3), -1., 1)
    value = ops.tensor_binary(cast(a, torch.float32), dt if dt is not None else cast(dt_bias, torch.float32), 0)
    value = ops.tensor_softplus(value, float(beta), float(threshold))
    return ops.tensor_binary(left, value, 1).unsqueeze(0), ops.tensor_unary(b, 4).unsqueeze(0)

@lru_cache(maxsize=1)
def _shared_flash_workspace(max_length, chunk, heads, dim):
    br, _ = torch.ops.sgl_kernel.get_flash_attention_block_kunpeng()
    capacity = (max_length + 1023) // 1024 * 1024
    use_hbm = os.environ.get(
        "SGLANG_KUNPENG_QWEN_PREFILL_PACKED_KV_HBW",
        os.environ.get("SGLANG_KUNPENG_QWEN_PREFILL_WORKSPACE_HBM", "0"),
    ) == "1"
    small_hbm = use_hbm or os.environ.get(
        "SGLANG_KUNPENG_QWEN_PREFILL_SMALL_WORKSPACE_HBW",
        os.environ.get("SGLANG_KUNPENG_QWEN_PREFILL_SMALL_WORKSPACE_HBM", "0"),
    ) == "1"
    if small_hbm:
        from sglang.srt.hardware_backend.cpu_kunpeng.allocator.kunpeng_hbw_allocator import KunpengHBWPool
        pool = KunpengHBWPool.get_instance()
        allocate_small = lambda shape, dtype: pool.alloc(shape, dtype, auto_free=True)
    else:
        allocate_small = lambda shape, dtype: torch.empty(shape, dtype=dtype)
    allocate_packed = (
        allocate_small if use_hbm
        else lambda shape, dtype: torch.empty(shape, dtype=dtype)
    )
    scratch_bytes = torch.ops.sgl_kernel.qwen_prefill_workspace_bytes(chunk, heads, dim)
    scratch = allocate_small((scratch_bytes,), torch.uint8)
    q = allocate_small((chunk + br, heads, dim), torch.bfloat16)
    packed_k = allocate_packed((capacity, heads, dim), torch.bfloat16)
    packed_v = allocate_packed((capacity, heads, dim), torch.bfloat16)
    out = allocate_small(tuple(q.shape), torch.bfloat16)
    print(
        f"[QwenPrefillWorkspace] location={'hbm' if use_hbm else 'ddr'} "
        f"small_location={'hbm' if small_hbm else 'ddr'} "
        f"packed_bytes={packed_k.numel() * 4} scratch_bytes={scratch.numel()} "
        f"capacity={capacity}",
        flush=True,
    )
    _shared_flash_workspace._hbm_buffers = (q, packed_k, packed_v, out, scratch)
    return q, packed_k, packed_v, out, scratch


@lru_cache(maxsize=1)
def draft_prefill_hidden_staging(chunk, hidden_size):
    """Keep the Target-to-Draft condition outside the overwritten graph pool."""
    from sglang.srt.hardware_backend.cpu_kunpeng.allocator.kunpeng_hbw_allocator import KunpengHBWPool

    return KunpengHBWPool.get_instance().alloc(
        (chunk, hidden_size), torch.bfloat16, auto_free=True,
        label="draft_prefill_hidden_staging",
    )
