"""Optional BF16 packed LM-head capability using the existing public APIs.

Architecture backends identify the semantic head. This helper owns no model
selection, environment switch, allocator, graph interface, or native kernel.
Logical weight remains available for every unsupported shape and M1.
"""

import os

import torch

from sglang.srt.graph import is_capturing, ops

_BUFFER = "_kunpeng_packed_lm_head_weight"


def _dense_bf16(tensor):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.ndim == 2
        and tensor.device.type == "cpu"
        and tensor.dtype == torch.bfloat16
        and tensor.is_contiguous()
        and min(tensor.shape) > 0
    )


def _plan(m, n, k):
    if os.environ.get("KUTACC_BF16_SMALL_M_FULL_K") != "1":
        return None
    try:
        with torch._C._DisableTorchDispatch():
            tm, tn, tk = map(
                int, torch.ops.sgl_kernel.bgemm_find_optimal_tiling_plan(m, n, k)
            )
            workers = int(torch.ops.sgl_kernel.get_flash_attention_thread_num())
    except RuntimeError:
        # Only a capability lookup may decline; execution errors are not hidden.
        return None
    if (
        min(tm, tn, tk) <= 0
        or workers != 32
        or tm != m
        or n % tn
        or k % tk
        or tk != k
        or tk % 2
        or tk < 4096
        or tn < 32
        or (m // tm) * (n // tn) * (k // tk) != workers
    ):
        return None
    return dict(
        tile_n=tn, tile_k=tk, blocks_n=n // tn, blocks_k=k // tk, workers=workers
    )


def _in_pool(tensor, pool):
    begin = tensor.data_ptr()
    return (
        pool._base_addr <= begin
        and begin + tensor.numel() * tensor.element_size()
        <= pool._base_addr + pool.pool_size
    )


def prepare_weight(head, pool):
    """Pack a marked semantic head directly into one persistent HBM buffer."""
    if is_capturing():
        raise RuntimeError("LM-head weight preparation must precede graph capture")
    if not getattr(head, "_kunpeng_lm_head_role", False):
        return False
    logical = getattr(head, "weight", None)
    if not _dense_bf16(logical) or not _in_pool(logical, pool):
        return False
    n, k = map(int, logical.shape)
    plan = _plan(1, n, k)
    if plan is None:
        return False
    if getattr(head, _BUFFER, None) is not None:
        previous = getattr(head, "_kunpeng_lm_head_plan", None)
        if (
            previous is None
            or previous["logical_data_ptr"] != logical.data_ptr()
            or not _in_pool(getattr(head, _BUFFER), pool)
        ):
            raise RuntimeError(
                "Prepared LM head does not match the live logical weight/pool"
            )
        return True
    packed = pool.alloc(tuple(logical.shape), torch.bfloat16, auto_free=False)
    if packed.data_ptr() == logical.data_ptr() or not _in_pool(packed, pool):
        raise RuntimeError("LM-head Pack requires an independent HBM allocation")
    try:
        torch.ops.sgl_kernel.bf16_gemm_pack_kunpeng(
            logical, packed, plan["tile_n"], plan["tile_k"]
        )
        head.register_buffer(_BUFFER, packed, persistent=False)
    except Exception:
        pool.free(packed)
        raise
    head._kunpeng_lm_head_plan = dict(
        **plan, n=n, k=k, logical_data_ptr=logical.data_ptr()
    )
    return True


def try_linear(x, head, bias=None):
    """Return dense BF16 logits for continuous M1..128, or None for ATen.

    M1 (every MTP draft step) is admitted as well: `_plan` requires the M1
    tiling to keep the prepared (tile_n, tile_k), so the same packed weight
    stays valid for a single row.
    """
    packed = getattr(head, _BUFFER, None)
    prepared = getattr(head, "_kunpeng_lm_head_plan", None)
    logical = getattr(head, "weight", None)
    if (
        bias is not None
        or not _dense_bf16(x)
        or not 1 <= x.shape[0] <= 128
        or prepared is None
        or not _dense_bf16(logical)
        or not _dense_bf16(packed)
        or logical.data_ptr() != prepared["logical_data_ptr"]
        or tuple(logical.shape) != (prepared["n"], prepared["k"])
        or tuple(packed.shape) != tuple(logical.shape)
        or x.shape[1] != prepared["k"]
    ):
        return None
    m = int(x.shape[0])
    plan = _plan(m, prepared["n"], prepared["k"])
    if plan is None or plan != {key: prepared[key] for key in plan}:
        return None
    activation = ops.bf16_gemm_pack_kunpeng(x, m, plan["tile_k"])
    # One full-K task has no partials and never reads tmpc.
    workspace = ops.alloc_buffer(1, dtype=torch.bfloat16)
    return ops.bf16_packed_gemm_kunpeng(
        activation, packed, workspace, plan["workers"],
        profile_name=(
            f"bf16_packed_gemm_kunpeng@M{m}"
            f"xN{prepared['n']}xK{prepared['k']}"
        ),
    )


def placement_snapshot(model, pool):
    """Metadata only, called from the existing on-demand placement snapshot."""
    rows = []
    for name, module in model.named_modules():
        packed = getattr(module, _BUFFER, None)
        if packed is None:
            continue
        logical = module.weight
        plan = module._kunpeng_lm_head_plan
        rows.append(
            dict(
                name=name,
                buffer_name=_BUFFER,
                shape=list(packed.shape),
                stride=list(packed.stride()),
                storage_offset=int(packed.storage_offset()),
                dtype=str(packed.dtype),
                address=int(packed.data_ptr()),
                bytes=packed.numel() * packed.element_size(),
                in_pool=_in_pool(packed, pool),
                persistent=False,
                logical_address=int(logical.data_ptr()),
                logical_bytes=logical.numel() * logical.element_size(),
                logical_in_pool=_in_pool(logical, pool),
                separate_from_logical=packed.data_ptr() != logical.data_ptr(),
                plan=dict(plan),
                supported_rows=[2, 128],
            )
        )
    return rows


def prepare(head, pool):
    n, k = head.weight.shape
    _, tn, tk = torch.ops.sgl_kernel.bgemm_find_optimal_tiling_plan(1, n, k)
    if tk != k or n // tn != 32:
        raise ValueError('LM-head full-K plan requires 32 output tasks')
    packed = pool.alloc(tuple(head.weight.shape), head.weight.dtype, label='lm_head_packed')
    torch.ops.sgl_kernel.bf16_gemm_pack_kunpeng(head.weight, packed, tn, tk)
    head.register_buffer('_kunpeng_packed_lm_head_weight', packed, persistent=False)
    head._kunpeng_lm_head_plan = dict(tile_n=tn, tile_k=tk, blocks_n=n // tn,
        blocks_k=k // tk, workers=32, n=n, k=k, logical_data_ptr=head.weight.data_ptr())


def linear(x, head, bias=None):
    if bias is not None:
        raise ValueError('Explicit LM head expects bias=False')
    # The prepared full-K packed plan is valid for every M whose optimal
    # tiling keeps the prepared (tile_n, tile_k); try it first so small M,
    # including the M1 of every MTP draft step, stays on the native GEMM.
    packed_logits = try_linear(x, head, bias)
    if packed_logits is not None:
        return packed_logits
    if x.shape[0] == 1 and not getattr(
        head, "_kunpeng_lm_head_packed_any_m", False
    ):
        # Preserve the existing logical-weight ATen M1 contract, as a typed out op.
        # Dense Qwen3 opts out: its tied embedding keeps the logical weight in
        # DDR, so the M1 mm re-reads vocab*hidden bytes every step, while the
        # prepared packed copy may live in HBW. The tiling only depends on
        # {N, K}, so the prepared buffer is valid for a single row as well.
        return ops.tensor_mm(x, head.weight)
    # General path: same packed buffer and tiling that prepare() recorded.
    k = head._kunpeng_lm_head_plan["tile_k"]
    packed = ops.bf16_gemm_pack_kunpeng(x, x.shape[0], k)
    workspace = ops.alloc_buffer(1, dtype=x.dtype)
    return ops.bf16_packed_gemm_kunpeng(
        packed, getattr(head, _BUFFER), workspace, 32,
        profile_name=(
            f"bf16_packed_gemm_kunpeng@M{x.shape[0]}"
            f"xN{head._kunpeng_lm_head_plan['n']}xK{head._kunpeng_lm_head_plan['k']}"
        ),
    )
