"""CPU checkpoints for linear, top-k-one Qwen MTP verification."""

import os
from functools import lru_cache

import torch

from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import (
    load_library,
    native_path,
    register_dispatch,
)
from sglang.srt.graph import ops

# Fused verify recurrence (one native call per (layer, batch) instead of one
# single-token decode per speculative step plus a full state snapshot per
# step). SGLANG_KUNPENG_GDN_VERIFY_FUSED=0 restores the per-step path.
_FUSED_VERIFY = os.environ.get("SGLANG_KUNPENG_GDN_VERIFY_FUSED", "1") == "1"

# TileLang replacement for the fused C++ kernel. Its compiled entry is
# registered into common_ops by shape (tilelang_gdn_verify.register_tilelang_verify)
# so TARGET_VERIFY keeps using the common graph.
_TILELANG_VERIFY = os.environ.get("SGLANG_KUNPENG_GDN_VERIFY_TILELANG", "0") == "1"

if _TILELANG_VERIFY:
    print(
        "[QwenVerify] SGLANG_KUNPENG_GDN_VERIFY_TILELANG=1: GDN verify uses the TileLang kernel.",
        flush=True,
    )

if not _FUSED_VERIFY:
    # The per-step fallback gathers/snapshots the recurrent state with plain
    # ATen, which the explicit graph cannot record, so TARGET_VERIFY is kept
    # eager. Say it once, up front, instead of only in the coverage counters.
    print(
        "[QwenVerify] SGLANG_KUNPENG_GDN_VERIFY_FUSED=0: target verify runs the "
        "per-step eager path and is NOT graph-captured; decode throughput will "
        "be lower than the fused verify.",
        flush=True,
    )


def verify_fused_enabled() -> bool:
    return _FUSED_VERIFY


def _register_verify_conv(path):
    from sglang.srt.graph import register_op

    if path in _conv_libraries:
        return
    lib = load_library(path)
    if lib.q4_verify_conv_init() != 1:
        raise RuntimeError("verify conv SiLU initialization failed")
    register_dispatch("qwen_conv_verify_roll", lib.q4_verify_conv_dispatch)
    register_op("qwen_conv_verify_roll", lambda x, *args: [(tuple(x.shape), x.dtype)])
    _conv_libraries[path] = lib


_conv_libraries = {}


def verify_conv(x, state, weight, cache_indices, checkpoints, checkpoint_indices):
    # x is the token-major [tokens, dim] qkv partition (dense rows, possibly a
    # strided projection partition); the result keeps that layout.
    steps = checkpoints.shape[1]
    dim = x.shape[-1]
    batch = x.shape[0] // steps
    if _FUSED_VERIFY:
        # The kernel walks the steps itself and writes each window snapshot
        # straight into the checkpoint block: no per-step gather/slice/stack/
        # fancy-index node is captured, and no repack is required.
        from sglang.srt.graph import is_capturing
        path = native_path()
        mode = os.environ.get("KUTACC_Q4_VCONV_MODE", "1")
        if (path and mode == "1" and is_capturing()
                and os.environ.get("SGLANG_KUNPENG_QWEN4") == "1"
                and x.dtype == torch.bfloat16 and x.device.type == "cpu"
                and x.ndim == 2 and x.stride(1) == 1 and x.stride(0) >= dim
                and steps > 0 and dim > 0 and 0 < batch <= 256):
            _register_verify_conv(path)
            return ops.qwen_conv_verify_roll(
                x, state, weight, cache_indices, checkpoints, checkpoint_indices,
                profile_name=f"qwen_conv_verify_roll@T{x.shape[0]}xS{steps}xC{dim}",
            )
        return ops.qwen_conv_verify(
            x, state, weight, cache_indices, checkpoints, checkpoint_indices,
            profile_name=(
                f"qwen_conv_verify@T{x.shape[0]}xS{steps}xC{dim}"
            ),
        )

    x = x.contiguous().view(batch, steps, dim).transpose(1, 2)
    local_state = state[cache_indices].contiguous()
    local_indices = torch.arange(batch, dtype=torch.int32, device=x.device)
    outputs = []
    for step in range(steps):
        outputs.append(
            ops.qwen_causal_conv(
                x[:, :, step].contiguous(), local_state, weight, local_indices,
                profile_name=f"qwen_causal_conv@B{batch}xC{dim}",
            )
        )
        checkpoints[checkpoint_indices, step] = local_state
    return torch.stack(outputs, dim=2).transpose(1, 2).reshape(batch * steps, dim)


@lru_cache(None)
def _register_q4_gdn_slab(path):
    from sglang.srt.graph import register_op

    lib = load_library(path)
    register_dispatch("qwen_gdn_verify_slab", lib.q4_gdn_slab_dispatch)

    def shape(A, bias, q, k, v, a, b, state, indices, checkpoints, ck_indices):
        return [(tuple(v.shape), v.dtype)]

    register_op("qwen_gdn_verify_slab", shape)
    return lib


def verify_gdn(
    A_log,
    dt_bias,
    q,
    k,
    v,
    a,
    b,
    state,
    cache_indices,
    checkpoints,
    checkpoint_indices,
    steps,
):
    batch = cache_indices.numel()
    use_tilelang = False
    if _TILELANG_VERIFY:
        from . import tilelang_gdn_verify

        # Batches pinned to C++ by
        # SGLANG_KUNPENG_GDN_VERIFY_TILELANG_FALLBACK_BATCH_SIZE (bs=1 is
        # faster natively), plus shapes whose compilation failed, are served by
        # the reference C++ kernel.
        use_tilelang = not tilelang_gdn_verify.tilelang_disabled(batch)
    if use_tilelang:
        assert checkpoints.shape[1] == steps, "checkpoint block must match steps"
        # q/k/v are strided views of the fused qkv row and a/b of the BA row.
        # The TileLang kernel reads contiguous packed tiles. Packing must use
        # registered primitives only: this target captures without the
        # automatic ATen adapter, so a plain torch.cat/clone would allocate
        # storages the graph never learns about and the next op would fail
        # lookup_or_register on them.
        q = q.reshape(-1, q.shape[-2], q.shape[-1])
        k = k.reshape(-1, k.shape[-2], k.shape[-1])
        v = v.reshape(-1, v.shape[-2], v.shape[-1])
        a = a.reshape(-1, a.shape[-1])
        b = b.reshape(-1, b.shape[-1])
        tokens, q_heads, key_dim = q.shape
        v_heads, value_dim = v.shape[1], v.shape[2]
        qk = ops.alloc_buffer(
            tokens * 2 * q_heads * key_dim, dtype=q.dtype
        ).view(tokens, 2 * q_heads, key_dim)
        ops.copy_kunpeng(qk[:, :q_heads], q)
        ops.copy_kunpeng(qk[:, q_heads:], k)
        ab = ops.alloc_buffer(tokens * 2 * v_heads, dtype=a.dtype).view(
            tokens, 2 * v_heads
        )
        ops.copy_kunpeng(ab[:, :v_heads], a)
        ops.copy_kunpeng(ab[:, v_heads:], b)
        packed_v = ops.alloc_buffer(
            tokens * v_heads * value_dim, dtype=v.dtype
        ).view(tokens, v_heads, value_dim)
        ops.copy_kunpeng(packed_v, v)
        # Compiling must not leak its own torch calls into the captured graph.
        try:
            with torch._C._DisableTorchDispatch():
                tilelang_gdn_verify.prepare(
                    A_log, dt_bias, qk, packed_v, ab, state, cache_indices,
                    checkpoints, checkpoint_indices,
                )
        except Exception as exc:
            # Keep serving: this batch degrades to the C++ kernel below.
            tilelang_gdn_verify.mark_failed(
                batch, exc, qk, packed_v, ab, state, checkpoints
            )
        else:
            output = ops.qwen_gdn_verify_tilelang(
                A_log,
                dt_bias,
                qk,
                packed_v,
                ab,
                state,
                cache_indices,
                checkpoints,
                checkpoint_indices,
                profile_name=(
                    f"qwen_gdn_verify_tilelang@B{batch}xS{steps}"
                    f"xHQ{q_heads}xHV{v_heads}xDK{key_dim}xDV{value_dim}"
                ),
            )
            return output.reshape(1, batch * steps, v_heads, value_dim)

    if _FUSED_VERIFY:
        # The persistent slot is read once; every step then rolls the state
        # into the next checkpoint block, so the live state stays untouched
        # and no per-step gather/stack happens inside the captured graph.
        assert checkpoints.shape[1] == steps, "checkpoint block must match steps"
        # q/k/v are slices of the fused qkv row and a/b keep their strided
        # projection partitions; the kernel addresses rows with explicit token
        # strides, so nothing is repacked or cloned here.
        q = q.reshape(-1, q.shape[-2], q.shape[-1])
        k = k.reshape(-1, k.shape[-2], k.shape[-1])
        v = v.reshape(-1, v.shape[-2], v.shape[-1])
        a = a.reshape(-1, a.shape[-1])
        b = b.reshape(-1, b.shape[-1])
        from sglang.srt.graph import is_capturing
        path = native_path()
        use_slab = (
            path and is_capturing()
            and os.environ.get("SGLANG_KUNPENG_QWEN4") == "1"
            and q.shape[1:] == (1, 128) and v.shape[1:] == (2, 128)
            and steps > 0 and batch > 0
        )
        if use_slab:
            _register_q4_gdn_slab(path)
            extra = ()
        else:
            workspace = ops.alloc_buffer(
                batch * (2 * q.shape[1] + 3 * v.shape[2]), dtype=torch.float32
            )
            extra = (workspace,)
        name = "qwen_gdn_verify_slab" if use_slab else "qwen_gdn_verify"
        op = ops.qwen_gdn_verify_slab if use_slab else ops.qwen_gdn_verify
        output = op(
            A_log,
            dt_bias,
            q,
            k,
            v,
            a,
            b,
            state,
            cache_indices,
            checkpoints,
            checkpoint_indices,
            *extra,
            profile_name=(
                f"{name}@B{batch}xS{steps}"
                f"xHQ{q.shape[1]}xHV{v.shape[1]}"
                f"xDK{q.shape[2]}xDV{v.shape[2]}"
            ),
        )
        return output.reshape(1, batch * steps, *v.shape[-2:])

    q, k, v = [t.reshape(batch, steps, *t.shape[-2:]) for t in (q, k, v)]
    a, b = [t.reshape(batch, steps, -1) for t in (a, b)]
    local_state = state[cache_indices].contiguous()
    local_indices = torch.arange(batch, dtype=torch.int32, device=q.device)
    workspace = ops.alloc_buffer(
        batch * (2 * q.shape[-2] + 3 * v.shape[-1]), dtype=torch.float32
    )
    outputs = []
    for step in range(steps):
        outputs.append(
            ops.qwen_gdn_decode(
                A_log,
                dt_bias,
                q[:, step].contiguous(),
                k[:, step].contiguous(),
                v[:, step].contiguous(),
                a[:, step].contiguous(),
                b[:, step].contiguous(),
                local_state,
                local_indices,
                workspace,
                profile_name=(
                    f"qwen_gdn_decode@B{batch}xHQ{q.shape[2]}xHV{v.shape[2]}"
                    f"xDK{q.shape[3]}xDV{v.shape[3]}"
                ),
            )
        )
        checkpoints[checkpoint_indices, step] = local_state
    return torch.stack(outputs, dim=1).reshape(1, batch * steps, *v.shape[-2:])


def commit_states(destination, checkpoints, slots, steps):
    # The same indexing contract as the GPU scatter: row i selects its own
    # accepted checkpoint; a negative step means no state update for that row.
    #
    # 逐 slot 连续块拷贝：aten 高级索引
    # `destination[:, slots] = checkpoints[:, rows, steps]` 在 [L, S, ...]
    # 状态张量上走 gather-temp + 逐元素 scatter 慢路径（静默探针 27ms vs
    # 逐行 6ms @ 48层×4slot×196KB），这里改为每 slot 一条
    # [n_layers, 状态扁平宽] 内层连续的 copy_，负 step 行按契约跳过。
    valid = steps >= 0
    if steps.numel() == 1 and bool(valid[0]):
        # bs=1 fast path: int-index select turns the scatter into a plain
        # strided copy; production 920F MTP verify commits a single accepted
        # row per step.
        destination[:, slots[0]] = checkpoints[:, 0, steps[0]]
        return
    steps_list = steps.tolist()
    slots_list = slots.tolist()
    n_layers = destination.shape[0]
    # reshape (not view): tolerates non-contiguous pool slices; zero-copy for
    # the contiguous production pools, same semantics as view there.
    dst = destination.reshape(n_layers, destination.shape[1], -1)
    src = checkpoints.reshape(n_layers, checkpoints.shape[1], checkpoints.shape[2], -1)
    for i, st in enumerate(steps_list):
        if st >= 0:
            dst[:, slots_list[i]].copy_(src[:, i, st])
