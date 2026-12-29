"""Explicit Kunpeng Qwen primitives. No automatic capture, provider, or arena."""
from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import native_path
import ctypes
import os
from functools import lru_cache
import torch
from sgl_kernel import common_ops
from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import load_library, register_dispatch
from sglang.srt.graph import is_capturing, ops
from sglang.srt.graph.torch_capture import install_boxed_bridge
from sglang.srt.layers.attention.fla.chunk_delta_h import CHUNK_SIZE as FLA_CHUNK_SIZE
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.attention.fla.layernorm_gated import RMSNorm
from sglang.srt.layers.attention.linear.kernels.kernel_backend import LinearAttnKernelBase
from . import ops as primitives
from .capabilities import NATIVE_DECODE_MAX_TOKENS, get_capabilities

def contiguous(x):
    return x if x.is_contiguous() else ops.contiguous_kunpeng(x)

def cast(x, dtype):
    if x.dtype == dtype:
        return x
    out = ops.alloc_buffer(x.numel(), dtype=dtype).view(x.shape)
    ops.copy_kunpeng(out, x)
    return out

@lru_cache(None)
def _q4_post_library(path):
    import ctypes
    from sglang.srt.graph import register_op

    lib = load_library(path)
    lib.q4_post_version.restype = ctypes.c_char_p
    if lib.q4_post_version().decode() != str(torch.__version__):
        raise RuntimeError("POST plugin does not match the tested CPU build")
    register_dispatch("q4_gdn_post", lib.q4_post_dispatch)
    register_op("q4_gdn_post", lambda x, z, w, eps: [(tuple(x.shape), x.dtype)])
    return lib


def select(x, indices):
    return ops.tensor_select(x, indices)

def scatter(x, indices, source):
    ops.tensor_scatter(x, cast(indices, torch.int64), cast(source, x.dtype))

@lru_cache()
def initialize():
    lib = primitives.register_primitives()
    primitives.register_rows()
    # The attached MTP draft is captured through the automatic ATen adapter,
    # whose records replay as the boxed bridge op, so the bridge must exist
    # before the first capture. The explicit target path records no boxed ops;
    # a build without the export keeps working for it.
    try:
        install_boxed_bridge(common_ops.__file__)
    except (AttributeError, OSError) as exc:
        print(
            f"[QwenRegisteredGraph] boxed ATen bridge unavailable: {exc}",
            flush=True,
        )
    from ..activation_ops import register_sigmoid_mul_bf16, register_sigmoid_mul_quant
    register_sigmoid_mul_bf16()
    register_sigmoid_mul_quant()
    from .layout import register_projection_split
    register_projection_split(common_ops.__file__)
    lib.qwen36_gdn_prefill_with_workspace.restype = ctypes.c_int
    lib.qwen36_gdn_prefill_with_workspace.argtypes = (
        [ctypes.c_void_p] * 8 + [ctypes.c_int64] * 6 + [ctypes.c_void_p, ctypes.c_int64]
    )
    lib.qwen36_gdn_prefill_parallel_with_workspace.restype = ctypes.c_int
    lib.qwen36_gdn_prefill_parallel_with_workspace.argtypes = (
        [ctypes.c_void_p] * 8 + [ctypes.c_int64] * 7 + [ctypes.c_void_p, ctypes.c_int64]
    )
    # Keep no_buffer usable with an sgl-kernel that predates state tracking.
    track_prefill = getattr(
        lib, "qwen36_gdn_prefill_parallel_with_track_workspace", None
    )
    if track_prefill is not None:
        track_prefill.restype = ctypes.c_int
        track_prefill.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_int64] * 7
            + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
            + [ctypes.c_void_p, ctypes.c_int64]
        )
    multi_track_prefill = getattr(
        lib, "qwen36_gdn_prefill_parallel_with_multi_track_workspace", None
    )
    if multi_track_prefill is not None:
        multi_track_prefill.restype = ctypes.c_int
        multi_track_prefill.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_int64] * 7
            + [ctypes.c_void_p] * 3
            + [ctypes.c_void_p, ctypes.c_int64]
        )
    return lib

@lru_cache()
def supports_state_tracking():
    """Whether the loaded sgl-kernel can emit GDN chunk-boundary states."""
    return hasattr(
        ctypes.CDLL(common_ops.__file__),
        "qwen36_gdn_prefill_parallel_with_track_workspace",
    )


@lru_cache()
def supports_multi_state_tracking():
    return hasattr(
        ctypes.CDLL(common_ops.__file__),
        "qwen36_gdn_prefill_parallel_with_multi_track_workspace",
    )


from .prefill import conv_prefill, gating


class QwenGemmaRMSNorm(GemmaRMSNorm):
    _kunpeng_qwen = True

    def forward_cpu(
        self, x, residual=None, post_residual_addition=None, quantize=False
    ):
        emit_quantized = quantize or getattr(self, "_kunpeng_int8_consumer", False)
        if emit_quantized:
            # The public DeepSeek norm-quant algebra measures the F32 weighted
            # max before normalizing, then quantizes from the BF16 residual.
            # It intentionally does not materialize a BF16 norm-output tensor.
            flat_x = x.reshape(-1, x.shape[-1])
            if residual is None:
                return ops.rmsnorm_quant_kunpeng(
                    flat_x, self.gemma_weight, self.variance_epsilon,
                    profile_name=(
                        f"rmsnorm_quant_kunpeng@M{flat_x.shape[0]}xN{flat_x.shape[1]}"
                    ),
                )
            if post_residual_addition is not None:
                residual = ops.tensor_binary(residual, post_residual_addition, 0)
            q, scale = ops.fused_add_rmsnorm_quant_kunpeng(
                flat_x,
                residual.reshape(-1, residual.shape[-1]),
                self.gemma_weight,
                self.variance_epsilon,
                profile_name=(
                    f"fused_add_rmsnorm_quant_kunpeng@M{flat_x.shape[0]}"
                    f"xN{flat_x.shape[1]}"
                ),
            )
            if quantize:
                # Match the common RMSNorm explicit quantize=True protocol.
                return q, scale, residual
            return (q, scale), residual
        flat_x = x.reshape(-1, x.shape[-1])
        rows, hidden = flat_x.shape
        if residual is not None:
            if post_residual_addition is not None:
                residual = ops.tensor_binary(residual, post_residual_addition, 0)
            out = ops.fused_add_rmsnorm_kunpeng(
                flat_x,
                residual.reshape(-1, residual.shape[-1]),
                self.gemma_weight,
                self.variance_epsilon,
                profile_name=(
                    f"fused_add_rmsnorm_kunpeng@M{rows}xN{hidden}"
                ),
            )
            return out.reshape_as(x), residual
        return ops.rmsnorm_kunpeng(
            flat_x, self.gemma_weight, self.variance_epsilon,
            profile_name=f"rmsnorm_kunpeng@M{rows}xN{hidden}",
        ).reshape_as(x)


# TileLang replacement for the C++ SVE segmented prefill kernel. Its compiled
# entry is registered by shape (tilelang_gdn_prefill.register_tilelang_prefill),
# so the op stays replayable from the common prefill graph. Off by default.
_TILELANG_PREFILL = (
    os.environ.get("SGLANG_KUNPENG_GDN_PREFILL_TILELANG", "0") == "1"
)

if _TILELANG_PREFILL:
    print(
        "[QwenPrefill] SGLANG_KUNPENG_GDN_PREFILL_TILELANG=1: GDN prefill uses "
        "the TileLang kernel.",
        flush=True,
    )

# Granularity of the value-column slab a TileLang task owns.  The FLA kernel
# uses 16-column slabs for value_dim=128 (the standalone benchmark's grain).
_TILELANG_PREFILL_GRAIN = 16


def _tilelang_gdn_prefill(q, k, v, g, beta, state, qsl, grain, profile_name):
    """Run the TileLang GDN prefill kernel; ``None`` means use the C++ path."""
    from . import tilelang_gdn_prefill as tlp

    rows, v_heads, value_dim = int(q.shape[1]), int(v.shape[2]), int(v.shape[3])
    # The kernel ABI is the flat/graph form: q/k/v drop the leading batch dim
    # and g/beta are [tokens, v_heads]. All of these are metadata views.
    q3 = q.reshape(rows, q.shape[2], q.shape[3])
    k3 = k.reshape(rows, k.shape[2], k.shape[3])
    v3 = v.reshape(rows, v_heads, value_dim)
    g2 = g.reshape(rows, v_heads)
    beta2 = beta.reshape(rows, v_heads)
    if not tlp.supported(q3, k3, v3, g2, beta2, state, qsl, grain):
        return None
    # The op and its replay dispatch are published by register_primitives();
    # model setup already ran it, so this is the lru_cache hit.
    initialize()
    if not tlp.usable(q3, k3, v3, g2, beta2, state, qsl, grain):
        return None
    # The FLA single kernel has blocking cross-task barriers: every task must be
    # resident.  Keep the native C++ path for batches whose task grid exceeds
    # the KuPL worker pool (the split-kernel version can support them).
    num_tasks = (int(qsl.numel()) - 1) * v_heads * (value_dim // grain)
    workers = int(os.environ.get("KUPL_EXECUTOR_COUNT", "32"))
    if os.environ.get("TL_KUPL_ASYNC_LAUNCH", "0").lower() in ("1", "true"):
        workers -= 1
    if num_tasks > workers:
        return None
    try:
        # Compiling must not leak its own torch calls into the captured graph.
        with torch._C._DisableTorchDispatch():
            tlp.prepare(q3, k3, v3, g2, beta2, state, qsl, grain)
    except Exception as exc:
        # Keep serving: this shape degrades to the C++ prefill path below.
        tlp.mark_failed(q3, k3, v3, g2, beta2, state, qsl, grain, exc)
        return None
    output = ops.qwen_gdn_prefill_tilelang(
        q3, k3, v3, g2, beta2, state, qsl, grain, profile_name=profile_name
    )
    # The graph path returns O plus the FLA scratch outputs; eager calls return
    # only O.
    if isinstance(output, tuple):
        output = output[0]
    return output.reshape(1, rows, v_heads, value_dim)


def _tilelang_gdn_prefill_multi_checkpoint_prepare(
    q, k, v, g, beta, state, qsl, track_states, grain
):
    """Prepare the tracking kernel for the graph multi-checkpoint path."""
    from . import tilelang_gdn_prefill as tlp

    rows, v_heads, value_dim = int(q.shape[1]), int(v.shape[2]), int(v.shape[3])
    q3 = q.reshape(rows, q.shape[2], q.shape[3])
    k3 = k.reshape(rows, q.shape[2], q.shape[3])
    v3 = v.reshape(rows, v_heads, value_dim)
    g2 = g.reshape(rows, v_heads)
    beta2 = beta.reshape(rows, v_heads)
    if not tlp.supported(q3, k3, v3, g2, beta2, state, qsl, grain):
        return False
    if track_states.shape[0] > tlp.TRACK_CAP:
        return False
    if not tlp.task_grid_fits(
        int(qsl.numel()) - 1, v_heads, value_dim, grain
    ):
        return False
    initialize()
    if not tlp.multi_track_available():
        return False
    if not tlp.multi_usable(q3, k3, v3, g2, beta2, state, qsl, grain):
        return False
    try:
        with torch._C._DisableTorchDispatch():
            tlp.prepare_multi_track(q3, k3, v3, g2, beta2, state, qsl, grain)
    except Exception as exc:
        tlp.mark_multi_failed(
            q3, k3, v3, g2, beta2, state, qsl, grain, exc
        )
        return False
    return True


def _tilelang_gdn_prefill_multi_checkpoint_eager(
    q, k, v, g, beta, state, qsl, track_states, track_offsets, track_tokens,
    mixed_qkv, conv, conv_dst, conv_start, grain,
):
    """Eager multi-checkpoint recurrence plus its conv snapshots via TL."""
    from . import tilelang_gdn_prefill as tlp

    rows, v_heads, value_dim = int(q.shape[1]), int(v.shape[2]), int(v.shape[3])
    q3 = q.reshape(rows, q.shape[2], q.shape[3])
    k3 = k.reshape(rows, q.shape[2], q.shape[3])
    v3 = v.reshape(rows, v_heads, value_dim)
    g2 = g.reshape(rows, v_heads)
    beta2 = beta.reshape(rows, v_heads)
    if not tlp.supported(q3, k3, v3, g2, beta2, state, qsl, grain):
        return None
    if track_states.shape[0] > tlp.TRACK_CAP:
        return None
    if not tlp.tracking_supported(
        qsl, track_states, track_offsets, track_tokens
    ):
        return None
    if not tlp.task_grid_fits(
        int(qsl.numel()) - 1, v_heads, value_dim, grain
    ):
        return None
    initialize()
    if not tlp.multi_track_available():
        return None
    if not tlp.multi_usable(q3, k3, v3, g2, beta2, state, qsl, grain):
        return None
    try:
        with torch._C._DisableTorchDispatch():
            tlp.prepare_multi_track(q3, k3, v3, g2, beta2, state, qsl, grain)
    except Exception as exc:
        tlp.mark_multi_failed(
            q3, k3, v3, g2, beta2, state, qsl, grain, exc
        )
        return None

    # Same conv snapshot contract as the graph wrapper's C++ loop.
    width = int(conv.shape[-1])
    valid = conv_start >= 0
    if bool(valid.any()):
        positions = (
            conv_start[valid].to(torch.int64).unsqueeze(1)
            + torch.arange(width, device=conv_start.device, dtype=torch.int64)
        )
        conv[conv_dst[valid].to(torch.int64)] = (
            mixed_qkv[positions].transpose(1, 2)
        )
    output = tlp.gdn_prefill_multi_checkpoint(
        q3, k3, v3, g2, beta2, state, qsl,
        track_states, track_offsets, track_tokens, grain,
    )
    return output.reshape(1, rows, v_heads, value_dim)


class QwenGDNKernel(LinearAttnKernelBase):
    _kunpeng_validate_extend_metadata = True
    _kunpeng_accepts_postconv_base = True
    supports_track_state_snapshot = True

    def decode(
        self,
        q,
        k,
        v,
        a,
        b,
        *,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        query_start_loc,
        **kwargs,
    ):
        get_capabilities().require_decode(q.shape[1], q.shape[1])
        post_conv_base = kwargs.get("post_conv_base")
        if is_capturing() and primitives.p20_enabled_for_base(post_conv_base):
            if (8 <= post_conv_base.shape[0] <= 32
                    and q.ndim == k.ndim == v.ndim == 4
                    and q.shape[0] == k.shape[0] == v.shape[0] == 1
                    and q.shape[2:] == k.shape[2:] == (1, 128)
                    and v.shape[2:] == (3, 128)
                    and q.shape[1] == k.shape[1] == v.shape[1] == post_conv_base.shape[0]
                    and primitives.p2_gdn_head_selected(
                        post_conv_base.shape[0], q.shape[2], v.shape[2], q.shape[3], v.shape[3])):
                q_view, k_view, v_view = q[0], k[0], v[0]
                if primitives.p20_selected(post_conv_base, q_view, k_view, v_view):
                    workspace = ops.alloc_buffer(
                        q_view.shape[0] * (2 * q_view.shape[1] + 3 * v_view.shape[2]),
                        dtype=torch.float32,
                    )
                    return ops.qwen_p20_gdn_postconv(
                        A_log, dt_bias, post_conv_base, contiguous(a), contiguous(b),
                        ssm_states, cache_indices, workspace, q_view.shape[1],
                        profile_name=(
                            f"qwen_p20_gdn_postconv@B{post_conv_base.shape[0]}"
                            f"xHQ{q_view.shape[1]}xHV{v_view.shape[1]}"
                            f"xDK{q_view.shape[2]}xDV{v_view.shape[2]}"
                        ),
                    ).unsqueeze(1)
        q0, k0, v0 = contiguous(q[0]), contiguous(k[0]), contiguous(v[0])
        workspace = ops.alloc_buffer(
            q0.shape[0] * (2 * q0.shape[1] + 3 * v0.shape[2]), dtype=torch.float32
        )
        operation = ops.qwen_gdn_decode
        if q0.shape[0] >= 8 and primitives.p2_gdn_head_selected(
            q0.shape[0], q0.shape[1], v0.shape[1], q0.shape[2], v0.shape[2]
        ):
            operation = ops.qwen_p2_gdn_head
        return operation(
            A_log,
            dt_bias,
            q0,
            k0,
            v0,
            contiguous(a),
            contiguous(b),
            ssm_states,
            cache_indices,
            workspace,
            profile_name=(
                f"{operation.name}@B{q0.shape[0]}xHQ{q0.shape[1]}xHV{v0.shape[1]}"
                f"xDK{q0.shape[2]}xDV{v0.shape[2]}"
            ),
        ).unsqueeze(1)

    def extend(
        self,
        q,
        k,
        v,
        g,
        beta,
        *,
        ssm_states,
        cache_indices,
        query_start_loc,
        track_state=None,
        track_chunk_idx=None,
        track_offsets=None,
        track_tokens=None,
        **kwargs,
    ):
        q, k, v = contiguous(q), contiguous(k), contiguous(v)
        g, beta = contiguous(cast(g, torch.float32)), contiguous(cast(beta, torch.float32))
        state = select(ssm_states, cache_indices)
        from . import prefill_graph

        if (
            _TILELANG_PREFILL
            and q.ndim == 4
            and q.shape[0] == 1
            and v.ndim == 4
            and track_state is None
            and track_offsets is None
        ):
            # The TileLang kernel has no state-tracking entry, so tracking
            # batches keep the C++ recurrence; everything else runs as one
            # task-per-(sequence, v_head, slab) launch without a workspace.
            output = _tilelang_gdn_prefill(
                q, k, v, g, beta, state, query_start_loc,
                _TILELANG_PREFILL_GRAIN,
                profile_name=(
                    f"qwen_gdn_prefill_tilelang@M{q.shape[1]}"
                    f"xS{query_start_loc.numel() - 1}"
                    f"xHQ{q.shape[2]}xHV{v.shape[2]}"
                    f"xDK{q.shape[3]}xDV{v.shape[3]}"
                ),
            )
            if output is not None:
                return output, state, None

        if (
            prefill_graph.enabled()
            and track_state is None
            and track_offsets is None
            and prefill_graph.gdn_supported(q, k, v)
        ):
            prefill_graph.register()
            grain = 32
            size = prefill_graph.gdn_workspace_numel(
                q.shape[1], query_start_loc.numel() - 1
            )
            workspace = ops.alloc_buffer(size, dtype=torch.float32)
            output = ops.qwen_gdn_prefill(
                q, k, v, g, beta, state, query_start_loc, workspace, grain,
                profile_name=(
                    f"qwen_gdn_prefill@M{q.shape[1]}"
                    f"xS{query_start_loc.numel() - 1}"
                    f"xHQ{q.shape[2]}xHV{v.shape[2]}"
                    f"xDK{q.shape[3]}xDV{v.shape[3]}"
                ),
            )
            return output, state, None
        if is_capturing():
            raise RuntimeError(
                "Qwen GDN prefill geometry has no registered graph primitive; "
                "ctypes execution during capture is forbidden"
            )
        output = torch.empty_like(v)
        library = initialize()
        # The kernel contract (enforced by the graph-side gdn() checks) is
        # m == qsl[-1]: with bucket padding, q.shape[1] also counts padding
        # rows that belong to no segment.
        m = int(query_start_loc[-1])
        parallel = m > 32
        sequences = query_start_loc.numel() - 1
        grain = (
            32
            if (prefill_graph.gdn_supported(q, k, v) or query_start_loc.numel() <= 3)
            else 128
        )
        if parallel:
            slices = (v.shape[3] + grain - 1) // grain
            size = (
                2 * q.shape[1] * q.shape[2]
                + sequences * v.shape[2] * slices * 3 * grain
            )
            if prefill_graph.gdn_supported(q, k, v):
                size = max(size, prefill_graph.gdn_workspace_numel(q.shape[1], sequences))
        else:
            size = 2 * q.shape[2] + 3 * v.shape[3]
        workspace = ops.alloc_buffer(size, dtype=torch.float32)
        pointers = tuple(
            t.data_ptr()
            for t in (q, k, v, g, beta, state, query_start_loc, output)
        )
        if parallel:
            if track_offsets is not None:
                assert track_state is not None and track_tokens is not None
                assert track_chunk_idx is None, (
                    "Single and multi checkpoint tracking cannot be combined"
                )
                kernel = getattr(
                    library,
                    "qwen36_gdn_prefill_parallel_with_multi_track_workspace",
                    None,
                )
                if kernel is None:
                    raise RuntimeError(
                        "Mamba multi-checkpoint tracking needs a rebuilt sgl-kernel: "
                        "missing qwen36_gdn_prefill_parallel_with_multi_track_workspace"
                    )
                rc = kernel(
                    *pointers,
                    sequences,
                    m,
                    q.shape[2],
                    v.shape[2],
                    q.shape[3],
                    v.shape[3],
                    grain,
                    track_state.data_ptr(),
                    track_offsets.data_ptr(),
                    track_tokens.data_ptr(),
                    workspace.data_ptr(),
                    workspace.numel(),
                )
            elif track_state is None:
                kernel = library.qwen36_gdn_prefill_parallel_with_workspace
                rc = kernel(
                    *pointers,
                    sequences,
                    m,
                    q.shape[2],
                    v.shape[2],
                    q.shape[3],
                    v.shape[3],
                    grain,
                    workspace.data_ptr(),
                    workspace.numel(),
                )
            else:
                assert (
                    track_chunk_idx is not None
                ), "track_state requires the per-sequence chunk indices"
                kernel = getattr(
                    library, "qwen36_gdn_prefill_parallel_with_track_workspace", None
                )
                if kernel is None:
                    raise RuntimeError(
                        "Mamba extra_buffer needs a rebuilt sgl-kernel: missing "
                        "qwen36_gdn_prefill_parallel_with_track_workspace"
                    )
                # Keep short tails serial. Larger chunks reuse each worker's
                # state slice across the token recurrence, with one pool launch
                # per layer.
                rc = kernel(
                    *pointers,
                    sequences,
                    m,
                    q.shape[2],
                    v.shape[2],
                    q.shape[3],
                    v.shape[3],
                    grain,
                    track_state.data_ptr(),
                    track_chunk_idx.data_ptr(),
                    FLA_CHUNK_SIZE,
                    workspace.data_ptr(),
                    workspace.numel(),
                )
        else:
            assert track_state is None and track_offsets is None, (
                "GDN state tracking requires the parallel prefill kernel"
            )
            kernel = library.qwen36_gdn_prefill_with_workspace
            rc = kernel(
                *pointers,
                sequences,
                m,
                q.shape[2],
                v.shape[2],
                q.shape[3],
                v.shape[3],
                workspace.data_ptr(),
                workspace.numel(),
            )
        if rc:
            raise RuntimeError(f"Qwen GDN prefill failed: {rc}")
        # The kernel only writes the live rows; zero the padding tail so
        # uninitialized bytes (possibly NaN/Inf) never reach the finiteness-
        # checked norm/quant kernels downstream. Mirrors the C++ gdn() tail.
        if m < output.shape[1]:
            output[:, m:].zero_()
        return output, state, None

    def target_verify(
        self,
        A_log,
        dt_bias,
        q,
        k,
        v,
        a,
        b,
        *,
        ssm_states,
        cache_indices,
        query_start_loc,
        intermediate_states_buffer,
        intermediate_state_indices,
        cache_steps,
        **kwargs,
    ):
        from .speculative import verify_gdn

        return verify_gdn(
            A_log,
            dt_bias,
            q,
            k,
            v,
            a,
            b,
            ssm_states,
            cache_indices[: query_start_loc.numel() - 1],
            intermediate_states_buffer,
            intermediate_state_indices[: query_start_loc.numel() - 1],
            cache_steps,
        )


def conv_decode(x, state, weight, bias, activation, conv_state_indices, **kwargs):
    assert bias is None and activation in ("silu", "swish")
    if kwargs.get("intermediate_conv_window") is not None:
        # Target verify owns the per-step window checkpoints; it takes the
        # token-major [tokens, dim] rows and returns the same layout.
        from .speculative import verify_conv

        return verify_conv(
            x,
            state,
            weight,
            conv_state_indices,
            kwargs["intermediate_conv_window"],
            kwargs["intermediate_state_indices"],
        )
    get_capabilities().require_decode(x.shape[0], x.shape[0])
    if os.environ.get("SGLANG_KUNPENG_QWEN_GDN_CONV_REQUEST_PARALLEL", "0") == "1" and 8 <= x.shape[0] <= 32:
        return ops.qwen_p2_decode_conv_requests(
            contiguous(x), state, weight, conv_state_indices,
            profile_name=(
                f"qwen_p2_decode_conv_requests@B{x.shape[0]}xC{x.shape[1]}"
            ),
        )
    return ops.qwen_causal_conv(
        contiguous(x), state, weight, conv_state_indices,
        profile_name=f"qwen_causal_conv@B{x.shape[0]}xC{x.shape[1]}",
    )


def draft_extend_ragged(fb):
    """Per-row request id and KV length of the ragged EAGLE draft-extend.

    Each request contributes `num_accepted_tokens` rows (1..N), so the row to
    request mapping is data dependent and cannot be rebuilt inside a captured
    graph. Build it here, outside the graph, and let the graph provider bind
    the result as a dynamic input.
    """
    counts = fb.extend_seq_lens
    prefix = fb.seq_lens - counts
    starts = torch.cumsum(counts, 0) - counts
    rows = torch.arange(fb.input_ids.numel(), dtype=counts.dtype) - (
        starts.repeat_interleave(counts)
    )
    return (
        fb.req_pool_indices.repeat_interleave(counts),
        prefix.repeat_interleave(counts) + rows + 1,
    )


_draft_extend_clipped = set()


def _note_draft_extend_clip(tokens, loc, counts):
    """Report each clipped draft-extend shape once, with the raw numbers."""
    key = (
        tokens,
        None if loc is None else loc.numel(),
        None if counts is None else tuple(counts.tolist()),
    )
    if key in _draft_extend_clipped:
        return
    _draft_extend_clipped.add(key)
    print(
        f"[KunpengDraftExtend] clip tokens={key[0]} "
        f"out_cache_loc={key[1]} counts={key[2]}",
        flush=True,
    )


# The row-wise cache-attention kernel admits at most this many rows per call
# (`qwen_graph_limits::decode_tokens`, mirrored by the Python shape adapter).
GQA_ROW_BLOCK = NATIVE_DECODE_MAX_TOKENS


def rowwise_gqa(query, kb, vb, table, requests, lengths, scale):
    """Row-wise cache attention for an arbitrary number of rows.

    Every row is an independent (query row, request, length) triple, so the
    batch can be cut into <= `GQA_ROW_BLOCK` row groups without changing any
    row's arithmetic. Decode/verify/draft-extend rows grow with the decode
    batch and the accepted token count, so chunking keeps the captured graph
    free of a row-count limit above the kernel's single-call capacity.
    """
    rows = query.shape[0]
    dense = (
        query.shape[2] != 256
        or query.shape[1] not in (2, 6)
        or kb.shape[1] != 1
    )
    if dense:
        # Dense GQA uses the shape-generic kernel. Batched decode reuses the
        # chunked row scheduler inside a captured graph; eager forwards keep
        # the direct decode op.
        op = (
            ops.qwen_gqa_rows
            if is_capturing() and rows >= 8 and rows <= GQA_ROW_BLOCK
            else ops.qwen_gqa_decode
        )
        output, _ = op(query, kb, vb, table, requests, lengths, scale)
        return output
    if not is_capturing() or rows <= GQA_ROW_BLOCK:
        op = ops.qwen_gqa_rows if is_capturing() else ops.qwen_gqa_decode
        output, _ = op(
            query, kb, vb, table, requests, lengths, scale,
            profile_name=(
                f"{op.name}@R{query.shape[0]}xHQ{query.shape[1]}xD{query.shape[2]}"
            ),
        )
        return output
    output = ops.alloc_buffer(
        rows * query.shape[1] * query.shape[2], dtype=query.dtype
    ).view(query.shape)
    for begin in range(0, rows, GQA_ROW_BLOCK):
        stop = min(begin + GQA_ROW_BLOCK, rows)
        piece, _ = ops.qwen_gqa_rows(
            query[begin:stop],
            kb,
            vb,
            table,
            requests[begin:stop],
            lengths[begin:stop],
            scale,
            profile_name=(
                f"qwen_gqa_rows@R{stop - begin}"
                f"xHQ{query.shape[1]}xD{query.shape[2]}"
            ),
        )
        ops.copy_kunpeng(output[begin:stop], piece)
    return output


_GQA_SWAP_MANAGER = None


def gqa_swap_manager():
    return _GQA_SWAP_MANAGER


def prepare_gqa_swap(runner):
    """Register D-side or opt-in single-node pools before the first capture."""
    global _GQA_SWAP_MANAGER
    manager = runner.kunpeng_runner.swap_mgr
    from . import single_decode_priority

    if not manager.enable_swap_kv_in or (
        os.environ.get("IS_PREFILL", "1") != "0" and not single_decode_priority()
    ):
        return
    if manager.enable_swap_expert:
        raise ValueError("Qwen GQA SDMA does not support expert swap")
    pool = runner.token_to_kv_pool
    mapping = getattr(pool, "full_attention_layer_id_mapping", None)
    layers = sorted(mapping) if mapping is not None else list(
        range(pool.start_layer, pool.end_layer)
    )
    swap = _GQA_SWAP_MANAGER
    if swap is None or swap.manager is not manager:
        from .kv_swap import QwenKVSwap

        swap = QwenKVSwap(manager)
    swap.register_gqa_kv_pool(
        pool, layers, is_target=not runner.is_draft_worker,
        request_table=runner.req_to_token_pool.req_to_token)
    if runner.is_draft_worker:
        swap.register_draft_mirror_reuse(pool, runner.req_to_token_pool, runner.server_args)
    _GQA_SWAP_MANAGER = swap


def _prepare_gqa_kv(layer, fb, k, v, loc, save_kv_cache, requests, lengths):
    """Keep DDR authoritative and mirror new rows only after swap-in waits."""
    owner = fb.token_to_kv_pool
    dim = layer.qk_head_dim
    kv_width = layer.tp_k_head_num * dim
    key = owner.get_key_buffer(layer.layer_id)
    value = owner.get_value_buffer(layer.layer_id)
    manager = gqa_swap_manager()
    if manager is not None:
        # A plain EXTEND (including draft seeding) retains the packed prefill
        # path. All row-wise decode/verify/draft-extend calls use the mirror.
        kb, vb = manager.get_gqa_kv(
            owner, layer.layer_id, fb.req_to_token_pool.req_to_token, requests, lengths
        )
    else:
        kb, vb = key, value
    if save_kv_cache:
        cache_k = contiguous(k.reshape(-1, kv_width))
        cache_v = contiguous(v.reshape(-1, kv_width))
        # Synchronous DDR stores cover speculative tails, acceptance rollback,
        # slot reuse and PD sends; there is no deferred SDMA write-back state.
        ops.set_kv_buffer_kunpeng(key.view(-1, kv_width), loc, cache_k, profile_name="set_kv_buffer_kunpeng@main_kv_ddr_k")
        ops.set_kv_buffer_kunpeng(value.view(-1, kv_width), loc, cache_v, profile_name="set_kv_buffer_kunpeng@main_kv_ddr_v")
        if manager is not None:
            ops.set_kv_buffer_kunpeng(kb.view(-1, kv_width), loc, cache_k, profile_name="set_kv_buffer_kunpeng@main_kv_hbw_k")
            ops.set_kv_buffer_kunpeng(vb.view(-1, kv_width), loc, cache_v, profile_name="set_kv_buffer_kunpeng@main_kv_hbw_v")
    if manager is not None:
        # Publish only after copy wait AND all fresh DDR/HBW stores completed.
        manager.commit_draft_mirror_reuse(
            owner, fb.req_to_token_pool.req_to_token, requests)
    return kb, vb


def _prefetch_gqa_kv_before_attention(layer, fb):
    manager = gqa_swap_manager()
    if manager is not None:
        manager.prefetch_gqa_kv_before_attention(fb.token_to_kv_pool, layer.layer_id)


def _prefetch_gqa_kv(layer, fb):
    manager = gqa_swap_manager()
    if manager is not None:
        manager.swap_next_gqa_kv(fb.token_to_kv_pool, layer.layer_id)


class QwenAttention:
    def __init__(self):
        initialize()

    def forward_draft_extend(self, q, k, v, layer, fb, save_kv_cache=True):
        # out_cache_loc is allocated before finished requests are filtered, so
        # it can be longer than the surviving token count. Only the leading
        # `tokens` slots belong to the rows we write; this is the same prefix
        # assumption as the chunked-prefill path this replaces. Clipping here
        # keeps the captured KV write at a fixed `tokens` rows.
        tokens = fb.input_ids.numel()
        loc = fb.out_cache_loc
        if loc is not None and loc.numel() > tokens:
            _note_draft_extend_clip(tokens, loc, fb.extend_seq_lens)
            loc = loc[:tokens]
        dim = layer.qk_head_dim
        # The provider precomputes the ragged mapping; the ordinary eager path
        # has no binding and derives it here.
        ragged = getattr(fb, "_draft_extend_ragged", None)
        requests, lengths = (
            draft_extend_ragged(fb) if ragged is None else ragged
        )
        kb, vb = _prepare_gqa_kv(
            layer, fb, k, v, loc, save_kv_cache, requests, lengths
        )
        query = q.reshape(-1, layer.tp_q_head_num, dim).contiguous()
        _prefetch_gqa_kv_before_attention(layer, fb)
        output = rowwise_gqa(
            query,
            kb,
            vb,
            fb.req_to_token_pool.req_to_token,
            requests,
            lengths,
            float(layer.scaling),
        )
        _prefetch_gqa_kv(layer, fb)
        return output.reshape(-1, layer.tp_q_head_num * dim)

    def forward_verify(self, q, k, v, layer, fb, save_kv_cache=True):
        dim = layer.qk_head_dim
        steps = fb.spec_info.draft_token_num
        requests = getattr(fb.spec_info, "_kunpeng_verify_requests", None)
        lengths = getattr(fb.spec_info, "_kunpeng_verify_lengths", None)
        if requests is None or lengths is None:
            # Eager / non-attached paths still build the row metadata here.
            lengths = (
                fb.seq_lens[:, None]
                + torch.arange(
                    1, steps + 1, dtype=fb.seq_lens.dtype, device=q.device
                )[None, :]
            ).reshape(-1)
            requests = fb.req_pool_indices.repeat_interleave(steps)
        kb, vb = _prepare_gqa_kv(
            layer, fb, k, v, fb.out_cache_loc, save_kv_cache, requests, lengths
        )
        query = contiguous(q.reshape(-1, layer.tp_q_head_num, dim))
        _prefetch_gqa_kv_before_attention(layer, fb)
        output = rowwise_gqa(
            query,
            kb,
            vb,
            fb.req_to_token_pool.req_to_token,
            requests,
            lengths,
            float(layer.scaling),
        )
        _prefetch_gqa_kv(layer, fb)
        return output.reshape(-1, layer.tp_q_head_num * dim)

    def forward_decode(self, q, k, v, layer, fb, save_kv_cache=True):
        # Reject unsupported geometry before the first persistent KV write.
        dim = layer.qk_head_dim
        get_capabilities().require_decode(fb.batch_size, fb.input_ids.numel())
        kb, vb = _prepare_gqa_kv(
            layer, fb, k, v, fb.out_cache_loc, save_kv_cache,
            fb.req_pool_indices, fb.seq_lens
        )
        query = contiguous(q.reshape(-1, layer.tp_q_head_num, dim))
        _prefetch_gqa_kv_before_attention(layer, fb)
        output = rowwise_gqa(
            query,
            kb,
            vb,
            fb.req_to_token_pool.req_to_token,
            fb.req_pool_indices,
            fb.seq_lens,
            float(layer.scaling),
        )
        _prefetch_gqa_kv(layer, fb)
        return output.reshape(-1, layer.tp_q_head_num * dim)


def compact_weight_loaders(module):
    from .compact_attention import (
        load_compact_o_weight,
        load_compact_qkv_weight,
        load_compact_o_scale,
        load_compact_qkv_scale,
    )

    rank = module.attn_tp_rank

    def bind(param, loader):
        if hasattr(param, "_weight_loader"):
            param._weight_loader = loader
        else:
            param.weight_loader = loader

    bind(
        module.qkv_proj.weight,
        lambda param, weight, loaded_shard_id=None: load_compact_qkv_weight(
            param.data, weight, loaded_shard_id, rank
        ),
    )
    bind(
        module.o_proj.weight,
        lambda param, weight: load_compact_o_weight(param.data, weight, rank),
    )
    for name, dummy_value in (("weight_scale", 1.0), ("weight_offset", 0.0)):
        qkv_param = getattr(module.qkv_proj, name, None)
        if qkv_param is not None:
            bind(
                qkv_param,
                lambda param, scale, loaded_shard_id=None, value=dummy_value: load_compact_qkv_scale(
                    param.data, scale, loaded_shard_id, rank, value
                ),
            )
        o_param = getattr(module.o_proj, name, None)
        if o_param is not None:
            bind(o_param, lambda param, scale: load_compact_o_scale(param.data, scale))


def qkv_layout(qkv):
    q, gate, k, v = ops.qwen_qkv_layout(
        qkv,
        profile_name=f"qwen_qkv_layout@M{qkv.shape[0]}xC{qkv.shape[1]}",
    )
    return q, k, v, gate


def native_rope_cache(module):
    # get_rope() already shares one rotary module between equal layers.
    # Keep its BF16 conversion on that owner instead of copying it per layer.
    rotary = module.rotary_emb
    cache = getattr(rotary, "kunpeng_bf16_cache", None)
    if cache is None:
        # Prepare speculative tail positions before capture; retain all existing rows.
        rotary._ensure_cos_sin_cache_length(
            int(os.environ["SGLANG_KUNPENG_MAX_SEQ_LEN"]) - 1
        )
        cache = rotary.cos_sin_cache.to(torch.bfloat16).contiguous()
        rotary.kunpeng_bf16_cache = cache
    module.registered_graph_rope_cache = cache
    return cache


def qknorm_rope(module, positions, q, k):
    cache = native_rope_cache(module)
    sections = getattr(module.rotary_emb, "mrope_section", None) or (0, 0, 0)
    return ops.qwen_qknorm_rope(
        q,
        k,
        module.q_norm.gemma_weight,
        module.k_norm.gemma_weight,
        cache,
        positions,
        float(module.q_norm.variance_epsilon),
        0, *map(int, sections),
        bool(getattr(module.rotary_emb, "mrope_interleaved", False)),
        profile_name=(
            f"qwen_qknorm_rope@M{q.shape[0]}xQ{q.shape[1]}xK{k.shape[1]}"
        ),
    )


def configure_modules(model):
    initialize()
    from sglang.srt.server_args import get_global_server_args

    if (
        get_global_server_args().enable_mamba_extra_buffer()
        and not supports_state_tracking()
    ):
        raise ValueError(
            "Mamba extra_buffer needs a rebuilt sgl-kernel with "
            "qwen36_gdn_prefill_parallel_with_track_workspace; rebuild "
            "sgl-kernel or use --mamba-scheduler-strategy no_buffer."
        )
    if (
        get_global_server_args().mamba_checkpoint_stride_pages is not None
        and not supports_multi_state_tracking()
    ):
        raise ValueError(
            "Mamba multi-checkpoint tracking needs a rebuilt sgl-kernel with "
            "qwen36_gdn_prefill_parallel_with_multi_track_workspace"
        )
    torch.set_num_threads(int(os.environ.get("SGLANG_KUNPENG_TORCH_NUM_THREADS", "32")))
    from .linear import apply_dense, declare_projection, prepare_dense
    from sglang.srt.layers.quantization.modelslim.schemes.cpu920f_w8a8_dynamic import CPU920FModelSlimW8A8Dynamic
    for module in model.modules():
        mlp = getattr(module, 'mlp', None)
        gate = getattr(mlp, 'gate_up_proj', None)
        post = getattr(module, 'post_attention_layernorm', None)
        if post is not None:
            post._kunpeng_int8_consumer = isinstance(getattr(gate, 'scheme', None), CPU920FModelSlimW8A8Dynamic)
        qkv = getattr(module, 'qkv_proj', None)
        norm = getattr(module, 'input_layernorm', None)
        if norm is not None:
            norm._kunpeng_int8_consumer = isinstance(getattr(qkv, 'scheme', None), CPU920FModelSlimW8A8Dynamic)
        if getattr(module, '_cpu_projection_role', None):
            if module.weight.dtype == torch.bfloat16:
                module._cpu_linear_prepare = prepare_dense
                module._cpu_linear_apply = apply_dense
            module._cpu_allreduce = allreduce
        if isinstance(module, QwenGemmaRMSNorm):
            module._cpu_allreduce = allreduce

class QwenGatedRMSNorm(RMSNorm):
    def forward(self, x, z=None):
        if z is None:
            raise ValueError('GDN gated Norm requires its gate')
        gate_type = getattr(self, 'output_gate_type', 'silu')
        if gate_type not in ('silu', 'sigmoid'):
            raise ValueError(f'Unsupported GDN output gate: {gate_type}')
        if gate_type == 'silu' and x.shape[0] <= 96:
            from .norm_rowgroups_full_occupancy import decode_norm
            return decode_norm(contiguous(x), self.weight, contiguous(z), self.eps)
        if gate_type == "silu" and os.environ.get("SGLANG_KUNPENG_QWEN_GDN_NORM_REDUCE_KEEP_SILU", "0") == "1":
            from . import prefill_graph
            prefill_graph.register()
            activated = ops.tensor_unary(cast(z, torch.float32), 5)
            width = int(os.environ["SGLANG_KUNPENG_QWEN_GDN_NORM_VECTOR_WIDTH"])
            return ops.qwen_p2_norm_reduce_keep_silu(
                x, self.weight, activated, float(self.eps), width,
                profile_name=(
                    f"qwen_p2_norm_reduce_keep_silu@M{x.shape[0]}xN{x.shape[1]}"
                ),
            )
        from . import q4_gdn_active, q4_gdn_verify
        # In Qwen4's captured long Prefill, use the existing FP32 reduction,
        # sigmoid and final BF16 conversion. Keep small-batch routes unchanged.
        layer = q4_gdn_active.get()
        long_prefill = (
            layer and is_capturing() and x.ndim == 2
            and x.shape[0] > 128 * (layer.num_v_heads // layer.attn_tp_size)
            and x.is_contiguous() and self.weight.is_contiguous()
        )
        post = native_path()
        mode = os.environ.get("KUTACC_Q4_POST_MODE", "1")
        if (post and is_capturing() and gate_type == "sigmoid"
                and x.ndim == 2 and x.shape[1] == 128 and z.shape == x.shape
                and 0 < x.shape[0] <= 12288 and self.weight.numel() == 128
                and x.dtype == z.dtype == self.weight.dtype == torch.bfloat16
                and x.device.type == z.device.type == self.weight.device.type == "cpu"
                and x.is_contiguous() and z.is_contiguous() and self.weight.is_contiguous()
                and ((long_prefill and mode in ("1", "3"))
                     or (q4_gdn_verify.get() and x.shape[0] <= 128 and mode in ("2", "3")))):
            _q4_post_library(post)
            return ops.q4_gdn_post(x, z, self.weight, float(self.eps))
        if ((q4_gdn_verify.get() or long_prefill) and gate_type=="sigmoid" and x.ndim==2
                and x.shape[1]==128 and z.shape==x.shape
                and x.dtype==z.dtype==self.weight.dtype==torch.bfloat16):
            var=ops.qwen4_ssq_sum(ops.tensor_unary(cast(x,torch.float32),0))
            gate=ops.tensor_unary(cast(z,torch.float32),4)
            return ops.qwen4_verify_norm(contiguous(x),gate,contiguous(self.weight),var,float(self.eps))
        original = x.dtype
        x, z, weight = cast(x, torch.float32), cast(z, torch.float32), cast(self.weight, torch.float32)
        variance = ops.tensor_mean_last(ops.tensor_unary(x, 0))
        denominator = ops.tensor_unary(ops.tensor_scalar(variance, float(self.eps), 0), 1)
        rstd = ops.tensor_unary(denominator, 2)
        value = ops.tensor_binary(ops.tensor_binary(x, rstd, 1), weight, 1)
        value = ops.tensor_binary(value, ops.tensor_unary(z, 4 if gate_type == "sigmoid" else 5), 1)
        return cast(value, original)

def apply_gqa_output_gate(output, gate, forward_batch):
    return ops.sigmoid_mul_bf16_kunpeng(output, gate)

def allreduce(tensor, profile_name="shm_allreduce_kunpeng@qwen_backend"):
    """SGLANG_KUNPENG_RDMA_ALLREDUCE=1 routes the TP16 allreduce socket swap
    onto the RoCE NICs (kutacc::shm_rdma_allreduce) instead of the shm path."""
    return ops.allreduce(tensor, profile_name=profile_name)


def zeros_like(x):
    out = ops.alloc_buffer(x.numel(), dtype=x.dtype).view(x.shape)
    ops.zero_(out)
    return out
