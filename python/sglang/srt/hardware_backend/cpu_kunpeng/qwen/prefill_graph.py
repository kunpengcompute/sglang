"""Segmented prefill capability using the common record-only GraphOps.

Capacity is separate from live lengths. Request/state indices and prefix
contents are graph inputs; only the actual token shape selects a cached graph.
"""

from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import native_path
import ctypes
from functools import lru_cache
import os

import torch
from sgl_kernel import common_ops
from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import load_library, register_dispatch
from sglang.srt.graph import is_capturing, ops, register_op
from . import image_prefill_graph_enabled
from .capabilities import get_capabilities


def tokens_supported(tokens):
    return 1 <= tokens <= get_capabilities().prefill_max_tokens


_libraries = []


def enabled():
    return os.environ.get("SGLANG_KUNPENG_ENABLE_PREFILL_GRAPH", "0") == "1"


def unsupported_reason(fb):
    if not enabled():
        return "prefill_graph_disabled"
    if fb.forward_mode.name != "EXTEND":
        return "prefill_regular_extend_only"
    if not tokens_supported(fb.input_ids.numel()):
        return "prefill_total_tokens_outside_1_4096"
    if not 1 <= fb.batch_size <= fb.input_ids.numel():
        return "prefill_invalid_request_count"
    if fb.contains_image_inputs() and not image_prefill_graph_enabled():
        # War B: with SGLANG_KUNPENG_GRAPH_IMAGE_PREFILL=1 the provider's
        # bind() runs the vision tower + mm merge eagerly and binds the
        # merged embeddings as dynamic graph inputs, so the captured body
        # is the language tower + logits only (graph_provider.py).
        return "image_inputs"
    # The provider checks the mask before capture. Calling any() while capturing
    # would create an unregistered scalar tensor in the boxed ATen bridge.
    if getattr(fb, "mamba_checkpoint_offsets", None) is not None and getattr(
        fb, "kunpeng_checkpoint_plan", None
    ) is None:
        return "mamba_state_tracking"
    if (
        fb.mamba_track_mask is not None
        and not is_capturing()
        and bool(fb.mamba_track_mask.any())
    ):
        return "mamba_state_tracking"
    if fb.return_logprob:
        return "return_logprob"
    for name in (
        "extend_seq_lens",
        "extend_prefix_lens",
        "extend_start_loc",
        "req_pool_indices",
        "seq_lens",
    ):
        value = getattr(fb, name, None)
        if (
            value is None
            or value.ndim != 1
            or value.numel() != fb.batch_size
            or value.device.type != "cpu"
            or value.dtype not in (torch.int32, torch.int64)
            or not value.is_contiguous()
        ):
            return "prefill_metadata_" + name
    if (
        os.environ.get("SGLANG_KUNPENG_QWEN_PREFILL_BACKEND") != "kutacc"
        or os.environ.get("SGLANG_KUNPENG_QWEN_SHARED_PREFILL_KV") != "1"
    ):
        return "prefill_requires_existing_shared_flash"
    return None


@lru_cache()
def register():
    from sgl_kernel import graph_cpp

    bridge = ctypes.CDLL(common_ops.__file__)
    _libraries.append(bridge)
    registry = graph_cpp.GraphOpRegistry.instance()
    for name, symbol in (
        ("qwen_gdn_prefill", "qwen_graph_gdn_prefill_dispatch"),
        (
            "qwen_gdn_prefill_multi_checkpoint",
            "qwen_graph_gdn_prefill_multi_checkpoint_dispatch",
        ),
        (
            "qwen_validate_extend_metadata",
            "qwen_graph_validate_extend_metadata_dispatch",
        ),
        ("qwen_prefill_shared", "qwen_graph_prefill_shared_dispatch"),
        ("qwen_conv_prefill", "qwen_graph_conv_prefill_dispatch"),
        ("qwen_validate_prefill_kv", "qwen_graph_validate_prefill_kv_dispatch"),
        ("qwen_conv_window_product", "qwen_graph_conv_window_product_dispatch"),
        ("qwen_conv_window_reduce", "qwen_graph_conv_window_reduce_dispatch"),
    ):
        info = graph_cpp.OpInfo()
        info.dispatch_fn = ctypes.cast(getattr(bridge, symbol), ctypes.c_void_p).value
        registry.register_op(name, info)

    if os.environ.get("SGLANG_KUNPENG_QWEN_GDN_NORM_REDUCE_KEEP_SILU", "0") == "1":
        info = graph_cpp.OpInfo()
        info.dispatch_fn = ctypes.cast(
            bridge.qwen_graph_p2_norm_reduce_keep_silu_dispatch, ctypes.c_void_p
        ).value
        registry.register_op("qwen_p2_norm_reduce_keep_silu", info)

        def reduce_norm_shape(x, weight, silu_gate, eps, reference_width):
            assert x.device.type == weight.device.type == silu_gate.device.type == "cpu"
            assert x.dtype == weight.dtype == torch.bfloat16 and silu_gate.dtype == torch.float32
            assert x.ndim == 2 and x.shape[0] > 0 and x.shape[1] == 128
            assert weight.shape == (128,) and silu_gate.shape == x.shape
            assert all(t.is_contiguous() for t in (x, weight, silu_gate))
            assert reference_width in (4, 8, 16)
            return [(tuple(x.shape), torch.bfloat16)]

        register_op(
            "qwen_p2_norm_reduce_keep_silu", reduce_norm_shape,
            lambda *args: torch.ops.sgl_kernel.qwen_registered_p2_norm_reduce_keep_silu(*args),
        )

    def gdn_shape(q, k, v, g, beta, state, qsl, workspace, grain):
        assert gdn_supported(q, k, v) and grain == 32
        sequences = qsl.numel() - 1
        assert qsl.ndim == 1 and sequences > 0 and qsl.dtype == torch.int32
        value_heads = v.shape[2]
        assert tuple(state.shape) == (sequences, value_heads, 128, 128)
        assert g.numel() == beta.numel() == q.shape[1] * value_heads
        assert workspace.ndim == 1 and workspace.dtype == torch.float32
        assert workspace.numel() >= gdn_workspace_numel(q.shape[1], sequences)
        return [(tuple(v.shape), v.dtype)]

    register_op(
        "qwen_gdn_prefill",
        gdn_shape,
        lambda *args: torch.ops.sgl_kernel.qwen_registered_gdn_prefill(*args),
    )

    def gdn_multi_checkpoint_shape(
        q, k, v, g, beta, state, qsl, workspace, mixed_qkv, conv, conv_dst,
        conv_start, track_states, track_offsets, track_tokens, grain
    ):
        assert gdn_supported(q, k, v) and grain == 32
        sequences = qsl.numel() - 1
        assert qsl.ndim == 1 and sequences > 0 and qsl.dtype == torch.int32
        value_heads = v.shape[2]
        assert tuple(state.shape) == (sequences, value_heads, 128, 128)
        assert g.numel() == beta.numel() == q.shape[1] * value_heads
        assert workspace.ndim == 1 and workspace.dtype == torch.float32
        # Tracking always runs the parallel recurrence, whatever the token count.
        assert workspace.numel() >= 2 * q.shape[1] + sequences * 1152
        rows = conv_dst.numel()
        assert (
            mixed_qkv.ndim == 2
            and mixed_qkv.shape[0] == q.shape[1]
            and mixed_qkv.dtype == torch.bfloat16
            and mixed_qkv.is_contiguous()
            and conv.ndim == 3
            and conv.shape[1] == mixed_qkv.shape[1]
            and conv.dtype == torch.bfloat16
            and rows > 0
            and conv_start.numel() == track_tokens.numel() == rows
            and track_states.shape[0] == rows
            and track_offsets.numel() == sequences + 1
            and tuple(track_states.shape[1:]) == (value_heads, 128, 128)
            and track_states.dtype == torch.float32
            and all(
                t.dtype == torch.int32 and t.ndim == 1
                for t in (conv_dst, conv_start, track_offsets, track_tokens)
            )
        ), "GDN multi-checkpoint static tracking contract"
        outputs = [(tuple(v.shape), v.dtype)]
        if (
            os.environ.get("SGLANG_KUNPENG_GDN_PREFILL_TILELANG", "0") == "1"
            and q.is_contiguous()
            and k.is_contiguous()
            and v.is_contiguous()
            and g.is_contiguous()
            and beta.is_contiguous()
            and state.is_contiguous()
            and g.dtype == beta.dtype == state.dtype == torch.float32
            and track_states.is_contiguous()
            and track_offsets.is_contiguous()
            and track_tokens.is_contiguous()
        ):
            from . import tilelang_gdn_prefill as tlp

            grain_tl = tlp.grain_for(v.shape[3])
            q_rows = int(q.shape[1])
            q_heads = int(q.shape[2])
            key_dim = int(q.shape[3])
            v_heads = int(v.shape[2])
            value_dim = int(v.shape[3])
            if (
                grain_tl > 0
                and tlp.multi_track_available()
                and track_states.shape[0] <= tlp.TRACK_CAP
                and tlp.task_grid_fits(sequences, v_heads, value_dim, grain_tl)
                and tlp.multi_shape_usable(
                    q_rows, sequences, q_heads, v_heads, key_dim,
                    value_dim, grain_tl,
                )
            ):
                outputs += tlp.scratch_shapes(
                    q_rows, sequences, q_heads, v_heads, key_dim, value_dim
                )
        return outputs

    register_op(
        "qwen_gdn_prefill_multi_checkpoint",
        gdn_multi_checkpoint_shape,
        lambda *args: torch.ops.sgl_kernel.qwen_registered_gdn_prefill_multi_checkpoint(
            *args
        ),
    )
    register_op(
        "qwen_validate_extend_metadata",
        lambda *args: [],
        lambda *args: torch.ops.sgl_kernel.qwen_registered_validate_extend_metadata(
            *args
        ),
    )
    # The output and all shared buffers are explicit mutated inputs. Recording
    # this void op allocates/executes nothing and preserves the caller alias.
    def shared_eager(q, k, v, table, req, seq, prefix, count, start,
                     out, qb, pk, pv, ob, scratch, scale, metadata_validated=False):
        # Public eager/native entries always validate. The final scalar is an
        # internal graph-composition promise made after validate_prefill_kv.
        return torch.ops.sgl_kernel.qwen_registered_prefill_shared(
            q, k, v, table, req, seq, prefix, count, start,
            out, qb, pk, pv, ob, scratch, scale,
        )

    register_op("qwen_prefill_shared", lambda *args: [], shared_eager)
    register_op(
        "qwen_validate_prefill_kv",
        lambda *args: [],
        lambda *args: torch.ops.sgl_kernel.qwen_registered_validate_prefill_kv(*args),
    )

    def conv_shape(x, weight, state, initial, indices, qsl, metadata_validated=False):
        assert x.ndim == 2 and x.dtype == torch.bfloat16
        channels, tokens = x.shape
        assert tokens_supported(tokens) and weight.shape == (channels, 4)
        assert weight.dtype == torch.float32 and state.shape[1:] == (channels, 3)
        assert qsl.ndim == indices.ndim == initial.ndim == 1
        assert qsl.numel() == indices.numel() + 1 == initial.numel() + 1
        return [(tuple(x.shape), x.dtype)]

    register_op(
        "qwen_conv_prefill",
        conv_shape,
        lambda x, w, s, initial, ids, qsl, metadata_validated=False:
            torch.ops.sgl_kernel.qwen_registered_conv_prefill(
                x, w, s, initial, ids, qsl),
    )

    def product_shape(windows, weight):
        assert _conv_window_view_supported(windows)
        _, channels, _, width = windows.shape
        assert (
            weight.device.type == "cpu"
            and weight.dtype == torch.float32
            and tuple(weight.shape) == (1, channels, 1, width)
            and weight.is_contiguous()
        )
        return [(tuple(windows.shape), torch.float32)]

    register_op(
        "qwen_conv_window_product",
        product_shape,
        lambda windows, weight: torch.ops.sgl_kernel.qwen_registered_conv_window_product(
            windows, weight
        ),
    )
    def reduce_shape(windows, weight):
        assert _conv_window_view_supported(windows) and windows.shape[-1] == 4
        _, channels, rows, _ = windows.shape
        assert weight.device.type == "cpu" and weight.dtype == torch.float32
        assert tuple(weight.shape) == (1, channels, 1, 4) and weight.is_contiguous()
        return [((1, channels, rows), torch.float32)]

    register_op(
        "qwen_conv_window_reduce", reduce_shape,
        lambda windows, weight: torch.ops.sgl_kernel.qwen_registered_conv_window_reduce(
            windows, weight
        ),
    )
    return bridge


def gdn_supported(q, k, v):
    return (
        q.ndim == k.ndim == v.ndim == 4
        and tuple(q.shape) == tuple(k.shape)
        and q.shape[0] == v.shape[0] == 1
        and tokens_supported(q.shape[1])
        and v.shape[1] == q.shape[1]
        and tuple(q.shape[2:]) == (1, 128)
        and tuple(v.shape[2:]) in ((2, 128), (3, 128))
        and all(t.device.type == "cpu" and t.dtype == torch.bfloat16 for t in (q, k, v))
    )


def gdn_workspace_numel(tokens, sequences):
    assert tokens_supported(tokens) and 0 < sequences <= tokens
    base = 386 if tokens <= 32 else 2 * tokens + sequences * 1152
    if tokens > 32 and os.environ.get("SGLANG_KUNPENG_QWEN_C2_INTEGRATED") == "1":
        base += ((tokens + 15) // 16) * 512 + tokens * 3
    return base


# The capture path needs one fixed checkpoint row count per graph key. Rows are
# padded up to this bound; larger batches keep the eager implementation.
CHECKPOINT_GRAPH_CAPACITY = 64
CHECKPOINT_GRAPH_GRAIN = 32


class CheckpointPlan:
    """Static-shape checkpoint metadata shared by every GDN layer of a batch."""

    __slots__ = ("offsets", "tokens", "dst", "conv_start", "track_states")


def capture_enabled():
    # Must agree with KunpengGraphRunner.is_graph_active(), which also resolves
    # the flag once at import time. Reading the env var here on every call can
    # build static-shape plans for batches that never reach graph replay.
    from sglang.srt.utils.common import is_kunpeng_graph_capture

    return is_kunpeng_graph_capture()


def multi_checkpoint_workspace_numel(tokens, sequences):
    # Tracking always takes the parallel recurrence: 2*m*q_heads plus
    # sequences*v_heads*ceil(value_dim/grain)*3*grain, with q_heads=1,
    # v_heads=3, value_dim=128 and grain=32.
    return 2 * tokens + sequences * 1152


_track_buffers = {}
_eager_track_buffer = None


def _track_state_buffer(rows, shape):
    """Stable buffer per padded row count: a captured graph keeps the pointer."""
    buffer = _track_buffers.get(rows)
    if buffer is None:
        buffer = torch.zeros((rows,) + tuple(shape), dtype=torch.float32)
        _track_buffers[rows] = buffer
    return buffer


def _eager_track_state_buffer(rows, shape):
    """One grow-only scratch buffer: eager row counts differ on every batch."""
    global _eager_track_buffer
    if (
        _eager_track_buffer is None
        or _eager_track_buffer.shape[0] < rows
        or tuple(_eager_track_buffer.shape[1:]) != tuple(shape)
    ):
        _eager_track_buffer = torch.zeros(
            (rows,) + tuple(shape), dtype=torch.float32
        )
    return _eager_track_buffer[:rows]


def prepare_checkpoint_plan(fb, query_start_loc, conv_width, dummy_slot, state_shape):
    """Build checkpoint metadata for the fused primitive, or None when it cannot run.

    Capture replays a fixed shape, so rows are padded up to a static bound and
    the extra rows are neutralised (dummy state slot, negative conv start).
    Eager runs the same primitive with exactly the live rows, so both modes
    share a single implementation.
    """
    offsets = getattr(fb, "mamba_checkpoint_offsets", None)
    tokens = (
        [] if offsets is None else fb.mamba_checkpoint_tokens.tolist()
    )
    if not tokens or conv_width <= 0:
        return None
    if capture_enabled():
        from sglang.srt.server_args import get_global_server_args

        args = get_global_server_args()
        stride = args.mamba_checkpoint_stride_pages * args.page_size
        if stride <= 0 or dummy_slot is None:
            return None
        rows = fb.input_ids.numel() // stride + fb.batch_size
        if not 1 <= rows <= CHECKPOINT_GRAPH_CAPACITY or len(tokens) > rows:
            return None
        # Bucket the padded rows: one stable tracking buffer per bucket, and
        # at most log2(CAP) buffers exist in total.
        rows = 1 << (rows - 1).bit_length()
    else:
        rows = len(tokens)
    plan = CheckpointPlan()
    plan.offsets = offsets.to(torch.int32).contiguous()
    plan.tokens = torch.full((rows,), -1, dtype=torch.int32)
    plan.tokens[: len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
    plan.dst = fb.mamba_checkpoint_indices.to(torch.int32).contiguous()
    if rows > plan.dst.numel():
        plan.dst = torch.cat(
            [
                plan.dst,
                torch.full(
                    (rows - plan.dst.numel(),), dummy_slot, dtype=torch.int32
                ),
            ]
        )
    plan.conv_start = torch.full((rows,), -1, dtype=torch.int32)
    boundaries = plan.offsets.tolist()
    starts = query_start_loc.tolist()
    for seq in range(len(boundaries) - 1):
        first, last = boundaries[seq], boundaries[seq + 1]
        if first == last:
            continue
        assert seq < len(starts)
        base = starts[seq]
        for row in range(first, last):
            # The snapshot window has to sit inside this chunk. A shorter offset
            # would reach back into the request prefix, whose conv state is not
            # part of mixed_qkv, so hand the batch back to the legacy path.
            if tokens[row] < conv_width:
                return None
            plan.conv_start[row] = base + tokens[row] - conv_width
    plan.track_states = (
        _track_state_buffer(rows, state_shape)
        if capture_enabled()
        else _eager_track_state_buffer(rows, state_shape)
    )
    return plan


def validate_extend_metadata(qsl, indices, slots):
    """Record a read-only runtime check before conv/gather/global state writes.

    The token boundary is not a parameter: it would become a capture-time
    scalar while ``qsl`` is replayed live, and the native check reads the
    boundary from ``qsl`` itself instead.
    """
    register()
    ops.qwen_validate_extend_metadata(qsl, indices, slots)


def resources(heads=2, dim=256):
    from .prefill import _shared_flash_workspace

    maximum = int(os.environ["SGLANG_KUNPENG_MAX_SEQ_LEN"])
    chunk = int(os.environ.get("SGLANG_KUNPENG_MAX_CUR_LEN", "4096"))
    assert chunk >= get_capabilities().prefill_max_tokens
    return _shared_flash_workspace(maximum, chunk, heads, dim)


def _conv_window_view_supported(windows):
    if (
        windows.device.type != "cpu"
        or windows.dtype != torch.bfloat16
        or windows.ndim != 4
        or windows.shape[0] != 1
    ):
        return False
    _, channels, rows, width = windows.shape
    return (
        channels > 0
        and 128 < rows <= get_capabilities().prefill_max_tokens
        and 0 < width <= 4096
        and tuple(windows.stride())
        == (channels * (rows + width - 1), rows + width - 1, 1, 1)
    )


@lru_cache(None)
def _q4_window_library(path):
    lib = load_library(path)
    register_dispatch("q4_window", lib.q4_window_dispatch)
    register_op("q4_window", lambda x, history, w: [((x.shape[1], x.shape[0]), x.dtype)])
    return lib


def _q4_window(x, weight, prefix, fixed):
    path = native_path()
    channels, count = x.shape
    if not (path and is_capturing() and 128 < count <= 4096
            and channels > 0 and x.stride(0) == 1 and x.stride(1) >= channels
            and prefix.shape == (1, channels, 3)
            and x.device.type == prefix.device.type == weight.device.type == "cpu"
            and x.dtype == prefix.dtype == torch.bfloat16
            and weight.shape == (channels, 4) and weight.is_contiguous()
            and weight.dtype in (torch.bfloat16, torch.float32)):
        return None

    from .backend import contiguous, cast

    w = fixed if fixed is not None and fixed.shape == weight.shape else cast(weight, torch.float32)
    if w.device.type != "cpu" or w.dtype != torch.float32 or not w.is_contiguous():
        return None
    _q4_window_library(path)
    return ops.q4_window(x, contiguous(prefix), w)


def conv_c1(x, weight, bias, activation, state, has_initial_state, indices):
    """Same F32 windows/sum -> BF16 -> SiLU contract as conv_prefill."""
    assert bias is None and activation in ("silu", "swish")
    channels, count = x.shape
    width = weight.shape[-1]
    assert tokens_supported(count) and indices.numel() == 1
    from .backend import select, cast, contiguous, scatter, zeros_like
    selected = select(state, indices)
    prefix = ops.tensor_where(
        has_initial_state.view(1, 1, 1), selected, zeros_like(selected)
    )
    from . import q4_gdn_active
    fused = q4_gdn_active.get() and x.dtype==prefix.dtype==torch.bfloat16
    if fused and width == 4:
        value = _q4_window(x, weight, prefix, getattr(q4_gdn_active.get(), "q4_conv_f32", None))
        if value is not None:
            # conv_c1 is already restricted to a complete unpadded sequence.
            # Only the last three original, unactivated rows enter conv state.
            tail = contiguous(x[:, -3:].unsqueeze(0))
            scatter(state, indices, tail)
            return ops.qwen4_silu(value, 1.0).transpose(0, 1)
    joined = (ops.qwen4_join(contiguous(prefix), x) if fused
              else ops.cat_kunpeng(prefix, x.unsqueeze(0), -1))
    # Equivalent to unfold(-1,width,1); as_strided is an existing registered
    # metadata view, so no generic capture alias whitelist change is required.
    windows = joined.as_strided(
        (1, channels, count, width), (joined.stride(0), joined.stride(1), 1, 1)
    )
    if (
        _conv_window_view_supported(windows)
        and weight.device.type == "cpu"
        and weight.dtype in (torch.bfloat16, torch.float32)
        and tuple(weight.shape) == (channels, width)
        and weight.is_contiguous()
    ):
        register()
        fixed=getattr(q4_gdn_active.get(),"q4_conv_f32",None)
        native_weight = (fixed if fixed is not None and fixed.shape==weight.shape
                         else cast(weight, torch.float32)).view(1, channels, 1, width)
        if width != 4:
            raise ValueError("Explicit conv window reduction requires width=4")
        value = ops.qwen_conv_window_reduce(
            windows, native_weight,
            profile_name=(
                f"qwen_conv_window_reduce@C{windows.shape[1]}"
                f"xR{windows.shape[2]}xW{windows.shape[3]}"
            ),
        )
    else:
        raise ValueError("Conv prefill geometry has no explicit graph operation")
    if fused:
        scatter(state, indices, joined[:, :, -(width - 1) :])
        return ops.qwen4_silu(cast(value,x.dtype),1.0).view(channels,count)
    value = ops.tensor_unary(cast(value, x.dtype), 5)
    scatter(state, indices, joined[:, :, -(width - 1) :])
    # Preserve empty_like(x)'s strides, as in the existing portable path.
    output = ops.alloc_buffer(x.numel(), dtype=x.dtype).view(x.shape)
    ops.copy_kunpeng(output, value.squeeze(0))
    return output


def conv_segmented(x, weight, bias, activation, state, has_initial_state, indices, qsl,
                   *, metadata_validated=False):
    """Consume live segment boundaries at replay, retaining the C1 arithmetic."""
    assert bias is None and activation in ("silu", "swish")
    assert weight.shape == (x.shape[0], 4) and tokens_supported(x.shape[1])
    from .backend import cast, contiguous
    register()
    channels, tokens = x.shape
    from sglang.srt.graph import is_capturing

    # conv_shape and eager_conv each provide a fresh, dense [channels, tokens]
    # tensor. Let the split views consume it without an intermediate copy.
    return ops.qwen_conv_prefill(
        x, contiguous(cast(weight, torch.float32)), state, has_initial_state, indices, qsl,
        bool(metadata_validated and is_capturing()),
        profile_name=f"qwen_conv_prefill@C{channels}xT{tokens}",
    )


def forward_attention(q, k, v, layer, fb, save_kv_cache):
    from .backend import contiguous
    # Mamba state tracking is handled by the GDN layers; it does not constrain
    # the full-attention prefill kernel, which is the only eager implementation
    # for the explicit Qwen backend.
    reason = unsupported_reason(fb)
    assert reason is None or reason == "mamba_state_tracking", reason
    register()
    heads, dim = layer.tp_q_head_num, layer.qk_head_dim
    kv_heads = layer.tp_k_head_num
    assert heads > 0 and dim > 0 and kv_heads > 0 and heads % kv_heads == 0
    assert not layer.is_cross_attention
    keys = fb.token_to_kv_pool.get_key_buffer(layer.layer_id)
    values = fb.token_to_kv_pool.get_value_buffer(layer.layer_id)
    qbuf, packed_k, packed_v, outbuf, scratch = resources(heads, dim)
    # Validate the entire batch before either KV store. The shared node below
    # only reads KV and serially reuses the existing packed workspace.
    ops.qwen_validate_prefill_kv(
        fb.req_to_token_pool.req_to_token, fb.req_pool_indices, fb.seq_lens,
        fb.extend_prefix_lens, fb.extend_seq_lens, fb.extend_start_loc,
        fb.out_cache_loc, q.shape[0], keys.shape[0], packed_k.shape[0],
        bool(save_kv_cache),
    )
    if save_kv_cache:
        kv_width = kv_heads * dim
        ops.set_kv_buffer_kunpeng(
            keys.view(-1, kv_width), fb.out_cache_loc, k.reshape(-1, kv_width),
            profile_name="set_kv_buffer_kunpeng@main_kv_ddr_k",
        )
        ops.set_kv_buffer_kunpeng(
            values.view(-1, kv_width), fb.out_cache_loc, v.reshape(-1, kv_width),
            profile_name="set_kv_buffer_kunpeng@main_kv_ddr_v",
        )
    query = contiguous(q.reshape(-1, heads, dim))
    output = ops.alloc_buffer(query.numel(), dtype=query.dtype).view(query.shape)
    ops.qwen_prefill_shared(
        query,
        keys,
        values,
        fb.req_to_token_pool.req_to_token,
        fb.req_pool_indices,
        fb.seq_lens,
        fb.extend_prefix_lens,
        fb.extend_seq_lens,
        fb.extend_start_loc,
        output,
        qbuf,
        packed_k,
        packed_v,
        outbuf,
        scratch,
        float(layer.scaling),
        True,  # Same live metadata was validated before the two KV stores above.
        profile_name=f"qwen_prefill_shared@R{query.shape[0]}xH{heads}xD{dim}",
    )
    # The padding tail of `output` is zeroed by the shared kernel itself: it
    # recomputes the live coverage from the replayed metadata, while a slice
    # taken here would freeze the capture batch's boundary into the graph.
    return output.reshape(-1, heads * dim)


@lru_cache(maxsize=1)
def _overflow_arena():
    # Same lifetime/serialization as the rank's regular HBW graph pool.
    # Reserve virtual space only. First touch is by the CPU replay workers.
    alignment = 2 * 1024 * 1024
    capacity = 1 << 30
    raw = torch.empty(capacity + alignment, dtype=torch.uint8, device="cpu")
    offset = (-raw.data_ptr()) % alignment
    return raw.narrow(0, offset, capacity)


def regular_overflow_pool(required):
    if not 0 < required <= 1 << 30:
        return None
    return _overflow_arena()


class GraphResources:
    """Qwen placement policy; capture, execution and ownership stay in the runner."""

    def __init__(self, model_runner):
        from . import single_decode_priority

        self.runner = model_runner
        self.single = single_decode_priority()
        self.model_hbw = getattr(model_runner.model, "_kunpeng_graph_use_hbw", False)
        make_buckets = getattr(model_runner.model, "create_draft_buckets", None)
        self.draft_buckets = (
            make_buckets(model_runner) if model_runner.is_draft_worker and make_buckets else None
        )
        self.small_hbw = os.environ.get(
            "SGLANG_KUNPENG_QWEN_PREFILL_SMALL_WORKSPACE_HBW",
            os.environ.get("SGLANG_KUNPENG_QWEN_PREFILL_SMALL_WORKSPACE_HBM", "0"),
        ) == "1"
        self.cap_bytes = int(os.environ.get("SGLANG_KUNPENG_GRAPH_HBW_CAP_MIB", "0")) * 2**20
        if self.cap_bytes < 0:
            raise ValueError("GRAPH_HBW_CAP_MIB must be nonnegative")

    def extend_hbw(self, fb, default):
        if self.model_hbw:
            # An explicit model may already own its prefill and hidden staging.
            return True
        if self.single and self.runner.is_draft_worker and fb.forward_mode.name == "EXTEND":
            hidden = fb.spec_info.hidden_states
            staging = self._hidden_staging()[:hidden.shape[0]]
            staging.copy_(hidden)
            fb.spec_info.hidden_states = staging
        return default or self.single

    def _hidden_staging(self):
        from .prefill import draft_prefill_hidden_staging

        return draft_prefill_hidden_staging(
            int(os.environ.get("SGLANG_KUNPENG_MAX_CUR_LEN", "4096")),
            self.runner.model_config.hidden_size,
        )

    def prepare_capture(self):
        if self.small_hbw and not self.model_hbw:
            # A hybrid backend already owns its workspace. For a dense model,
            # derive the local geometry instead of reserving a TP16-only shape.
            if getattr(self.runner.attn_backend, "workspace", None) is None:
                attn = next(m for m in self.runner.model.modules() if hasattr(m, "tp_q_head_num"))
                resources(attn.tp_q_head_num, attn.qk_head_dim)
            if self.single:
                self._hidden_staging()

    def allocation_bytes(self, available):
        return min(available, self.cap_bytes + 2 * 2**20) if self.cap_bytes else available

    def bind_pool(self, pool):
        if self.cap_bytes:
            if pool.numel() < self.cap_bytes:
                raise RuntimeError(
                    f"Insufficient contiguous Qwen graph capacity: graph capture needs "
                    f"{self.cap_bytes / 1024 / 1024:.0f} MiB of contiguous HBW pool "
                    f"(SGLANG_KUNPENG_GRAPH_HBW_CAP_MIB), but only "
                    f"{pool.numel() / 1024 / 1024:.1f} MiB could be claimed. Free HBW "
                    "residents with SGLANG_KUNPENG_MAMBA_STATE_DDR=1, "
                    "SGLANG_KUNPENG_MAMBA_CHECKPOINT_HBW=0, "
                    "SGLANG_KUNPENG_HBW_RESIDENT_NON_EXPERT_WEIGHTS=0 or QWEN_KV_SWAP=0."
                )
            pool = pool[:self.cap_bytes]
        return pool
