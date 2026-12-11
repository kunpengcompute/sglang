"""TileLang (kunpeng_pto) implementation of ``qwen_gdn_prefill``.

Experimental replacement for the C++ SVE segmented prefill kernel behind
``SGLANG_KUNPENG_GDN_PREFILL_TILELANG=1``. The kernel is copied from
``3rdparty/cpp_op_bench/kernels/gdn_prefill/tilelang_impl.py`` (single-kernel
form): the token-sequential recurrence is independent across
``(sequence, v_head, value-column slab)``, so one launch does the whole op. A
task IS one ``column_grain`` column slab (the same 32-column split the C++
kernel uses) and walks its segment's tokens serially inside the task -- no
workspace, no prep/scan/cvt staging.

Per task: state slab load -> per token { q/k RMS via BFDOT (scales folded to
the use sites), mem read, delta, state update, output projection } -> state
write-back (in-place, matching the C++ kernel contract).

The kernel is compiled per concrete shape, because tilelang bakes every tensor
shape into the generated code. Its ``extern "C" void call(uint8_t* ...)`` entry
is registered into ``common_ops`` by shape so ``qwen_gdn_prefill_tilelang`` can
be replayed by the common graph through
``qwen_graph_gdn_prefill_tilelang_dispatch``
(``sgl-kernel/csrc/cpu/cpu_kunpeng/qwen/qwen_tilelang_gdn_prefill.cpp``).

``qsl`` (``query_start_loc``) is live at both entries: the kernel walks
``[qsl[seq], qsl[seq + 1])``, so bucket-padded rows are never touched and the
padding tail of the output is zeroed by the Python eager wrapper here and by
the C++ replay dispatch, which recomputes the live boundary from ``qsl`` on
every execution (a Python-side slice would freeze the capture batch's boundary
into the graph).
"""

# NOTE: no `from __future__ import annotations` in this file (tilelang reads
# the PrimFunc annotations eagerly; postponed annotations break TVM).

import contextlib
import ctypes
import fcntl
import math
import os
import time
from functools import lru_cache

import torch

import tilelang
import tilelang.language as T

_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
}

_bridge = None
_register_call = None
_registered = set()

# Shape keys whose TileLang compile failed in this process. There is no
# per-batch fallback list for this operator: a failing shape simply keeps the
# reference C++ path for the rest of the process instead of recompiling (and
# failing) on every request.
_failed = set()


def enabled() -> bool:
    return os.environ.get("SGLANG_KUNPENG_GDN_PREFILL_TILELANG", "0") == "1"


def _gdn_prefill_kernel(tokens, seqs, q_heads, v_heads, key_dim, value_dim,
                        grain):
    group = v_heads // q_heads
    query_scale = 1.0 / math.sqrt(key_dim)
    ncol = value_dim // grain
    num_tasks = seqs * v_heads * ncol

    @T.prim_func
    def main(
        Q: T.Tensor((tokens, q_heads, key_dim), 'bfloat16'),
        K: T.Tensor((tokens, q_heads, key_dim), 'bfloat16'),
        V: T.Tensor((tokens, v_heads, value_dim), 'bfloat16'),
        G: T.Tensor((tokens, v_heads), 'float'),
        Beta: T.Tensor((tokens, v_heads), 'float'),
        State: T.Tensor((seqs, v_heads, key_dim, value_dim), 'float'),
        CuS: T.Tensor((seqs + 1,), 'int32'),
        O: T.Tensor((tokens, v_heads, value_dim), 'bfloat16'),
    ):
        with T.Kernel(num_tasks, is_cpu=True) as tid:
            seq = tid // (v_heads * ncol)
            rem = tid % (v_heads * ncol)
            vh = rem // ncol
            c = rem % ncol
            kh = vh // group
            col = c * grain

            S = T.alloc_buffer([key_dim, grain], dtype='float',
                               scope='shared')
            Qb = T.alloc_buffer([key_dim], dtype='bfloat16', scope='shared')
            Kb = T.alloc_buffer([key_dim], dtype='bfloat16', scope='shared')
            Db = T.alloc_buffer([grain], dtype='float', scope='shared')

            begin = CuS[seq].astype('int32')
            stop = CuS[seq + 1].astype('int32')

            # ---- slab of the persistent state (read at task start) ----
            for i in T.serial(key_dim):
                srow = T.sve.load(State[seq, vh, i, col], grain,
                                  dtype='float')
                T.sve.store(srow, S[i, 0])

            for t in T.serial(stop - begin):
                token = begin + t

                # ---- q/k RMS via BFDOT; scales fold to the use sites ----
                q_raw = T.sve.load(Q[token, kh, 0], key_dim,
                                   dtype='bfloat16')
                T.sve.store(q_raw, Qb[0])
                q_sq = T.sve.dot(q_raw, q_raw)
                q_s = query_scale / T.sqrt(q_sq + 1e-6)

                k_raw = T.sve.load(K[token, kh, 0], key_dim,
                                   dtype='bfloat16')
                T.sve.store(k_raw, Kb[0])
                k_sq = T.sve.dot(k_raw, k_raw)
                k_s = 1.0 / T.sqrt(k_sq + 1e-6)

                decay = T.exp(G[token, vh])
                beta = Beta[token, vh]
                s_d = beta * k_s

                # ---- mem = (sum_i k[i] * S[i,:]) * (decay * k_s),
                #      two accumulators halve the add chain ----
                m0 = T.sve.load(S[0, 0], grain, dtype='float')
                T.sve.mul(m0, 0.0)
                m1 = T.sve.load(S[0, 0], grain, dtype='float')
                T.sve.mul(m1, 0.0)
                for i in T.serial(key_dim // 2):
                    r0 = T.sve.load(S[2 * i, 0], grain, dtype='float')
                    T.sve.mul(r0, Kb[2 * i] * 1.0)
                    T.sve.add(m0, r0)
                    r1 = T.sve.load(S[2 * i + 1, 0], grain, dtype='float')
                    T.sve.mul(r1, Kb[2 * i + 1] * 1.0)
                    T.sve.add(m1, r1)
                T.sve.add(m0, m1)
                T.sve.mul(m0, decay * k_s)
                T.sve.store(m0, Db[0])

                # ---- delta = (v - mem) * (beta * k_s): bf16 fma form ----
                v_raw = T.sve.load(V[token, vh, col], grain,
                                   dtype='bfloat16')
                zv = T.sve.load(Db[0], grain, dtype='float')
                T.sve.mul(zv, 0.0)
                T.sve.fma(v_raw, zv, s_d)
                dvec = T.sve.load(Db[0], grain, dtype='float')
                T.sve.mul(dvec, -s_d)
                T.sve.add(dvec, zv)
                T.sve.store(dvec, Db[0])

                # ---- S = S * decay + k (outer) delta, two rows/iter ----
                for i in T.serial(key_dim // 2):
                    r0 = T.sve.load(S[2 * i, 0], grain, dtype='float')
                    T.sve.mul(r0, decay)
                    d0 = T.sve.load(Db[0], grain, dtype='float')
                    T.sve.mul(d0, Kb[2 * i] * 1.0)
                    T.sve.add(r0, d0)
                    T.sve.store(r0, S[2 * i, 0])
                    r1 = T.sve.load(S[2 * i + 1, 0], grain, dtype='float')
                    T.sve.mul(r1, decay)
                    d1 = T.sve.load(Db[0], grain, dtype='float')
                    T.sve.mul(d1, Kb[2 * i + 1] * 1.0)
                    T.sve.add(r1, d1)
                    T.sve.store(r1, S[2 * i + 1, 0])

                # ---- out = (sum_i q[i] * S_new[i,:]) * q_s ----
                o0 = T.sve.load(Db[0], grain, dtype='float')
                T.sve.mul(o0, 0.0)
                o1 = T.sve.load(Db[0], grain, dtype='float')
                T.sve.mul(o1, 0.0)
                for i in T.serial(key_dim // 2):
                    r0 = T.sve.load(S[2 * i, 0], grain, dtype='float')
                    T.sve.mul(r0, Qb[2 * i] * 1.0)
                    T.sve.add(o0, r0)
                    r1 = T.sve.load(S[2 * i + 1, 0], grain, dtype='float')
                    T.sve.mul(r1, Qb[2 * i + 1] * 1.0)
                    T.sve.add(o1, r1)
                T.sve.add(o0, o1)
                T.sve.mul(o0, q_s)
                o16 = T.sve.convert(o0, 'bfloat16')
                T.sve.store(o16, O[token, vh, col])

            # ---- write the final slab back (in-place state contract) ----
            for i in T.serial(key_dim):
                srow = T.sve.load(S[i, 0], grain, dtype='float')
                T.sve.store(srow, State[seq, vh, i, col])

    return main


def _disk_cache_has_entry(prim):
    """Whether the disk cache already holds this PrimFunc's built kernel."""
    try:
        from tilelang.cache.kernel_cache import (
            KERNEL_LIB_PATH,
            PARAMS_PATH,
            WRAPPED_KERNEL_PATH,
            KernelCache,
        )
        from tilelang.env import is_cache_enabled
        from tilelang.utils.target import determine_platform

        if not is_cache_enabled():
            return False
        cache = KernelCache()
        key = cache._generate_key(
            func=prim,
            out_idx=[7],
            workspace_idx=None,
            execution_backend="cython",
            args=(),
            target="pto",
            target_host=None,
            platform=determine_platform("auto"),
            pass_configs=_PASS_CONFIGS,
        )
        cache_path = os.path.join(cache.cache_dir, key)
        return all(
            os.path.exists(os.path.join(cache_path, name))
            for name in (WRAPPED_KERNEL_PATH, PARAMS_PATH, KERNEL_LIB_PATH)
        )
    except Exception:
        return False


@contextlib.contextmanager
def _key_compile_lock(key):
    """Serialize one shape's build across processes sharing the cache dir."""
    try:
        from tilelang.env import TILELANG_CACHE_DIR

        lock_dir = os.path.join(TILELANG_CACHE_DIR, "locks")
        os.makedirs(lock_dir, exist_ok=True)
        path = os.path.join(
            lock_dir, "gdn_prefill_%s.lock" % "_".join(str(v) for v in key)
        )
        fp = open(path, "w")
    except Exception:
        yield
        return
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
        finally:
            fp.close()


@lru_cache(maxsize=None)
def _compiled(tokens, seqs, q_heads, v_heads, key_dim, value_dim, grain):
    key = (tokens, seqs, q_heads, v_heads, key_dim, value_dim, grain)
    prim = _gdn_prefill_kernel(tokens, seqs, q_heads, v_heads, key_dim,
                               value_dim, grain)
    with _key_compile_lock(key):
        cache_hit = _disk_cache_has_entry(prim)
        t0 = time.perf_counter()
        kernel = tilelang.compile(prim, out_idx=[7], target='pto',
                                  pass_configs=_PASS_CONFIGS)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        # Keep the ctypes handle alive next to the kernel; replay calls its raw
        # `call` entry directly, without the cython wrapper.
        lib = getattr(kernel.adapter, "lib", None)
        if lib is None:
            lib = ctypes.CDLL(kernel.adapter.lib_generator.libpath)
        if not hasattr(lib, "call"):
            raise RuntimeError("TileLang GDN prefill library has no 'call' entry")
    if not cache_hit:
        print(
            "[QwenPrefill] TL gdn_prefill tokens=%d seqs=%d hq=%d hv=%d "
            "dk=%d dv=%d grain=%d compiled in %.0f ms"
            % (tokens, seqs, q_heads, v_heads, key_dim, value_dim, grain,
               elapsed_ms),
            flush=True,
        )
    return kernel, lib, cache_hit, elapsed_ms


def _shape_key(q, k, v, g, beta, state, qsl, grain):
    return (
        int(q.shape[0]),
        int(qsl.numel()) - 1,
        int(q.shape[1]),
        int(v.shape[1]),
        int(q.shape[2]),
        int(v.shape[2]),
        int(grain),
    )


def supported(q, k, v, g, beta, state, qsl, grain) -> bool:
    """Whether the TileLang kernel implements this call's geometry.

    ``q``/``k`` are ``[tokens, q_heads, key_dim]``, ``v``/``O`` are
    ``[tokens, v_heads, value_dim]``, ``g``/``beta`` are ``[tokens, v_heads]``
    and ``state`` is ``[sequences, v_heads, key_dim, value_dim]``; ``qsl`` is
    the int32 segment boundary row of the ABI the C++ kernel uses too.
    """
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        return False
    tokens, q_heads, key_dim = (int(s) for s in q.shape)
    v_heads, value_dim = int(v.shape[1]), int(v.shape[2])
    if tokens <= 0 or q_heads <= 0 or key_dim <= 0 or v_heads <= 0:
        return False
    if value_dim <= 0 or v_heads % q_heads != 0:
        return False
    if tuple(k.shape) != tuple(q.shape) or int(v.shape[0]) != tokens:
        return False
    # The slab ops are whole 32-element SVE chunks, so the grain must be a
    # multiple of 32 and divide the value width (the C++ kernel tolerates a
    # partial last slab; this kernel does not).
    grain = int(grain)
    if grain <= 0 or grain % 32 or value_dim % grain:
        return False
    if qsl.ndim != 1 or qsl.numel() < 2 or qsl.dtype != torch.int32:
        return False
    sequences = int(qsl.numel()) - 1
    if sequences > tokens:
        return False
    if g.ndim != 2 or beta.ndim != 2 or tuple(g.shape) != (tokens, v_heads):
        return False
    if tuple(beta.shape) != tuple(g.shape):
        return False
    if state.ndim != 4:
        return False
    if tuple(state.shape) != (sequences, v_heads, key_dim, value_dim):
        return False
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return False
    if g.dtype != torch.float32 or beta.dtype != torch.float32 or state.dtype != torch.float32:
        return False
    # The compiled kernel reads/writes dense buffers: every operand has to be
    # contiguous (the C++ replay dispatch re-checks this).
    return all(
        t.device.type == "cpu" and t.is_contiguous()
        for t in (q, k, v, g, beta, state, qsl)
    )


def _check(q, k, v, g, beta, state, qsl, grain):
    assert all(t.dtype == torch.bfloat16 for t in (q, k, v))
    assert g.dtype == beta.dtype == state.dtype == torch.float32
    assert qsl.dtype == torch.int32
    assert supported(q, k, v, g, beta, state, qsl, grain)


def usable(q, k, v, g, beta, state, qsl, grain) -> bool:
    """False once this shape's compile failed (it stays on the C++ path)."""
    return _shape_key(q, k, v, g, beta, state, qsl, grain) not in _failed


def failed_shapes() -> set:
    """Shape keys whose TileLang compile failed in this process."""
    return _failed


def mark_failed(q, k, v, g, beta, state, qsl, grain, exc):
    """Log a failed shape once; the C++ prefill path keeps serving it."""
    key = _shape_key(q, k, v, g, beta, state, qsl, grain)
    if key in _failed:
        return
    _failed.add(key)
    print(
        "[QwenPrefill] TL gdn_prefill tokens=%d seqs=%d hq=%d hv=%d dk=%d "
        "dv=%d grain=%d fallback to C++: %s: %s"
        % (key[0], key[1], key[2], key[3], key[4], key[5], key[6],
           type(exc).__name__, exc),
        flush=True,
    )


def prepare(q, k, v, g, beta, state, qsl, grain):
    """Compile this shape and publish its entry to the graph dispatcher."""
    _check(q, k, v, g, beta, state, qsl, grain)
    key = _shape_key(q, k, v, g, beta, state, qsl, grain)
    kernel, lib, cache_hit, elapsed_ms = _compiled(*key)
    if key not in _registered:
        if _bridge is None:
            raise RuntimeError(
                "TileLang GDN prefill graph dispatch is not registered; "
                "SGLANG_KUNPENG_GDN_PREFILL_TILELANG requires a rebuilt sgl-kernel"
            )
        _register_call(*key, ctypes.cast(lib.call, ctypes.c_void_p))
        _registered.add(key)
    return kernel, cache_hit, elapsed_ms


def gdn_prefill(q, k, v, g, beta, state, qsl, grain):
    """Eager entry: compile/register this shape and run the TileLang kernel."""
    # The kernel trusts qsl; the graph replay dispatch re-checks it too. Keep
    # the eager entry from walking outside the rows it was compiled for.
    first, live = int(qsl[0]), int(qsl[-1])
    if first != 0 or live < 0 or live > q.shape[0]:
        raise RuntimeError(
            "TileLang GDN prefill invalid qsl coverage: qsl[0]=%d qsl[-1]=%d "
            "rows=%d" % (first, live, q.shape[0])
        )
    kernel, _, _ = prepare(q, k, v, g, beta, state, qsl, grain)
    output = kernel(
        q.contiguous(), k.contiguous(), v.contiguous(),
        g.contiguous(), beta.contiguous(), state.contiguous(),
        qsl.contiguous(),
    )
    # Only the live rows are produced; zero the bucket-padding tail so stale
    # bytes never reach the finiteness-checked norm/quant kernels downstream.
    # During graph replay the C++ dispatch does the same from the live qsl.
    if live < output.shape[0]:
        output[live:].zero_()
    return output


def _shape(q, k, v, g, beta, state, qsl, grain):
    if not supported(q, k, v, g, beta, state, qsl, grain):
        raise ValueError("unsupported TileLang GDN prefill geometry")
    return [(tuple(v.shape), v.dtype)]


def register_tilelang_prefill(bridge, register_dispatch):
    """Register the graph op and its C++ replay dispatch into common_ops."""
    global _bridge, _register_call
    from sglang.srt.graph import register_op

    try:
        register_call = bridge.qwen_tilelang_register_gdn_prefill
    except AttributeError as exc:
        raise RuntimeError(
            "sgl-kernel is missing the TileLang GDN prefill graph dispatch; "
            "rebuild it from sources that include qwen_tilelang_gdn_prefill.cpp"
        ) from exc
    register_call.argtypes = [ctypes.c_int64] * 7 + [ctypes.c_void_p]
    register_call.restype = None
    _register_call = register_call
    _bridge = bridge
    register_op("qwen_gdn_prefill_tilelang", _shape, gdn_prefill)
    register_dispatch(bridge, "qwen_gdn_prefill_tilelang",
                      "qwen_graph_gdn_prefill_tilelang_dispatch")
