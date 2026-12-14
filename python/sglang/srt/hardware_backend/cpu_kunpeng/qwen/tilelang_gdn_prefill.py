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

Startup precompilation (``SGLANG_KUNPENG_TL_OP_PRECOMPILE=1``) builds the
deployment's ``(tokens, seqs)`` set ahead of the first request.  With EXTEND
power-of-two padding (the deployment default) every live row count is rounded
to a bucket, so the buckets are exactly the reachable compile shapes;
``precompile_gdn_prefill`` enumerates them (capped by ``max_running_requests``)
and compiles/registers every kernel.  PP is deliberately not adapted: a PP
launch raises ``NotImplementedError`` instead of silently leaving the first
request to compile.
"""

# NOTE: no `from __future__ import annotations` in this file (tilelang reads
# the PrimFunc annotations eagerly; postponed annotations break TVM).

import contextlib
import ctypes
import fcntl
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache

import torch
from tqdm import tqdm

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

# Set while the startup precompiler runs so 200+ cache-miss lines do not bury
# the progress bar; the bar carries the hit/compiled counters instead.
_precompiling = False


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
    if not cache_hit and not _precompiling:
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


# ---------------------------------------------------------------------------
# Startup precompile (SGLANG_KUNPENG_TL_OP_PRECOMPILE=1)
# ---------------------------------------------------------------------------


def _extend_pad_enabled() -> bool:
    from sglang.srt.utils.common import is_kunpeng_extend_pad

    return is_kunpeng_extend_pad()


def _padded_buckets(chunk: int) -> list:
    """Every EXTEND row count the padding policy can produce, deduplicated.

    The deployment runs with power-of-two padding, so a live count in
    ``1..chunk`` is rounded to a bucket; reusing ``padded_tokens`` keeps these
    values identical to what ``pad_extend_tokens`` writes at runtime.
    """
    from sglang.srt.hardware_backend.cpu_kunpeng.attention.kunpeng_hybrid_backend import (
        padded_tokens,
    )

    return sorted({int(padded_tokens(n, cap=chunk)) for n in range(1, chunk + 1)})


def _explicit_tokens(raw: str) -> list:
    tokens = []
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            token = int(item)
        except ValueError:
            token = 0
        if token < 1:
            raise ValueError(
                "SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_TOKENS must be "
                "a comma-separated list of positive ints, got %r" % (raw,)
            )
        tokens.append(token)
    return sorted(set(tokens))


def prefill_shapes(chunk: int, max_seqs: int, explicit_tokens=()) -> list:
    """``(tokens, seqs)`` compile keys reachable with this deployment.

    ``tokens`` is the padded row count (the kernel is compiled for the tensor
    rows and walks the live interval from ``qsl``) and ``seqs`` is the EXTEND
    batch size.  A bucket narrower than ``max_seqs`` can only carry that many
    requests, hence the triangular prune.
    """
    chunk = int(chunk)
    max_seqs = max(1, int(max_seqs))
    if chunk < 1:
        return []
    if explicit_tokens:
        tokens = sorted({int(token) for token in explicit_tokens})
        if any(token < 1 or token > chunk for token in tokens):
            raise ValueError(
                "precompile tokens %s must be within 1..%d" % (tokens, chunk)
            )
    elif _extend_pad_enabled():
        tokens = _padded_buckets(chunk)
    else:
        # Without EXTEND padding only the full chunk is predictable; shorter
        # tails keep the lazy compile path on first use.
        tokens = [chunk]
    return [
        (token, seqs)
        for token in tokens
        for seqs in range(1, min(max_seqs, token) + 1)
    ]


def _precompile_shapes(shapes, geometry, jobs, cpus):
    """Compile and register every shape; returns the failed ``(tokens, seqs)``."""
    hq, hv, dk, dv, grain = geometry
    max_tokens = max(token for token, _ in shapes)
    max_seqs = max(seqs for _, seqs in shapes)
    dtype = torch.bfloat16
    # Only shapes and dtypes reach the compiler; contents are never read, so
    # one max-sized stub set is sliced per shape and no kernel is executed.
    q = torch.empty((max_tokens, hq, dk), dtype=dtype)
    k = torch.empty_like(q)
    v = torch.empty((max_tokens, hv, dv), dtype=dtype)
    g = torch.empty((max_tokens, hv), dtype=torch.float32)
    beta = torch.empty((max_tokens, hv), dtype=torch.float32)
    state = torch.empty((max_seqs, hv, dk, dv), dtype=torch.float32)
    qsl = torch.zeros((max_seqs + 1,), dtype=torch.int32)

    allowed = list(cpus) or list(range(max(1, os.cpu_count() or 1)))
    workers = max(1, min(int(jobs), len(shapes), len(allowed)))
    bind_error = []

    def _compile_one(tokens, seqs, cpu):
        try:
            os.sched_setaffinity(0, {cpu})
        except OSError as exc:
            # Usually the container cpuset is narrower than the node; report
            # once and keep compiling instead of failing the shape.
            if not bind_error:
                bind_error.append(exc)
                print(
                    "[QwenPrefill] precompile cannot bind cpu %d: %s"
                    % (cpu, exc),
                    flush=True,
                )
        t0 = time.perf_counter()
        try:
            _, cache_hit, _ = prepare(
                q[:tokens], k[:tokens], v[:tokens],
                g[:tokens], beta[:tokens],
                state[:seqs], qsl[:seqs + 1], grain,
            )
        except Exception as exc:  # reported by mark_failed, degraded at runtime
            mark_failed(
                q[:tokens], k[:tokens], v[:tokens],
                g[:tokens], beta[:tokens],
                state[:seqs], qsl[:seqs + 1], grain, exc,
            )
            return (tokens, seqs), None, (time.perf_counter() - t0) * 1e3
        return (tokens, seqs), cache_hit, (time.perf_counter() - t0) * 1e3

    global _precompiling
    hits = compiles = 0
    failures = []
    started = time.perf_counter()
    _precompiling = True
    # Always draw: the deployment redirects stdout to a log file (non-TTY);
    # tqdm still renders there when the log is followed with `tail -f`.
    bar = tqdm(
        total=len(shapes),
        desc="[QwenPrefill] TL gdn_prefill",
        unit="shape",
        dynamic_ncols=True,
        mininterval=1.0,
        disable=False,
        file=sys.stdout,
    )
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _compile_one, tokens, seqs, allowed[i % len(allowed)]
                )
                for i, (tokens, seqs) in enumerate(shapes)
            ]
            for future in as_completed(futures):
                shape, cache_hit, elapsed_ms = future.result()
                if cache_hit is None:
                    failures.append(shape)
                elif cache_hit:
                    hits += 1
                else:
                    compiles += 1
                bar.set_postfix(
                    hit=hits, compiled=compiles,
                    last="%.0fms" % elapsed_ms, refresh=False,
                )
                bar.update(1)
    finally:
        _precompiling = False
        bar.close()

    failures.sort()
    print(
        "[QwenPrefill] precompile done: %d shapes (%d compiled, %d hit) in "
        "%.1fs, workers=%d, failed=%s"
        % (
            len(shapes), compiles, hits, time.perf_counter() - started,
            workers, failures,
        ),
        flush=True,
    )
    return failures


def precompile_gdn_prefill(runner) -> None:
    """Compile the deployment's gdn_prefill shapes before the first request.

    Called once per scheduler process after ``init_memory_pool()`` (the mamba
    pool and ``max_running_requests`` are final by then).  Only one rank per
    node compiles: it builds every shape into the node-local TileLang cache,
    and every rank meets at the TP-group barrier so a long compile cannot
    desynchronize a later collective.  Other ranks register a shape lazily on
    first use, which is a local disk-cache hit.

    PP is intentionally not adapted: this operator targets the Qwen
    small-model deployments (PP1, at most PD).  A PP launch raises instead of
    silently leaving the first request to compile.
    """
    if not enabled():
        return
    server_args = runner.server_args
    if server_args.disaggregation_mode == "decode":
        # The operator only runs on the prefill / mixed instance.
        return
    if runner.is_draft_worker:
        return  # the target runner in the same process compiles
    if int(server_args.pp_size) != 1:
        raise NotImplementedError(
            "SGLANG_KUNPENG_GDN_PREFILL_TILELANG precompile does not support PP "
            "(pp_size=%d); PP is not adapted for this operator. Run with PP1 "
            "or set SGLANG_KUNPENG_TL_OP_PRECOMPILE=0."
            % int(server_args.pp_size)
        )

    from .capabilities import get_capabilities
    from .tilelang_common import (
        affinity_summary,
        first_gdn_layer,
        machine_cpu_count,
        precompile_cpus,
        precompile_jobs,
    )

    gdn = first_gdn_layer(runner.model)
    if gdn is None:
        print(
            "[QwenPrefill] precompile skipped: no GDN layer on this rank",
            flush=True,
        )
        return
    pool = getattr(
        getattr(getattr(runner, "req_to_token_pool", None), "mamba_pool", None),
        "mamba_cache",
        None,
    )
    if pool is None or getattr(pool, "temporal", None) is None:
        print(
            "[QwenPrefill] precompile skipped: mamba state pool unavailable",
            flush=True,
        )
        return
    state = pool.temporal[0]
    hv = int(state.shape[1])
    dk = int(state.shape[2])
    dv = int(state.shape[3])
    hq = int(gdn.num_q_heads)
    grain = 32
    if hq <= 0 or hv % hq or dv % grain:
        print(
            "[QwenPrefill] precompile skipped: unsupported geometry "
            "hq=%d hv=%d dk=%d dv=%d grain=%d" % (hq, hv, dk, dv, grain),
            flush=True,
        )
        return

    cap = int(get_capabilities().prefill_max_tokens)
    chunk = server_args.chunked_prefill_size
    if chunk is None or int(chunk) <= 0:
        chunk = server_args.max_prefill_tokens
    chunk = min(int(chunk), cap)
    max_seqs = min(int(runner.max_running_requests), chunk)

    raw_seqs = os.environ.get(
        "SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_SEQS", ""
    ).strip()
    if raw_seqs:
        try:
            max_seqs = min(max_seqs, int(raw_seqs))
        except ValueError:
            max_seqs = 0
        if max_seqs < 1:
            raise ValueError(
                "SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_SEQS must be a "
                "positive integer, got %r" % (raw_seqs,)
            )
    explicit = _explicit_tokens(
        os.environ.get(
            "SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_TOKENS", ""
        )
    )
    shapes = prefill_shapes(chunk, max_seqs, explicit)
    if not shapes:
        print("[QwenPrefill] precompile skipped: empty shape set", flush=True)
        return
    raw_shapes = os.environ.get(
        "SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_MAX_SHAPES", "512"
    ).strip()
    try:
        max_shapes = int(raw_shapes)
    except ValueError:
        max_shapes = 0
    if max_shapes < 1:
        raise ValueError(
            "SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_MAX_SHAPES must be "
            "a positive integer, got %r" % (raw_shapes,)
        )
    if len(shapes) > max_shapes:
        raise ValueError(
            "gdn_prefill precompile would build %d shapes, above "
            "SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_MAX_SHAPES=%d; "
            "narrow ..._PRECOMPILE_TOKENS/_SEQS or raise the cap"
            % (len(shapes), max_shapes)
        )

    import torch.distributed as dist

    from sglang.srt.distributed.parallel_state import get_tp_group
    from sglang.srt.hardware_backend.cpu_kunpeng.distributed import rank_layout

    pp_size = int(server_args.pp_size)
    rin_in_node = rank_layout.compute_rin_in_node(
        int(getattr(runner, "pp_rank", 0)),
        int(getattr(runner, "tp_rank", 0)),
        pp_size,
    )
    jobs = precompile_jobs()
    cpus = precompile_cpus()
    if rin_in_node == 0:
        pad_on = _extend_pad_enabled()
        token_desc = explicit if explicit else (
            "buckets" if pad_on else [chunk]
        )
        print(
            "[QwenPrefill] precompile start: tp_rank=%d rin_in_node=%d "
            "chunk=%d seqs=1..%d shapes=%d hq=%d hv=%d dk=%d dv=%d grain=%d "
            "jobs=%d affinity_cpus=%s machine_cpus=%d padding=%s tokens=%s"
            % (
                int(getattr(runner, "tp_rank", 0)), rin_in_node, chunk,
                max_seqs, len(shapes), hq, hv, dk, dv, grain, jobs,
                affinity_summary(), machine_cpu_count(),
                "on" if pad_on else "off", token_desc,
            ),
            flush=True,
        )

    tp_group = get_tp_group()
    failure = None
    if rin_in_node == 0:
        try:
            failures = _precompile_shapes(
                shapes, (hq, hv, dk, dv, grain), jobs, cpus
            )
            if len(failures) == len(shapes):
                failure = (
                    "gdn_prefill precompile failed for all %d shapes"
                    % len(shapes)
                )
        except BaseException as exc:
            failure = "gdn_prefill precompile crashed: %r" % (exc,)
    # Barrier first: a failed node warmer must not strand its peers on a later
    # collective before the failure takes the process down.
    dist.barrier(group=tp_group.cpu_group)
    if failure is not None:
        raise RuntimeError(failure)
