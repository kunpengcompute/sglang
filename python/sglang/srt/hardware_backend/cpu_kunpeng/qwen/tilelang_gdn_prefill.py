"""TileLang (kunpeng_pto) implementations of the GDN prefill recurrences.

FLA chunked delta rule (one launch, three phases) behind
``SGLANG_KUNPENG_GDN_PREFILL_TILELANG=1``.  The kernel is copied from
``3rdparty/cpp_op_bench/kernels/gdn_prefill/tilelang_impl.py`` and adapted to
the sglang graph ABI: it takes the raw gate ``G`` (expanded inside the local
phase), maps padded rows back to live rows through ``TOKMAP``, and keeps the
FLA workspaces as graph outputs so the common prefill graph plans them.

One launch owns all tasks.  Its local phase is striped over
``q_heads * maxblk`` chunk/head units; the global phase is striped over
``(sequence, v_head, grain slab)`` tasks and walks each sequence's C=32
chunks; the final phase converts the fp32 output tile to bf16.  Because the
two blocking barriers require every task to be resident, this path is only
selected when the launch's task count fits the KuPL worker pool; larger
batches fall back to the native C++ path.

The kernel's ``qsl``/``TOKMAP`` are live at graph replay: the C++ dispatch
re-packs the C=32 layout and recomputes the output tail from the replayed
``qsl`` on every execution, rather than freezing a capture-time boundary.

The multi-checkpoint variant uses the same FLA kernel plus a fixed
``TRACK_CAP`` set of checkpoint rows.  It snapshots ``S`` after each C=32 chunk
whose end matches a target token, while targets equal to the sequence length
are filled from the final state by the Python/C++ wrapper.  The graph
``qwen_gdn_prefill_multi_checkpoint`` op appends the same 17 scratch outputs
when this path is selected; its C++ dispatch falls back to the native
multi-track kernel if the tracking metadata is unsupported.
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
    # tile_mapping takes its TileMat stride from the buffer's logic shape.
    # AscendStorageRewrite's default free-list reuse can merge task-local
    # buffers across phases and leave tile_mapping with a host buffer whose
    # last dim (hence stride) is wrong, which makes the matmuls write past
    # their local allocations (heap corruption).  The pass does not read
    # TL_DISABLE_STORAGE_REWRITE; setting tir.merge_static_smem disables its
    # reuse path (enable_reuse=false).
    tilelang.PassConfigKey.TIR_MERGE_STATIC_SMEM: True,
}

# FLA chunk size (BT); per-sequence padded blocks are C tokens wide.
_C = 32
# Hidden-state checkpoint rows compiled into the tracking kernel.  The graph
# planner caps checkpoint rows at CHECKPOINT_GRAPH_CAPACITY (64).
TRACK_CAP = 64

def _padded_capacity(rows, sequences) -> int:
    """Compile-time upper bound on the per-sequence C-aligned token rows."""
    return ((int(rows) + (_C - 1) * int(sequences) + _C - 1) // _C) * _C


def grain_for(value_dim) -> int:
    """Value-column slab width the FLA kernel uses (16 if possible, else 32)."""
    value_dim = int(value_dim)
    if value_dim % 16 == 0:
        return 16
    if value_dim % 32 == 0:
        return 32
    return 0

_bridge = None
_register_call = None
_register_track_call = None
_registered = set()
_registered_multi_track = set()

# Shape keys whose TileLang compile failed in this process. There is no
# per-batch fallback list for this operator: a failing shape simply keeps the
# reference C++ path for the rest of the process instead of recompiling (and
# failing) on every request.
_failed = set()
# Keep the tracking-kernel failures separate so a failed tracking compile does
# not disable the normal prefill TileLang path.
_multi_failed = set()

# Set while the startup precompiler runs so 200+ cache-miss lines do not bury
# the progress bar; the bar carries the hit/compiled counters instead.
_precompiling = False


def enabled() -> bool:
    return os.environ.get("SGLANG_KUNPENG_GDN_PREFILL_TILELANG", "0") == "1"


def _worker_count() -> int:
    workers = int(os.environ.get("KUPL_EXECUTOR_COUNT", "32"))
    if os.environ.get("TL_KUPL_ASYNC_LAUNCH", "0").lower() in ("1", "true"):
        workers -= 1
    return workers


def task_grid_fits(sequences, v_heads, value_dim, grain) -> bool:
    """Whether the blocking-barrier FLA launch fits the KuPL worker pool."""
    grain = int(grain)
    if grain <= 0 or int(value_dim) % grain:
        return False
    return int(sequences) * int(v_heads) * (int(value_dim) // grain) <= _worker_count()


def _gdn_prefill_kernel(tokens, rows, seqs, q_heads, v_heads, key_dim,
                        value_dim, grain):
    C = _C
    group = v_heads // q_heads
    query_scale = 1.0 / math.sqrt(key_dim)
    num_blocks = value_dim // grain
    num_tasks = seqs * v_heads * num_blocks
    maxblk = tokens // C
    num_prep = q_heads * maxblk

    @T.prim_func
    def main(
        Q: T.Tensor((tokens, q_heads, key_dim), 'bfloat16'),
        K: T.Tensor((tokens, q_heads, key_dim), 'bfloat16'),
        V: T.Tensor((tokens, v_heads, value_dim), 'bfloat16'),
        G: T.Tensor((tokens, v_heads), 'float'),
        Beta: T.Tensor((tokens, v_heads), 'float'),
        KcT: T.Tensor((maxblk, q_heads, key_dim, C), 'float'),
        QcT: T.Tensor((maxblk, q_heads, key_dim, C), 'float'),
        TINV: T.Tensor((maxblk, v_heads, C, C), 'float'),
        W: T.Tensor((maxblk, v_heads, C, C), 'float'),
        NBEG: T.Tensor((maxblk, v_heads, C), 'float'),
        ES: T.Tensor((maxblk, v_heads, C), 'float'),
        LAM: T.Tensor((maxblk, v_heads, C), 'float'),
        DBLK: T.Tensor((maxblk, v_heads), 'float'),
        BV: T.Tensor((tokens, v_heads, value_dim), 'float'),
        State: T.Tensor((seqs, v_heads, key_dim, value_dim), 'float'),
        QSL: T.Tensor((seqs + 1,), 'int32'),
        # OF is flattened across heads: T.tile_mapping takes its row stride
        # from the buffer's last dim, so a [tokens, v_heads, value_dim]
        # view with a fixed head would stride by value_dim instead of
        # v_heads*value_dim whenever v_heads > 1.
        OF: T.Tensor((tokens, v_heads * value_dim), 'float'),
        TOKMAP: T.Tensor((tokens,), 'int32'),
        O: T.Tensor((rows, v_heads, value_dim), 'bfloat16'),
        Sync: T.Tensor((2 + num_tasks,), 'int32'),
    ):
        with T.Kernel(num_tasks, is_cpu=True) as tid:
            seq = tid // (v_heads * num_blocks)
            h = (tid // num_blocks) % v_heads
            cb = tid % num_blocks
            qh = h // group
            v0 = cb * grain

            KK = T.alloc_buffer([C, C], dtype='float', scope='shared')
            QK = T.alloc_buffer([C, C], dtype='float', scope='shared')
            R = T.alloc_buffer([C, C], dtype='float', scope='shared')
            Ab = T.alloc_buffer([C, C], dtype='float', scope='shared')
            Khb = T.alloc_buffer([C, key_dim], dtype='float', scope='shared')
            Qhb = T.alloc_buffer([C, key_dim], dtype='float', scope='shared')
            Dbh = T.alloc_buffer([group, C], dtype='float', scope='shared')
            ESacc = T.alloc_buffer([1], dtype='float', scope='shared')
            S = T.alloc_buffer([key_dim, grain], dtype='float',
                               scope='shared')
            KS = T.alloc_buffer([C, grain], dtype='float', scope='shared')
            Db = T.alloc_buffer([C, grain], dtype='float', scope='shared')

            # ---- Phase L: local (striped prep) ----
            prep_cnt = (num_prep + num_tasks - 1) // num_tasks
            for p in T.serial(prep_cnt):
                unit = tid + p * num_tasks
                if unit < num_prep:
                    pqh = unit // maxblk
                    pblk = unit % maxblk
                    pbase = pblk * C

                    # norms staged to contiguous (C, key) rows
                    for pt in T.serial(C):
                        ptoken = pbase + pt
                        k_raw = T.sve.load(K[ptoken, pqh, 0], key_dim,
                                           dtype='bfloat16')
                        ssq_k = T.sve.dot(k_raw, k_raw)
                        k_s = 1.0 / T.sqrt(ssq_k + 1e-6)
                        k_v = T.sve.convert(k_raw, 'float')
                        T.sve.mul(k_v, k_s)
                        T.sve.store(k_v, Khb[pt, 0])

                        q_raw = T.sve.load(Q[ptoken, pqh, 0], key_dim,
                                           dtype='bfloat16')
                        ssq_q = T.sve.dot(q_raw, q_raw)
                        q_s = query_scale / T.sqrt(ssq_q + 1e-6)
                        q_v = T.sve.convert(q_raw, 'float')
                        T.sve.mul(q_v, q_s)
                        T.sve.store(q_v, Qhb[pt, 0])

                        for phi in T.serial(group):
                            pvh = pqh * group + phi
                            Dbh[phi, pt] = T.exp(G[ptoken, pvh])
                            beta_val = Beta[ptoken, pvh]
                            v_raw = T.sve.load(V[ptoken, pvh, 0], value_dim,
                                               dtype='bfloat16')
                            v_v = T.sve.convert(v_raw, 'float')
                            T.sve.mul(v_v, beta_val)
                            T.sve.store(v_v, BV[ptoken, pvh, 0])

                    # per-chunk transposed blocks (key_dim x C, contiguous)
                    for pd in T.serial(key_dim):
                        for pt2 in T.serial(C):
                            KcT[pblk, pqh, pd, pt2] = Khb[pt2, pd]
                            QcT[pblk, pqh, pd, pt2] = Qhb[pt2, pd]

                    # KK = k. k^T and QK = q. k^T as matmuls
                    tile_kct = T.tile_mapping(KcT[pblk, pqh, 0, 0],
                                              key_dim, C)
                    tile_qct = T.tile_mapping(QcT[pblk, pqh, 0, 0],
                                              key_dim, C)
                    tile_kk = T.tile_mapping(KK[0, 0], C, C)
                    tile_qk = T.tile_mapping(QK[0, 0], C, C)
                    T.matmul(True, False, tile_kct, tile_kct, tile_kk,
                             init=True)
                    T.matmul(True, False, tile_qct, tile_kct, tile_qk,
                             init=True)

                    # per head: R, LAM, ES, DBLK, NBEG, A/W fills, T
                    for phi in T.serial(group):
                        pvh = pqh * group + phi
                        R[0, 0] = 1.0
                        for pt in T.serial(C - 1):
                            rrow = T.sve.load(R[pt, 0], C, dtype='float')
                            T.sve.mul(rrow, Dbh[phi, pt + 1])
                            T.sve.store(rrow, R[pt + 1, 0])
                            R[pt + 1, pt + 1] = 1.0
                        lrow = T.sve.load(R[C - 1, 0], C, dtype='float')
                        T.sve.store(lrow, LAM[pblk, pvh, 0])
                        ESacc[0] = 1.0
                        for pt in T.serial(C):
                            ESacc[0] = ESacc[0] * Dbh[phi, pt]
                            ES[pblk, pvh, pt] = ESacc[0]
                            NBEG[pblk, pvh, pt] = (
                                0.0 - Beta[pbase + pt, pvh] * ESacc[0])
                        DBLK[pblk, pvh] = ESacc[0]
                        for pt in T.serial(C):
                            bt = Beta[pbase + pt, pvh]
                            for ps in T.serial(pt + 1):
                                Ab[pt, ps] = 0.0 - bt * R[pt, ps] * KK[pt, ps]
                                W[pblk, pvh, pt, ps] = R[pt, ps] * QK[pt, ps]
                            for pz in T.serial(C - 1 - pt):
                                W[pblk, pvh, pt, pt + 1 + pz] = 0.0

                        # T = (I - A)^-1 via row recurrence
                        TINV[pblk, pvh, 0, 0] = 1.0
                        for pz in T.serial(C - 1):
                            TINV[pblk, pvh, 0, 1 + pz] = 0.0
                        for pt in T.serial(C - 1):
                            ta0 = T.sve.load(BV[pbase + pt, 0, 0], 16,
                                             dtype='float')
                            T.sve.mul(ta0, 0.0)
                            ta1 = T.sve.load(BV[pbase + pt, 0, 0], 16,
                                             dtype='float')
                            T.sve.mul(ta1, 0.0)
                            for pm in T.serial(pt + 1):
                                tv0 = T.sve.load(TINV[pblk, pvh, pm, 0], 16,
                                                 dtype='float')
                                T.sve.mul(tv0, Ab[pt + 1, pm])
                                T.sve.add(ta0, tv0)
                                tv1 = T.sve.load(TINV[pblk, pvh, pm, 16], 16,
                                                 dtype='float')
                                T.sve.mul(tv1, Ab[pt + 1, pm])
                                T.sve.add(ta1, tv1)
                            T.sve.store(ta0, TINV[pblk, pvh, pt + 1, 0])
                            T.sve.store(ta1, TINV[pblk, pvh, pt + 1, 16])
                            TINV[pblk, pvh, pt + 1, pt + 1] = 1.0
                            for pz in T.serial(C - 2 - pt):
                                TINV[pblk, pvh, pt + 1, pt + 2 + pz] = 0.0

            # ---- barrier 1: local results visible to all tasks ----
            T.sve.barrier_wait(Sync[0], num_tasks)

            # ---- Phase G: global + output (sequential, five matmuls) ----
            begin = QSL[seq].astype('int32')
            end = QSL[seq + 1].astype('int32')
            nblk = (end - begin + C - 1) // C  # ceil: tail is zero-padded

            for i in T.serial(key_dim):
                srow = T.sve.load(State[seq, h, i, v0], grain,
                                  dtype='float')
                T.sve.store(srow, S[i, 0])

            for blk in T.serial(nblk):
                base = begin + blk * C
                gblk = begin // C + blk
                dblk = DBLK[gblk, h]

                # ---- kS = K @ S (state readout GEMM) ----
                tile_kct = T.tile_mapping(KcT[gblk, qh, 0, 0], key_dim, C)
                tile_s = T.tile_mapping(S[0, 0], key_dim, grain)
                tile_ks = T.tile_mapping(KS[0, 0], C, grain)
                T.matmul(True, False, tile_kct, tile_s, tile_ks, init=True)

                # ---- b = BV + NBEG * kS ----
                for bj in T.serial(C):
                    bvv = T.sve.load(BV[base + bj, h, v0], grain,
                                     dtype='float')
                    ksv = T.sve.load(KS[bj, 0], grain, dtype='float')
                    T.sve.mul(ksv, NBEG[gblk, h, bj])
                    T.sve.add(bvv, ksv)
                    T.sve.store(bvv, Db[bj, 0])

                # ---- u = T @ b (the substitution as a matmul) ----
                tile_tinv = T.tile_mapping(TINV[gblk, h, 0, 0], C, C)
                tile_db = T.tile_mapping(Db[0, 0], C, grain)
                T.matmul(False, False, tile_tinv, tile_db, tile_ks,
                         init=True)

                # ---- E1: OF = Q @ S_in ----
                tile_qct = T.tile_mapping(QcT[gblk, qh, 0, 0], key_dim, C)
                tile_of = T.tile_mapping(OF[base, h * value_dim + v0], C, grain)
                T.matmul(True, False, tile_qct, tile_s, tile_of, init=True)

                # ---- E2a: OF *= ES (row-wise decay) ----
                for r in T.serial(C):
                    osv = T.sve.load(OF[base + r, h * value_dim + v0], grain,
                                     dtype='float')
                    T.sve.mul(osv, ES[gblk, h, r])
                    T.sve.store(osv, OF[base + r, h * value_dim + v0])

                # ---- E2b: OF += W @ u ----
                tile_w = T.tile_mapping(W[gblk, h, 0, 0], C, C)
                tile_u = T.tile_mapping(KS[0, 0], C, grain)
                T.matmul(False, False, tile_w, tile_u, tile_of, init=False)

                # ---- Lu = LAM * u (b buffer reused) ----
                for r in T.serial(C):
                    usv = T.sve.load(KS[r, 0], grain, dtype='float')
                    T.sve.mul(usv, LAM[gblk, h, r])
                    T.sve.store(usv, Db[r, 0])

                # ---- D: S = DBLK * S + K^T (LAM*u) ----
                for i in T.serial(key_dim):
                    srow = T.sve.load(S[i, 0], grain, dtype='float')
                    T.sve.mul(srow, dblk)
                    T.sve.store(srow, S[i, 0])
                tile_lu = T.tile_mapping(Db[0, 0], C, grain)
                T.matmul(False, False, tile_kct, tile_lu, tile_s, init=False)

            for i in T.serial(key_dim):
                srow = T.sve.load(S[i, 0], grain, dtype='float')
                T.sve.store(srow, State[seq, h, i, v0])

            # ---- barrier 2: OF complete before the bf16 conversion ----
            T.sve.barrier_wait(Sync[0], num_tasks)

            # ---- Phase V: striped fp32 -> bf16 (padded row -> live row) ----
            cvt_cnt = (tokens + num_tasks - 1) // num_tasks
            for p2 in T.serial(cvt_cnt):
                vtok = tid + p2 * num_tasks
                if vtok < tokens:
                    tok = TOKMAP[vtok]
                    if tok >= 0:
                        for vhh in T.serial(v_heads):
                            o_v = T.sve.load(
                                OF[vtok, vhh * value_dim], value_dim,
                                dtype='float')
                            o16 = T.sve.convert(o_v, 'bfloat16')
                            T.sve.store(o16, O[tok, vhh, 0])

    return main


def _gdn_prefill_multi_checkpoint_kernel(tokens, rows, seqs, q_heads, v_heads, key_dim,
                                        value_dim, grain):
    C = _C
    group = v_heads // q_heads
    query_scale = 1.0 / math.sqrt(key_dim)
    num_blocks = value_dim // grain
    num_tasks = seqs * v_heads * num_blocks
    maxblk = tokens // C
    num_prep = q_heads * maxblk

    @T.prim_func
    def main(
        Q: T.Tensor((tokens, q_heads, key_dim), 'bfloat16'),
        K: T.Tensor((tokens, q_heads, key_dim), 'bfloat16'),
        V: T.Tensor((tokens, v_heads, value_dim), 'bfloat16'),
        G: T.Tensor((tokens, v_heads), 'float'),
        Beta: T.Tensor((tokens, v_heads), 'float'),
        KcT: T.Tensor((maxblk, q_heads, key_dim, C), 'float'),
        QcT: T.Tensor((maxblk, q_heads, key_dim, C), 'float'),
        TINV: T.Tensor((maxblk, v_heads, C, C), 'float'),
        W: T.Tensor((maxblk, v_heads, C, C), 'float'),
        NBEG: T.Tensor((maxblk, v_heads, C), 'float'),
        ES: T.Tensor((maxblk, v_heads, C), 'float'),
        LAM: T.Tensor((maxblk, v_heads, C), 'float'),
        DBLK: T.Tensor((maxblk, v_heads), 'float'),
        BV: T.Tensor((tokens, v_heads, value_dim), 'float'),
        State: T.Tensor((seqs, v_heads, key_dim, value_dim), 'float'),
        QSL: T.Tensor((seqs + 1,), 'int32'),
        # OF is flattened across heads: T.tile_mapping takes its row stride
        # from the buffer's last dim, so a [tokens, v_heads, value_dim]
        # view with a fixed head would stride by value_dim instead of
        # v_heads*value_dim whenever v_heads > 1.
        OF: T.Tensor((tokens, v_heads * value_dim), 'float'),
        TOKMAP: T.Tensor((tokens,), 'int32'),
        O: T.Tensor((rows, v_heads, value_dim), 'bfloat16'),
        Sync: T.Tensor((2 + num_tasks,), 'int32'),
        TrackStates: T.Tensor((TRACK_CAP, v_heads, key_dim, value_dim), 'float'),
        TrackOffsets: T.Tensor((seqs + 1,), 'int32'),
        TrackTokens: T.Tensor((TRACK_CAP,), 'int32'),
    ):
        with T.Kernel(num_tasks, is_cpu=True) as tid:
            seq = tid // (v_heads * num_blocks)
            h = (tid // num_blocks) % v_heads
            cb = tid % num_blocks
            qh = h // group
            v0 = cb * grain

            KK = T.alloc_buffer([C, C], dtype='float', scope='shared')
            QK = T.alloc_buffer([C, C], dtype='float', scope='shared')
            R = T.alloc_buffer([C, C], dtype='float', scope='shared')
            Ab = T.alloc_buffer([C, C], dtype='float', scope='shared')
            Khb = T.alloc_buffer([C, key_dim], dtype='float', scope='shared')
            Qhb = T.alloc_buffer([C, key_dim], dtype='float', scope='shared')
            Dbh = T.alloc_buffer([group, C], dtype='float', scope='shared')
            ESacc = T.alloc_buffer([1], dtype='float', scope='shared')
            S = T.alloc_buffer([key_dim, grain], dtype='float',
                               scope='shared')
            KS = T.alloc_buffer([C, grain], dtype='float', scope='shared')
            Db = T.alloc_buffer([C, grain], dtype='float', scope='shared')
            track_begin = TrackOffsets[seq]
            track_end = TrackOffsets[seq + 1]

            # ---- Phase L: local (striped prep) ----
            prep_cnt = (num_prep + num_tasks - 1) // num_tasks
            for p in T.serial(prep_cnt):
                unit = tid + p * num_tasks
                if unit < num_prep:
                    pqh = unit // maxblk
                    pblk = unit % maxblk
                    pbase = pblk * C

                    # norms staged to contiguous (C, key) rows
                    for pt in T.serial(C):
                        ptoken = pbase + pt
                        k_raw = T.sve.load(K[ptoken, pqh, 0], key_dim,
                                           dtype='bfloat16')
                        ssq_k = T.sve.dot(k_raw, k_raw)
                        k_s = 1.0 / T.sqrt(ssq_k + 1e-6)
                        k_v = T.sve.convert(k_raw, 'float')
                        T.sve.mul(k_v, k_s)
                        T.sve.store(k_v, Khb[pt, 0])

                        q_raw = T.sve.load(Q[ptoken, pqh, 0], key_dim,
                                           dtype='bfloat16')
                        ssq_q = T.sve.dot(q_raw, q_raw)
                        q_s = query_scale / T.sqrt(ssq_q + 1e-6)
                        q_v = T.sve.convert(q_raw, 'float')
                        T.sve.mul(q_v, q_s)
                        T.sve.store(q_v, Qhb[pt, 0])

                        for phi in T.serial(group):
                            pvh = pqh * group + phi
                            Dbh[phi, pt] = T.exp(G[ptoken, pvh])
                            beta_val = Beta[ptoken, pvh]
                            v_raw = T.sve.load(V[ptoken, pvh, 0], value_dim,
                                               dtype='bfloat16')
                            v_v = T.sve.convert(v_raw, 'float')
                            T.sve.mul(v_v, beta_val)
                            T.sve.store(v_v, BV[ptoken, pvh, 0])

                    # per-chunk transposed blocks (key_dim x C, contiguous)
                    for pd in T.serial(key_dim):
                        for pt2 in T.serial(C):
                            KcT[pblk, pqh, pd, pt2] = Khb[pt2, pd]
                            QcT[pblk, pqh, pd, pt2] = Qhb[pt2, pd]

                    # KK = k. k^T and QK = q. k^T as matmuls
                    tile_kct = T.tile_mapping(KcT[pblk, pqh, 0, 0],
                                              key_dim, C)
                    tile_qct = T.tile_mapping(QcT[pblk, pqh, 0, 0],
                                              key_dim, C)
                    tile_kk = T.tile_mapping(KK[0, 0], C, C)
                    tile_qk = T.tile_mapping(QK[0, 0], C, C)
                    T.matmul(True, False, tile_kct, tile_kct, tile_kk,
                             init=True)
                    T.matmul(True, False, tile_qct, tile_kct, tile_qk,
                             init=True)

                    # per head: R, LAM, ES, DBLK, NBEG, A/W fills, T
                    for phi in T.serial(group):
                        pvh = pqh * group + phi
                        R[0, 0] = 1.0
                        for pt in T.serial(C - 1):
                            rrow = T.sve.load(R[pt, 0], C, dtype='float')
                            T.sve.mul(rrow, Dbh[phi, pt + 1])
                            T.sve.store(rrow, R[pt + 1, 0])
                            R[pt + 1, pt + 1] = 1.0
                        lrow = T.sve.load(R[C - 1, 0], C, dtype='float')
                        T.sve.store(lrow, LAM[pblk, pvh, 0])
                        ESacc[0] = 1.0
                        for pt in T.serial(C):
                            ESacc[0] = ESacc[0] * Dbh[phi, pt]
                            ES[pblk, pvh, pt] = ESacc[0]
                            NBEG[pblk, pvh, pt] = (
                                0.0 - Beta[pbase + pt, pvh] * ESacc[0])
                        DBLK[pblk, pvh] = ESacc[0]
                        for pt in T.serial(C):
                            bt = Beta[pbase + pt, pvh]
                            for ps in T.serial(pt + 1):
                                Ab[pt, ps] = 0.0 - bt * R[pt, ps] * KK[pt, ps]
                                W[pblk, pvh, pt, ps] = R[pt, ps] * QK[pt, ps]
                            for pz in T.serial(C - 1 - pt):
                                W[pblk, pvh, pt, pt + 1 + pz] = 0.0

                        # T = (I - A)^-1 via row recurrence
                        TINV[pblk, pvh, 0, 0] = 1.0
                        for pz in T.serial(C - 1):
                            TINV[pblk, pvh, 0, 1 + pz] = 0.0
                        for pt in T.serial(C - 1):
                            ta0 = T.sve.load(BV[pbase + pt, 0, 0], 16,
                                             dtype='float')
                            T.sve.mul(ta0, 0.0)
                            ta1 = T.sve.load(BV[pbase + pt, 0, 0], 16,
                                             dtype='float')
                            T.sve.mul(ta1, 0.0)
                            for pm in T.serial(pt + 1):
                                tv0 = T.sve.load(TINV[pblk, pvh, pm, 0], 16,
                                                 dtype='float')
                                T.sve.mul(tv0, Ab[pt + 1, pm])
                                T.sve.add(ta0, tv0)
                                tv1 = T.sve.load(TINV[pblk, pvh, pm, 16], 16,
                                                 dtype='float')
                                T.sve.mul(tv1, Ab[pt + 1, pm])
                                T.sve.add(ta1, tv1)
                            T.sve.store(ta0, TINV[pblk, pvh, pt + 1, 0])
                            T.sve.store(ta1, TINV[pblk, pvh, pt + 1, 16])
                            TINV[pblk, pvh, pt + 1, pt + 1] = 1.0
                            for pz in T.serial(C - 2 - pt):
                                TINV[pblk, pvh, pt + 1, pt + 2 + pz] = 0.0

            # ---- barrier 1: local results visible to all tasks ----
            T.sve.barrier_wait(Sync[0], num_tasks)

            # ---- Phase G: global + output (sequential, five matmuls) ----
            begin = QSL[seq].astype('int32')
            end = QSL[seq + 1].astype('int32')
            nblk = (end - begin + C - 1) // C  # ceil: tail is zero-padded

            for i in T.serial(key_dim):
                srow = T.sve.load(State[seq, h, i, v0], grain,
                                  dtype='float')
                T.sve.store(srow, S[i, 0])

            for blk in T.serial(nblk):
                base = begin + blk * C
                gblk = begin // C + blk
                dblk = DBLK[gblk, h]

                # ---- kS = K @ S (state readout GEMM) ----
                tile_kct = T.tile_mapping(KcT[gblk, qh, 0, 0], key_dim, C)
                tile_s = T.tile_mapping(S[0, 0], key_dim, grain)
                tile_ks = T.tile_mapping(KS[0, 0], C, grain)
                T.matmul(True, False, tile_kct, tile_s, tile_ks, init=True)

                # ---- b = BV + NBEG * kS ----
                for bj in T.serial(C):
                    bvv = T.sve.load(BV[base + bj, h, v0], grain,
                                     dtype='float')
                    ksv = T.sve.load(KS[bj, 0], grain, dtype='float')
                    T.sve.mul(ksv, NBEG[gblk, h, bj])
                    T.sve.add(bvv, ksv)
                    T.sve.store(bvv, Db[bj, 0])

                # ---- u = T @ b (the substitution as a matmul) ----
                tile_tinv = T.tile_mapping(TINV[gblk, h, 0, 0], C, C)
                tile_db = T.tile_mapping(Db[0, 0], C, grain)
                T.matmul(False, False, tile_tinv, tile_db, tile_ks,
                         init=True)

                # ---- E1: OF = Q @ S_in ----
                tile_qct = T.tile_mapping(QcT[gblk, qh, 0, 0], key_dim, C)
                tile_of = T.tile_mapping(OF[base, h * value_dim + v0], C, grain)
                T.matmul(True, False, tile_qct, tile_s, tile_of, init=True)

                # ---- E2a: OF *= ES (row-wise decay) ----
                for r in T.serial(C):
                    osv = T.sve.load(OF[base + r, h * value_dim + v0], grain,
                                     dtype='float')
                    T.sve.mul(osv, ES[gblk, h, r])
                    T.sve.store(osv, OF[base + r, h * value_dim + v0])

                # ---- E2b: OF += W @ u ----
                tile_w = T.tile_mapping(W[gblk, h, 0, 0], C, C)
                tile_u = T.tile_mapping(KS[0, 0], C, grain)
                T.matmul(False, False, tile_w, tile_u, tile_of, init=False)

                # ---- Lu = LAM * u (b buffer reused) ----
                for r in T.serial(C):
                    usv = T.sve.load(KS[r, 0], grain, dtype='float')
                    T.sve.mul(usv, LAM[gblk, h, r])
                    T.sve.store(usv, Db[r, 0])

                # ---- D: S = DBLK * S + K^T (LAM*u) ----
                for i in T.serial(key_dim):
                    srow = T.sve.load(S[i, 0], grain, dtype='float')
                    T.sve.mul(srow, dblk)
                    T.sve.store(srow, S[i, 0])
                tile_lu = T.tile_mapping(Db[0, 0], C, grain)
                T.matmul(False, False, tile_kct, tile_lu, tile_s, init=False)

                # Checkpoint snapshots: target t snapshots the state after the
                # chunk ending at token t, matching the native multi-track cursor
                # that captures state before processing token index t.
                for ti in T.serial(track_end - track_begin):
                    trow = track_begin + ti
                    if TrackTokens[trow] == (blk + 1) * C:
                        for si in T.serial(key_dim):
                            sv = T.sve.load(S[si, 0], grain, dtype='float')
                            T.sve.store(sv, TrackStates[trow, h, si, v0])

            for i in T.serial(key_dim):
                srow = T.sve.load(S[i, 0], grain, dtype='float')
                T.sve.store(srow, State[seq, h, i, v0])

            # ---- barrier 2: OF complete before the bf16 conversion ----
            T.sve.barrier_wait(Sync[0], num_tasks)

            # ---- Phase V: striped fp32 -> bf16 (padded row -> live row) ----
            cvt_cnt = (tokens + num_tasks - 1) // num_tasks
            for p2 in T.serial(cvt_cnt):
                vtok = tid + p2 * num_tasks
                if vtok < tokens:
                    tok = TOKMAP[vtok]
                    if tok >= 0:
                        for vhh in T.serial(v_heads):
                            o_v = T.sve.load(
                                OF[vtok, vhh * value_dim], value_dim,
                                dtype='float')
                            o16 = T.sve.convert(o_v, 'bfloat16')
                            T.sve.store(o16, O[tok, vhh, 0])

    return main


def _disk_cache_has_entry(prim, out_idx):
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
            out_idx=[out_idx],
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
def _compiled(rows, seqs, q_heads, v_heads, key_dim, value_dim, grain):
    key = (rows, seqs, q_heads, v_heads, key_dim, value_dim, grain)
    tokens = _padded_capacity(rows, seqs)
    prim = _gdn_prefill_kernel(
        tokens, rows, seqs, q_heads, v_heads, key_dim, value_dim, grain
    )
    with _key_compile_lock(key):
        cache_hit = _disk_cache_has_entry(prim, 18)
        t0 = time.perf_counter()
        kernel = tilelang.compile(prim, out_idx=[18], target='pto',
                                  pass_configs=_PASS_CONFIGS)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        # Keep the ctypes handle alive next to the kernel; replay calls its
        # raw `call` entry directly, without the cython wrapper.
        lib = getattr(kernel.adapter, "lib", None)
        if lib is None:
            lib = ctypes.CDLL(kernel.adapter.lib_generator.libpath)
        if not hasattr(lib, "call"):
            raise RuntimeError(
                "TileLang GDN prefill library has no 'call' entry"
            )
    if not cache_hit and not _precompiling:
        print(
            "[QwenPrefill] TL gdn_prefill tokens=%d seqs=%d hq=%d hv=%d "
            "dk=%d dv=%d grain=%d padded=%d compiled in %.0f ms"
            % (rows, seqs, q_heads, v_heads, key_dim, value_dim, grain,
               tokens, elapsed_ms),
            flush=True,
        )
    return kernel, lib, cache_hit, elapsed_ms


@lru_cache(maxsize=None)
def _compiled_multi_track(rows, seqs, q_heads, v_heads, key_dim, value_dim, grain):
    key = (rows, seqs, q_heads, v_heads, key_dim, value_dim, grain)
    tokens = _padded_capacity(rows, seqs)
    prim = _gdn_prefill_multi_checkpoint_kernel(
        tokens, rows, seqs, q_heads, v_heads, key_dim, value_dim, grain
    )
    with _key_compile_lock(key):
        cache_hit = _disk_cache_has_entry(prim, 18)
        t0 = time.perf_counter()
        kernel = tilelang.compile(prim, out_idx=[18], target='pto',
                                  pass_configs=_PASS_CONFIGS)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        lib = getattr(kernel.adapter, "lib", None)
        if lib is None:
            lib = ctypes.CDLL(kernel.adapter.lib_generator.libpath)
        if not hasattr(lib, "call"):
            raise RuntimeError(
                "TileLang GDN multi-checkpoint prefill library has no 'call' entry"
            )
    if not cache_hit and not _precompiling:
        print(
            "[QwenPrefill] TL gdn_prefill_multi_checkpoint tokens=%d seqs=%d "
            "hq=%d hv=%d dk=%d dv=%d grain=%d padded=%d compiled in %.0f ms"
            % (rows, seqs, q_heads, v_heads, key_dim, value_dim, grain,
               tokens, elapsed_ms),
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
    # FLA loads float rows ``grain`` at a time: the slab is a 16- or 32-element
    # SVE vector and must divide the value width.
    grain = int(grain)
    if grain not in (16, 32) or value_dim % grain:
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


def multi_track_available() -> bool:
    """Whether the loaded sgl-kernel exports the TL multi-track registry."""
    return _register_track_call is not None


def multi_shape_key(rows, sequences, q_heads, v_heads, key_dim, value_dim,
                    grain):
    return (
        int(rows),
        int(sequences),
        int(q_heads),
        int(v_heads),
        int(key_dim),
        int(value_dim),
        int(grain),
    )


def multi_shape_usable(rows, sequences, q_heads, v_heads, key_dim, value_dim,
                       grain) -> bool:
    return multi_shape_key(rows, sequences, q_heads, v_heads, key_dim,
                           value_dim, grain) not in _multi_failed


def multi_usable(q, k, v, g, beta, state, qsl, grain) -> bool:
    return _shape_key(q, k, v, g, beta, state, qsl, grain) not in _multi_failed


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


def mark_multi_failed(q, k, v, g, beta, state, qsl, grain, exc):
    """Log a failed tracking compile once; the native multi-track path serves."""
    key = _shape_key(q, k, v, g, beta, state, qsl, grain)
    if key in _multi_failed:
        return
    _multi_failed.add(key)
    print(
        "[QwenPrefill] TL gdn_prefill_multi_checkpoint tokens=%d seqs=%d "
        "hq=%d hv=%d dk=%d dv=%d grain=%d fallback to native multi-track: "
        "%s: %s"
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


def prepare_multi_track(q, k, v, g, beta, state, qsl, grain):
    """Compile this shape's tracking kernel and publish its entry."""
    _check(q, k, v, g, beta, state, qsl, grain)
    key = _shape_key(q, k, v, g, beta, state, qsl, grain)
    kernel, lib, cache_hit, elapsed_ms = _compiled_multi_track(*key)
    if key not in _registered_multi_track:
        if _register_track_call is None:
            raise RuntimeError(
                "TileLang GDN multi-checkpoint graph dispatch is not registered; "
                "rebuild sgl-kernel from sources that include "
                "qwen_tilelang_gdn_prefill.cpp"
            )
        _register_track_call(*key, ctypes.cast(lib.call, ctypes.c_void_p))
        _registered_multi_track.add(key)
    return kernel, cache_hit, elapsed_ms


def tracking_supported(qsl, track_states, track_offsets, track_tokens) -> bool:
    """Whether the eager multi-checkpoint metadata can use the tracking kernel."""
    if (
        qsl.ndim != 1
        or qsl.numel() < 2
        or qsl.dtype != torch.int32
        or track_states.ndim != 4
        or track_states.dtype != torch.float32
        or track_offsets.ndim != 1
        or track_offsets.dtype != torch.int32
        or track_tokens.ndim != 1
        or track_tokens.dtype != torch.int32
    ):
        return False
    sequences = int(qsl.numel()) - 1
    track_rows = int(track_states.shape[0])
    if track_rows <= 0 or track_rows > TRACK_CAP:
        return False
    if (
        track_offsets.numel() != sequences + 1
        or track_tokens.numel() != track_rows
        or not all(
            t.device.type == "cpu" and t.is_contiguous()
            for t in (qsl, track_states, track_offsets, track_tokens)
        )
    ):
        return False
    try:
        cu = [int(value) for value in qsl.tolist()]
        offsets = [int(value) for value in track_offsets.tolist()]
        tokens = [int(value) for value in track_tokens.tolist()]
    except Exception:
        return False
    if cu[0] != 0 or offsets[0] != 0 or offsets[-1] > track_rows:
        return False
    for seq in range(sequences):
        length = cu[seq + 1] - cu[seq]
        begin = offsets[seq]
        end = offsets[seq + 1]
        if length < 0 or begin < 0 or end < begin or end > track_rows:
            return False
        previous = 0
        for row in range(begin, end):
            target = tokens[row]
            if target < 0:
                continue
            if target <= previous or target > length:
                return False
            previous = target
            # Internal snapshots land on C=32 chunk boundaries; a final
            # target equal to the segment length is filled after the scan.
            if target != length and target % _C:
                return False
    return True


def gdn_prefill_multi_checkpoint(q, k, v, g, beta, state, qsl, track_states,
                                 track_offsets, track_tokens, grain):
    """Eager entry for the tracking kernel (multi-checkpoint snapshots)."""
    first, live = int(qsl[0]), int(qsl[-1])
    if first != 0 or live < 0 or live > q.shape[0]:
        raise RuntimeError(
            "TileLang GDN prefill invalid qsl coverage: qsl[0]=%d qsl[-1]=%d "
            "rows=%d" % (first, live, q.shape[0])
        )
    _check(q, k, v, g, beta, state, qsl, grain)
    if tuple(track_states.shape[1:]) != tuple(state.shape[1:]):
        raise RuntimeError(
            "TileLang GDN prefill tracking state shape does not match"
        )
    if not tracking_supported(
        qsl, track_states, track_offsets, track_tokens
    ):
        raise RuntimeError(
            "TileLang GDN prefill tracking metadata is not chunk-aligned or is "
            "outside the tracking capacity"
        )
    sequences = int(qsl.numel()) - 1
    v_heads, value_dim = int(v.shape[1]), int(v.shape[2])
    if not task_grid_fits(sequences, v_heads, value_dim, grain):
        raise RuntimeError(
            "TileLang GDN prefill tracking task grid exceeds the KuPL worker pool"
        )
    kernel, _, _ = prepare_multi_track(q, k, v, g, beta, state, qsl, grain)
    qp, kp, vp, gp, betap, qslp, tokmap = _pack_padded(
        q, k, v, g, beta, qsl
    )
    rows, q_heads, key_dim = (int(s) for s in q.shape)
    capacity = _padded_capacity(rows, sequences)
    maxblk = capacity // _C
    kct = torch.empty((maxblk, q_heads, key_dim, _C), dtype=torch.float32)
    qct = torch.empty_like(kct)
    tinv = torch.empty((maxblk, v_heads, _C, _C), dtype=torch.float32)
    w = torch.empty_like(tinv)
    nbeg = torch.empty((maxblk, v_heads, _C), dtype=torch.float32)
    es = torch.empty_like(nbeg)
    lam = torch.empty_like(nbeg)
    dblk = torch.empty((maxblk, v_heads), dtype=torch.float32)
    bv = torch.empty((capacity, v_heads, value_dim), dtype=torch.float32)
    of = torch.empty((capacity, v_heads * value_dim), dtype=torch.float32)
    n = int(track_states.shape[0])
    track_pad = torch.zeros(
        (TRACK_CAP,) + tuple(track_states.shape[1:]),
        dtype=torch.float32,
    )
    track_pad[:n] = track_states
    tokens_pad = torch.full((TRACK_CAP,), -1, dtype=torch.int32)
    tokens_pad[:n] = track_tokens
    track_offsets = track_offsets.contiguous()
    num_tasks = sequences * v_heads * (value_dim // grain)
    sync = torch.zeros((2 + num_tasks,), dtype=torch.int32)
    output = kernel(
        qp, kp, vp, gp, betap,
        kct, qct, tinv, w, nbeg, es, lam, dblk, bv,
        state, qslp, of, tokmap, sync,
        track_pad, track_offsets, tokens_pad,
    )
    # Targets equal to the segment length are not reached by the chunk loop.
    lengths = [int(value) for value in (qsl[1:] - qsl[:-1]).tolist()]
    offsets = [int(value) for value in track_offsets.tolist()]
    tokens = [int(value) for value in track_tokens.tolist()]
    for seq in range(sequences):
        for row in range(offsets[seq], offsets[seq + 1]):
            if tokens[row] == lengths[seq]:
                track_pad[row].copy_(state[seq])
    track_states.copy_(track_pad[:n])
    if live < output.shape[0]:
        output[live:].zero_()
    return output


def _flatten_prefill_operands(q, k, v, g, beta):
    rows = int(q.shape[1])
    v_heads = int(v.shape[2])
    value_dim = int(v.shape[3])
    q3 = q.reshape(rows, q.shape[2], q.shape[3])
    k3 = k.reshape(rows, k.shape[2], k.shape[3])
    v3 = v.reshape(rows, v_heads, value_dim)
    g2 = g.reshape(rows, v_heads)
    beta2 = beta.reshape(rows, v_heads)
    return q3, k3, v3, g2, beta2, rows, v_heads, value_dim


def run_graph_prefill(q, k, v, g, beta, state, qsl, profile_name=""):
    """Graph-op entry for the normal FLA prefill; ``None`` means native C++."""
    grain = grain_for(v.shape[3])
    if grain <= 0:
        return None
    q3, k3, v3, g2, beta2, rows, v_heads, value_dim = (
        _flatten_prefill_operands(q, k, v, g, beta)
    )
    if not supported(q3, k3, v3, g2, beta2, state, qsl, grain):
        return None
    if not usable(q3, k3, v3, g2, beta2, state, qsl, grain):
        return None
    if not task_grid_fits(
        int(qsl.numel()) - 1, v_heads, value_dim, grain
    ):
        return None
    try:
        # Compiling must not leak its own torch calls into the captured graph.
        with torch._C._DisableTorchDispatch():
            prepare(q3, k3, v3, g2, beta2, state, qsl, grain)
    except Exception as exc:
        mark_failed(q3, k3, v3, g2, beta2, state, qsl, grain, exc)
        return None
    from sglang.srt.graph import ops

    output = ops.qwen_gdn_prefill_tilelang(
        q3, k3, v3, g2, beta2, state, qsl, grain,
        profile_name=profile_name,
    )
    if isinstance(output, tuple):
        output = output[0]
    return output.reshape(1, rows, v_heads, value_dim)


def _multi_checkpoint_ready(q3, k3, v3, g2, beta2, state, qsl,
                            track_states, grain):
    if not supported(q3, k3, v3, g2, beta2, state, qsl, grain):
        return False
    if track_states.shape[0] > TRACK_CAP:
        return False
    if not task_grid_fits(
        int(qsl.numel()) - 1, int(v3.shape[1]), int(v3.shape[2]), grain
    ):
        return False
    if not multi_track_available():
        return False
    if not multi_usable(q3, k3, v3, g2, beta2, state, qsl, grain):
        return False
    try:
        with torch._C._DisableTorchDispatch():
            prepare_multi_track(
                q3, k3, v3, g2, beta2, state, qsl, grain
            )
    except Exception as exc:
        mark_multi_failed(q3, k3, v3, g2, beta2, state, qsl, grain, exc)
        return False
    return True


def prepare_graph_multi_checkpoint(q, k, v, g, beta, state, qsl, track_states):
    """Prepare the tracking kernel used by the graph multi-checkpoint op."""
    grain = grain_for(v.shape[3])
    if grain <= 0:
        return False
    q3, k3, v3, g2, beta2, _, _, _ = _flatten_prefill_operands(
        q, k, v, g, beta
    )
    return _multi_checkpoint_ready(
        q3, k3, v3, g2, beta2, state, qsl, track_states, grain
    )


def run_eager_multi_checkpoint(
    q, k, v, g, beta, state, qsl, track_states, track_offsets,
    track_tokens,
):
    """Eager TL multi-checkpoint recurrence; ``None`` means native fallback."""
    grain = grain_for(v.shape[3])
    if grain <= 0:
        return None
    q3, k3, v3, g2, beta2, rows, v_heads, value_dim = (
        _flatten_prefill_operands(q, k, v, g, beta)
    )
    if not supported(q3, k3, v3, g2, beta2, state, qsl, grain):
        return None
    if track_states.shape[0] > TRACK_CAP:
        return None
    if not tracking_supported(
        qsl, track_states, track_offsets, track_tokens
    ):
        return None
    if not _multi_checkpoint_ready(
        q3, k3, v3, g2, beta2, state, qsl, track_states, grain
    ):
        return None
    output = gdn_prefill_multi_checkpoint(
        q3, k3, v3, g2, beta2, state, qsl,
        track_states, track_offsets, track_tokens, grain,
    )
    return output.reshape(1, rows, v_heads, value_dim)


def _pack_padded(q, k, v, g, beta, qsl):
    """Build the C-aligned zero-padded inputs, ``QSLp`` and ``TOKMAP``."""
    rows, q_heads, key_dim = (int(s) for s in q.shape)
    v_heads, value_dim = int(v.shape[1]), int(v.shape[2])
    sequences = int(qsl.numel()) - 1
    tokens = _padded_capacity(rows, sequences)
    qp = torch.zeros((tokens, q_heads, key_dim), dtype=torch.bfloat16)
    kp = torch.zeros_like(qp)
    vp = torch.zeros((tokens, v_heads, value_dim), dtype=torch.bfloat16)
    gp = torch.zeros((tokens, v_heads), dtype=torch.float32)
    betap = torch.zeros_like(gp)
    qslp = torch.zeros((sequences + 1,), dtype=torch.int32)
    tokmap = torch.full((tokens,), -1, dtype=torch.int32)

    bounds = [int(value) for value in qsl.tolist()]
    dst = 0
    for seq in range(sequences):
        lo, hi = bounds[seq], bounds[seq + 1]
        if lo < 0 or hi < lo or hi > rows:
            raise RuntimeError(
                "TileLang GDN prefill invalid qsl segment: "
                "qsl[%d]=%d qsl[%d]=%d rows=%d"
                % (seq, lo, seq + 1, hi, rows)
            )
        seg = hi - lo
        if seg:
            qp[dst:dst + seg] = q[lo:hi]
            kp[dst:dst + seg] = k[lo:hi]
            vp[dst:dst + seg] = v[lo:hi]
            gp[dst:dst + seg] = g[lo:hi]
            betap[dst:dst + seg] = beta[lo:hi]
            tokmap[dst:dst + seg] = torch.arange(
                lo, hi, dtype=torch.int32
            )
        dst += ((seg + _C - 1) // _C) * _C
        qslp[seq + 1] = dst
    if dst > tokens:
        raise RuntimeError(
            "TileLang GDN prefill padded rows %d exceed compiled capacity %d"
            % (dst, tokens)
        )
    return qp, kp, vp, gp, betap, qslp, tokmap


def gdn_prefill(q, k, v, g, beta, state, qsl, grain):
    """Eager entry: compile/register this shape and run the FLA kernel."""
    first, live = int(qsl[0]), int(qsl[-1])
    if first != 0 or live < 0 or live > q.shape[0]:
        raise RuntimeError(
            "TileLang GDN prefill invalid qsl coverage: qsl[0]=%d qsl[-1]=%d "
            "rows=%d" % (first, live, q.shape[0])
        )
    kernel, _, _ = prepare(q, k, v, g, beta, state, qsl, grain)
    qp, kp, vp, gp, betap, qslp, tokmap = _pack_padded(q, k, v, g, beta, qsl)
    rows, q_heads, key_dim = (int(s) for s in q.shape)
    v_heads, value_dim = int(v.shape[1]), int(v.shape[2])
    sequences = int(qsl.numel()) - 1
    capacity = _padded_capacity(rows, sequences)
    maxblk = capacity // _C
    kct = torch.empty((maxblk, q_heads, key_dim, _C), dtype=torch.float32)
    qct = torch.empty_like(kct)
    tinv = torch.empty((maxblk, v_heads, _C, _C), dtype=torch.float32)
    w = torch.empty_like(tinv)
    nbeg = torch.empty((maxblk, v_heads, _C), dtype=torch.float32)
    es = torch.empty_like(nbeg)
    lam = torch.empty_like(nbeg)
    dblk = torch.empty((maxblk, v_heads), dtype=torch.float32)
    bv = torch.empty((capacity, v_heads, value_dim), dtype=torch.float32)
    of = torch.empty((capacity, v_heads * value_dim), dtype=torch.float32)
    num_tasks = sequences * v_heads * (value_dim // grain)
    sync = torch.zeros((2 + num_tasks,), dtype=torch.int32)
    output = kernel(
        qp, kp, vp, gp, betap,
        kct, qct, tinv, w, nbeg, es, lam, dblk, bv,
        state, qslp, of, tokmap, sync,
    )
    if live < output.shape[0]:
        output[live:].zero_()
    return output


def scratch_shapes(rows, sequences, q_heads, v_heads, key_dim, value_dim):
    """Scratch outputs appended to a multi-checkpoint graph op (without O)."""
    rows = int(rows)
    sequences = int(sequences)
    tokens = _padded_capacity(rows, sequences)
    maxblk = tokens // _C
    C = _C
    # Order matches the C++ replay helpers: padded inputs, then workspaces.
    return [
        ((tokens, q_heads, key_dim), torch.bfloat16),        # Qp
        ((tokens, q_heads, key_dim), torch.bfloat16),        # Kp
        ((tokens, v_heads, value_dim), torch.bfloat16),      # Vp
        ((tokens, v_heads), torch.float32),                  # Gp
        ((tokens, v_heads), torch.float32),                  # Betap
        ((sequences + 1,), torch.int32),                     # QSLp
        ((tokens,), torch.int32),                            # TOKMAP
        ((maxblk, q_heads, key_dim, C), torch.float32),      # KcT
        ((maxblk, q_heads, key_dim, C), torch.float32),      # QcT
        ((maxblk, v_heads, C, C), torch.float32),            # TINV
        ((maxblk, v_heads, C, C), torch.float32),            # W
        ((maxblk, v_heads, C), torch.float32),               # NBEG
        ((maxblk, v_heads, C), torch.float32),               # ES
        ((maxblk, v_heads, C), torch.float32),               # LAM
        ((maxblk, v_heads), torch.float32),                  # DBLK
        ((tokens, v_heads, value_dim), torch.float32),       # BV
        ((tokens, v_heads * value_dim), torch.float32),      # OF (flat tile)
    ]


def _shape(q, k, v, g, beta, state, qsl, grain):
    if not supported(q, k, v, g, beta, state, qsl, grain):
        raise ValueError("unsupported TileLang GDN prefill geometry")
    rows, q_heads, key_dim = (int(s) for s in q.shape)
    v_heads, value_dim = int(v.shape[1]), int(v.shape[2])
    sequences = int(qsl.numel()) - 1
    # Order matches the replay dispatch: O, padded inputs, then workspaces.
    return [((rows, v_heads, value_dim), torch.bfloat16)] + scratch_shapes(
        rows, sequences, q_heads, v_heads, key_dim, value_dim
    )


def register_tilelang_prefill(bridge, register_dispatch):
    """Register the graph op and its C++ replay dispatch into common_ops."""
    global _bridge, _register_call, _register_track_call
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
    # The multi-track registry is optional for compatibility with an
    # sgl-kernel built before TL multi-checkpoint support.  If absent, the
    # normal TL prefill path still works and multi-checkpoint stays native.
    register_track = getattr(
        bridge, "qwen_tilelang_register_gdn_prefill_multi_track", None
    )
    if register_track is not None:
        register_track.argtypes = [ctypes.c_int64] * 7 + [ctypes.c_void_p]
        register_track.restype = None
    _register_track_call = register_track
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
    """``(rows, seqs)`` compile keys reachable with this deployment.

    ``rows`` is the padded tensor row count (the FLA kernel is compiled for the
    C=32 per-sequence capacity derived from these rows and ``seqs``) and
    ``seqs`` is the EXTEND batch size.  A bucket narrower than ``max_seqs`` can
    only carry that many requests, hence the triangular prune.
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


def _precompile_shapes(shapes, geometry, jobs, cpus, multi_track=False):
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
            if multi_track:
                try:
                    _, track_hit, _ = prepare_multi_track(
                        q[:tokens], k[:tokens], v[:tokens],
                        g[:tokens], beta[:tokens],
                        state[:seqs], qsl[:seqs + 1], grain,
                    )
                    cache_hit = cache_hit and track_hit
                except Exception as exc:
                    mark_multi_failed(
                        q[:tokens], k[:tokens], v[:tokens],
                        g[:tokens], beta[:tokens],
                        state[:seqs], qsl[:seqs + 1], grain, exc,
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
    grain = grain_for(dv)
    if hq <= 0 or hv % hq or grain <= 0 or dv % grain:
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
    # The single-kernel FLA path has blocking barriers: only launches whose
    # task grid fits the KuPL worker pool are selected (the rest fall back to
    # C++ in the backend).  Do not precompile unreachable seq counts.
    workers = int(os.environ.get("KUPL_EXECUTOR_COUNT", "32"))
    if os.environ.get("TL_KUPL_ASYNC_LAUNCH", "0").lower() in ("1", "true"):
        workers -= 1
    max_seqs = min(
        max_seqs, max(1, workers // (hv * (dv // grain)))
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
    multi_track = bool(
        getattr(server_args, "enable_mamba_extra_buffer", lambda: False)()
        and getattr(server_args, "mamba_checkpoint_stride_pages", None) is not None
    )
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
            "jobs=%d affinity_cpus=%s machine_cpus=%d padding=%s tokens=%s "
            "multi_track=%s"
            % (
                int(getattr(runner, "tp_rank", 0)), rin_in_node, chunk,
                max_seqs, len(shapes), hq, hv, dk, dv, grain, jobs,
                affinity_summary(), machine_cpu_count(),
                "on" if pad_on else "off", token_desc, multi_track,
            ),
            flush=True,
        )

    tp_group = get_tp_group()
    failure = None
    if rin_in_node == 0:
        try:
            failures = _precompile_shapes(
                shapes, (hq, hv, dk, dv, grain), jobs, cpus,
                multi_track=multi_track,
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
