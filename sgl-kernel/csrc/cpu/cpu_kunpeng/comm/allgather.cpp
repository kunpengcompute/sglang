/*
 * Copyright 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================
 */

#include <ATen/ATen.h>
#include <torch/all.h>
#include <torch/library.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <arm_bf16.h>
#include <arm_sve.h>

#include "sgl_kernel_ops.h"
#include "kunpeng_comm.h"
#include "../memory/kunpeng_shm.h"
#include <kutacc.h>

#ifndef SGLANG_KUTACC_HAS_FULL_ALLGATHER
#define SGLANG_KUTACC_HAS_FULL_ALLGATHER 1
#endif

#ifndef SGLANG_KUTACC_HAS_SHM_ALLGATHER
#define SGLANG_KUTACC_HAS_SHM_ALLGATHER 1
#endif

static kutacc::shm_allgather_request_h g_ag_request = nullptr;        // comm16
static kutacc::shm_allgather_request_h g_ag_request_comm8 = nullptr;  // comm8
static bool g_ag_initialized = false;
static int intra_node_rank;
static int intra_node_size;

// Fixed pre-allocated SHM buffers for shm_batched_allgather_kunpeng's eager
// fallback.  Key insight: they are NOT keyed by dim (unlike a cache), so a
// dynamically varying (batch, dim) reuses the same pre-sized region instead of
// lazily carving pool memory at run time (which OOMs once the static graph has
// claimed the pool).
static at::Tensor g_batch_ag_send;
static at::Tensor g_batch_ag_recv;
static int64_t g_batch_ag_send_cap = 0;  // in elements
static int64_t g_batch_ag_recv_cap = 0;  // in elements
static bool g_batch_ag_initialized = false;

void shm_allgather_init_kunpeng()
{
    TORCH_CHECK(is_shm_initialized(), "shm_allgather_init_kunpeng called before shm_pool_create_kunpeng");

    if (g_ag_initialized) return;

    intra_node_rank = get_intra_node_rank();
    intra_node_size = get_intra_node_size();

    kutacc::shm_allgather_request_create(intra_node_rank, intra_node_size, g_ag_request);
    kutacc::shm_allgather_request_init(kupl_win_intra_die, kupl_win_intra_socket, kupl_win_intra_node, g_ag_request);

    // comm8 request: rank within the socket (0..7), comm_size = 8
    int comm8_rank = intra_node_rank % 8;
    kutacc::shm_allgather_request_create(comm8_rank, 8, g_ag_request_comm8);
    kutacc::shm_allgather_request_init(kupl_win_intra_die, kupl_win_intra_socket, kupl_win_intra_node,
                                       g_ag_request_comm8);

    g_ag_initialized = true;
    std::cout << "[KuTACC] AllGather initialized, rank=" << intra_node_rank << ", size=" << intra_node_size
              << std::endl;
}

/**
 * Pre-allocate FIXED SHM buffers for shm_batched_allgather_kunpeng's eager
 * fallback.
 *
 * Must be called BEFORE the static graph captures the rest of the SHM pool,
 * otherwise the eager fallback's lazy allocation hits "Not enough shared
 * memory" once the pool is fully claimed.  Unlike a dim-keyed cache, these two
 * buffers (send + receive) are reused by ANY (batch, dim) within capacity,
 * because the varying runtime dim is NOT part of a lookup key -- the eager path
 * just memcpys into the pre-sized region.  This is what makes a dynamically
 * varying batch dimension safe.
 *
 * @param send_cap  Send buffer capacity in elements (single-row dim width).
 *                  Should cover the largest per-step hidden shard
 *                  (>= batch-token cap / comm_size * hidden).
 */
void shm_batched_allgather_init_kunpeng(int64_t send_cap)
{
    TORCH_CHECK(is_shm_initialized(),
                "shm_batched_allgather_init_kunpeng called before shm_pool_create_kunpeng");
    if (g_batch_ag_initialized) return;
    TORCH_CHECK(send_cap > 0,
                "shm_batched_allgather_init_kunpeng: send_cap must be positive, got ", send_cap);

    int64_t ws = get_intra_node_size();
    g_batch_ag_send_cap = send_cap;
    g_batch_ag_recv_cap = send_cap * ws;

    // Both tensors are 1D; the run-time (batch, dim) view slices the leading
    // batch*dim / batch*dim*ws contiguous elements out of them.
    g_batch_ag_send = create_shm_tensor_kunpeng(at::kBFloat16, {g_batch_ag_send_cap});
    g_batch_ag_recv = create_shm_tensor_kunpeng(at::kBFloat16, {g_batch_ag_recv_cap});
    g_batch_ag_initialized = true;

    std::cout << "[KuTACC] Batched AllGather fixed SHM preallocated: send_cap="
              << g_batch_ag_send_cap << " recv_cap=" << g_batch_ag_recv_cap << std::endl;
}

/**
 * Perform batched shared memory allgather.
 *
 * Copy in, allgather, and copy out are all done inside C++.
 * SHM send/recv buffers are cached by dim and sized by batch (see get_or_create_shm_tensor).
 *
 * @param input      2D regular tensor [batch, dim] (bfloat16).
 * @param output     2D regular tensor [batch, dim * comm_size] (bfloat16).
 * @param comm_size  Communication group size (8 or 16).
 */
void shm_batched_allgather_kunpeng(at::Tensor input, at::Tensor output, int64_t comm_size)
{
    TORCH_CHECK(g_ag_initialized, "shm_batched_allgather_kunpeng called before shm_allgather_init_kunpeng");
    TORCH_CHECK(comm_size == 8 || comm_size == 16, "comm_size must be 8 or 16, got ", comm_size);

    int64_t batch = input.size(0);
    int64_t dim = input.size(1);

    if (batch == 0) return;

    size_t send_total_bytes = static_cast<size_t>(input.numel()) * sizeof(bfloat16_t);
    size_t recv_total_bytes = static_cast<size_t>(output.numel()) * sizeof(bfloat16_t);

    // If both input and output already live in shared memory (e.g. graph SHM pool),
    // use them directly as send/recv buffers: no copy in/out, no temp buffer.
    bool shm_path = is_shm_tensor(input) && is_shm_tensor(output);
    at::Tensor sendbuf_tensor, recvbuf_tensor;
    void *sendbuf;
    void *recvbuf;

    if (shm_path) {
        sendbuf = input.data_ptr();
        recvbuf = output.data_ptr();
    } else {
        // Prefer the fixed pre-allocated SHM buffers whenever this (batch, dim)
        // fits: avoids lazily carving more pool memory at run time (which OOMs
        // once the static graph has claimed the pool), and works for any
        // varying batch dimension.  Fall back to the legacy dim-keyed cache for
        // an oversized request.
        if (g_batch_ag_initialized &&
            input.numel() <= static_cast<size_t>(g_batch_ag_send_cap) &&
            output.numel() <= static_cast<size_t>(g_batch_ag_recv_cap)) {
            sendbuf = g_batch_ag_send.data_ptr();
            recvbuf = g_batch_ag_recv.data_ptr();
            std::memcpy(sendbuf, input.data_ptr(), send_total_bytes);
        } else if (!g_batch_ag_initialized) {
            // Not pre-allocated (e.g. unit tests): keep the legacy dim-keyed cache.
            sendbuf_tensor = get_or_create_shm_tensor(dim, batch);
            recvbuf_tensor = get_or_create_shm_tensor(dim * comm_size, batch);
            sendbuf = sendbuf_tensor.data_ptr();
            recvbuf = recvbuf_tensor.data_ptr();
            std::memcpy(sendbuf, input.data_ptr(), send_total_bytes);
        } else {
            // Fixed buffers exist but this (batch, dim) exceeds them.  Fail
            // loudly with the actual sizes so the cap can be raised, instead of
            // lazily carving pool memory at run time (which crashes with a
            // cryptic OOM once the static graph has claimed the pool).
            TORCH_CHECK(false,
                        "shm_batched_allgather_kunpeng exceeds pre-allocated SHM cap: send ",
                        input.numel(), " > ", g_batch_ag_send_cap, " or recv ",
                        output.numel(), " > ", g_batch_ag_recv_cap,
                        ". Raise SGLANG_KUNPENG_PP_ALLGATHER_MAX_DIM and repackage.");
        }
    }

    // build remote peer pointers for sendbuf and recvbuf
    int64_t comm_rank = (comm_size == 8) ? (intra_node_rank % 8) : intra_node_rank;
    int64_t comm_start = intra_node_rank - comm_rank;

    uint8_t *remote_sendbuf[comm_size];
    uint8_t *remote_recvbuf[comm_size];
    for (int64_t i = 0; i < comm_size; ++i) {
        get_peer_shm_baseptr(comm_start + i, sendbuf, reinterpret_cast<void **>(&remote_sendbuf[i]));
        get_peer_shm_baseptr(comm_start + i, recvbuf, reinterpret_cast<void **>(&remote_recvbuf[i]));
    }

    // ensure all peers have finished copying their input into SHM before allgather reads them
    kupl_shm_fence(kupl_win_intra_node);

    // batch allgather in-place on SHM buffers
    kutacc::shm_allgather_request_h request = (comm_size == 8) ? g_ag_request_comm8 : g_ag_request;
    // Replicated Qwen4 rows. Preserve [row][rank][column] order,
    // with disjoint vector ranges even when the logical batch is one.
    static const bool q4_enabled = [] {
        const char* v = std::getenv("SGLANG_KUNPENG_QWEN4");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (q4_enabled && shm_path && comm_size == 16 && intra_node_size == 16
        && kutacc::get_thread_num() == 32 && input.is_contiguous() && output.is_contiguous()
        && ((batch == 1 && dim == 262144))) {
        constexpr int group = 8;
        const int first = (comm_rank / group) * group;
        const int64_t per_worker = batch * dim / 32;
        auto** sends = remote_sendbuf;
        auto** recvs = remote_recvbuf;
        kutacc::parallel_for(0, 32, 1, [&](int64_t lo, int64_t hi) {
            for (int64_t offset = lo * per_worker; offset < hi * per_worker; ) {
                const int64_t row = offset / dim;
                const int64_t stop = std::min(hi * per_worker, (row + 1) * dim);
                const auto mask = svwhilelt_b16(uint64_t(offset), uint64_t(stop));
                for (int peer = comm_rank % group; peer < 16; peer += group) {
                    const auto* src = reinterpret_cast<const uint16_t*>(sends[peer]);
                    auto value = svld1_u16(mask, src + offset);
                    for (int d = first; d < first + group; ++d) {
                        auto* dst = reinterpret_cast<uint16_t*>(recvs[d]);
                        svst1_u16(mask, dst + (row * 16 + peer) * dim + offset % dim, value);
                    }
                }
                offset = std::min(stop, offset + int64_t(svcnth()));
            }
        });
        kupl_shm_fence(kupl_win_intra_node);
        return;
    }
    kutacc::shm_batch_allgather(batch, sendbuf, dim, recvbuf, dim * comm_size, kutacc::SHM_DATATYPE_BFLOAT16,
                                remote_sendbuf, remote_recvbuf, 0, request, false, false);

    // copy out: SHM recvbuf -> user output (only for the eager fallback path)
    if (!shm_path)
        std::memcpy(output.data_ptr(), recvbuf, recv_total_bytes);
}

void shm_dual_allgather_kunpeng(at::Tensor src0_tensor, at::Tensor dst0_tensor, at::Tensor src1_tensor,
                                at::Tensor dst1_tensor)
{
    TORCH_CHECK(g_ag_initialized, "shm_dual_allgather_kunpeng called before shm_allgather_init_kunpeng");

    void *src0 = src0_tensor.data_ptr();
    int64_t src0_size = src0_tensor.nbytes();
    void *dst0 = dst0_tensor.data_ptr();

    void *src1 = src1_tensor.data_ptr();
    int64_t src1_size = src1_tensor.nbytes();
    void *dst1 = dst1_tensor.data_ptr();

    void *remote_buffers0[intra_node_size];
    void *remote_buffers1[intra_node_size];

    for (int i = 0; i < intra_node_size; ++i) {
        get_peer_shm_baseptr(i, dst0, &remote_buffers0[i]);
        get_peer_shm_baseptr(i, dst1, &remote_buffers1[i]);
    }

    auto barrier = []() { kupl_shm_fence(kupl_win_intra_node); };

    kutacc::shm_dual_allgather(src0, src0_size, dst0, src0_size, src1, src1_size, dst1, src1_size, remote_buffers0,
                               remote_buffers1, kutacc::SHM_DATATYPE_UINT8, barrier, g_ag_request);
}

// ── shm_allgather ────────────────────────────────────────────────────────
// kutacc::shm_allgather (one-phase mirror-pair write dissemination) wrapper.
// Dtype-generic: raw bytes.
//
// SHM path (graph capture/replay): both storages are SHM, so the kernel
// gathers directly between peer buffers -- zero extra copies. Replay keeps
// the ranks in lockstep, which the remote-write dissemination requires.
//
// Eager fallback: pull-based peer gather through the dim-keyed send cache.
// Peers' send blocks are read and only the LOCAL output is written: no
// receive-side SHM buffer is carved (the pool is fully claimed once the
// static graph is captured, so a lazy recv allocation OOMs -- and it is
// 8x the send width), and eager ranks are not lockstep, so remote writes
// into a shared receive buffer are unsafe.
// `rows` limits the gather to the FIRST rows rows of every rank (the real rows
// of the distributed radix selection; the padded tail is not transferred). The
// gathered layout stays rank-major with `rows` rows per rank, so the consumer
// indexes rank r's block at r * rows.
static void shm_allgather_impl(const at::Tensor &input, const at::Tensor &output, int64_t rows)
{
    TORCH_CHECK(g_ag_initialized, "shm_allgather_kunpeng called before shm_allgather_init_kunpeng");
    TORCH_CHECK(input.is_contiguous() && output.is_contiguous(),
                "shm_allgather_kunpeng requires contiguous tensors");
    TORCH_CHECK(output.scalar_type() == input.scalar_type(),
                "shm_allgather_kunpeng: dtype mismatch ", input.scalar_type(),
                " vs ", output.scalar_type());
    TORCH_CHECK(input.dim() >= 1 && input.dim() == output.dim(),
                "shm_allgather_kunpeng: rank mismatch ", input.dim(),
                " vs ", output.dim());

    const int64_t local_batch = input.size(0);
    TORCH_CHECK(local_batch > 0 && output.size(0) % local_batch == 0,
                "shm_allgather_kunpeng: output rows ", output.size(0),
                " not a multiple of input rows ", local_batch);
    TORCH_CHECK(rows >= 0 && rows <= local_batch, "shm_allgather_kunpeng: rows ", rows,
                " outside [0, ", local_batch, "]");
    const int64_t comm_size = output.size(0) / local_batch;
    TORCH_CHECK(comm_size == intra_node_size,
                "shm_allgather_kunpeng: comm_size ", comm_size,
                " != intra_node_size ", intra_node_size,
                " (sub-group gathers unsupported: layout is intra-node rank-major)");

    const int64_t row_bytes =
        input.numel() / local_batch * input.element_size();
    const size_t block_bytes = static_cast<size_t>(rows) * static_cast<size_t>(row_bytes);
    if (block_bytes == 0) return;

    if (is_shm_tensor(input) && is_shm_tensor(output)) {
#if SGLANG_KUTACC_HAS_SHM_ALLGATHER
        uint8_t *sendbuf = reinterpret_cast<uint8_t *>(input.data_ptr());
        uint8_t *recvbuf = reinterpret_cast<uint8_t *>(output.data_ptr());

        // peer translations: remote_sendbuf[i] is peer i's send block (read by
        // the kernel from the mirror peer), remote_recvbuf[i] is peer i's
        // receive buffer (this rank's writes land in the peer's dst slot).
        void *remote_sendbuf[intra_node_size];
        void *remote_recvbuf[intra_node_size];
        for (int i = 0; i < intra_node_size; ++i) {
            get_peer_shm_baseptr(i, sendbuf, &remote_sendbuf[i]);
            get_peer_shm_baseptr(i, recvbuf, &remote_recvbuf[i]);
        }

        auto barrier = []() { kupl_shm_fence(kupl_win_intra_node); };

        kutacc::shm_allgather(sendbuf, static_cast<int64_t>(block_bytes),
                              recvbuf, static_cast<int64_t>(block_bytes) * comm_size,
                              remote_sendbuf, remote_recvbuf,
                              kutacc::SHM_DATATYPE_UINT8, barrier, g_ag_request);
#else
        TORCH_CHECK(false, "This KuTACC build does not provide kutacc::shm_allgather; install a matching KuTACC release to use shm_allgather_kunpeng");
#endif
        return;
    }

    // Eager fallback: copy the local block into an SHM send buffer, then
    // pull the peers' blocks into the local output. The cached buffers are
    // bf16 ([rows, width] elements), so the row width must be requested in
    // 2-byte units; wider dtypes (fp32 per-token quant scales) then gather
    // as raw bytes like every other dtype.
    const int64_t width_2b = (row_bytes + 1) / 2;  // row width in 2-byte units
    at::Tensor send_tensor = get_or_create_shm_tensor(width_2b, local_batch);
    TORCH_CHECK(static_cast<int64_t>(block_bytes) <=
                    send_tensor.numel() * send_tensor.element_size(),
                "shm_allgather_kunpeng: SHM buffer too small for ",
                block_bytes, " bytes");
    std::memcpy(send_tensor.data_ptr(), input.data_ptr(), block_bytes);
    uint8_t *in = reinterpret_cast<uint8_t *>(send_tensor.data_ptr());

    // peer r's send block via KUPL translation (symmetric pool layout)
    uint8_t *peer_in[intra_node_size];
    for (int i = 0; i < intra_node_size; ++i) {
        get_peer_shm_baseptr(i, in, reinterpret_cast<void **>(&peer_in[i]));
    }

    // all producer writes to the send buffers visible before reads
    kupl_shm_fence(kupl_win_intra_node);

    const int my_rank = intra_node_rank;
    uint8_t *out = reinterpret_cast<uint8_t *>(output.data_ptr());
    kutacc::parallel_for(0, intra_node_size, 1, [&](int64_t start, int64_t end) {
        for (int64_t r = start; r < end; ++r) {
            const uint8_t *src = (r == my_rank) ? in : peer_in[r];
            std::memcpy(out + r * block_bytes, src, block_bytes);
        }
    });

    // all reads done before any producer overwrites the send buffers
    kupl_shm_fence(kupl_win_intra_node);
}

void shm_allgather_kunpeng(at::Tensor input, at::Tensor output)
{
    shm_allgather_impl(input, output, input.size(0));
}

// Row-limited all-gather of the distributed radix selection's round
// histograms: only the first `rows[0]` rows of every rank are transferred (the
// padded rows carry nothing), and the gathered layout is rank-major with
// `rows[0]` rows per rank.
void shm_allgather_rows_kunpeng(at::Tensor input, at::Tensor output, at::Tensor rows)
{
    TORCH_CHECK(rows.dim() == 1 && rows.scalar_type() == at::kInt && rows.numel() >= 1,
                "shm_allgather_rows_kunpeng: rows must be a non-empty 1D int32 tensor");
    shm_allgather_impl(input, output, rows.data_ptr<int32_t>()[0]);
}

// Conditional all-gather for the distributed radix selection (see
// attention/indexer_radix_select.cpp). The flag tensor is written by
// indexer_radix_select_kunpeng from the all-gathered histograms, so EVERY rank
// holds the same value and takes the same branch: a round nobody needs costs
// one flag read and leaves both buffers untouched. A mismatch would desync the
// collective, hence the debug-only cross-check in the selection op.
void shm_allgather_if_kunpeng(at::Tensor input, at::Tensor output, at::Tensor flag, at::Tensor rows)
{
    TORCH_CHECK(flag.dim() == 1 && flag.scalar_type() == at::kInt && flag.numel() >= 1,
                "shm_allgather_if_kunpeng: flag must be a non-empty 1D int32 tensor");
    if (flag.data_ptr<int32_t>()[0] == 0) {
        return;
    }
    shm_allgather_rows_kunpeng(input, output, rows);
}

void shm_allgather_finalize_kunpeng()
{
    if (g_ag_request != nullptr) {
        kutacc::shm_allgather_request_destroy(g_ag_request);
        g_ag_request = nullptr;
    }
    if (g_ag_request_comm8 != nullptr) {
        kutacc::shm_allgather_request_destroy(g_ag_request_comm8);
        g_ag_request_comm8 = nullptr;
    }
    g_ag_initialized = false;
    g_batch_ag_initialized = false;
    g_batch_ag_send_cap = 0;
    g_batch_ag_recv_cap = 0;
    std::cout << "[KuTACC] AllGather finalized" << std::endl;
}

// ---------------------------------------------------------------------------
// RDMA full-mesh allgather wrappers
//
// These wrap kutacc::kurmcl_allgather_full_{init,finalize} and
// kutacc::kurmcl_allgather_full.  They run on the dedicated ctrl-plane domain
// g_ctrl_ds_conn_info, lazily created by ensure_ctrl_domain_kunpeng()
// (kunpeng_moe.cpp) on the first init call.  Isolated QPs/CQs keep the
// count-based recv waits here from consuming MoE data-plane CQEs.
// ---------------------------------------------------------------------------

void rdma_allgather_full_init_kunpeng(at::Tensor send_buf, int64_t send_size, at::Tensor recv_buf, int64_t recv_size)
{
#if SGLANG_KUTACC_HAS_FULL_ALLGATHER
    TORCH_CHECK(g_comm_initialized, "MoE RDMA communication domain not initialized");
    ensure_ctrl_domain_kunpeng();  // no-op after the first call
    TORCH_CHECK(g_ctrl_ds_conn_info != nullptr, "ctrl RDMA communication domain not initialized");

    void *send_buf_ptr = reinterpret_cast<void *>(send_buf.data_ptr());
    void *recv_buf_ptr = reinterpret_cast<void *>(recv_buf.data_ptr());

    kutacc::kurmcl_allgather_full_init(send_buf_ptr, static_cast<int>(send_size), recv_buf_ptr,
                                       static_cast<int>(recv_size), g_ctrl_ds_conn_info);

#else
    TORCH_CHECK(false, "This KuTACC build does not provide SGLANG_KUTACC_HAS_FULL_ALLGATHER; install a matching KuTACC release to use rdma_allgather_full_init_kunpeng");

#endif
}

void rdma_allgather_full_kunpeng(at::Tensor send_buf, int64_t send_size, at::Tensor recv_buf, int64_t recv_size)
{
#if SGLANG_KUTACC_HAS_FULL_ALLGATHER
    TORCH_CHECK(g_ctrl_ds_conn_info != nullptr, "ctrl RDMA communication domain not initialized");

    void *send_buf_ptr = reinterpret_cast<void *>(send_buf.data_ptr());
    void *recv_buf_ptr = reinterpret_cast<void *>(recv_buf.data_ptr());

    int ret = kutacc::kurmcl_allgather_full(send_buf_ptr, static_cast<int>(send_size), recv_buf_ptr,
                                            static_cast<int>(recv_size), g_ctrl_ds_conn_info);
    TORCH_CHECK(ret == 0, "kurmcl_allgather_full failed with code ", ret);

#else
    TORCH_CHECK(false, "This KuTACC build does not provide SGLANG_KUTACC_HAS_FULL_ALLGATHER; install a matching KuTACC release to use rdma_allgather_full_kunpeng");

#endif
}

void rdma_allgather_full_finalize_kunpeng()
{
#if SGLANG_KUTACC_HAS_FULL_ALLGATHER
    TORCH_CHECK(g_comm_initialized, "RDMA communication domain not initialized");
    kutacc::kurmcl_allgather_full_finalize();

#else
#endif
}
