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

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <arm_bf16.h>
#include <arm_neon.h>
#include <arm_sve.h>

#include "sgl_kernel_ops.h"
#include "kunpeng_comm.h"
#include "../memory/kunpeng_shm.h"
#include "../utils/kunpeng_oob.h"
#include <kutacc.h>

#ifndef SGLANG_KUTACC_HAS_RDMA_ALLREDUCE
#define SGLANG_KUTACC_HAS_RDMA_ALLREDUCE 1
#endif

namespace {
bool prefill_hierarchical_ready() {
    static const bool value=[] {
        const char *qwen=std::getenv("SGLANG_KUNPENG_QWEN");
        const char *p=std::getenv("SGLANG_KUNPENG_QWEN_PREFILL_HIERARCHICAL_READY");
        return qwen && std::strcmp(qwen,"1")==0 && p && std::strcmp(p,"1")==0;
    }();return value;
}
}
static kutacc::shm_allreduce_request_h g_ar_request = nullptr;
static std::vector<bfloat16_t *> extra_buffers;
static size_t extra_buffer_size = 0;
static bool g_ar_initialized = false;
static int intra_node_rank;
static int intra_node_size;

// ── shm_rdma_allreduce state (kutacc::rdma_channel over the intra-node group) ──
#if SGLANG_KUTACC_HAS_RDMA_ALLREDUCE
static kutacc::rdma_channel_h g_ar_rdma_channel = nullptr;
static bool g_ar_rdma_enabled = false;
// Dedicated request for NIC exchange: its capacity is capped to the 4MB NIC
// block limit (16M bf16 elements), independently of the full-capacity request
// above. Larger allreduces are split into <=capacity chunks by the caller.
static kutacc::shm_allreduce_request_h g_ar_rdma_request = nullptr;
static std::vector<bfloat16_t *> extra_buffers_rdma;
static size_t extra_buffer_size_rdma = 0;
static size_t g_ar_rdma_max_elements = 0;
#endif

// SGLANG_KUNPENG_RDMA_ALLREDUCE=1 routes the TP16 allreduce socket swap
// onto the RoCE NICs (kutacc::shm_rdma_allreduce) instead of the shm path.
static bool rdma_allreduce_requested()
{
    const char *env = std::getenv("SGLANG_KUNPENG_RDMA_ALLREDUCE");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

// Bump-allocate from the shared SHM pool with an explicit alignment. The pool
// allocator only guarantees 1-byte alignment; RDMA staging needs hugepage/page
// alignment for ibv_reg_mr on sls windows and the fence slots live on 128B
// boundaries (kutacc ALIGNMENT), so align both explicitly like the reference
// kupl_shm_win_alloc staging window does.
static void *alloc_shm_aligned(size_t bytes, size_t alignment)
{
    TORCH_CHECK(alignment > 0 && (alignment & (alignment - 1)) == 0,
                "alloc_shm_aligned: alignment must be a power of two, got ", alignment);
    void *raw = alloc_shm_raw(bytes + alignment - 1);
    uintptr_t addr = reinterpret_cast<uintptr_t>(raw);
    addr = (addr + alignment - 1) & ~static_cast<uintptr_t>(alignment - 1);
    return reinterpret_cast<void *>(addr);
}

// ── shm_allreduce_min_int8 state ──
static bool g_ar_min_int8_initialized = false;
static int g_ar_min_int8_rank = 0;
static int g_ar_min_int8_size = 0;
static uint8_t *g_ar_min_int8_buffer = nullptr;
static uint8_t **g_ar_min_int8_peer_buffers = nullptr;
static size_t g_ar_min_int8_max_elements = 0;

// ── shm_allreduce_min_int8 init ──────────────────────────────────────────
// Pre-allocates the SHM buffer + peer pointers via KUPL address translation.
// Must be called before the graph capture claims the remaining SHM pool bytes,
// otherwise lazy allocation would fail with "Not enough shared memory".
void shm_allreduce_min_int8_init_kunpeng(int64_t max_elements)
{
    TORCH_CHECK(is_shm_initialized(),
                "shm_allreduce_min_int8_init_kunpeng called before shm_pool_create_kunpeng");

    if (g_ar_min_int8_initialized) return;

    TORCH_CHECK(max_elements > 0,
                "shm_allreduce_min_int8_init_kunpeng: max_elements must be positive, got ",
                max_elements);

    g_ar_min_int8_rank = get_intra_node_rank();
    g_ar_min_int8_size = get_intra_node_size();
    g_ar_min_int8_max_elements = std::max(static_cast<size_t>(1024),
                                          static_cast<size_t>(max_elements));

    size_t slot_bytes = g_ar_min_int8_max_elements;
    size_t total_bytes = static_cast<size_t>(g_ar_min_int8_size) * slot_bytes;
    void *buf = alloc_shm_raw(total_bytes);
    g_ar_min_int8_buffer = reinterpret_cast<uint8_t *>(buf);

    // Build peer pointers via KUPL translation (same pattern as the original)
    g_ar_min_int8_peer_buffers = new uint8_t *[g_ar_min_int8_size];
    for (int i = 0; i < g_ar_min_int8_size; ++i) {
        get_peer_shm_baseptr(i, g_ar_min_int8_buffer,
                             reinterpret_cast<void **>(&g_ar_min_int8_peer_buffers[i]));
    }

    g_ar_min_int8_initialized = true;
    std::cout << "[KuTACC] AllReduce min_int8 initialized, rank=" << g_ar_min_int8_rank
              << ", size=" << g_ar_min_int8_size
              << ", max_elements=" << g_ar_min_int8_max_elements << std::endl;
}

#if SGLANG_KUTACC_HAS_RDMA_ALLREDUCE
// Build the one-sided RDMA block-exchange channel used by
// kutacc::shm_rdma_allreduce for the TP16 socket swap. Mirrors kutacc's own
// init-time wiring condition (kutacc.h shm_allreduce_request_init): only
// comm_size 16 can run on the NIC, everything else stays on the pure-shm path.
// The caller sizes max_num_elements within the 4MB NIC exchange-block cap.
// Collective over the intra-node group, so every rank must reach it in the
// same call.
static kutacc::rdma_channel_h create_ar_rdma_channel(size_t max_num_elements)
{
    const size_t block_bytes = max_num_elements / 8 * sizeof(bfloat16_t);
    if (intra_node_size != 16) {
        std::cout << "[KuTACC] rdma allreduce disabled: comm_size=" << intra_node_size
                  << ", the NIC socket swap only supports 16" << std::endl;
        return nullptr;
    }

    // Each side covers the exchange block plus its flip half (the channel area
    // alternates per call), so one staging buffer is 2 * block_bytes. Both come
    // from the shm pool (kupl window memory, already marked MADV_DONTFORK whole
    // at pool creation); keep the pair hugepage-aligned like the reference
    // dedicated staging window before registering the MRs.
    const size_t staging_bytes = 2 * block_bytes;
    constexpr size_t STAGING_ALIGN = 2 * 1024 * 1024;
    uint8_t *base = reinterpret_cast<uint8_t *>(
        alloc_shm_aligned(2 * staging_bytes, STAGING_ALIGN));
    uint8_t *send_buf = base;
    uint8_t *recv_buf = base + staging_bytes;

    kutacc::kurmcl_oob_cb_t oob_cbs;
    kutacc::kurmcl_oob_cb_h oob_cbs_h = &oob_cbs;
    oob_cbs_h->oob_allgather = kunpeng_oob::kurmcl_oob_allgather;
    oob_cbs_h->oob_barrier = kunpeng_oob::kurmcl_oob_barrier;
    oob_cbs_h->oob_alltoall = kunpeng_oob::kurmcl_oob_alltoall;

    kutacc::rdma_channel_h channel = nullptr;
    int ret = kutacc::rdma_channel_create(intra_node_size, intra_node_rank, oob_cbs_h, get_intra_node_group_ptr(),
                                          send_buf, recv_buf, staging_bytes, channel);
    TORCH_CHECK(ret == 0, "rdma_channel_create failed with code ", ret);

    // rdma_channel_create goes through kurmcl_comm_create, so the channel joins
    // the process-global kurmcl domain: with an existing MoE/PP domain it maps
    // onto the same QPs/CQs, and its count-based arrivals poll can then consume
    // that domain's completions. Only one kurmcl consumer may run at a time.
    std::cout << "[KuTACC] RDMA allreduce channel created, rank=" << intra_node_rank << ", size=" << intra_node_size
              << ", staging=" << staging_bytes << " B, existing kurmcl domain=" << (g_comm_initialized ? "yes" : "no")
              << std::endl;
    if (g_comm_initialized) {
        std::cout << "[KuTACC] WARNING: the allreduce channel shares the kurmcl QPs/CQs of the MoE/PP data plane; "
                     "overlapping count-based waits are unsafe"
                  << std::endl;
    }
    return channel;
}
#endif

void shm_allreduce_init_kunpeng(int64_t max_num_elements)
{
    TORCH_CHECK(is_shm_initialized(), "shm_allreduce_init_kunpeng called before shm_pool_create_kunpeng");

    if (g_ar_initialized) return;

    intra_node_rank = get_intra_node_rank();
    intra_node_size = get_intra_node_size();

    extra_buffers.resize(intra_node_size);

    // kutacc::shm_allreduce_request_create requires max_num_elements to be a
    // multiple of 8 * num_threads (its intra-kernel split granularity). The
    // python side passes max_tokens * SHM_ALIGN_SIZE with SHM_ALIGN_SIZE=7168
    // (2^10 * 7): always divisible when kupl executors are a power of two
    // (e.g. 32), but not when the count carries an odd factor (e.g. 38 ->
    // 8 * 38 = 304 = 16 * 19 and 4096 * 7168 % 304 != 0). Round UP to the
    // next multiple: capacity grows by < one granularity unit and nothing
    // else consumes max_num_elements.
    const int64_t granularity = 8 * kutacc::get_thread_num();
    if (granularity > 0 && max_num_elements % granularity != 0) {
        max_num_elements = ((max_num_elements + granularity - 1) / granularity) * granularity;
    }

    kutacc::shm_allreduce_request_create(intra_node_rank, intra_node_size, static_cast<size_t>(max_num_elements),
                                         kutacc::SHM_DATATYPE_BFLOAT16, extra_buffer_size, g_ar_request);
    std::cout << "[KuTACC] AllReduce extra_buffer_size = " << extra_buffer_size << std::endl;

    constexpr size_t EXTRA_ALIGN = 4096;
    void *extra_ptr = alloc_shm_aligned(extra_buffer_size, EXTRA_ALIGN);
    extra_buffers[intra_node_rank] = reinterpret_cast<bfloat16_t *>(extra_ptr);

    for (int i = 0; i < intra_node_size; ++i) {
        if (i != intra_node_rank) {
            get_peer_shm_baseptr(i, extra_buffers[intra_node_rank], (void **)&extra_buffers[i]);
        }
    }

#if SGLANG_KUTACC_HAS_RDMA_ALLREDUCE
    kutacc::shm_allreduce_request_init((void **)extra_buffers.data(), kupl_win_intra_node, kupl_win_intra_die,
                                       kupl_win_intra_socket, kupl_win_intra_node, g_ar_request, nullptr);
    if (rdma_allreduce_requested()) {
        // The 4MB NIC exchange-block cap allows 16M bf16 elements for the 8-way
        // exchange. Keep a dedicated request within that cap; larger allreduce
        // calls are split into <=capacity chunks by allreduce_kunpeng_impl.
        constexpr size_t RDMA_MAX_ELEMENTS = 16 * 1024 * 1024;
        size_t rdma_elements = std::min(static_cast<size_t>(max_num_elements), RDMA_MAX_ELEMENTS);
        if (granularity > 0) rdma_elements = (rdma_elements / granularity) * granularity;
        if (rdma_elements > 0) {
            g_ar_rdma_channel = create_ar_rdma_channel(rdma_elements);
        }
        if (g_ar_rdma_channel != nullptr) {
            kutacc::shm_allreduce_request_create(intra_node_rank, intra_node_size, rdma_elements,
                                                 kutacc::SHM_DATATYPE_BFLOAT16, extra_buffer_size_rdma,
                                                 g_ar_rdma_request);
            extra_buffers_rdma.resize(intra_node_size);
            void *extra_rdma_ptr = alloc_shm_aligned(extra_buffer_size_rdma, EXTRA_ALIGN);
            extra_buffers_rdma[intra_node_rank] = reinterpret_cast<bfloat16_t *>(extra_rdma_ptr);
            for (int i = 0; i < intra_node_size; ++i) {
                if (i != intra_node_rank) {
                    get_peer_shm_baseptr(i, extra_buffers_rdma[intra_node_rank],
                                         (void **)&extra_buffers_rdma[i]);
                }
            }
            kutacc::shm_allreduce_request_init((void **)extra_buffers_rdma.data(), kupl_win_intra_node,
                                               kupl_win_intra_die, kupl_win_intra_socket, kupl_win_intra_node,
                                               g_ar_rdma_request, g_ar_rdma_channel);
            g_ar_rdma_max_elements = rdma_elements;
            g_ar_rdma_enabled = true;
            std::cout << "[KuTACC] RDMA allreduce enabled: capacity=" << g_ar_rdma_max_elements
                      << " elements (larger requests are chunked)" << std::endl;
        }
    }
#else
    TORCH_CHECK(!rdma_allreduce_requested(),
                "This KuTACC build does not provide SGLANG_KUTACC_HAS_RDMA_ALLREDUCE; install a matching KuTACC "
                "release to use SGLANG_KUNPENG_RDMA_ALLREDUCE");
    kutacc::shm_allreduce_request_init((void **)extra_buffers.data(), kupl_win_intra_node, kupl_win_intra_die,
                                       kupl_win_intra_socket, kupl_win_intra_node, g_ar_request);
#endif

    g_ar_initialized = true;
    std::cout << "[KuTACC] AllReduce initialized, rank=" << intra_node_rank << ", size=" << intra_node_size
              << ", max_num_elements=" << max_num_elements << std::endl;
}

// ── shm_allreduce_naive ──────────────────────────────────────────────────
// TEMP: kutacc::shm_allreduce equivalent (SGLANG_KUNPENG_ALLREDUCE_NAIVE=1).
// Same contract: in-place reduce of shared buffers, no allocation, no copy.
// Single-writer scheme: rank 0 sums all peers into its own buffer, then the
// fence makes it visible and non-zero ranks copy the result into their own
// buffers. kupl_shm_fence is a window barrier (kutacc allgather passes it as
// its barrier callback), so no flag memory is needed.
void shm_allreduce_naive(void **buffers, int64_t num_elements)
{
    int rank = get_intra_node_rank();
    bfloat16_t **b = reinterpret_cast<bfloat16_t **>(buffers);

    // single writer: rank 0 sums all peers (incl. itself) into its own buffer.
    // Two-phase parallel reduce: threads first SVE-accumulate their segment
    // into a private tmp (shared input stays read-only), parallel_barrier,
    // then copy tmp into b[0] (no thread reads b[0] during the writes).
    if (rank == 0) {
        kutacc::parallel_for(0, num_elements, 1,
                             [&](int64_t start, int64_t end) {
            static thread_local std::vector<bfloat16_t> tmp;
            int64_t seg = end - start;
            tmp.resize(seg);
            svbfloat16_t sve_zero = svdup_bf16(0);
            for (int64_t i = start; i < end; i += 32) {
                svbool_t pred = svwhilelt_b16(i, end);
                svfloat32_t sve0 = svdup_f32(0);
                svfloat32_t sve1 = svdup_f32(0);
                for (int r = 0; r < intra_node_size; ++r) {
                    svbfloat16_t sve = svld1(pred, b[r] + i);
                    sve0 = svadd_m(svptrue_b32(), sve0,
                                   svreinterpret_f32(svzip1(sve_zero, sve)));
                    sve1 = svadd_m(svptrue_b32(), sve1,
                                   svreinterpret_f32(svzip2(sve_zero, sve)));
                }
                svbfloat16_t out = svuzp1(svcvt_bf16_x(svptrue_b32(), sve0),
                                          svcvt_bf16_x(svptrue_b32(), sve1));
                svst1(pred, tmp.data() + (i - start), out);
            }
            kutacc::parallel_barrier();
            std::memcpy(b[0] + start, tmp.data(),
                        static_cast<size_t>(seg) * sizeof(bfloat16_t));
            kutacc::parallel_barrier();
        });
    }

    // fence: rank 0's result is ready before anyone reads it
    kupl_shm_fence(kupl_win_intra_node);

    // non-zero ranks: copy rank 0's result into their own buffer
    // (the caller's copy-out then sees the result on every rank)
    if (rank != 0) {
        kutacc::parallel_for(0, num_elements, 1, [&](int64_t start, int64_t end) {
            std::memcpy(b[rank] + start, b[0] + start,
                        static_cast<size_t>(end - start) * sizeof(bfloat16_t));
        });
    }

    // fence: all writes done before the next call's copy-in races them
    kupl_shm_fence(kupl_win_intra_node);
}

// rdma selects the dedicated NIC entry (kutacc::shm_rdma_allreduce) for the
// TP16 socket swap; staging, fences and copy in/out are identical.
static void allreduce_kunpeng_impl(at::Tensor input, bool rdma)
{
    TORCH_CHECK(g_ar_initialized, "allreduce called before shm_allreduce_init_kunpeng");

    int64_t batch = input.size(0);
    int64_t dim = input.size(1);

    if (batch == 0) return;

    size_t total_bytes = static_cast<size_t>(input.numel()) * sizeof(bfloat16_t);

    // If the input already lives in shared memory (e.g. graph SHM pool),
    // operate on it in-place directly: no copy in/out, no temp buffer.
    bool input_in_shm = is_shm_tensor(input);
    bfloat16_t *local_buffer_ptr;
    if (input_in_shm) {
        local_buffer_ptr = reinterpret_cast<bfloat16_t *>(input.data_ptr());
    } else {
        // copy in: user input -> SHM buffer (eager fallback)
        at::Tensor shm_tensor = get_or_create_shm_tensor(dim, batch);
        std::memcpy(shm_tensor.data_ptr(), input.data_ptr(), total_bytes);
        local_buffer_ptr = reinterpret_cast<bfloat16_t *>(shm_tensor.data_ptr());
    }

    // build remote peer pointers for the SHM buffer
    bfloat16_t *remote_buffers_ptr[intra_node_size];

    // Both branches above have already resolved a local SHM allocation.
    // The same byte offset identifies the payload in every peer window.
    const auto offset = reinterpret_cast<const char *>(local_buffer_ptr) -
                        static_cast<const char *>(kupl_shm_group_baseptr[intra_node_rank]);
    for (int i = 0; i < intra_node_size; ++i) {
        auto *base = static_cast<char *>(kupl_shm_group_baseptr[i]);
        remote_buffers_ptr[i] = reinterpret_cast<bfloat16_t *>(base + offset);
    }
    // ensure all peers have finished copying their input into SHM before allreduce reads them
    static const bool use_naive = [] {
        const char *env = std::getenv("SGLANG_KUNPENG_ALLREDUCE_NAIVE");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    const bool eligible=input_in_shm && intra_node_size==16 && batch==4096 && dim==5120 &&
        input.scalar_type()==at::kBFloat16 && input.is_contiguous() &&
        kutacc::get_thread_num()==32 && input.numel()%(8*32)==0 && !use_naive;
    // The qualified comm16 path publishes local inputs with its die fence
    // and remote partials via ready flags. All other paths need the node fence;
    // RDMA always needs the node fence even for the eligible prefill shape.
    if (!(eligible && prefill_hierarchical_ready() && !rdma)) {
        kupl_shm_fence(kupl_win_intra_node);
    }

    // allreduce in-place on the SHM buffer
    size_t num_elements = input.numel();
    // TEMP: SGLANG_KUNPENG_ALLREDUCE_NAIVE=1 dispatches to the equivalent
    // non-kutacc implementation instead of kutacc::shm_allreduce.
    if (use_naive) {
        shm_allreduce_naive((void **)remote_buffers_ptr, num_elements);
    } else if (rdma) {
#if SGLANG_KUTACC_HAS_RDMA_ALLREDUCE
        const int threads = kutacc::get_thread_num();
        const size_t granularity = threads > 0 ? static_cast<size_t>(8 * threads) : 0;
        const bool divisible = granularity > 0 && num_elements % granularity == 0;
        if (g_ar_rdma_enabled && divisible) {
            if (num_elements <= g_ar_rdma_max_elements) {
                kutacc::shm_rdma_allreduce((void **)remote_buffers_ptr, num_elements, g_ar_rdma_request);
            } else {
                // Prefill tensors can exceed the 16M-element NIC cap (e.g.
                // 4096 x 5120 = 20.97M). Split into <=capacity RDMA chunks; the
                // peer pointer array is offset per slice, and every chunk stays
                // a multiple of 8*threads because capacity and total both are.
                static bool warned_chunked = false;
                if (!warned_chunked) {
                    warned_chunked = true;
                    std::cout << "[KuTACC] RDMA allreduce: chunking num_elements=" << num_elements
                              << " into chunks of <= " << g_ar_rdma_max_elements << std::endl;
                }
                bfloat16_t *slice_buffers[16];
                size_t elem_offset = 0;
                while (elem_offset < num_elements) {
                    const size_t chunk = std::min(g_ar_rdma_max_elements, num_elements - elem_offset);
                    for (int i = 0; i < intra_node_size; ++i) {
                        slice_buffers[i] = remote_buffers_ptr[i] + elem_offset;
                    }
                    kutacc::shm_rdma_allreduce((void **)slice_buffers, chunk, g_ar_rdma_request);
                    elem_offset += chunk;
                }
            }
        } else if (g_ar_rdma_enabled) {
            // kutacc's comm16 split kernel requires num_elements to be a
            // multiple of 8*threads (reference bench aborts at startup if not);
            // keep unaligned shapes on the shm request instead of truncating.
            static bool warned_unaligned = false;
            if (!warned_unaligned) {
                warned_unaligned = true;
                std::cout << "[KuTACC] RDMA allreduce: num_elements=" << num_elements
                          << " is not a multiple of 8*threads=" << 8 * threads
                          << ", falling back to shm_allreduce" << std::endl;
            }
            kutacc::shm_allreduce((void **)remote_buffers_ptr, num_elements, g_ar_request);
        } else {
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::cout << "[KuTACC] WARNING: shm_rdma_allreduce requested without a wired channel, "
                             "falling back to shm_allreduce"
                          << std::endl;
            }
            kutacc::shm_allreduce((void **)remote_buffers_ptr, num_elements, g_ar_request);
        }
#else
        TORCH_CHECK(false, "This KuTACC build does not provide SGLANG_KUTACC_HAS_RDMA_ALLREDUCE; install a matching "
                           "KuTACC release to use shm_rdma_allreduce_kunpeng");
#endif
    } else {
        kutacc::shm_allreduce((void **)remote_buffers_ptr, num_elements, g_ar_request);
    }

    // copy out: SHM buffer -> user input (only for the eager fallback path)
    if (!input_in_shm)
        std::memcpy(input.data_ptr(), local_buffer_ptr, total_bytes);
}

void shm_allreduce_kunpeng(at::Tensor input)
{
    allreduce_kunpeng_impl(input, false);
}

void shm_rdma_allreduce_kunpeng(at::Tensor input)
{
    allreduce_kunpeng_impl(input, true);
}

// ── shm_allreduce_min_int8 ────────────────────────────────────────────────
// Follows the exact same pattern as shm_allreduce_kunpeng:
//   1. Copy input into shared SHM buffer (one slot per intra-node rank)
//   2. Build peer ptrs via get_peer_shm_baseptr (KUPL address translation)
//   3. kupl_shm_fence (same as original)
//   4. Manual element-wise MIN via peer ptrs + NEON vminq_u8
//   5. Copy result back
//
// Differs only in: datatype (uint8 vs bf16), op (MIN vs SUM),
// and reduce step (manual NEON vs kutacc::shm_allreduce).

void shm_allreduce_min_int8_kunpeng(at::Tensor input, at::Tensor group_ranks)
{
    TORCH_CHECK(
        is_shm_initialized(),
        "shm_allreduce_min_int8_kunpeng requires shm_pool_create_kunpeng to be called first");
    TORCH_CHECK(
        input.dtype() == at::kByte,
        "shm_allreduce_min_int8_kunpeng requires uint8 tensor (got ", input.dtype(), ")");
    TORCH_CHECK(
        input.is_contiguous(),
        "shm_allreduce_min_int8_kunpeng requires contiguous tensor");
    TORCH_CHECK(
        group_ranks.dtype() == at::kInt && group_ranks.dim() == 1,
        "shm_allreduce_min_int8_kunpeng: group_ranks must be a 1D int32 tensor");

    size_t num_elements = static_cast<size_t>(input.numel());
    if (num_elements == 0) return;

    const int32_t *ranks_data = group_ranks.data_ptr<int32_t>();
    int64_t group_size = group_ranks.size(0);
    TORCH_CHECK(group_size >= 1, "shm_allreduce_min_int8_kunpeng: group must have at least 1 rank");

    // Pre-allocated in shm_allreduce_min_int8_init_kunpeng (must be called first).
    TORCH_CHECK(g_ar_min_int8_initialized,
                "shm_allreduce_min_int8_kunpeng called before shm_allreduce_min_int8_init_kunpeng");

    TORCH_CHECK(
        num_elements <= g_ar_min_int8_max_elements,
        "shm_allreduce_min_int8_kunpeng: input elements ", num_elements,
        " exceeds max ", g_ar_min_int8_max_elements);

    const int my_rank = g_ar_min_int8_rank;
    const size_t stride = g_ar_min_int8_max_elements;
    uint8_t *output = input.data_ptr<uint8_t>();

    // 1) copy in: user input -> this rank's SHM slot
    uint8_t *my_slot = g_ar_min_int8_buffer + my_rank * stride;
    std::memcpy(my_slot, output, num_elements);

    // 2) fence: ensure all peers have finished copying (same as original)
    kupl_shm_fence(kupl_win_intra_node);

    // 3) element-wise min across group_ranks
    //    group_ranks contains GLOBAL ranks (e.g. 256~263 on PP1).
    //    Peer buffers are indexed by intra-node LOCAL rank (0~N-1).
    //    Map: local_idx = global_rank - base_global_rank,
    //    where base_global_rank = ranks_data[0] (global rank of local rank 0).
    int32_t base_global = ranks_data[0];
    size_t vec_main = num_elements / 16;
    size_t remainder = num_elements % 16;

    int32_t first_local = ranks_data[0] - base_global;
    for (size_t i = 0; i < vec_main; ++i) {
        size_t off = i * 16;
        uint8x16_t minv = vld1q_u8(
            g_ar_min_int8_peer_buffers[first_local] + first_local * stride + off);
        for (int64_t gi = 1; gi < group_size; ++gi) {
            int32_t local_idx = ranks_data[gi] - base_global;
            uint8x16_t pv = vld1q_u8(
                g_ar_min_int8_peer_buffers[local_idx] + local_idx * stride + off);
            minv = vminq_u8(minv, pv);
        }
        vst1q_u8(output + off, minv);
    }
    for (size_t i = vec_main * 16; i < num_elements; ++i) {
        uint8_t mv = g_ar_min_int8_peer_buffers[first_local][first_local * stride + i];
        for (int64_t gi = 1; gi < group_size; ++gi) {
            int32_t local_idx = ranks_data[gi] - base_global;
            uint8_t v = g_ar_min_int8_peer_buffers[local_idx][local_idx * stride + i];
            if (v < mv) mv = v;
        }
        output[i] = mv;
    }
}

void shm_allreduce_min_int8_finalize_kunpeng()
{
    // Cleanup uint8 min-allreduce (pre-allocated SHM buffer)
    g_ar_min_int8_initialized = false;
    delete[] g_ar_min_int8_peer_buffers;
    g_ar_min_int8_peer_buffers = nullptr;
    g_ar_min_int8_buffer = nullptr;
    g_ar_min_int8_max_elements = 0;

    std::cout << "[KuTACC] AllReduce min_int8 finalized" << std::endl;
}

void shm_allreduce_finalize_kunpeng()
{
    // Cleanup bf16 sum-allreduce: destroy both requests before the RDMA channel
    // (the requests own kupl events pointing at the executor, while the channel
    // only deregisters the staging MRs). Mirrors kutacc bench_allreduce.cpp
    // destroy() ordering.
#if SGLANG_KUTACC_HAS_RDMA_ALLREDUCE
    if (g_ar_rdma_request != nullptr) {
        kutacc::shm_allreduce_request_destroy(g_ar_rdma_request);
        g_ar_rdma_request = nullptr;
    }
#endif
    if (g_ar_request != nullptr) {
        kutacc::shm_allreduce_request_destroy(g_ar_request);
        g_ar_request = nullptr;
    }
#if SGLANG_KUTACC_HAS_RDMA_ALLREDUCE
    // Deregisters the channel MRs; the staging buffers stay in the shm pool and
    // the shared kurmcl conn is left alone (kurmcl_comm_create hands out the
    // same pointer for a group that already owns a domain).
    if (g_ar_rdma_channel != nullptr) {
        kutacc::rdma_channel_destroy(g_ar_rdma_channel);
        g_ar_rdma_channel = nullptr;
    }
    extra_buffers_rdma.clear();
    extra_buffer_size_rdma = 0;
    g_ar_rdma_max_elements = 0;
    g_ar_rdma_enabled = false;
#endif
    g_ar_initialized = false;

    // Cleanup uint8 min-allreduce (pre-allocated SHM buffer)
    shm_allreduce_min_int8_finalize_kunpeng();

    std::cout << "[KuTACC] AllReduce finalized" << std::endl;
}
