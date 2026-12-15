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

#include <torch/all.h>
#include <torch/library.h>

#include <kutacc.h>

#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <array>
#include <vector>

#include "cpu_kunpeng/adapters/register_graph_kernels.h"
#include "cpu_kunpeng/memory/kunpeng_shm.h"
#include "cpu_kunpeng/utils/sdma_util.h"
#include "cpu_kunpeng/utils/sdma_thres_util.h"

constexpr int64_t kSwapChunkBytes = 14 * 1024 * 1024;  // 14 MB

// Follow the runtime SDMA event pool (SGLANG_KUNPENG_SDMA_MAX_EVENTS, capped
// at the driver's 1024-event limit) instead of a hard-coded 512. Block-wise
// index-K swap issues one event per 64-token page but is limited to 256 pages
// per layer by the swap manager (the two ping-pong mirrors then need at most
// half of the pool, leaving the other half to the KV store / KV swap / draft
// residency of the same step); larger page sets fall back to the whole-layer
// chunked copy.
inline int64_t swap_max_pending_events()
{
    return static_cast<int64_t>(utils::sdma_event_num());
}

static inline void check_event_table(const at::Tensor& event_tensor, int64_t prior,
                                    int64_t added, const char* op)
{
    TORCH_CHECK(prior >= 0 && prior + added <= event_tensor.numel(),
                op, ": SDMA event table overflow (pending=", prior, ", new=", added,
                ", capacity=", event_tensor.numel(), "). Increase "
                "SGLANG_KUNPENG_SDMA_MAX_EVENTS or drain events before submitting.");
}

int64_t get_sdma_event_num()
{
    return static_cast<int64_t>(utils::sdma_event_num());
}

void kupl_sdma_init_torch(int64_t sdmathreshold)
{
    const char *noroot = std::getenv("SGLANG_ENABLE_NOROOT_USER");
    if (!(noroot && std::strcmp(noroot, "1") == 0)) {
        TORCH_CHECK(SdmaCtlThredInit() == 0,
                    "SDMA threshold initialization failed; cannot map /dev/mem");
        SetSdmaThreshold(sdmathreshold);
    }
    utils::kupl_sdma_init();
}

void kupl_sdma_clear_torch()
{
    utils::kupl_sdma_clear();
    DevmemFdDestroy();
}

int64_t kupl_get_free_event_id_torch()
{
    return static_cast<int64_t>(utils::kupl_get_free_event_id());
}

void kupl_sdma_async_torch(int64_t event_id, at::Tensor dst, at::Tensor src, int64_t dst_byte_offset,
                           int64_t src_byte_offset, int64_t byte_counts)
{
    TORCH_CHECK(dst.is_contiguous(), "kupl_sdma_async: dst must be contiguous");
    TORCH_CHECK(src.is_contiguous(), "kupl_sdma_async: src must be contiguous");
    TORCH_CHECK(dst_byte_offset >= 0, "kupl_sdma_async: dst_byte_offset must be non-negative");
    TORCH_CHECK(src_byte_offset >= 0, "kupl_sdma_async: src_byte_offset must be non-negative");
    TORCH_CHECK(byte_counts > 0, "kupl_sdma_async: byte_counts must be positive");
    void *dst_ptr = static_cast<char *>(dst.data_ptr()) + dst_byte_offset;
    const void *src_ptr = static_cast<const char *>(src.data_ptr()) + src_byte_offset;
    utils::kupl_sdma_async(static_cast<int>(event_id), dst_ptr, src_ptr, static_cast<int>(byte_counts), 0);
}

void kupl_sdma_wait_torch(int64_t event_id)
{
    utils::kupl_sdma_wait(static_cast<int>(event_id));
}

// ==========================================================================
// Graph-compatible SDMA chunked copy (graph-op entry point)
// ==========================================================================

void kupl_sdma_memcpy_chunked(at::Tensor dst, at::Tensor src,
                              at::Tensor event_tensor, at::Tensor event_num_tensor,
                              int64_t dst_byte_offset, int64_t src_byte_offset,
                              int64_t total_bytes,
                              int64_t chunk_bytes, int64_t max_pending_events)
{
    // No-op when dst and src alias the same region.
    if (dst.data_ptr() == src.data_ptr() && dst_byte_offset == src_byte_offset)
        return;

    TORCH_CHECK(dst.dtype() == src.dtype(),
                "kupl_sdma_memcpy_chunked: dtype mismatch (dst=",
                dst.dtype(), ", src=", src.dtype(), ")");
    TORCH_CHECK(dst.element_size() == src.element_size(),
                "kupl_sdma_memcpy_chunked: element size mismatch");

    // dst must already be contiguous.
    TORCH_CHECK(dst.is_contiguous(),
                "kupl_sdma_memcpy_chunked: dst must be contiguous");

    // Materialise src if it is a non-contiguous view.
    at::Tensor src_contig = src.is_contiguous() ? src : src.contiguous();

    if (total_bytes == 0)
        return;

    int64_t dst_capacity = dst.numel() * dst.element_size();
    TORCH_CHECK(dst_capacity >= dst_byte_offset + total_bytes,
                "kupl_sdma_memcpy_chunked: dst too small "
                "(dst=", dst_capacity, "B, dst_byte_offset=", dst_byte_offset,
                ", need=", dst_byte_offset + total_bytes, "B)");
    int64_t src_capacity = src_contig.numel() * src_contig.element_size();
    TORCH_CHECK(src_capacity >= src_byte_offset + total_bytes,
                "kupl_sdma_memcpy_chunked: src too small "
                "(src=", src_capacity, "B, src_byte_offset=", src_byte_offset,
                ", need=", src_byte_offset + total_bytes, "B)");

    int event_count = event_num_tensor.item<int>();
    int next_slot = event_count;
    int n_chunks = static_cast<int>((total_bytes + chunk_bytes - 1) / chunk_bytes);
    check_event_table(event_tensor, event_count, n_chunks, "kupl_sdma_memcpy_chunked");
    int *event_ptr = event_tensor.data_ptr<int>();

    for (int i = 0; i < n_chunks; i++) {
        int64_t rel_offset = static_cast<int64_t>(i) * chunk_bytes;
        int64_t size = std::min(chunk_bytes, total_bytes - rel_offset);


        int event_id = utils::kupl_get_free_event_id();
        void *dst_ptr = static_cast<char *>(dst.data_ptr()) + dst_byte_offset + rel_offset;
        const void *src_ptr =
            static_cast<const char *>(src_contig.data_ptr()) + src_byte_offset + rel_offset;
        utils::kupl_sdma_async(event_id, dst_ptr, src_ptr, static_cast<int>(size), 0);

        event_ptr[next_slot] = event_id;
        next_slot += 1;
    }

    event_num_tensor.data_ptr<int>()[0] = next_slot;

}

// ==========================================================================
// Graph-compatible SDMA event drain (graph-op entry point)
// ==========================================================================

void kupl_sdma_wait_all(at::Tensor event_tensor, at::Tensor event_num_tensor)
{

    int event_num = event_num_tensor.data_ptr<int>()[0];
    if (event_num == 0)
        return;

    auto *event_data = event_tensor.data_ptr<int>();
    for (int i = 0; i < event_num; i++) {
        utils::kupl_sdma_wait(event_data[i]);
    }
    event_num_tensor.data_ptr<int>()[0] = 0;
}

void kupl_sdma_set_kv_buffer(at::Tensor kv_buffer, at::Tensor loc, at::Tensor cache_k, at::Tensor event_tensor,
                             at::Tensor event_num_tensor)
{
    TORCH_CHECK(kv_buffer.dim() == 2, "kv_buffer must be 2D");
    TORCH_CHECK(loc.dim() == 1, "loc must be 1D");
    TORCH_CHECK(cache_k.dim() == 2, "cache_k must be 2D");
    TORCH_CHECK(cache_k.size(1) == kv_buffer.size(1), "cache_k dim-1 must match kv_buffer dim-1");
    TORCH_CHECK(cache_k.size(0) == loc.size(0), "cache_k and loc token count mismatch");
    TORCH_CHECK(kv_buffer.stride(1) == 1 && cache_k.stride(1) == 1,
                "kv_buffer and cache_k must have contiguous dim-1 (stride==1)");

    int64_t kdim = kv_buffer.size(1);
    int64_t tokens = loc.size(0);
    if (tokens == 0) return;
    check_event_table(event_tensor, event_num_tensor.item<int>(), tokens, "kupl_sdma_set_kv_buffer");

    int64_t elem_sz = kv_buffer.element_size();
    int64_t dst_stride = kv_buffer.stride(0) * elem_sz;
    int64_t src_stride = cache_k.stride(0) * elem_sz;
    int64_t row_bytes = kdim * elem_sz;

    uint8_t *buf = static_cast<uint8_t *>(kv_buffer.data_ptr());
    uint8_t *src = static_cast<uint8_t *>(cache_k.data_ptr());

    int event_count = event_num_tensor.item<int>();
    int next_slot = event_count;
    int *event_ptr = event_tensor.data_ptr<int>();

    if (loc.scalar_type() == at::kInt) {
        int32_t *idx = loc.data_ptr<int32_t>();
        for (int64_t i = 0; i < tokens; i++) {
            int event_id = utils::kupl_get_free_event_id();
            utils::kupl_sdma_async(event_id, buf + static_cast<int64_t>(idx[i]) * dst_stride, src + i * src_stride,
                                   static_cast<int>(row_bytes), 0);
            event_ptr[next_slot] = event_id;
            next_slot++;
        }
    } else {
        int64_t *idx = loc.data_ptr<int64_t>();
        for (int64_t i = 0; i < tokens; i++) {
            int event_id = utils::kupl_get_free_event_id();
            utils::kupl_sdma_async(event_id, buf + idx[i] * dst_stride, src + i * src_stride,
                                   static_cast<int>(row_bytes), 0);
            event_ptr[next_slot] = event_id;
            next_slot++;
        }
    }
    event_num_tensor.data_ptr<int>()[0] = next_slot;
}

void kupl_sdma_set_kv_buffer_2(at::Tensor kv_buffer, at::Tensor loc, at::Tensor k_nope, at::Tensor k_pe,
                               at::Tensor event_tensor, at::Tensor event_num_tensor)
{
    TORCH_CHECK(kv_buffer.dim() == 2, "kv_buffer must be 2D");
    TORCH_CHECK(loc.dim() == 1, "loc must be 1D");
    TORCH_CHECK(k_nope.dim() == 2, "k_nope must be 2D");
    TORCH_CHECK(k_pe.dim() == 2, "k_pe must be 2D");
    TORCH_CHECK(k_nope.size(0) == loc.size(0) && k_pe.size(0) == loc.size(0),
                "k_nope/k_pe and loc token count mismatch");
    TORCH_CHECK(k_nope.size(1) + k_pe.size(1) == kv_buffer.size(1),
                "k_nope dim-1 + k_pe dim-1 must match kv_buffer dim-1");
    TORCH_CHECK(kv_buffer.stride(1) == 1 && k_nope.stride(1) == 1 && k_pe.stride(1) == 1,
                "kv_buffer, k_nope and k_pe must have contiguous dim-1 (stride==1)");

    int64_t kdim_n = k_nope.size(1);
    int64_t kdim_p = k_pe.size(1);
    int64_t tokens = loc.size(0);
    if (tokens == 0) return;
    check_event_table(event_tensor, event_num_tensor.item<int>(), 2 * tokens,
                      "kupl_sdma_set_kv_buffer_2");

    int64_t elem_sz = kv_buffer.element_size();
    int64_t dst_stride = kv_buffer.stride(0) * elem_sz;
    int64_t nope_stride = k_nope.stride(0) * elem_sz;
    int64_t pe_stride = k_pe.stride(0) * elem_sz;
    int64_t nope_bytes = kdim_n * elem_sz;
    int64_t pe_bytes = kdim_p * elem_sz;

    uint8_t *buf = static_cast<uint8_t *>(kv_buffer.data_ptr());
    uint8_t *nope = static_cast<uint8_t *>(k_nope.data_ptr());
    uint8_t *pe = static_cast<uint8_t *>(k_pe.data_ptr());

    int event_count = event_num_tensor.item<int>();
    int next_slot = event_count;
    int *event_ptr = event_tensor.data_ptr<int>();

    if (loc.scalar_type() == at::kInt) {
        int32_t *idx = loc.data_ptr<int32_t>();
        for (int64_t i = 0; i < tokens; i++) {
            // Long-context decode CP: foreign pages carry slot -1 and must be
            // skipped (they used to be dropped by an eager boolean-mask filter,
            // which is not graph-capture safe).
            if (idx[i] < 0) continue;
            uint8_t *dst = buf + static_cast<int64_t>(idx[i]) * dst_stride;
            int event_id = utils::kupl_get_free_event_id();
            utils::kupl_sdma_async(event_id, dst, nope + i * nope_stride,
                                   static_cast<int>(nope_bytes), 0);
            event_ptr[next_slot] = event_id;
            next_slot++;
            event_id = utils::kupl_get_free_event_id();
            utils::kupl_sdma_async(event_id, dst + nope_bytes, pe + i * pe_stride,
                                   static_cast<int>(pe_bytes), 0);
            event_ptr[next_slot] = event_id;
            next_slot++;
        }
    } else {
        int64_t *idx = loc.data_ptr<int64_t>();
        for (int64_t i = 0; i < tokens; i++) {
            if (idx[i] < 0) continue;
            uint8_t *dst = buf + idx[i] * dst_stride;
            int event_id = utils::kupl_get_free_event_id();
            utils::kupl_sdma_async(event_id, dst, nope + i * nope_stride,
                                   static_cast<int>(nope_bytes), 0);
            event_ptr[next_slot] = event_id;
            next_slot++;
            event_id = utils::kupl_get_free_event_id();
            utils::kupl_sdma_async(event_id, dst + nope_bytes, pe + i * pe_stride,
                                   static_cast<int>(pe_bytes), 0);
            event_ptr[next_slot] = event_id;
            next_slot++;
        }
    }
    event_num_tensor.data_ptr<int>()[0] = next_slot;
}

void kupl_sdma_kv_swapin(at::Tensor dst, at::Tensor src, at::Tensor event_tensor, at::Tensor event_num_tensor,
                         int64_t total_bytes)
{
    kupl_sdma_memcpy_chunked(dst, src, event_tensor, event_num_tensor,
                             0,  // dst_byte_offset
                             0,  // src_byte_offset
                             total_bytes, kSwapChunkBytes, swap_max_pending_events());
}

// Qwen keeps physical slot indices unchanged. The mask is refreshed by a
// recorded operation on EVERY replay, using the same row metadata as attention.
// A page is a copy granule only, not an allocator page or a compacted KV index.
static int64_t gqa_sdma_index(const at::Tensor &tensor, int64_t index)
{
    return tensor.scalar_type() == at::kInt ? tensor.data_ptr<int32_t>()[index]
                                           : tensor.data_ptr<int64_t>()[index];
}

void kupl_sdma_gqa_prepare_pages(at::Tensor table, at::Tensor requests,
                                at::Tensor lengths, at::Tensor pages,
                                at::Tensor stats, int64_t capacity_rows,
                                int64_t page_rows)
{
    for (const auto &t : {table, requests, lengths, pages, stats})
        TORCH_CHECK(t.device().is_cpu() && t.is_contiguous(),
                    "GQA SDMA metadata must be contiguous CPU tensors");
    TORCH_CHECK(table.dim() == 2 && requests.dim() == 1 && lengths.dim() == 1 &&
                    requests.numel() == lengths.numel(), "GQA SDMA row metadata shape mismatch");
    for (const auto &t : {table, requests, lengths})
        TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong,
                    "GQA SDMA indices must be int32 or int64");
    TORCH_CHECK(capacity_rows > 0 && page_rows > 0 && pages.dim() == 1 &&
                    pages.scalar_type() == at::kInt &&
                    pages.numel() == (capacity_rows + page_rows - 1) / page_rows &&
                    stats.scalar_type() == at::kLong && stats.numel() == 8,
                "GQA SDMA page/stats geometry mismatch");
    auto *mask = pages.data_ptr<int32_t>();
    std::fill(mask, mask + pages.numel(), 0);
    // Verify rows often share one request/history. Scan each request prefix
    // only once, up to its largest causal row length (including new KV rows).
    std::vector<int64_t> maxima(table.size(0), -1);
    for (int64_t row = 0; row < requests.numel(); ++row) {
        const auto request = gqa_sdma_index(requests, row);
        const auto length = gqa_sdma_index(lengths, row);
        TORCH_CHECK(request >= 0 && request < table.size(0) &&
                        length >= 0 && length <= table.size(1),
                    "GQA SDMA request/length outside request table");
        maxima[request] = std::max(maxima[request], length);
    }
    int64_t logical_rows = 0;
    for (int64_t request = 0; request < table.size(0); ++request) {
        const auto length = maxima[request];
        if (length <= 0) continue;
        logical_rows += length;
        for (int64_t token = 0; token < length; ++token) {
            const auto slot = gqa_sdma_index(table, request * table.size(1) + token);
            TORCH_CHECK(slot >= 0 && slot < capacity_rows,
                        "GQA SDMA physical slot outside KV pool");
            mask[slot / page_rows] = 1;
        }
    }
    auto *values = stats.data_ptr<int64_t>();
    values[0] += 1;  // number of runtime preparations, including capture execution
    values[1] = logical_rows;
    values[2] = 0;
    for (int64_t page = 0; page < pages.numel(); ++page) values[2] += mask[page];
    values[3] = 0;  // last submitted K+V bytes, filled by the copy operation
    values[6] = 0;  // last coalesced range count
    values[7] = 0;  // last submitted event count
}

// Per-owner cache tensors are external graph storage. No process-global cache
// or request-lifetime assumption: compare the actual prefix mapping on replay.
// Only the page conversion is incremental; memcmp still reads the saved prefix.
void kupl_sdma_gqa_prepare_pages_cached(at::Tensor table, at::Tensor requests,
    at::Tensor lengths, at::Tensor pages, at::Tensor stats,
    at::Tensor saved_table, at::Tensor saved_pages, at::Tensor saved_lengths,
    at::Tensor counters, int64_t capacity_rows, int64_t page_rows, int64_t tail_rows)
{
    for (const auto &t : {table, requests, lengths, pages, stats, saved_table,
                          saved_pages, saved_lengths, counters})
        TORCH_CHECK(t.device().is_cpu() && t.is_contiguous(),
                    "GQA cached page metadata must be contiguous CPU tensors");
    TORCH_CHECK(table.dim() == 2 && requests.dim() == 1 && lengths.dim() == 1 &&
                    requests.numel() == lengths.numel(), "GQA cached row metadata shape");
    for (const auto &t : {table, requests, lengths})
        TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong,
                    "GQA cached indices must be int32/int64");
    TORCH_CHECK(capacity_rows > 0 && page_rows > 0 && tail_rows >= 0 &&
                    pages.dim() == 1 && pages.scalar_type() == at::kInt &&
                    pages.numel() == (capacity_rows + page_rows - 1) / page_rows &&
                    stats.scalar_type() == at::kLong && stats.numel() == 8 &&
                    saved_table.sizes() == table.sizes() && saved_table.dtype() == table.dtype() &&
                    saved_pages.scalar_type() == at::kInt && saved_pages.dim() == 2 &&
                    saved_pages.size(0) == table.size(0) && saved_pages.size(1) == pages.numel() &&
                    saved_lengths.scalar_type() == at::kLong && saved_lengths.dim() == 1 &&
                    saved_lengths.numel() == table.size(0) &&
                    counters.scalar_type() == at::kLong && counters.numel() == 8,
                "GQA cached page geometry mismatch");
    auto *mask = pages.data_ptr<int32_t>();
    auto *cached_masks = saved_pages.data_ptr<int32_t>();
    auto *cached_lengths = saved_lengths.data_ptr<int64_t>();
    auto *count = counters.data_ptr<int64_t>();
    const auto row_bytes = table.size(1) * table.element_size();
    auto *current = static_cast<const char *>(table.data_ptr());
    auto *saved = static_cast<char *>(saved_table.data_ptr());
    std::fill(mask, mask + pages.numel(), 0);
    std::vector<int64_t> maxima(table.size(0), -1);
    for (int64_t row = 0; row < requests.numel(); ++row) {
        const auto request = gqa_sdma_index(requests, row);
        const auto length = gqa_sdma_index(lengths, row);
        TORCH_CHECK(request >= 0 && request < table.size(0) &&
                        length >= 0 && length <= table.size(1),
                    "GQA cached request/length outside table");
        maxima[request] = std::max(maxima[request], length);
    }
    ++count[0];
    int64_t logical_rows = 0;
    for (int64_t request = 0; request < table.size(0); ++request) {
        const auto length = maxima[request];
        if (length <= 0) {
            if (cached_lengths[request] >= 0) ++count[6];
            cached_lengths[request] = -1;
            continue;
        }
        logical_rows += length;
        const auto stable = std::max(int64_t(0), length - tail_rows);
        auto previous = cached_lengths[request];
        TORCH_CHECK(previous >= -1 && previous <= table.size(1),
                    "GQA cached prefix length outside table");
        auto *cached_mask = cached_masks + request * pages.numel();
        bool rebuild = previous < 0 || previous > stable;
        if (!rebuild && previous) {
            count[1] += previous;
            rebuild = std::memcmp(current + request * row_bytes, saved + request * row_bytes,
                                  previous * table.element_size()) != 0;
        }
        if (rebuild) {
            // Also covers shrink/rollback, prefix remapping, and reused slots.
            // No other request's mask is cleared, even if pages are shared.
            std::fill(cached_mask, cached_mask + pages.numel(), 0);
            previous = 0;
            cached_lengths[request] = -1;
            ++count[4];
        } else {
            ++count[3];
        }
        for (int64_t token = previous; token < stable; ++token) {
            const auto slot = gqa_sdma_index(table, request * table.size(1) + token);
            TORCH_CHECK(slot >= 0 && slot < capacity_rows, "GQA cached physical slot outside pool");
            cached_mask[slot / page_rows] = 1;
        }
        count[2] += stable - previous;
        if (stable > previous)
            std::memcpy(saved + request * row_bytes + previous * table.element_size(),
                        current + request * row_bytes + previous * table.element_size(),
                        (stable - previous) * table.element_size());
        cached_lengths[request] = stable;
        for (int64_t page = 0; page < pages.numel(); ++page) mask[page] |= cached_mask[page];
        // The uncommitted MTP tail is always regenerated, never persisted in
        // the prefix mask. Rejected tail pages cannot leak into later plans.
        for (int64_t token = stable; token < length; ++token) {
            const auto slot = gqa_sdma_index(table, request * table.size(1) + token);
            TORCH_CHECK(slot >= 0 && slot < capacity_rows, "GQA cached tail slot outside pool");
            mask[slot / page_rows] = 1;
        }
        count[5] += length - stable;
    }
    auto *values = stats.data_ptr<int64_t>();
    values[0] += 1;
    values[1] = logical_rows;
    values[2] = 0;
    for (int64_t page = 0; page < pages.numel(); ++page) values[2] += mask[page];
    values[3] = values[6] = values[7] = 0;
    count[7] += values[2];
}

void kupl_sdma_gqa_copy_pages(at::Tensor dst_key, at::Tensor dst_value,
                             at::Tensor src_key, at::Tensor src_value,
                             at::Tensor pages, at::Tensor stats,
                             at::Tensor events, at::Tensor event_count,
                             int64_t page_rows)
{
    const auto capacity_rows = src_key.size(0);
    TORCH_CHECK(capacity_rows > 0 && page_rows > 0 && src_key.dim() >= 2 && src_value.sizes() == src_key.sizes() &&
                    dst_key.sizes() == src_key.sizes() && dst_value.sizes() == src_key.sizes(),
                "GQA SDMA K/V geometry mismatch");
    for (const auto &t : {src_key, src_value, dst_key, dst_value})
        TORCH_CHECK(t.device().is_cpu() && t.is_contiguous() &&
                        t.scalar_type() == src_key.scalar_type(),
                    "GQA SDMA K/V must be matching contiguous CPU tensors");
    TORCH_CHECK(pages.device().is_cpu() && pages.is_contiguous() &&
                    pages.scalar_type() == at::kInt && pages.dim() == 1 &&
                    pages.numel() == (capacity_rows + page_rows - 1) / page_rows &&
                    stats.device().is_cpu() && stats.is_contiguous() &&
                    stats.scalar_type() == at::kLong && stats.numel() == 8 &&
                    events.device().is_cpu() && events.is_contiguous() &&
                    events.scalar_type() == at::kInt &&
                    event_count.device().is_cpu() && event_count.is_contiguous() &&
                    event_count.scalar_type() == at::kInt && event_count.numel() == 1,
                "GQA SDMA copy metadata mismatch");
    const auto row_bytes = src_key.numel() / capacity_rows * src_key.element_size();
    const auto *mask = pages.data_ptr<int32_t>();
    // First validate the whole plan and event capacity before issuing any DMA.
    int64_t required_events = 0, pair_bytes = 0, ranges = 0;
    for (int64_t page = 0; page < pages.numel();) {
        TORCH_CHECK(mask[page] == 0 || mask[page] == 1, "GQA SDMA invalid page mask");
        if (!mask[page]) { ++page; continue; }
        const auto begin = page++;
        while (page < pages.numel() && mask[page] == 1) ++page;
        const auto stop_row = std::min(page * page_rows, capacity_rows);
        const auto bytes = (stop_row - begin * page_rows) * row_bytes;
        required_events += 2 * ((bytes + kSwapChunkBytes - 1) / kSwapChunkBytes);
        pair_bytes += 2 * bytes;
        ++ranges;
    }
    const auto prior_events = event_count.data_ptr<int32_t>()[0];
    TORCH_CHECK(prior_events >= 0 && prior_events + required_events <= events.numel() &&
                    prior_events + required_events <= swap_max_pending_events(),
                "GQA SDMA event capacity exceeded before submission");
    for (int64_t page = 0; page < pages.numel();) {
        if (!mask[page]) { ++page; continue; }
        const auto begin = page++;
        while (page < pages.numel() && mask[page] == 1) ++page;
        const auto offset = begin * page_rows * row_bytes;
        const auto bytes = (std::min(page * page_rows, capacity_rows) - begin * page_rows) * row_bytes;
        kupl_sdma_memcpy_chunked(dst_key, src_key, events, event_count,
                                offset, offset, bytes, kSwapChunkBytes, swap_max_pending_events());
        kupl_sdma_memcpy_chunked(dst_value, src_value, events, event_count,
                                offset, offset, bytes, kSwapChunkBytes, swap_max_pending_events());
    }
    auto *values = stats.data_ptr<int64_t>();
    values[3] = pair_bytes;
    values[4] += pair_bytes;  // cumulative actual submitted bytes per owner
    values[5] += 1;          // layer-pair submissions per owner
    values[6] = ranges;
    values[7] = required_events;
}

// ==========================================================================
// Block-wise KV swap-in (DDR -> HBM), graph-op entry point
// ==========================================================================
//
// Issues one SDMA event per block (independent of whether ids are
// consecutive), appending the events to the caller's event table.

void kupl_sdma_kv_block_swapin(at::Tensor dst_hbm, at::Tensor src_ddr, at::Tensor ddr_block_ids,
                               at::Tensor hbw_block_ids, int64_t block_bytes, at::Tensor event_tensor,
                               at::Tensor event_num_tensor)
{
    TORCH_CHECK(dst_hbm.is_contiguous(), "kupl_sdma_kv_block_swapin: dst_hbm must be contiguous");
    TORCH_CHECK(src_ddr.is_contiguous(), "kupl_sdma_kv_block_swapin: src_ddr must be contiguous");
    TORCH_CHECK(ddr_block_ids.dim() == 1 && hbw_block_ids.dim() == 1,
                "kupl_sdma_kv_block_swapin: block id tensors must be 1D");
    TORCH_CHECK(ddr_block_ids.size(0) == hbw_block_ids.size(0),
                "kupl_sdma_kv_block_swapin: ddr_block_ids and hbw_block_ids length mismatch");
    TORCH_CHECK(block_bytes > 0, "kupl_sdma_kv_block_swapin: block_bytes must be positive");
    TORCH_CHECK(dst_hbm.dtype() == src_ddr.dtype(), "kupl_sdma_kv_block_swapin: dtype mismatch (dst=", dst_hbm.dtype(),
                ", src=", src_ddr.dtype(), ")");
    TORCH_CHECK(ddr_block_ids.scalar_type() == at::kInt && hbw_block_ids.scalar_type() == at::kInt,
                "kupl_sdma_kv_block_swapin: block id tensors must be int32");

    int64_t n_blocks = ddr_block_ids.size(0);
    if (n_blocks == 0) return;
    check_event_table(event_tensor, event_num_tensor.item<int>(), n_blocks,
                      "kupl_sdma_kv_block_swapin");

    uint8_t *dst_base = static_cast<uint8_t *>(dst_hbm.data_ptr());
    const uint8_t *src_base = static_cast<const uint8_t *>(src_ddr.data_ptr());
    int64_t dst_capacity = dst_hbm.numel() * dst_hbm.element_size();
    int64_t src_capacity = src_ddr.numel() * src_ddr.element_size();

    int event_count = event_num_tensor.item<int>();
    int next_slot = event_count;
    int *event_ptr = event_tensor.data_ptr<int>();

    const int32_t *ddr_ids = ddr_block_ids.data_ptr<int32_t>();
    const int32_t *hbw_ids = hbw_block_ids.data_ptr<int32_t>();

    for (int64_t i = 0; i < n_blocks; i++) {
        int64_t ddr_offset = static_cast<int64_t>(ddr_ids[i]) * block_bytes;
        int64_t hbw_offset = static_cast<int64_t>(hbw_ids[i]) * block_bytes;
        TORCH_CHECK(hbw_offset + block_bytes <= dst_capacity, "kupl_sdma_kv_block_swapin: dst too small for hbw block ",
                    hbw_ids[i]);
        TORCH_CHECK(ddr_offset + block_bytes <= src_capacity, "kupl_sdma_kv_block_swapin: src too small for ddr block ",
                    ddr_ids[i]);
        int event_id = utils::kupl_get_free_event_id();
        utils::kupl_sdma_async(event_id, dst_base + hbw_offset, src_base + ddr_offset, static_cast<int>(block_bytes),
                               0);
        event_ptr[next_slot] = event_id;
        next_slot++;
    }

    event_num_tensor.data_ptr<int>()[0] = next_slot;
}

// ==========================================================================
// Cross-rank index-K gather (NOT SDMA)
// ==========================================================================
//
// Gathers the local window's blocks from the 8 socket shards into a local
// contiguous buffer with plain memcpy (parallel over pages). Group sync is the
// caller's kupl_win_intra_socket fence; unused runs are zero-block runs.
void shm_index_k_gather_kunpeng(
    at::Tensor shard,
    at::Tensor dst,
    at::Tensor run_num,
    at::Tensor owners,
    at::Tensor src_offsets,
    at::Tensor dst_offsets,
    at::Tensor run_blocks,
    int64_t block_bytes,
    int64_t phase,
    int64_t group_rank,
    int64_t group_size)
{
    TORCH_CHECK(shard.is_contiguous(), "shm_index_k_gather_kunpeng: shard must be contiguous");
    TORCH_CHECK(shard.dim() == 3 && shard.size(0) == 2,
                "shm_index_k_gather_kunpeng: shard must be [2, tokens, dim]");
    TORCH_CHECK(dst.is_contiguous(), "shm_index_k_gather_kunpeng: dst must be contiguous");
    TORCH_CHECK(is_shm(shard.data_ptr()), "shm_index_k_gather_kunpeng: shard must be SHM");
    TORCH_CHECK(block_bytes > 0, "shm_index_k_gather_kunpeng: block_bytes must be positive");
    TORCH_CHECK(phase == 0 || phase == 1, "shm_index_k_gather_kunpeng: phase must be 0 or 1");
    TORCH_CHECK(group_size == 8 && group_rank >= 0 && group_rank < 8,
                "shm_index_k_gather_kunpeng: CP gather is socket-group only (8 ranks)");
    TORCH_CHECK(run_num.numel() >= 1, "shm_index_k_gather_kunpeng: run_num must have one element");
    const int64_t max_runs = owners.size(0);
    TORCH_CHECK(owners.dim() == 1 && src_offsets.dim() == 1 && dst_offsets.dim() == 1 &&
                    run_blocks.dim() == 1 && src_offsets.size(0) == max_runs &&
                    dst_offsets.size(0) == max_runs && run_blocks.size(0) == max_runs,
                "shm_index_k_gather_kunpeng: run metadata shape mismatch");
    TORCH_CHECK(owners.scalar_type() == at::kInt && src_offsets.scalar_type() == at::kInt &&
                    dst_offsets.scalar_type() == at::kInt && run_blocks.scalar_type() == at::kInt,
                "shm_index_k_gather_kunpeng: run metadata must be int32");

    int64_t n_runs = run_num.scalar_type() == at::kInt
                         ? static_cast<int64_t>(run_num.data_ptr<int32_t>()[0])
                         : static_cast<int64_t>(run_num.data_ptr<int64_t>()[0]);
    TORCH_CHECK(n_runs >= 0 && n_runs <= max_runs, "shm_index_k_gather_kunpeng: run_num ",
                n_runs, " outside [0, ", max_runs, "]");
    if (n_runs == 0) return;

    const int G = 8;
    const int intra_rank = get_intra_node_rank();
    const int group_start = intra_rank - static_cast<int>(group_rank);
    TORCH_CHECK(group_start >= 0 && group_start % G == 0,
                "shm_index_k_gather_kunpeng: CP group is not a socket-aligned "
                "8-rank group (intra_rank=", intra_rank,
                ", group_rank=", group_rank, ")");
    const int64_t shard_phase_bytes = shard.numel() * shard.element_size() / 2;
    const int64_t dst_capacity = dst.numel() * dst.element_size();
    uint8_t *dst_base = static_cast<uint8_t *>(dst.data_ptr());
    const int32_t *owner_ids = owners.data_ptr<int32_t>();
    const int32_t *src_ids = src_offsets.data_ptr<int32_t>();
    const int32_t *dst_ids = dst_offsets.data_ptr<int32_t>();
    const int32_t *blocks = run_blocks.data_ptr<int32_t>();

    std::vector<int64_t> prefix(n_runs + 1, 0);
    int64_t total_pages = 0;
    for (int64_t r = 0; r < n_runs; ++r) {
        const int64_t n_blocks = blocks[r];
        TORCH_CHECK(n_blocks >= 0, "shm_index_k_gather_kunpeng: run ", r,
                    " has negative block count");
        if (n_blocks == 0) {
            prefix[r + 1] = total_pages;
            continue;
        }
        TORCH_CHECK(owner_ids[r] >= 0 && owner_ids[r] < G,
                    "shm_index_k_gather_kunpeng: run ", r, " has invalid owner");
        TORCH_CHECK(src_ids[r] >= 0 && dst_ids[r] >= 0,
                    "shm_index_k_gather_kunpeng: run ", r, " has negative offset");
        const int64_t run_bytes = n_blocks * block_bytes;
        TORCH_CHECK(static_cast<int64_t>(src_ids[r]) * block_bytes + run_bytes <= shard_phase_bytes,
                    "shm_index_k_gather_kunpeng: run ", r, " exceeds shard capacity");
        TORCH_CHECK(static_cast<int64_t>(dst_ids[r]) * block_bytes + run_bytes <= dst_capacity,
                    "shm_index_k_gather_kunpeng: run ", r, " exceeds dst capacity");
        total_pages += n_blocks;
        prefix[r + 1] = total_pages;
    }
    if (total_pages == 0) return;

    std::array<const uint8_t *, 8> peer_phase{};
    for (int p = 0; p < G; ++p) {
        void *peer_shard = nullptr;
        get_peer_shm_baseptr(group_start + p, shard.data_ptr(), &peer_shard);
        peer_phase[p] = static_cast<const uint8_t *>(peer_shard) +
                        static_cast<int64_t>(phase) * shard_phase_bytes;
    }

    kutacc::parallel_for(0, total_pages, 1, [&](int64_t begin, int64_t end) {
        int64_t run = static_cast<int64_t>(
                          std::upper_bound(prefix.begin(), prefix.end(), begin) -
                          prefix.begin()) -
                      1;
        for (int64_t page = begin; page < end; ++page) {
            while (run + 1 < n_runs && prefix[run + 1] <= page) {
                ++run;
            }
            const int64_t local_page = page - prefix[run];
            const uint8_t *src = peer_phase[owner_ids[run]] +
                                 static_cast<int64_t>(src_ids[run]) * block_bytes +
                                 local_page * block_bytes;
            uint8_t *out = dst_base +
                           static_cast<int64_t>(dst_ids[run]) * block_bytes +
                           local_page * block_bytes;
            std::memcpy(out, src, static_cast<size_t>(block_bytes));
        }
    });
}

// ==========================================================================
// Torch library registration (eager mode)
// ==========================================================================

TORCH_LIBRARY_FRAGMENT(sgl_kernel, m)
{
    m.def("get_sdma_event_num() -> int");
    m.impl("get_sdma_event_num", get_sdma_event_num);

    m.def("kupl_sdma_init(int sdmathreshold) -> ()");
    m.impl("kupl_sdma_init", kupl_sdma_init_torch);

    m.def("kupl_sdma_clear() -> ()");
    m.impl("kupl_sdma_clear", kupl_sdma_clear_torch);

    m.def("kupl_get_free_event_id() -> int");
    m.impl("kupl_get_free_event_id", kupl_get_free_event_id_torch);

    m.def(
        "kupl_sdma_async(int event_id, Tensor dst, Tensor src, int dst_byte_offset, int src_byte_offset, int "
        "byte_counts) -> ()");
    m.impl("kupl_sdma_async", kupl_sdma_async_torch);

    m.def("kupl_sdma_wait(int event_id) -> ()");
    m.impl("kupl_sdma_wait", kupl_sdma_wait_torch);

    m.def(
        "kupl_sdma_memcpy_chunked(Tensor dst, Tensor src, "
        "Tensor(a!) event_tensor, Tensor(b!) event_num_tensor, "
        "int dst_byte_offset, int src_byte_offset, "
        "int total_bytes, int chunk_bytes, int max_pending_events) -> ()");
    m.impl("kupl_sdma_memcpy_chunked", kupl_sdma_memcpy_chunked);

    m.def(
        "kupl_sdma_wait_all(Tensor event_tensor, Tensor(b!) event_num_tensor) -> ()");
    m.impl("kupl_sdma_wait_all", kupl_sdma_wait_all);

    m.def(
        "kupl_sdma_kv_swapin(Tensor dst, Tensor src, "
        "Tensor(a!) event_tensor, Tensor(b!) event_num_tensor, "
        "int total_bytes) -> ()");
    m.impl("kupl_sdma_kv_swapin", kupl_sdma_kv_swapin);

    m.def("kupl_sdma_gqa_prepare_pages(Tensor table, Tensor requests, Tensor lengths, "
          "Tensor(a!) pages, Tensor(b!) stats, int capacity_rows, int page_rows) -> ()");
    m.impl("kupl_sdma_gqa_prepare_pages", kupl_sdma_gqa_prepare_pages);
    m.def("kupl_sdma_gqa_prepare_pages_cached(Tensor table, Tensor requests, Tensor lengths, "
          "Tensor(a!) pages, Tensor(b!) stats, Tensor(c!) saved_table, Tensor(d!) saved_pages, "
          "Tensor(e!) saved_lengths, Tensor(f!) counters, "
          "int capacity_rows, int page_rows, int tail_rows) -> ()");
    m.impl("kupl_sdma_gqa_prepare_pages_cached", kupl_sdma_gqa_prepare_pages_cached);
    m.def("kupl_sdma_gqa_copy_pages(Tensor(a!) dst_key, Tensor(b!) dst_value, "
          "Tensor src_key, Tensor src_value, Tensor pages, Tensor(c!) stats, "
          "Tensor(d!) events, Tensor(e!) event_count, int page_rows) -> ()");
    m.impl("kupl_sdma_gqa_copy_pages", kupl_sdma_gqa_copy_pages);

    m.def(
        "kupl_sdma_kv_block_swapin(Tensor dst_hbm, Tensor src_ddr, "
        "Tensor ddr_block_ids, Tensor hbw_block_ids, "
        "int block_bytes, Tensor(a!) event_tensor, Tensor(b!) event_num_tensor) -> ()");
    m.impl("kupl_sdma_kv_block_swapin", kupl_sdma_kv_block_swapin);

    m.def(
        "shm_index_k_gather_kunpeng(Tensor shard, Tensor(a!) dst, "
        "Tensor run_num, Tensor owners, Tensor src_offsets, Tensor dst_offsets, "
        "Tensor run_blocks, int block_bytes, int phase, int group_rank, int group_size) -> ()");
    m.impl("shm_index_k_gather_kunpeng", shm_index_k_gather_kunpeng);

    m.def(
        "kupl_sdma_set_kv_buffer(Tensor kv_buffer, Tensor loc, Tensor cache_k, "
        "Tensor(a!) event_tensor, Tensor(b!) event_num_tensor) -> ()");
    m.impl("kupl_sdma_set_kv_buffer", kupl_sdma_set_kv_buffer);

    m.def(
        "kupl_sdma_set_kv_buffer_2(Tensor kv_buffer, Tensor loc, "
        "Tensor k_nope, Tensor k_pe, "
        "Tensor(a!) event_tensor, Tensor(b!) event_num_tensor) -> ()");
    m.impl("kupl_sdma_set_kv_buffer_2", kupl_sdma_set_kv_buffer_2);
}

// ==========================================================================
// Graph-op registration (replay mode)
// ==========================================================================

static KernelRegistrar _r_sdma_memcpy_chunked(
    "kupl_sdma_memcpy_chunked",
    make_dispatch_v<decltype(&kupl_sdma_memcpy_chunked), &kupl_sdma_memcpy_chunked>);

static KernelRegistrar _r_sdma_wait_all(
    "kupl_sdma_wait_all",
    make_dispatch_v<decltype(&kupl_sdma_wait_all), &kupl_sdma_wait_all>);

static KernelRegistrar _r_sdma_kv_swapin("kupl_sdma_kv_swapin",
                                         make_dispatch_v<decltype(&kupl_sdma_kv_swapin), &kupl_sdma_kv_swapin>);

static KernelRegistrar _r_sdma_kv_block_swapin(
    "kupl_sdma_kv_block_swapin", make_dispatch_v<decltype(&kupl_sdma_kv_block_swapin), &kupl_sdma_kv_block_swapin>);

static KernelRegistrar _r_shm_index_k_gather(
    "shm_index_k_gather_kunpeng",
    make_dispatch_v<decltype(&shm_index_k_gather_kunpeng), &shm_index_k_gather_kunpeng>);

static KernelRegistrar _r_sdma_set_kv_buffer(
    "kupl_sdma_set_kv_buffer", make_dispatch_v<decltype(&kupl_sdma_set_kv_buffer), &kupl_sdma_set_kv_buffer>);

static KernelRegistrar _r_sdma_set_kv_buffer_2(
    "kupl_sdma_set_kv_buffer_2", make_dispatch_v<decltype(&kupl_sdma_set_kv_buffer_2), &kupl_sdma_set_kv_buffer_2>);

static KernelRegistrar _r_sdma_gqa_prepare_pages(
    "kupl_sdma_gqa_prepare_pages",
    make_dispatch_v<decltype(&kupl_sdma_gqa_prepare_pages), &kupl_sdma_gqa_prepare_pages>);
static KernelRegistrar _r_sdma_gqa_copy_pages(
    "kupl_sdma_gqa_copy_pages",
    make_dispatch_v<decltype(&kupl_sdma_gqa_copy_pages), &kupl_sdma_gqa_copy_pages>);
static KernelRegistrar _r_sdma_gqa_prepare_pages_cached(
    "kupl_sdma_gqa_prepare_pages_cached",
    make_dispatch_v<decltype(&kupl_sdma_gqa_prepare_pages_cached), &kupl_sdma_gqa_prepare_pages_cached>);
