// GQA graph binding; source-only Flash-Decoding candidate, not runtime validated.
#include <cmath>
#include <cstdint>
#include <kutacc.h>
#include <vector>
#include <ATen/ATen.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <string>
#include <variant>

#include "qwen36_graph_limits.h"

using ScalarArg = std::variant<bool, int64_t, double, std::string>;

// Isolated batched GQA scheduling candidate. Every row calls an existing
// validated C ABI; no dot-product, softmax or accumulation formula is changed.

extern "C" int qwen36_gqa_decode_bf16_serial_with_workspace(const uint16_t *, const uint16_t *,
                                                            const uint16_t *, const int32_t *,
                                                            uint16_t *, float *, int64_t, int64_t,
                                                            int64_t, int64_t, float, float *,
                                                            int64_t);
extern "C" int qwen36_gqa_decode_bf16_parallel_with_workspace(const uint16_t *, const uint16_t *,
                                                              const uint16_t *, const int32_t *,
                                                              uint16_t *, float *, int64_t, int64_t,
                                                              int64_t, int64_t, float, float *,
                                                              int64_t);
extern "C" int qwen36_gqa_decode_dense_bf16_with_workspace(
    const uint16_t *, const uint16_t *, const uint16_t *, const int32_t *, uint16_t *, float *,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, float, float *, int64_t);

// Opt-in split-KV (flash-decoding) driver over libkunpeng_llm SME; see
// qwen36_gqa_splitkv.cpp.  Nonzero return = fall back to the legacy path.
extern "C" int qwen36_gqa_decode_splitkv_bf16(const uint16_t *, const uint16_t *,
                                              const uint16_t *, const int32_t *,
                                              const int32_t *, const int32_t *,
                                              uint16_t *, int64_t, int64_t,
                                              int64_t, int64_t, int64_t, float);

extern "C" int qwen36_gqa_decode_batch_with_workspace(
    const uint16_t *q, const uint16_t *k, const uint16_t *v, const int32_t *table,
    const int32_t *requests, const int32_t *lengths, uint16_t *output, float *scratch,
    int64_t batch, int64_t heads, int64_t capacity, int64_t cache_tokens, int64_t request_slots,
    float scale, int64_t parallel_rows, float *pv_workspace, int64_t pv_numel) {
    if (!pv_workspace || pv_numel < batch * heads * 256)
        return 4;
    if (!q || !k || !v || !table || !requests || !lengths || !output || !scratch || batch < 1 ||
        batch > 32 || (heads != 2 && heads != 6) || capacity < 1 || cache_tokens < 1 ||
        request_slots < 1 || !std::isfinite(scale) || (parallel_rows != 0 && parallel_rows != 1))
        return 1;
    // Validate on the caller before entering worker callbacks.
    for (int64_t row = 0; row < batch; ++row) {
        if (requests[row] < 0 || requests[row] >= request_slots || lengths[row] < 1 ||
            lengths[row] > capacity)
            return 2;
        const auto *indices = table + int64_t(requests[row]) * capacity;
        for (int64_t j = 0; j < lengths[row]; ++j)
            if (indices[j] < 0 || indices[j] >= cache_tokens)
                return 3;
    }
    // Opt-in split-KV route (SGLANG_KUNPENG_GQA_SPLITKV=1, checked inside).
    // Nonzero return = disabled / library missing / misaligned pages -> the
    // legacy path below keeps the reference numerics.
    if (qwen36_gqa_decode_splitkv_bf16(q, k, v, table, requests, lengths, output,
                                       batch, heads, capacity, cache_tokens,
                                       request_slots, scale) == 0)
        return 0;
    int status[32] = {};
    auto row_call = [&](int64_t row, bool serial) {
        auto fn = serial || lengths[row] < 384 ? qwen36_gqa_decode_bf16_serial_with_workspace
                                               : qwen36_gqa_decode_bf16_parallel_with_workspace;
        status[row] =
            fn(q + row * heads * 256, k, v, table + int64_t(requests[row]) * capacity,
               output + row * heads * 256, scratch + (parallel_rows ? row * heads * capacity : 0),
               lengths[row], cache_tokens, heads, 256, scale,
               pv_workspace + (parallel_rows ? row * heads * 256 : 0), heads * 256);
    };
    if (parallel_rows) {
        // One launch for the batch; private scratch/output per request.
        // The called serial kernel never recursively enters the worker pool.
        kutacc::parallel_for(0, batch, 1, [&](int64_t begin, int64_t end) {
            for (int64_t row = begin; row < end; ++row)
                row_call(row, true);
        });
    } else {
        for (int64_t row = 0; row < batch; ++row)
            row_call(row, false);
    }
    for (int64_t row = 0; row < batch; ++row)
        if (status[row])
            return 10 + status[row];
    return 0;
}

extern "C" int qwen36_gqa_decode_batch(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                                       const int32_t *table, const int32_t *requests,
                                       const int32_t *lengths, uint16_t *output, float *scratch,
                                       int64_t batch, int64_t heads, int64_t capacity,
                                       int64_t cache_tokens, int64_t request_slots, float scale,
                                       int64_t parallel_rows) {
    if (batch < 1 || batch > 32 || (heads != 2 && heads != 6))
        return 1;
    std::vector<float> pv(batch * heads * 256);
    return qwen36_gqa_decode_batch_with_workspace(
        q, k, v, table, requests, lengths, output, scratch, batch, heads, capacity, cache_tokens,
        request_slots, scale, parallel_rows, pv.data(), pv.size());
}

// Preserve the public GraphOp ABI; bind this isolated source-only candidate.
extern "C" int64_t qwen36_gqa_flash_decode_workspace_numel(int64_t, int64_t, int64_t);
extern "C" int qwen36_gqa_flash_decode_validated_with_workspace(
    const uint16_t *, const uint16_t *, const uint16_t *, const int32_t *,
    const int32_t *, const int32_t *, uint16_t *, float *, int64_t,
    int64_t, int64_t, int64_t, float);
static std::atomic<uint64_t> calls{0}, parallel_calls{0}, fallback_calls{0};
extern "C" uint64_t qwen_graph_gqa_rows_calls() { return calls.load(); }
extern "C" uint64_t qwen_graph_gqa_rows_parallel_calls() { return parallel_calls.load(); }
extern "C" uint64_t qwen_graph_gqa_rows_fallback_calls() { return fallback_calls.load(); }
extern "C" void qwen_graph_gqa_rows_dispatch(std::vector<at::Tensor> &t,
                                             const std::vector<ScalarArg> &s) {
    TORCH_CHECK(t.size() == 8 && s.size() == 1, "GQA rows ABI");
    for (auto &x : t)
        TORCH_CHECK(x.device().is_cpu() && x.is_contiguous(), "GQA rows CPU contiguous");
    for (int i : {0, 1, 2, 6})
        TORCH_CHECK(t[i].scalar_type() == at::kBFloat16, "GQA rows BF16");
    TORCH_CHECK(t[3].scalar_type() == at::kInt && t[7].scalar_type() == at::kFloat,
                "GQA rows table/scratch dtype");
    for (int i : {4, 5})
        TORCH_CHECK(t[i].scalar_type() == at::kInt || t[i].scalar_type() == at::kLong,
                    "GQA rows metadata dtype");
    TORCH_CHECK(t[0].dim() == 3 && t[1].dim() == 3 && t[2].sizes() == t[1].sizes() &&
                    t[3].dim() == 2,
                "GQA rows ranks");
    auto b = t[0].size(0), h = t[0].size(1), dim = t[0].size(2), cap = t[3].size(1);
    const auto kv_heads = t[1].size(1);
    const bool dense = !(h == 2 || h == 6) || dim != 256 || kv_heads != 1;
    const auto scratch_rows = std::min<int64_t>(b, 32);
    // TP16 uses the validated Flash-Decoding layout; dense GQA reuses the
    // eager decode scratch layout (score scratch + per-row PV workspace).
    const auto required = dense
        ? scratch_rows * h * (cap + dim)
        : qwen36_gqa_flash_decode_workspace_numel(scratch_rows, h, cap);
    TORCH_CHECK(b >= 1 && b <= qwen_graph_limits::decode_tokens && h > 0 && dim > 0 &&
                    dim % 64 == 0 && kv_heads > 0 && h % kv_heads == 0 &&
                    t[1].size(2) == dim && t[4].numel() == b && t[5].numel() == b &&
                    t[6].sizes() == t[0].sizes() && cap > 0 && t[1].size(0) > 0 &&
                    t[3].size(0) > 0 && t[7].dim() == 1 && required > 0 &&
                    t[7].numel() >= required,
                "GQA rows shapes");
    const uintptr_t scratch_begin = reinterpret_cast<uintptr_t>(t[7].data_ptr());
    const uintptr_t scratch_end = scratch_begin + t[7].numel() * t[7].element_size();
    for (size_t i = 0; i < t.size(); ++i)
        if (i != 7) {
            const uintptr_t begin = reinterpret_cast<uintptr_t>(t[i].data_ptr());
            const uintptr_t end = begin + t[i].numel() * t[i].element_size();
            TORCH_CHECK(scratch_end <= begin || end <= scratch_begin,
                        "GQA scratch must not alias tensors");
        }
    int32_t req[qwen_graph_limits::decode_tokens], len[qwen_graph_limits::decode_tokens];
    for (int64_t j = 0; j < b; ++j) {
        for (int i : {4, 5}) {
            auto value = t[i].scalar_type() == at::kInt ? int64_t(t[i].data_ptr<int32_t>()[j])
                                                        : t[i].data_ptr<int64_t>()[j];
            TORCH_CHECK(value >= 0 && value <= INT32_MAX, "GQA rows metadata range");
            (i == 4 ? req : len)[j] = int32_t(value);
        }
        TORCH_CHECK(req[j] < t[3].size(0) && len[j] >= 1 && len[j] <= cap,
                    "GQA rows request/length");
    }
    const float scale = float(std::get<double>(s[0]));
    TORCH_CHECK(std::isfinite(scale), "GQA rows finite scale");
    // Validate each request's visible prefix once, before any output wave.
    // MTP rows share page-table prefixes but retain distinct causal lengths.
    int32_t unique_req[qwen_graph_limits::decode_tokens];
    int32_t unique_len[qwen_graph_limits::decode_tokens];
    int64_t count = 0;
    for (int64_t row = 0; row < b; ++row) {
        int64_t i = 0;
        while (i < count && unique_req[i] != req[row]) ++i;
        if (i == count) {
            unique_req[count] = req[row];
            unique_len[count++] = len[row];
        } else {
            unique_len[i] = std::max(unique_len[i], len[row]);
        }
    }
    for (int64_t i = 0; i < count; ++i) {
        const auto *indices = t[3].data_ptr<int32_t>() + int64_t(unique_req[i]) * cap;
        for (int64_t token = 0; token < unique_len[i]; ++token)
            TORCH_CHECK(indices[token] >= 0 && indices[token] < t[1].size(0),
                        "GQA rows KV index");
    }
    auto bf = [](const at::Tensor &x) { return reinterpret_cast<const uint16_t *>(x.data_ptr()); };
    // Dense GQA reuses a per-row PV workspace (h * head_dim floats) pooled
    // across the <=32-row wave, so parallel rows never share one buffer.
    std::vector<float> dense_pv;
    if (dense) dense_pv.resize(static_cast<size_t>(scratch_rows * h * dim));
    // The entire graph-owned arena is reused after each completed <=32-row wave.
    // No old full-history score layout or external forward arena is used.
    for (int64_t row = 0; row < b; row += 32) {
        const auto chunk = std::min<int64_t>(32, b - row);
        if (dense) {
            // Shape-generic kernel: one call per row, reusing the same scratch
            // layout as the eager decode op.  Offsets are chunk-local because
            // the reserved blocks are scratch_rows == min(b, 32): indexing with
            // the global row would walk past the pool for b > 32.
            //
            // Rows of 384 tokens or more already spread themselves over the
            // pool inside the kernel, so they stay serial here (a nested launch
            // would be unsafe).  Shorter rows run serially inside the kernel,
            // so those rows can be spread over the pool instead.
            int64_t longest = len[row];
            for (int64_t j = 1; j < chunk; ++j)
                longest = std::max<int64_t>(longest, len[row + j]);
            int status[32] = {};
            auto row_call = [&](int64_t inner) {
                const auto r = row + inner;
                status[inner] = qwen36_gqa_decode_dense_bf16_with_workspace(
                    bf(t[0]) + r * h * dim, bf(t[1]), bf(t[2]),
                    t[3].data_ptr<int32_t>() + int64_t(req[r]) * cap,
                    reinterpret_cast<uint16_t *>(t[6].data_ptr()) + r * h * dim,
                    t[7].data_ptr<float>() + inner * h * cap, len[r], t[1].size(0), h,
                    kv_heads, dim, t[1].stride(0), scale, dense_pv.data() + inner * h * dim,
                    h * dim);
            };
            if (chunk >= 2 && longest < 384) {
                kutacc::parallel_for(0, chunk, 1, [&](int64_t begin, int64_t end) {
                    for (int64_t inner = begin; inner < end; ++inner) row_call(inner);
                });
            } else {
                for (int64_t inner = 0; inner < chunk; ++inner) row_call(inner);
            }
            int rc = 0;
            for (int64_t inner = 0; inner < chunk && rc == 0; ++inner)
                if (status[inner]) rc = status[inner];
            TORCH_CHECK(rc == 0, "GQA rows dense failure ", rc);
        } else {
            const int rc = qwen36_gqa_flash_decode_validated_with_workspace(
                bf(t[0]) + row * h * 256, bf(t[1]), bf(t[2]), t[3].data_ptr<int32_t>(),
                req + row, len + row,
                reinterpret_cast<uint16_t *>(t[6].data_ptr()) + row * h * 256,
                t[7].data_ptr<float>(), t[7].numel(), chunk, h, cap, scale);
            TORCH_CHECK(rc == 0, "GQA Flash-Decoding native failure ", rc);
        }
    }
    ++calls;
    ++parallel_calls; // candidate uses a split phase followed by one merge phase
}
