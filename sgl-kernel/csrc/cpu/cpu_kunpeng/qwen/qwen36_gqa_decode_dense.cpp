// Dense GQA decode attention (Qwen3-style: 16 query heads / 8 KV heads / 128).
//
// The Qwen3.5 kernels are specialised for 2 query heads / 1 KV head / head_dim
// 256. This kernel keeps the same stable FP32 softmax and BF16 rounding, but
// derives the head geometry from the tensors and maps each query head onto its
// KV head (GQA) instead of expanding the cache.
//
// Rows of 384 tokens or more are split across the KuTACC executor pool.  The
// split keeps every reduction order intact, so the pooled route returns the
// same bits as the serial one:
//   QK^T   partition tokens (independent), one K row serves its whole GQA group
//   softmax one task per query head (the FP32 max/exp/sum chain stays in order)
//   P*V    one task per (KV head, 64-byte column block); each column still walks
//          tokens 0..L-1, and a block is exactly one cache line of BF16, so no
//          line is fetched by two workers.
#include <arm_bf16.h>
#include <arm_sve.h>
#include <kutacc.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

inline float bf16_to_float(uint16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

inline uint16_t float_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t rounding_bias = 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

#if defined(__ARM_FEATURE_SVE_BF16)
// One QK^T dot product.  The SVE accumulation and reduction order lives here
// only, so the serial and pooled routes cannot drift apart bit-wise.
inline float qk_dot_bf16(const uint16_t *query_head, const uint16_t *key_head,
                         int64_t head_dim, int64_t lanes) {
    const svbool_t pg16 = svptrue_b16();
    const svbool_t pg32 = svptrue_b32();
    svfloat32_t accumulator = svdup_f32(0.0f);
    for (int64_t column = 0; column < head_dim; column += lanes) {
        accumulator = svbfdot_f32(
            accumulator,
            svld1_bf16(pg16, reinterpret_cast<const bfloat16_t *>(query_head + column)),
            svld1_bf16(pg16, reinterpret_cast<const bfloat16_t *>(key_head + column)));
    }
    return svaddv_f32(pg32, accumulator);
}
#endif

} // namespace

extern "C" __attribute__((visibility("default"))) int
qwen36_gqa_decode_dense_bf16_with_workspace(
    const uint16_t *__restrict query, const uint16_t *__restrict key_cache,
    const uint16_t *__restrict value_cache, const int32_t *__restrict token_index,
    uint16_t *__restrict output, float *__restrict score_scratch,
    int64_t sequence_length, int64_t cache_tokens, int64_t query_heads,
    int64_t kv_heads, int64_t head_dim, int64_t kv_row_stride,
    float softmax_scale, float *__restrict pv_workspace, int64_t pv_numel) {
    if (!pv_workspace || pv_numel < query_heads * head_dim) return 4;
    if (query == nullptr || key_cache == nullptr || value_cache == nullptr ||
        token_index == nullptr || output == nullptr || score_scratch == nullptr ||
        sequence_length <= 0 || cache_tokens <= 0 || query_heads <= 0 || kv_heads <= 0 ||
        query_heads % kv_heads != 0 || head_dim <= 0 || head_dim % 64 != 0 ||
        kv_row_stride < kv_heads * head_dim || !std::isfinite(softmax_scale)) {
        return 1;
    }

#if !defined(__ARM_FEATURE_SVE_BF16)
    return 2;
#else
    const int64_t lanes = static_cast<int64_t>(svcnth());
    const int64_t group = query_heads / kv_heads;
    const int64_t workers = std::max<int64_t>(1, kutacc::get_thread_num());
    // Short rows stay out of the executor pool: the per-launch handshake costs
    // more than the work, and this is the same 384 cut-off the Qwen3.5 decode
    // dispatch uses to choose its parallel variant.
    const bool pooled = workers > 1 && sequence_length >= 384;

    // Validate every slot once before the first KV or output write, matching
    // the existing Qwen3.5 kernels' all-or-nothing contract.
    for (int64_t token = 0; token < sequence_length; ++token) {
        const int64_t source = static_cast<int64_t>(token_index[token]);
        if (source < 0 || source >= cache_tokens) return 3;
    }

    // QK^T: every (query head, token) pair is one SVE dot product. A GQA group
    // shares one physical KV head, so no expanded cache is materialised.
    if (!pooled) {
        for (int64_t head = 0; head < query_heads; ++head) {
            const int64_t kv_head = head / group;
            const uint16_t *q_head = query + head * head_dim;
            float *scores = score_scratch + head * sequence_length;
            for (int64_t token = 0; token < sequence_length; ++token) {
                const int64_t source = static_cast<int64_t>(token_index[token]);
                const uint16_t *key =
                    key_cache + source * kv_row_stride + kv_head * head_dim;
                scores[token] = qk_dot_bf16(q_head, key, head_dim, lanes) * softmax_scale;
            }
        }
    } else {
        // Tokens are independent, so they partition without touching any
        // reduction order.  Each worker walks one K row per token and feeds it
        // to the whole GQA group, so every cached key line is fetched once
        // instead of once per query head.
        const int64_t token_grain =
            std::max<int64_t>(1, (sequence_length + workers - 1) / workers);
        kutacc::parallel_for(0, sequence_length, token_grain, [&](int64_t begin, int64_t end) {
            for (int64_t token = begin; token < end; ++token) {
                const int64_t source = static_cast<int64_t>(token_index[token]);
                const uint16_t *row = key_cache + source * kv_row_stride;
                for (int64_t kv_head = 0; kv_head < kv_heads; ++kv_head) {
                    const uint16_t *key = row + kv_head * head_dim;
                    for (int64_t inner = 0; inner < group; ++inner) {
                        const int64_t head = kv_head * group + inner;
                        score_scratch[head * sequence_length + token] =
                            qk_dot_bf16(query + head * head_dim, key, head_dim, lanes) *
                            softmax_scale;
                    }
                }
            }
        });
    }

    // Stable FP32 softmax in place, one independent row per query head.  Each
    // head keeps its own max/exp/sum chain, so the split is bit-exact.
    auto softmax_head = [&](int64_t head) {
        float *scores = score_scratch + head * sequence_length;
        float maximum = scores[0];
        for (int64_t token = 1; token < sequence_length; ++token) {
            maximum = std::max(maximum, scores[token]);
        }
        float denominator = 0.0f;
        for (int64_t token = 0; token < sequence_length; ++token) {
            const float probability = std::exp(scores[token] - maximum);
            scores[token] = probability;
            denominator += probability;
        }
        const float reciprocal = 1.0f / denominator;
#pragma clang loop vectorize(enable) interleave(enable)
        for (int64_t token = 0; token < sequence_length; ++token) {
            scores[token] *= reciprocal;
        }
    };
    if (pooled) {
        kutacc::parallel_for(0, query_heads, 1, [&](int64_t begin, int64_t end) {
            for (int64_t head = begin; head < end; ++head) softmax_head(head);
        });
    } else {
        for (int64_t head = 0; head < query_heads; ++head) softmax_head(head);
    }

    // P*V: each column accumulates tokens strictly in 0..L-1 order, so the
    // column range is the only thing that may be split across workers.  A block
    // of 32 BF16 values is exactly one 64-byte cache line, which lets the
    // pooled route hand every line to a single worker.
    constexpr int64_t kColumnBlock = 32;
    auto pv_block = [&](int64_t kv_head, int64_t first, int64_t last) {
        for (int64_t token = 0; token < sequence_length; ++token) {
            const int64_t source = static_cast<int64_t>(token_index[token]);
            const uint16_t *value =
                value_cache + source * kv_row_stride + kv_head * head_dim;
            for (int64_t inner = 0; inner < group; ++inner) {
                const int64_t head = kv_head * group + inner;
                const float probability =
                    score_scratch[head * sequence_length + token];
                float *accumulator = pv_workspace + head * head_dim;
#pragma clang loop vectorize(enable) interleave(enable)
                for (int64_t column = first; column < last; ++column) {
                    accumulator[column] += probability * bf16_to_float(value[column]);
                }
            }
        }
        for (int64_t inner = 0; inner < group; ++inner) {
            const int64_t head = kv_head * group + inner;
            const float *accumulator = pv_workspace + head * head_dim;
#pragma clang loop vectorize(enable) interleave(enable)
            for (int64_t column = first; column < last; ++column) {
                output[head * head_dim + column] = float_to_bf16(accumulator[column]);
            }
        }
    };

    std::fill_n(pv_workspace, query_heads * head_dim, 0.0f);
    if (pooled) {
        const int64_t blocks = (head_dim + kColumnBlock - 1) / kColumnBlock;
        kutacc::parallel_for(0, kv_heads * blocks, 1, [&](int64_t begin, int64_t end) {
            for (int64_t task = begin; task < end; ++task) {
                const int64_t kv_head = task / blocks;
                const int64_t first = (task % blocks) * kColumnBlock;
                pv_block(kv_head, first, std::min(first + kColumnBlock, head_dim));
            }
        });
    } else {
        for (int64_t kv_head = 0; kv_head < kv_heads; ++kv_head) {
            pv_block(kv_head, 0, head_dim);
        }
    }
    return 0;
#endif
}
