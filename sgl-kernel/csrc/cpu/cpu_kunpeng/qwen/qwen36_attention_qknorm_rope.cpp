#include <arm_bf16.h>
#include <arm_sve.h>
#include <kutacc.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int64_t kQueryHeads = 2;
constexpr int64_t kKeyHeads = 1;
constexpr int64_t kHeadDim = 256;
constexpr int64_t kRotaryDim = 64;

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

inline float round_to_bf16_float(float value) { return bf16_to_float(float_to_bf16(value)); }

inline bool valid_common(const uint16_t *query, const uint16_t *key, uint16_t *query_output,
                         uint16_t *key_output, int64_t rows) {
    return query != nullptr && key != nullptr && query_output != nullptr && key_output != nullptr &&
           rows > 0 && query_output != query && query_output != key && key_output != query &&
           key_output != key && query_output != key_output;
}

int run_qknorm(uint16_t *query, uint16_t *key, const uint16_t *query_weight,
               const uint16_t *key_weight, uint16_t *query_output, uint16_t *key_output,
               int64_t rows, int64_t query_heads, int64_t key_heads, int64_t head_dim, float eps) {
    if (!valid_common(query, key, query_output, key_output, rows) || query_weight == nullptr ||
        key_weight == nullptr || query_heads <= 0 || key_heads <= 0 || head_dim <= 0 ||
        !std::isfinite(eps) || eps < 0.0f) {
        return 1;
    }
    kutacc::rmsnorm<false>(rows * query_heads, head_dim, reinterpret_cast<bfloat16_t *>(query),
                           head_dim, reinterpret_cast<const bfloat16_t *>(query_weight), eps,
                           nullptr, reinterpret_cast<bfloat16_t *>(query_output));
    kutacc::rmsnorm<false>(rows * key_heads, head_dim, reinterpret_cast<bfloat16_t *>(key),
                           head_dim, reinterpret_cast<const bfloat16_t *>(key_weight), eps, nullptr,
                           reinterpret_cast<bfloat16_t *>(key_output));
    return 0;
}

// Per-head RMSNorm that reads rows with an arbitrary row stride, so callers can
// feed a q/k view split out of the fused QKV tensor without an extra copy.
// Kept only for targets without SVE; the SVE path below fuses norm and RoPE.
#if !defined(__ARM_FEATURE_SVE)
inline void rmsnorm_strided(const uint16_t *x, const uint16_t *weight, uint16_t *out,
                            int64_t rows, int64_t row_stride, int64_t heads,
                            int64_t head_dim, float eps) {
    const float inv_dim = 1.0f / static_cast<float>(head_dim);
    for (int64_t row = 0; row < rows; ++row) {
        const uint16_t *src_row = x + row * row_stride;
        uint16_t *dst_row = out + row * heads * head_dim;
        for (int64_t head = 0; head < heads; ++head) {
            const uint16_t *src = src_row + head * head_dim;
            uint16_t *dst = dst_row + head * head_dim;
            float sum = 0.0f;
#pragma clang loop vectorize(enable)
            for (int64_t i = 0; i < head_dim; ++i) {
                const float v = bf16_to_float(src[i]);
                sum += v * v;
            }
            const float rstd = 1.0f / std::sqrt(sum * inv_dim + eps);
#pragma clang loop vectorize(enable)
            for (int64_t i = 0; i < head_dim; ++i) {
                dst[i] = float_to_bf16(bf16_to_float(src[i]) * rstd *
                                       bf16_to_float(weight[i]));
            }
        }
    }
}
#endif

template <bool kEagerRounding>
inline void rotate_one_head_inplace(uint16_t *__restrict data, const uint16_t *__restrict cos,
                                    const uint16_t *__restrict sin, int64_t half) {
#pragma clang loop vectorize(enable) interleave(enable)
    for (int64_t index = 0; index < half; ++index) {
        const float first = bf16_to_float(data[index]);
        const float second = bf16_to_float(data[index + half]);
        const float cosine = bf16_to_float(cos[index]);
        const float sine = bf16_to_float(sin[index]);
        if constexpr (kEagerRounding) {
            const float first_cos = round_to_bf16_float(first * cosine);
            const float second_sin = round_to_bf16_float(second * sine);
            const float second_cos = round_to_bf16_float(second * cosine);
            const float first_sin = round_to_bf16_float(first * sine);
            data[index] = float_to_bf16(first_cos - second_sin);
            data[index + half] = float_to_bf16(second_cos + first_sin);
        } else {
            data[index] = float_to_bf16(first * cosine - second * sine);
            data[index + half] = float_to_bf16(second * cosine + first * sine);
        }
    }
}

// Shape-generic single-axis RoPE: heads/head_dim/rotary_dim are runtime
// parameters.  Used by the TP16 partial-NeoX entry and the dense GQA entry.
template <bool kEagerRounding>
int apply_rope_inplace(uint16_t *query, uint16_t *key, const uint16_t *cos_sin_cache,
                       const int64_t *positions, int64_t rows, int64_t cache_rows,
                       int64_t query_heads, int64_t key_heads, int64_t head_dim,
                       int64_t rotary_dim) {
    if (query == nullptr || key == nullptr || cos_sin_cache == nullptr || positions == nullptr ||
        rows <= 0 || cache_rows <= 0 || query_heads <= 0 || key_heads <= 0 || head_dim <= 0 ||
        rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim % 2) != 0) {
        return 1;
    }
    const int64_t half = rotary_dim / 2;
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t position = positions[row];
        if (position < 0 || position >= cache_rows)
            return 2;
        const uint16_t *cache_row = cos_sin_cache + position * rotary_dim;
        const uint16_t *cos = cache_row;
        const uint16_t *sin = cache_row + half;
        for (int64_t head = 0; head < query_heads; ++head) {
            rotate_one_head_inplace<kEagerRounding>(
                query + (row * query_heads + head) * head_dim, cos, sin, half);
        }
        for (int64_t head = 0; head < key_heads; ++head) {
            rotate_one_head_inplace<kEagerRounding>(
                key + (row * key_heads + head) * head_dim, cos, sin, half);
        }
    }
    return 0;
}

// M-RoPE variant for the TP16 compact path (fixed 2 Q / 1 KV heads, 256 head
// dim, 64 rotary dim).  Kept separate from the shape-generic variant above so
// the multi-axis selection stays compile-time bounded.
template <bool kEagerRounding>
int apply_rope_inplace_mrope(uint16_t *query, uint16_t *key, const uint16_t *cos_sin_cache,
                             const int64_t *positions, int64_t rows, int64_t cache_rows,
                             int64_t axes, int64_t section_t, int64_t section_h,
                             int64_t section_w, bool interleaved) {
    if (query == nullptr || key == nullptr || cos_sin_cache == nullptr || positions == nullptr ||
        rows <= 0 || cache_rows <= 0 || (axes != 1 && axes != 3) ||
        (axes == 3 && section_t + section_h + section_w != kRotaryDim / 2)) {
        return 1;
    }
    for (int64_t row = 0; row < rows; ++row) {
        uint16_t selected_cos[kRotaryDim / 2], selected_sin[kRotaryDim / 2];
        for (int64_t axis = 0; axis < axes; ++axis) {
            const int64_t position = positions[axis * rows + row];
            if (position < 0 || position >= cache_rows) return 2;
        }
        const uint16_t *cache_row = cos_sin_cache + positions[row] * kRotaryDim;
        const uint16_t *cos = cache_row, *sin = cache_row + kRotaryDim / 2;
        if (axes == 3) {
            for (int64_t i = 0; i < kRotaryDim / 2; ++i) {
                const int64_t axis = interleaved
                    ? ((i % 3 == 1 && i < section_h * 3) ? 1
                       : (i % 3 == 2 && i < section_w * 3) ? 2 : 0)
                    : (i < section_t ? 0 : i < section_t + section_h ? 1 : 2);
                const auto *selected = cos_sin_cache + positions[axis * rows + row] * kRotaryDim;
                selected_cos[i] = selected[i];
                selected_sin[i] = selected[kRotaryDim / 2 + i];
            }
            cos = selected_cos; sin = selected_sin;
        }
        for (int64_t head = 0; head < kQueryHeads; ++head) {
            rotate_one_head_inplace<kEagerRounding>(query + (row * kQueryHeads + head) * kHeadDim,
                                                    cos, sin, kRotaryDim / 2);
        }
        rotate_one_head_inplace<kEagerRounding>(key + row * kKeyHeads * kHeadDim, cos, sin,
                                                kRotaryDim / 2);
    }
    return 0;
}

int run_rope(const uint16_t *query, const uint16_t *key, const uint16_t *cos_sin_cache,
             const int64_t *positions, uint16_t *query_output, uint16_t *key_output, int64_t rows,
             int64_t cache_rows, int64_t rounding_mode) {
    if (!valid_common(query, key, query_output, key_output, rows) || cos_sin_cache == nullptr ||
        positions == nullptr || cache_rows <= 0 || rounding_mode < 0 || rounding_mode > 1) {
        return 1;
    }
    std::memcpy(query_output, query,
                static_cast<size_t>(rows * kQueryHeads * kHeadDim) * sizeof(uint16_t));
    std::memcpy(key_output, key,
                static_cast<size_t>(rows * kKeyHeads * kHeadDim) * sizeof(uint16_t));
    if (rounding_mode == 0) {
        return apply_rope_inplace<true>(query_output, key_output, cos_sin_cache, positions, rows,
                                        cache_rows, kQueryHeads, kKeyHeads, kHeadDim, kRotaryDim);
    }
    return apply_rope_inplace<false>(query_output, key_output, cos_sin_cache, positions, rows,
                                     cache_rows, kQueryHeads, kKeyHeads, kHeadDim, kRotaryDim);
}

#if defined(__ARM_FEATURE_SVE)

// ---------------------------------------------------------------------------
// SVE path for the shape-generic dense entry (Qwen3: 16 Q / 8 KV / 128).
//
// Every lane keeps the scalar arithmetic of the fallback above:
//   * bf16 -> f32 widening is the same 16-bit shift as bf16_to_float;
//   * f32 -> bf16 narrowing applies the same round-to-nearest-even bias as
//     float_to_bf16, so each stored value is bit-identical;
//   * RMSNorm and RoPE are fused per head.  The normalised value is rounded to
//     BF16 in registers, which is exactly what the two-pass version wrote to
//     memory and read back, so the intermediate read/write pass disappears
//     without changing a single output bit.
// The one deliberate change is the RMS square sum, which now accumulates in
// vector lanes instead of one serial chain; that moves rstd by far less than
// one BF16 ULP (relative error ~1e-7 against a 4e-3 quantum).
// ---------------------------------------------------------------------------

inline svfloat32_t widen_bf16(svbool_t mask, const uint16_t *source) {
    return svreinterpret_f32_u32(svlsl_n_u32_z(mask, svld1uh_u32(mask, source), 16));
}

inline svuint32_t narrow_bf16_bits(svbool_t mask, svfloat32_t value) {
    const svuint32_t bits = svreinterpret_u32_f32(value);
    const svuint32_t parity = svand_n_u32_z(mask, svlsr_n_u32_z(mask, bits, 16), 1u);
    return svlsr_n_u32_z(mask, svadd_u32_z(mask, bits, svadd_n_u32_z(mask, parity, 0x7fffu)),
                         16);
}

inline svfloat32_t round_bf16(svbool_t mask, svfloat32_t value) {
    return svreinterpret_f32_u32(svlsl_n_u32_z(mask, narrow_bf16_bits(mask, value), 16));
}

inline void store_bf16(svbool_t mask, uint16_t *destination, svfloat32_t value) {
    svst1h_u32(mask, destination, narrow_bf16_bits(mask, value));
}

inline float sum_squares_bf16(const uint16_t *source, int64_t count) {
    const svbool_t all = svptrue_b32();
    svfloat32_t first = svdup_f32(0.0f);
    svfloat32_t second = svdup_f32(0.0f);
#if defined(__ARM_FEATURE_SVE_BF16)
    const int64_t lanes = static_cast<int64_t>(svcnth());
    const svbool_t all16 = svptrue_b16();
    int64_t column = 0;
    for (; column + 2 * lanes <= count; column += 2 * lanes) {
        const svbfloat16_t low =
            svld1_bf16(all16, reinterpret_cast<const bfloat16_t *>(source + column));
        const svbfloat16_t high =
            svld1_bf16(all16, reinterpret_cast<const bfloat16_t *>(source + column + lanes));
        first = svbfdot_f32(first, low, low);
        second = svbfdot_f32(second, high, high);
    }
    for (; column < count; column += lanes) {
        const svbool_t tail = svwhilelt_b16(int64_t{0}, count - column);
        const svbfloat16_t values =
            svld1_bf16(tail, reinterpret_cast<const bfloat16_t *>(source + column));
        first = svbfdot_f32(first, values, values);
    }
#else
    const int64_t lanes = static_cast<int64_t>(svcntw());
    int64_t column = 0;
    for (; column + 2 * lanes <= count; column += 2 * lanes) {
        const svfloat32_t low = widen_bf16(all, source + column);
        const svfloat32_t high = widen_bf16(all, source + column + lanes);
        first = svmla_f32_z(all, first, low, low);
        second = svmla_f32_z(all, second, high, high);
    }
    for (; column < count; column += lanes) {
        const svbool_t tail = svwhilelt_b32(int64_t{0}, count - column);
        const svfloat32_t values = widen_bf16(tail, source + column);
        first = svmla_f32_m(tail, first, values, values);
    }
#endif
    return svaddv_f32(all, svadd_f32_z(all, first, second));
}

// Normalise one head and apply the rotary part in the same pass.
template <bool kEagerRounding>
inline void norm_rope_head(const uint16_t *source, const uint16_t *weight, uint16_t *destination,
                           int64_t head_dim, float rstd, const uint16_t *cos,
                           const uint16_t *sin, int64_t half) {
    const int64_t lanes = static_cast<int64_t>(svcntw());
    const svfloat32_t scale = svdup_f32(rstd);
    for (int64_t index = 0; index < half; index += lanes) {
        const svbool_t mask = svwhilelt_b32(index, half);
        const svfloat32_t first = round_bf16(
            mask, svmul_f32_z(mask,
                              svmul_f32_z(mask, widen_bf16(mask, source + index), scale),
                              widen_bf16(mask, weight + index)));
        const svfloat32_t second = round_bf16(
            mask, svmul_f32_z(mask,
                              svmul_f32_z(mask, widen_bf16(mask, source + index + half), scale),
                              widen_bf16(mask, weight + index + half)));
        const svfloat32_t cosine = widen_bf16(mask, cos + index);
        const svfloat32_t sine = widen_bf16(mask, sin + index);
        if constexpr (kEagerRounding) {
            store_bf16(mask, destination + index,
                       svsub_f32_z(mask, round_bf16(mask, svmul_f32_z(mask, first, cosine)),
                                   round_bf16(mask, svmul_f32_z(mask, second, sine))));
            store_bf16(mask, destination + index + half,
                       svadd_f32_z(mask, round_bf16(mask, svmul_f32_z(mask, second, cosine)),
                                   round_bf16(mask, svmul_f32_z(mask, first, sine))));
        } else {
            store_bf16(mask, destination + index,
                       svsub_f32_z(mask, svmul_f32_z(mask, first, cosine),
                                   svmul_f32_z(mask, second, sine)));
            store_bf16(mask, destination + index + half,
                       svadd_f32_z(mask, svmul_f32_z(mask, second, cosine),
                                   svmul_f32_z(mask, first, sine)));
        }
    }
    // Tail of the head that RoPE does not touch (partial rotary models).
    for (int64_t index = 2 * half; index < head_dim; index += lanes) {
        const svbool_t mask = svwhilelt_b32(index, head_dim);
        store_bf16(mask, destination + index,
                   svmul_f32_z(mask, svmul_f32_z(mask, widen_bf16(mask, source + index), scale),
                               widen_bf16(mask, weight + index)));
    }
}

template <bool kEagerRounding>
inline void norm_rope_row(const uint16_t *query_row, const uint16_t *key_row,
                          const uint16_t *query_weight, const uint16_t *key_weight,
                          uint16_t *query_output, uint16_t *key_output, int64_t query_heads,
                          int64_t key_heads, int64_t head_dim, int64_t rotary_dim,
                          const uint16_t *cos, const uint16_t *sin, float eps) {
    const float inverse_dim = 1.0f / static_cast<float>(head_dim);
    const int64_t half = rotary_dim / 2;
    for (int64_t head = 0; head < query_heads; ++head) {
        const uint16_t *source = query_row + head * head_dim;
        const float rstd =
            1.0f / std::sqrt(sum_squares_bf16(source, head_dim) * inverse_dim + eps);
        norm_rope_head<kEagerRounding>(source, query_weight, query_output + head * head_dim,
                                       head_dim, rstd, cos, sin, half);
    }
    for (int64_t head = 0; head < key_heads; ++head) {
        const uint16_t *source = key_row + head * head_dim;
        const float rstd =
            1.0f / std::sqrt(sum_squares_bf16(source, head_dim) * inverse_dim + eps);
        norm_rope_head<kEagerRounding>(source, key_weight, key_output + head * head_dim,
                                       head_dim, rstd, cos, sin, half);
    }
}

template <bool kEagerRounding>
inline void run_dense_rows(const uint16_t *query, const uint16_t *key,
                           const uint16_t *query_weight, const uint16_t *key_weight,
                           const uint16_t *cos_sin_cache, const int64_t *positions,
                           uint16_t *query_output, uint16_t *key_output, int64_t rows,
                           int64_t query_row_stride, int64_t key_row_stride,
                           int64_t query_heads, int64_t key_heads, int64_t head_dim,
                           int64_t rotary_dim, float eps) {
    const int64_t workers =
        std::max<int64_t>(1, static_cast<int64_t>(kutacc::get_thread_num()));
    // Adaptive decode shapes (rows <= 32) stay out of the executor pool: the
    // per-launch handshake costs more than the whole row.
    const bool pooled = workers > 1 && rows >= 32;
    auto body = [&](int64_t first, int64_t last) {
        for (int64_t row = first; row < last; ++row) {
            const uint16_t *cache_row = cos_sin_cache + positions[row] * rotary_dim;
            norm_rope_row<kEagerRounding>(
                query + row * query_row_stride, key + row * key_row_stride, query_weight,
                key_weight, query_output + row * query_heads * head_dim,
                key_output + row * key_heads * head_dim, query_heads, key_heads, head_dim,
                rotary_dim, cache_row, cache_row + rotary_dim / 2, eps);
        }
    };
    if (pooled) {
        const int64_t grain = (rows + workers - 1) / workers;
        kutacc::parallel_for(0, rows, grain, body);
    } else {
        body(0, rows);
    }
}

#endif // __ARM_FEATURE_SVE

} // namespace

// Decode-only TP16 Compact Full-Attention Q/K Gemma RMSNorm.  The weights are
// the already-precomputed BF16 Gemma scales (checkpoint_weight + 1) used by
// the production KuTACC path, so this entry calls the same vendor kernel and
// changes only the Python/dispatcher boundary.
extern "C" __attribute__((visibility("default"))) int
qwen36_attention_qknorm_bf16(uint16_t *query, uint16_t *key, const uint16_t *query_weight,
                             const uint16_t *key_weight, uint16_t *query_output,
                             uint16_t *key_output, int64_t rows, float eps) {
    return run_qknorm(query, key, query_weight, key_weight, query_output, key_output, rows,
                      kQueryHeads, kKeyHeads, kHeadDim, eps);
}

// Exact partial NeoX RoPE for q[B,2,256] and k[B,1,256].  The cache row is
// BF16 [cos32, sin32], matching the current CPU path after cos/sin.to(BF16).
// mode 0 preserves eager BF16 multiply and add/sub rounding; mode 1 performs
// only the final conversion and remains micro-only until separately approved.
extern "C" __attribute__((visibility("default"))) int
qwen36_attention_partial_neox_rope_bf16(const uint16_t *query, const uint16_t *key,
                                        const uint16_t *cos_sin_cache, const int64_t *positions,
                                        uint16_t *query_output, uint16_t *key_output, int64_t rows,
                                        int64_t cache_rows, int64_t rounding_mode) {
    return run_rope(query, key, cos_sin_cache, positions, query_output, key_output, rows,
                    cache_rows, rounding_mode);
}

// Production candidate: two direct KuTACC RMSNorm calls followed by exact
// in-place partial RoPE inside one C ABI.  Input/output and the tiny norm/cache
// data remain rank-local DDR; no HBM object or collective is added.
extern "C" __attribute__((visibility("default"))) int qwen36_attention_qknorm_mrope_bf16(
    uint16_t *query, uint16_t *key, const uint16_t *query_weight, const uint16_t *key_weight,
    const uint16_t *cos_sin_cache, const int64_t *positions, uint16_t *query_output,
    uint16_t *key_output, int64_t rows, int64_t cache_rows, float eps, int64_t rounding_mode, int64_t axes,
    int64_t section_t, int64_t section_h, int64_t section_w, int64_t interleaved) {
    if (rounding_mode < 0 || rounding_mode > 1)
        return 1;
    const int norm_status =
        run_qknorm(query, key, query_weight, key_weight, query_output, key_output, rows,
                   kQueryHeads, kKeyHeads, kHeadDim, eps);
    if (norm_status != 0)
        return 10 + norm_status;
    if (rounding_mode == 0) {
        const int rope_status = apply_rope_inplace_mrope<true>(
            query_output, key_output, cos_sin_cache, positions, rows, cache_rows, axes, section_t,
            section_h, section_w, interleaved);
        return rope_status == 0 ? 0 : 20 + rope_status;
    }
    const int rope_status = apply_rope_inplace_mrope<false>(
        query_output, key_output, cos_sin_cache, positions, rows, cache_rows, axes, section_t,
        section_h, section_w, interleaved);
    return rope_status == 0 ? 0 : 20 + rope_status;
}

// Shape-generic variant for dense GQA models (Qwen3: 16 Q / 8 KV / 128).
// Same arithmetic as the TP16 entry above; heads, head_dim and rotary_dim are
// runtime parameters.
//
// SVE targets run the fused norm+RoPE path and split rows >= 32 across the
// KuTACC executor pool; each row stays a self-contained head loop, so the
// pooled route produces the same values as the serial one.  Other targets keep
// the two-pass scalar path unchanged.
extern "C" __attribute__((visibility("default"))) int
qwen36_attention_qknorm_rope_dense_bf16(
    const uint16_t *query, const uint16_t *key, const uint16_t *query_weight,
    const uint16_t *key_weight, const uint16_t *cos_sin_cache, const int64_t *positions,
    uint16_t *query_output, uint16_t *key_output, int64_t rows, int64_t cache_rows,
    int64_t query_row_stride, int64_t key_row_stride, int64_t query_heads, int64_t key_heads,
    int64_t head_dim, int64_t rotary_dim, float eps, int64_t rounding_mode) {
    if (rounding_mode < 0 || rounding_mode > 1) return 1;
    if (!valid_common(query, key, query_output, key_output, rows) ||
        query_weight == nullptr || key_weight == nullptr || cos_sin_cache == nullptr ||
        positions == nullptr || cache_rows <= 0 || query_heads <= 0 || key_heads <= 0 ||
        head_dim <= 0 || rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim % 2) != 0 ||
        query_row_stride < query_heads * head_dim ||
        key_row_stride < key_heads * head_dim || !std::isfinite(eps) || eps < 0.0f) {
        return 1;
    }
#if defined(__ARM_FEATURE_SVE)
    // Validate every RoPE slot before the first output write so a bad position
    // cannot leave a partially written q/k pair behind (same code as before).
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t position = positions[row];
        if (position < 0 || position >= cache_rows) return 22;
    }
    if (rounding_mode == 0) {
        run_dense_rows<true>(query, key, query_weight, key_weight, cos_sin_cache, positions,
                             query_output, key_output, rows, query_row_stride, key_row_stride,
                             query_heads, key_heads, head_dim, rotary_dim, eps);
    } else {
        run_dense_rows<false>(query, key, query_weight, key_weight, cos_sin_cache, positions,
                              query_output, key_output, rows, query_row_stride, key_row_stride,
                              query_heads, key_heads, head_dim, rotary_dim, eps);
    }
    return 0;
#else
    rmsnorm_strided(query, query_weight, query_output, rows, query_row_stride, query_heads,
                    head_dim, eps);
    rmsnorm_strided(key, key_weight, key_output, rows, key_row_stride, key_heads, head_dim, eps);
    if (rounding_mode == 0) {
        const int rope_status = apply_rope_inplace<true>(
            query_output, key_output, cos_sin_cache, positions, rows, cache_rows, query_heads,
            key_heads, head_dim, rotary_dim);
        return rope_status == 0 ? 0 : 20 + rope_status;
    }
    const int rope_status = apply_rope_inplace<false>(
        query_output, key_output, cos_sin_cache, positions, rows, cache_rows, query_heads,
        key_heads, head_dim, rotary_dim);
    return rope_status == 0 ? 0 : 20 + rope_status;
#endif
}

extern "C" __attribute__((visibility("default"))) int qwen36_attention_qknorm_rope_bf16(
    uint16_t *query, uint16_t *key, const uint16_t *query_weight, const uint16_t *key_weight,
    const uint16_t *cos_sin_cache, const int64_t *positions, uint16_t *query_output,
    uint16_t *key_output, int64_t rows, int64_t cache_rows, float eps, int64_t rounding_mode) {
    return qwen36_attention_qknorm_mrope_bf16(query, key, query_weight, key_weight,
        cos_sin_cache, positions, query_output, key_output, rows, cache_rows, eps,
        rounding_mode, 1, 0, 0, 0, false);
}
