// Qwen4 HC/PLE elementwise stages. GEMMs remain in the public SME operators.
#include "cpu_kunpeng/qwen4/vocab_lanes.h"
#include <ATen/ATen.h>
#include <torch/library.h>
#include <kutacc.h>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <variant>
#include <vector>
using ScalarArg = std::variant<bool, int64_t, double, std::string>;
using BF = at::BFloat16;
namespace {
inline float sig(float x) {
    return 1.f / (1.f + std::exp(-x));
}
inline float rounded(float x) {
    return float(BF(x));
}
#if defined(__ARM_FEATURE_SVE)
// Match the loaded Torch CPU BFloat16(float): NaN -> 0x7FC0, else software RNE.
inline svuint32_t qwen4_bf16_rne_bits(svbool_t pg, svfloat32_t value) {
    const auto bits = svreinterpret_u32_f32(value);
    const auto parity = svand_n_u32_x(pg, svlsr_n_u32_x(pg, bits, 16), 1);
    const auto bias = svadd_n_u32_x(pg, parity, 0x7fffu);
    const auto rounded = svlsr_n_u32_x(pg, svadd_u32_x(pg, bits, bias), 16);
    const auto nan = svcmpuo_f32(pg, value, value);
    return svsel_u32(nan, svdup_n_u32(0x7fc0u), rounded);
}
#endif

template <bool Silu>
const BF* activation_table() {
    alignas(64) static std::array<BF, 65536> table;
    static std::once_flag initialized;
    std::call_once(initialized, [] {
        for (uint32_t bits = 0; bits < table.size(); ++bits) {
            const auto raw = static_cast<uint16_t>(bits);
            BF input;
            std::memcpy(&input, &raw, sizeof(raw));
            const float cv = float(input);
            table[bits] = BF(Silu ? cv * sig(cv) : sig(cv));
        }
    });
    return table.data();
}
inline const BF* sigmoid_bf16_table() { return activation_table<false>(); }
inline const BF* silu_bf16_table() { return activation_table<true>(); }

void bf(const at::Tensor& t) {
    TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == at::kBFloat16 && t.is_contiguous(),
                "Qwen4 requires contiguous CPU BF16");
}
inline void qwen4_norm_output_row(const BF* a, const BF* w, BF* y, int64_t r, int64_t group, int64_t width,
                                  float scale) {
    int64_t j = 0;
#if defined(__ARM_FEATURE_SVE)
    const auto weight_offset = (r * group) % width;
    const auto vector_end = std::min(group, width - weight_offset);
    const auto step = static_cast<int64_t>(svcnth());
    const auto all_b = svptrue_b16(), all_f = svptrue_b32();
    const auto zero = svdup_bf16(0);
    const auto* row = reinterpret_cast<const bfloat16_t*>(a + r * group);
    const auto* weights = reinterpret_cast<const bfloat16_t*>(w + weight_offset);
    auto* output = reinterpret_cast<uint16_t*>(y + r * group);
    for (; j + step <= vector_end; j += step) {
        const auto xv = svld1_bf16(all_b, row + j), wv = svld1_bf16(all_b, weights + j);
        const auto x0 = svreinterpret_f32(svzip1(zero, xv)), x1 = svreinterpret_f32(svzip2(zero, xv));
        const auto w0 = svreinterpret_f32(svzip1(zero, wv)), w1 = svreinterpret_f32(svzip2(zero, wv));
        const auto y0 = svmul_x(all_f, svmul_n_f32_x(all_f, x0, scale), svadd_n_f32_x(all_f, w0, 1.f));
        const auto y1 = svmul_x(all_f, svmul_n_f32_x(all_f, x1, scale), svadd_n_f32_x(all_f, w1, 1.f));
        svst1_u16(all_b, output + j,
                  svuzp1_u16(svreinterpret_u16_u32(qwen4_bf16_rne_bits(all_f, y0)),
                             svreinterpret_u16_u32(qwen4_bf16_rne_bits(all_f, y1))));
    }
#endif
    for (; j < group; ++j)
        y[r * group + j] = BF(float(a[r * group + j]) * scale * (1.f + float(w[(r * group + j) % width])));
}
#if defined(__ARM_FEATURE_SVE) && defined(__clang__)
inline svfloat32_t qwen4_norm_ordered_square_add(svbool_t pg, svfloat32_t sum, svfloat32_t value) {
// Actual old large-group norm is FMUL then ordered FADDA, not fused FMLA.
#pragma clang fp contract(off)
    auto squared = svmul_f32_x(pg, value, value);
    // Materialize the rounded product across an opaque register dependency:
    // target intrinsic combines must not contract this with the following add.
    asm volatile("" : "+w"(squared));
    return svadd_f32_x(pg, sum, squared);
}
#endif
template <bool Pair = false>
void norm(at::Tensor x, at::Tensor weight, at::Tensor out, int64_t group, double eps, bool initial = false,
          BF* gate = nullptr) {
    bf(x);
    bf(weight);
    bf(out);
    TORCH_CHECK(group > 0 && x.numel() % group == 0, "Qwen4 grouped norm group");
    const auto rows = Pair ? x.size(0) : x.numel() / group;
    const auto width = Pair ? group : x.size(-1);
    const auto stride = Pair ? 2 * group : group;
    if constexpr (Pair) {
        TORCH_CHECK(!initial && gate && x.size(1) == 2 * group && out.numel() == rows * group);
    } else if (initial) {
        TORCH_CHECK(x.dim() == 2 && width == group && weight.numel() == 4 * width &&
                        out.sizes() == at::IntArrayRef({rows, 4 * width}),
                    "Qwen4 initial norm geometry");
    } else {
        TORCH_CHECK(weight.numel() == width && out.sizes() == x.sizes(), "Qwen4 grouped norm geometry");
    }
    auto* a = x.data_ptr<BF>();
    auto* w = weight.data_ptr<BF>();
    auto* y = out.data_ptr<BF>();
    auto emit = [&](int64_t row, float scale) {
        if constexpr (Pair) {
            qwen4_norm_output_row(a + row * stride, w, y + row * group, 0, group, group, scale);
            std::memcpy(gate + row * group, a + row * stride + group, group * sizeof(BF));
            return;
        }
        if (!initial) {
            qwen4_norm_output_row(a, w, y, row, group, width, scale);
            return;
        }
        // Same X and RMS across four streams. The learned weights stay independent.
        for (int i = 0; i < 4; ++i)
            qwen4_norm_output_row(a + row * width, w + i * width, y + (4 * row + i) * width, 0, group, width,
                                  scale);
    };
#if defined(__ARM_FEATURE_SVE) && defined(__clang__)
    const auto native_lanes = static_cast<int64_t>(svcntw());
    const auto lanes = std::min<int64_t>(native_lanes, 16);
    // Non-VL-aligned groups keep the original scalar-FMA tail below.
    if (x.size(0) > 128 && group % native_lanes == 0 &&
        static_cast<uint64_t>(group) <= uint64_t(UINT32_MAX) / static_cast<uint64_t>(lanes)) {
        const auto blocks = (rows + lanes - 1) / lanes;
        const auto* input = reinterpret_cast<const uint16_t*>(a);
        kutacc::parallel_for(0, blocks, 1, [&](int64_t begin, int64_t end) {
            alignas(64) float scales[16];
            for (int64_t block = begin; block < end; ++block) {
                const auto first = block * lanes, count = std::min(lanes, rows - first);
                const auto pg = svwhilelt_b32(uint64_t(0), static_cast<uint64_t>(count));
                const auto index = svindex_u32(0, static_cast<uint32_t>(stride));
                auto sum = svdup_f32(0);
                for (int64_t j = 0; j < group; ++j) {
                    const auto bits = svld1uh_gather_u32index_u32(pg, input + first * stride + j, index);
                    const auto value = svreinterpret_f32_u32(svlsl_n_u32_x(pg, bits, 16));
                    sum = qwen4_norm_ordered_square_add(pg, sum, value);
                }
                svst1_f32(pg, scales, sum);
                for (int64_t lane = 0; lane < count; ++lane) {
                    // Keep the exact scalar division/add/sqrt (including libm fallback).
                    const float ss = scales[lane];
                    scales[lane] = 1.f / std::sqrt(ss / group + float(eps));
                    emit(first + lane, scales[lane]);
                }
            }
        });
        return;
    }
#endif
    kutacc::parallel_for(0, rows, 1, [&](int64_t begin, int64_t end) {
        for (int64_t r = begin; r < end; ++r) {
            float ss = 0;
            for (int64_t j = 0; j < group; ++j) {
                float v = float(a[r * stride + j]);
                ss += v * v;
            }
            float scale = 1.f / std::sqrt(ss / group + float(eps));
            emit(r, scale);
        }
    });
}
void qsa_pair(at::Tensor pair, at::Tensor weight, at::Tensor query, at::Tensor gate, double eps) {
    const auto m = pair.size(0), d = pair.size(1) / 2;
    TORCH_CHECK(pair.dim() == 2 && pair.size(1) == 512 && m > 1 && query.dim() == 2 && query.size(0) == m &&
                    query.size(1) == d && gate.sizes() == query.sizes() && weight.numel() == d,
                "QSA local head");
    bf(gate);
    const auto fused = [&]() { norm<true>(pair, weight, query, d, eps, false, gate.data_ptr<BF>()); };
    fused();
}

void mix(at::Tensor normed, at::Tensor logits, at::Tensor out, int64_t hc) {
    bf(normed);
    bf(logits);
    bf(out);
    const auto m = normed.size(0), h = normed.size(1) / hc;
    TORCH_CHECK(hc > 1 && logits.sizes() == normed.sizes() && out.sizes() == at::IntArrayRef({m, h}),
                "Qwen4 HC mix geometry");
    auto* x = normed.data_ptr<BF>();
    auto* g = logits.data_ptr<BF>();
    auto* y = out.data_ptr<BF>();
    const auto* sigmoid = sigmoid_bf16_table();
    kutacc::parallel_for(0, m * h, 1, [&](int64_t begin, int64_t end) {
#if defined(__ARM_FEATURE_SVE)
        const auto* input = reinterpret_cast<const uint16_t*>(x);
        const auto* logits_bits = reinterpret_cast<const uint16_t*>(g);
        const auto* lookup = reinterpret_cast<const uint16_t*>(sigmoid);
        auto* output = reinterpret_cast<uint16_t*>(y);
        const auto lanes = static_cast<int64_t>(svcntw());
        for (int64_t i = begin; i < end;) {
            const auto row = i / h, column = i % h;
            const auto remaining = (end - i < h - column) ? end - i : h - column;
            const auto count = (remaining < lanes) ? remaining : lanes;
            const auto pg = svwhilelt_b32(uint64_t(0), static_cast<uint64_t>(count));
            auto sum = svdup_f32(0);
            for (int64_t branch = 0; branch < hc; ++branch) {
                const auto offset = (row * hc + branch) * h + column;
                const auto values =
                    svreinterpret_f32_u32(svlsl_n_u32_x(pg, svld1uh_u32(pg, input + offset), 16));
                const auto indices = svld1uh_u32(pg, logits_bits + offset);
                const auto gates = svreinterpret_f32_u32(
                    svlsl_n_u32_x(pg, svld1uh_gather_u32index_u32(pg, lookup, indices), 16));
                const auto product = svmul_f32_x(pg, values, gates);
                const auto rounded_product =
                    svreinterpret_f32_u32(svlsl_n_u32_x(pg, qwen4_bf16_rne_bits(pg, product), 16));
                sum = svadd_f32_x(pg, sum, rounded_product);
            }
            const auto result = qwen4_bf16_rne_bits(pg, svdiv_n_f32_x(pg, sum, static_cast<float>(hc)));
            svst1h_u32(pg, output + i, result);
            i += count;
        }
#else
 for(int64_t i=begin;i<end;++i){const auto r=i/h,d=i%h;float s=0;for(int64_t b=0;b<hc;++b){auto j=(r*hc+b)*h+d;uint16_t bits;std::memcpy(&bits,g+j,sizeof(bits));s+=rounded(float(x[j])*float(sigmoid[bits]));}y[i]=BF(s/hc);}
#endif
    });
}
// Same row-major SVE dot scheme as qwen4/qwen4_linear.cpp. Kept local
// because the existing GEMM entry writes a Tensor and no scratch is needed here.
inline float hc_inject_dot(const BF* x, const BF* w, int64_t width) {
    float sum = 0;
    int64_t d = 0;
#if defined(__ARM_FEATURE_SVE)
    svfloat32_t acc = svdup_f32(0);
    for (; d + svcnth() <= width; d += svcnth())
        acc = svbfdot_f32(acc, svld1_bf16(svptrue_b16(), reinterpret_cast<const bfloat16_t*>(x + d)),
                          svld1_bf16(svptrue_b16(), reinterpret_cast<const bfloat16_t*>(w + d)));
    sum = svaddv_f32(svptrue_b32(), acc);
#endif
    for (; d < width; ++d) sum += float(x[d]) * float(w[d]);
    return sum;
}
void combine(at::Tensor residual, at::Tensor normed, at::Tensor block, at::Tensor weight, at::Tensor out,
             int64_t hc) {
    bf(residual);
    bf(normed);
    bf(block);
    bf(weight);
    bf(out);
    const auto m = residual.size(0), width = residual.size(1), h = width / hc;
    TORCH_CHECK(normed.sizes() == residual.sizes() && out.sizes() == residual.sizes() &&
                    block.sizes() == at::IntArrayRef({m, h}) && weight.sizes() == at::IntArrayRef({hc, width}),
                "Qwen4 HC combine geometry");
    auto* r = residual.data_ptr<BF>();
    auto* n = normed.data_ptr<BF>();
    auto* b = block.data_ptr<BF>();
    auto* w = weight.data_ptr<BF>();
    auto* y = out.data_ptr<BF>();
    kutacc::parallel_for(0, m * hc, 1, [&](int64_t begin, int64_t end) {
        for (int64_t rb = begin; rb < end; ++rb) {
            int64_t row = rb / hc, branch = rb % hc;
            const float sum = hc_inject_dot(n + row * width, w + branch * width, width);
            float gate = rounded(2.f * rounded(sig(rounded(rounded(sum) / hc))));
            for (int64_t d = 0; d < h; ++d)
                y[rb * h + d] = BF(float(r[rb * h + d]) + rounded(float(b[row * h + d]) * gate));
        }
    });
}
void prepare_gate(at::Tensor normed, at::Tensor weight, at::Tensor out, int64_t hc) {
    bf(normed);
    bf(weight);
    bf(out);
    const auto m = normed.size(0), width = normed.size(1);
    TORCH_CHECK(hc > 1 && width % hc == 0 && weight.sizes() == at::IntArrayRef({hc, width}) &&
                    out.sizes() == at::IntArrayRef({m, hc}),
                "Qwen4 HC prepared gate geometry");
    auto* n = normed.data_ptr<BF>();
    auto* w = weight.data_ptr<BF>();
    auto* y = out.data_ptr<BF>();
    kutacc::parallel_for(0, m * hc, 1, [&](int64_t begin, int64_t end) {
        for (int64_t rb = begin; rb < end; ++rb) {
            int64_t row = rb / hc, branch = rb % hc;
            const float sum = hc_inject_dot(n + row * width, w + branch * width, width);
            float gate = rounded(2.f * rounded(sig(rounded(rounded(sum) / hc))));
            y[rb] = BF(gate);
        }
    });
}
void initial_combine(at::Tensor residual, at::Tensor block, at::Tensor gates, at::Tensor out) {
    bf(residual);
    bf(block);
    bf(gates);
    bf(out);
    const auto m = residual.size(0), h = residual.size(1);
    TORCH_CHECK(residual.dim() == 2 && residual.sizes() == block.sizes() &&
                    gates.sizes() == at::IntArrayRef({m, 4}) && out.sizes() == at::IntArrayRef({m, 4 * h}),
                "Qwen4 initial combine geometry");
    auto* r = residual.data_ptr<BF>();
    auto* b = block.data_ptr<BF>();
    auto* g = gates.data_ptr<BF>();
    auto* y = out.data_ptr<BF>();
    kutacc::parallel_for(0, m, 1, [&](int64_t lo, int64_t hi) {
        for (int64_t row = lo; row < hi; ++row)
            for (int64_t d = 0; d < h; ++d) {
                const float x = float(r[row * h + d]), v = float(b[row * h + d]);
                for (int i = 0; i < 4; ++i)
                    y[(row * 4 + i) * h + d] = BF(x + rounded(v * float(g[row * 4 + i])));
            }
    });
}
void combine_prepared(at::Tensor residual, at::Tensor block, at::Tensor gates, at::Tensor out, int64_t hc) {
    bf(residual);
    bf(block);
    bf(gates);
    bf(out);
    const auto m = residual.size(0), width = residual.size(1);
    TORCH_CHECK(hc > 1 && width % hc == 0 && out.sizes() == residual.sizes() &&
                    block.sizes() == at::IntArrayRef({m, width / hc}) &&
                    gates.sizes() == at::IntArrayRef({m, hc}),
                "Qwen4 HC prepared combine geometry");
    const auto h = width / hc;
    auto* r = residual.data_ptr<BF>();
    auto* b = block.data_ptr<BF>();
    auto* g = gates.data_ptr<BF>();
    auto* y = out.data_ptr<BF>();
    kutacc::parallel_for(0, m * hc, 1, [&](int64_t begin, int64_t end) {
        for (int64_t rb = begin; rb < end; ++rb) {
            int64_t row = rb / hc;
            float gate = float(g[rb]);
            for (int64_t d = 0; d < h; ++d)
                y[rb * h + d] = BF(float(r[rb * h + d]) + rounded(float(b[row * h + d]) * gate));
        }
    });
}
void ple_gate(at::Tensor key, at::Tensor query, at::Tensor value, at::Tensor out, int64_t hc) {
    bf(key);
    bf(query);
    bf(value);
    bf(out);
    const auto m = key.size(0), h = key.size(1) / hc;
    TORCH_CHECK(query.sizes() == key.sizes() && out.sizes() == key.sizes() &&
                    value.sizes() == at::IntArrayRef({m, h}),
                "Qwen4 PLE gate geometry");
    auto* k = key.data_ptr<BF>();
    auto* q = query.data_ptr<BF>();
    auto* v = value.data_ptr<BF>();
    auto* y = out.data_ptr<BF>();
    kutacc::parallel_for(0, m * hc, 1, [&](int64_t begin, int64_t end) {
        for (int64_t rb = begin; rb < end; ++rb) {
            float dot = 0;
            for (int64_t d = 0; d < h; ++d) dot += rounded(float(k[rb * h + d]) * float(q[rb * h + d]));
            float g = rounded(rounded(dot) / std::sqrt(float(h)));
            float z = rounded(std::sqrt(std::max(rounded(std::fabs(g)), rounded(1.e-6f))));
            z = rounded(z * (g > 0 ? 1.f : g < 0 ? -1.f : 0.f));
            float s = rounded(sig(z));
            for (int64_t d = 0; d < h; ++d) y[rb * h + d] = BF(float(v[(rb / hc) * h + d]) * s);
        }
    });
}
void rope(at::Tensor q, at::Tensor k, at::Tensor cache, at::Tensor positions, at::Tensor axes) {
    bf(q);
    bf(k);
    const auto M = q.size(0), D = q.size(2), half = axes.numel();
    TORCH_CHECK(k.size(0) == M && k.size(2) == D && half * 2 <= D && cache.scalar_type() == at::kFloat &&
                    cache.is_contiguous() && cache.size(1) == half * 2 &&
                    positions.scalar_type() == at::kLong && positions.sizes() == at::IntArrayRef({M, 3}) &&
                    axes.scalar_type() == at::kInt,
                "Qwen4 main RoPE geometry");
    auto* cs = cache.data_ptr<float>();
    auto* p = positions.data_ptr<int64_t>();
    auto* a = axes.data_ptr<int32_t>();
    auto* qdata = q.data_ptr<BF>();
    auto* kdata = k.data_ptr<BF>();
    const auto nq = q.size(1), nk = k.size(1);
    kutacc::parallel_for(0, M, 1, [&](int64_t begin, int64_t end) {
        for (auto row = begin; row < end; ++row)
            for (int64_t j = 0; j < half; ++j) {
                auto position = p[row * 3 + a[j]];
                float c = cs[position * half * 2 + j], s = cs[position * half * 2 + half + j];
                for (int64_t h = 0; h < nq + nk; ++h) {
                    BF* data = h < nq ? qdata + (row * nq + h) * D : kdata + (row * nk + h - nq) * D;
                    float v0 = float(data[j]), v1 = float(data[half + j]);
                    data[j] = BF(v0 * c - v1 * s);
                    data[half + j] = BF(v1 * c + v0 * s);
                }
            }
    });
}
int64_t read_i(const at::Tensor& t, int64_t i) {
    return t.scalar_type() == at::kLong ? t.data_ptr<int64_t>()[i] : t.data_ptr<int32_t>()[i];
}
void hash(at::Tensor ids, at::Tensor qsl, at::Tensor slots, at::Tensor prefix, at::Tensor history,
          at::Tensor checkpoints, at::Tensor multipliers, at::Tensor sizes, at::Tensor offsets, at::Tensor out,
          int64_t eos, bool verify) {
    const auto B = slots.numel(), M = ids.numel(), heads = sizes.numel(), ng = multipliers.numel();
    TORCH_CHECK(ng == 3 && history.scalar_type() == at::kLong && history.size(1) == 2 &&
                    out.sizes() == at::IntArrayRef({M, heads}) && qsl.numel() == B + 1,
                "Qwen4 ngram geometry");
    auto* hist = history.data_ptr<int64_t>();
    auto* cp = checkpoints.data_ptr<int64_t>();
    auto* y = out.data_ptr<int64_t>();
    for (int64_t b = 0; b < B; ++b) {
        auto slot = read_i(slots, b), start = read_i(qsl, b), end = read_i(qsl, b + 1);
        if (slot < 0 || read_i(prefix, b) < 0) {
            for (auto r = start; r < end; ++r) std::fill(y + r * heads, y + (r + 1) * heads, 0);
            continue;
        }
        TORCH_CHECK(slot < history.size(0) && (!verify || end - start <= checkpoints.size(1) - 1),
                    "Qwen4 ngram slot/verify capacity");
        int64_t old0 = read_i(prefix, b) == 0 ? eos : hist[slot * 2],
                old1 = read_i(prefix, b) == 0 ? eos : hist[slot * 2 + 1];
        if (verify) {
            cp[(slot * checkpoints.size(1)) * 2] = old0;
            cp[(slot * checkpoints.size(1)) * 2 + 1] = old1;
        }
        auto emit = [&](int64_t r, int64_t old0, int64_t old1) {
            int64_t token = read_i(ids, r);
            uint64_t z = uint64_t(token) * uint64_t(read_i(multipliers, 0));
            for (int64_t n = 2; n <= 3; ++n) {
                z ^= uint64_t(n == 2 ? old1 : old0) * uint64_t(read_i(multipliers, n - 1));
                for (int64_t j = 0; j < heads / 2; ++j) {
                    auto h = (n - 2) * (heads / 2) + j, mod = read_i(sizes, h);
                    int64_t v = int64_t(z) % mod;
                    if (v < 0) v += mod;
                    y[r * heads + h] = v + read_i(offsets, h);
                }
            }
            return token;
        };
        if (!verify && end - start >= 128) {
            kutacc::parallel_for(start, end, 1, [&](int64_t lo, int64_t hi) {
                for (auto r = lo; r < hi; ++r) {
                    const auto prev = r == start ? old1 : read_i(ids, r - 1);
                    const auto prev2 =
                        r == start ? old0 : (prev == eos ? eos : (r == start + 1 ? old1 : read_i(ids, r - 2)));
                    emit(r, prev2, prev);
                }
            });
            const auto last = read_i(ids, end - 1);
            hist[slot * 2] = last == eos ? eos : read_i(ids, end - 2);
            hist[slot * 2 + 1] = last;
            continue;
        }
        for (auto r = start; r < end; ++r) {
            const auto token = emit(r, old0, old1);
            if (token == eos) {
                old0 = eos;
                old1 = token;
            } else {
                old0 = old1;
                old1 = token;
            }
            if (verify) {
                auto p = (slot * checkpoints.size(1) + (r - start) + 1) * 2;
                cp[p] = old0;
                cp[p + 1] = old1;
            }
        }
        if (!verify) {
            hist[slot * 2] = old0;
            hist[slot * 2 + 1] = old1;
        }
    }
}
void conv(at::Tensor x, at::Tensor gated, at::Tensor weight, at::Tensor qsl, at::Tensor slots,
          at::Tensor prefix, at::Tensor state, at::Tensor checkpoints, at::Tensor out, int64_t dilation,
          bool verify, at::Tensor residual = {}) {
    const BF* skip = nullptr;
    if (residual.defined()) {
        bf(residual);
        TORCH_CHECK(residual.sizes() == x.sizes());
        skip = residual.data_ptr<BF>();
    }
    bf(x);
    bf(gated);
    bf(weight);
    bf(state);
    bf(checkpoints);
    bf(out);
    const auto M = x.size(0), C = x.size(1), K = weight.numel() / C, H = (K - 1) * dilation, B = slots.numel();
    TORCH_CHECK(x.sizes() == gated.sizes() && out.sizes() == x.sizes() && state.size(1) == C &&
                    state.size(2) == H && H <= 64,
                "Qwen4 PLE convolution geometry");
    auto* a = x.data_ptr<BF>();
    auto* g = gated.data_ptr<BF>();
    auto* w = weight.data_ptr<BF>();
    auto* s = state.data_ptr<BF>();
    auto* cp = checkpoints.data_ptr<BF>();
    auto* y = out.data_ptr<BF>();
    const auto S = checkpoints.size(1);
#if defined(__ARM_FEATURE_SVE)
    if (!verify && K == 4 && dilation == 3 && H == 9) {
        const auto* silu = reinterpret_cast<const uint16_t*>(silu_bf16_table());
        const auto* input = reinterpret_cast<const uint16_t*>(a);
        const auto* gated_bits = reinterpret_cast<const uint16_t*>(g);
        const auto* weights = reinterpret_cast<const uint16_t*>(w);
        auto* state_bits = reinterpret_cast<uint16_t*>(s);
        auto* output = reinterpret_cast<uint16_t*>(y);
        const auto lanes = static_cast<int64_t>(svcntw()), blocks = (C + lanes - 1) / lanes;
        kutacc::parallel_for(0, B * blocks, 1, [&](int64_t begin, int64_t end) {
            for (int64_t task = begin; task < end; ++task) {
                const auto b = task / blocks, column = (task % blocks) * lanes;
                const auto pg = svwhilelt_b32(static_cast<uint64_t>(column), static_cast<uint64_t>(C));
                const auto slot = read_i(slots, b), start = read_i(qsl, b), stop = read_i(qsl, b + 1);
                if (slot < 0 || read_i(prefix, b) < 0) {
                    for (auto row = start; row < stop; ++row) {
                        const auto j = row * C + column;
                        auto bits = skip ? svld1uh_u32(pg, reinterpret_cast<const uint16_t*>(skip + j))
                                         : svdup_n_u32(0);
                        svst1h_u32(pg, output + j, bits);
                    }
                    continue;
                }
                TORCH_CHECK(slot < state.size(0), "Qwen4 PLE convolution slot/verify capacity");
                auto* history = state_bits + (slot * C + column) * 9;
                const auto hi = svindex_u32(0, 9), wi = svindex_u32(0, 4);
                auto h0 = svdup_n_u32(0), h1 = h0, h2 = h0, h3 = h0, h4 = h0, h5 = h0, h6 = h0, h7 = h0,
                     h8 = h0;
                if (read_i(prefix, b) != 0) {
                    h0 = svld1uh_gather_u32index_u32(pg, history + 0, hi);
                    h1 = svld1uh_gather_u32index_u32(pg, history + 1, hi);
                    h2 = svld1uh_gather_u32index_u32(pg, history + 2, hi);
                    h3 = svld1uh_gather_u32index_u32(pg, history + 3, hi);
                    h4 = svld1uh_gather_u32index_u32(pg, history + 4, hi);
                    h5 = svld1uh_gather_u32index_u32(pg, history + 5, hi);
                    h6 = svld1uh_gather_u32index_u32(pg, history + 6, hi);
                    h7 = svld1uh_gather_u32index_u32(pg, history + 7, hi);
                    h8 = svld1uh_gather_u32index_u32(pg, history + 8, hi);
                }
                const auto w0 = svreinterpret_f32_u32(
                    svlsl_n_u32_x(pg, svld1uh_gather_u32index_u32(pg, weights + column * 4 + 0, wi), 16));
                const auto w1 = svreinterpret_f32_u32(
                    svlsl_n_u32_x(pg, svld1uh_gather_u32index_u32(pg, weights + column * 4 + 1, wi), 16));
                const auto w2 = svreinterpret_f32_u32(
                    svlsl_n_u32_x(pg, svld1uh_gather_u32index_u32(pg, weights + column * 4 + 2, wi), 16));
                const auto w3 = svreinterpret_f32_u32(
                    svlsl_n_u32_x(pg, svld1uh_gather_u32index_u32(pg, weights + column * 4 + 3, wi), 16));
                for (auto row = start; row < stop; ++row) {
                    const auto value = svld1uh_u32(pg, input + row * C + column);
                    auto acc = svmul_f32_x(pg, svreinterpret_f32_u32(svlsl_n_u32_x(pg, value, 16)), w3);
                    acc = svadd_f32_x(pg, acc,
                                      svmul_f32_x(pg, svreinterpret_f32_u32(svlsl_n_u32_x(pg, h0, 16)), w0));
                    acc = svadd_f32_x(pg, acc,
                                      svmul_f32_x(pg, svreinterpret_f32_u32(svlsl_n_u32_x(pg, h3, 16)), w1));
                    acc = svadd_f32_x(pg, acc,
                                      svmul_f32_x(pg, svreinterpret_f32_u32(svlsl_n_u32_x(pg, h6, 16)), w2));
                    const auto cv = qwen4_bf16_rne_bits(pg, acc);
                    const auto activated = svld1uh_gather_u32index_u32(pg, silu, cv);
                    const auto addend = svld1uh_u32(pg, gated_bits + row * C + column);
                    const auto result = svadd_f32_x(pg, svreinterpret_f32_u32(svlsl_n_u32_x(pg, addend, 16)),
                                                    svreinterpret_f32_u32(svlsl_n_u32_x(pg, activated, 16)));
                    auto bits = qwen4_bf16_rne_bits(pg, result);
                    if (skip) {
                        auto prev = svld1uh_u32(pg, reinterpret_cast<const uint16_t*>(skip + row * C + column));
                        auto combined = svadd_f32_x(pg, svreinterpret_f32_u32(svlsl_n_u32_x(pg, prev, 16)),
                                                    svreinterpret_f32_u32(svlsl_n_u32_x(pg, bits, 16)));
                        bits = qwen4_bf16_rne_bits(pg, combined);
                    }
                    svst1h_u32(pg, output + row * C + column, bits);
                    h0 = h1;
                    h1 = h2;
                    h2 = h3;
                    h3 = h4;
                    h4 = h5;
                    h5 = h6;
                    h6 = h7;
                    h7 = h8;
                    h8 = value;
                }
                svst1h_scatter_u32index_u32(pg, history + 0, hi, h0);
                svst1h_scatter_u32index_u32(pg, history + 1, hi, h1);
                svst1h_scatter_u32index_u32(pg, history + 2, hi, h2);
                svst1h_scatter_u32index_u32(pg, history + 3, hi, h3);
                svst1h_scatter_u32index_u32(pg, history + 4, hi, h4);
                svst1h_scatter_u32index_u32(pg, history + 5, hi, h5);
                svst1h_scatter_u32index_u32(pg, history + 6, hi, h6);
                svst1h_scatter_u32index_u32(pg, history + 7, hi, h7);
                svst1h_scatter_u32index_u32(pg, history + 8, hi, h8);
            }
        });
        return;
    }
#endif
    kutacc::parallel_for(0, B * C, 1, [&](int64_t begin, int64_t end) {
        for (int64_t task = begin; task < end; ++task) {
            const auto b = task / C, c = task % C;
            auto slot = read_i(slots, b), start = read_i(qsl, b), end = read_i(qsl, b + 1);
            if (slot < 0 || read_i(prefix, b) < 0) {
                for (auto r = start; r < end; ++r) y[r * C + c] = skip ? skip[r * C + c] : BF(0);
                continue;
            }
            TORCH_CHECK(slot < state.size(0) && (!verify || end - start < S),
                        "Qwen4 PLE convolution slot/verify capacity");
            BF local[64];
            for (int64_t j = 0; j < H; ++j)
                local[j] = read_i(prefix, b) == 0 ? BF(0) : s[(slot * C + c) * H + j];
            if (verify) std::memcpy(cp + ((slot * S) * C + c) * H, local, H * sizeof(BF));
            for (auto r = start; r < end; ++r) {
                float acc = float(a[r * C + c]) * float(w[c * K + K - 1]);
                for (int64_t j = 0; j < K - 1; ++j) acc += float(local[j * dilation]) * float(w[c * K + j]);
                float cv = rounded(acc);
                BF v = BF(float(g[r * C + c]) + rounded(cv * sig(cv)));
                y[r * C + c] = skip ? BF(float(skip[r * C + c]) + float(v)) : v;
                for (int64_t j = 0; j < H - 1; ++j) local[j] = local[j + 1];
                local[H - 1] = a[r * C + c];
                if (verify) std::memcpy(cp + ((slot * S + r - start + 1) * C + c) * H, local, H * sizeof(BF));
            }
            if (!verify) std::memcpy(s + (slot * C + c) * H, local, H * sizeof(BF));
        }
    });
}
} // namespace
extern "C" __attribute__((visibility("default"))) void qwen4_rope_dispatch(std::vector<at::Tensor>& t,
                                                                           std::vector<ScalarArg>& s) {
    rope(t[0], t[1], t[2], t[3], t[4]);
}
extern "C" __attribute__((visibility("default"))) void qwen4_qsa_norm_gate_dispatch(std::vector<at::Tensor>& t,
                                                                                    std::vector<ScalarArg>& s) {
    qsa_pair(t[0], t[1], t[2], t[3], std::get<double>(s[0]));
}
extern "C" __attribute__((visibility("default"))) void qwen4_hc_norm_dispatch(std::vector<at::Tensor>& t,
                                                                              std::vector<ScalarArg>& s) {
    norm(t[0], t[1], t[2], std::get<int64_t>(s[0]), std::get<double>(s[1]));
}
extern "C" __attribute__((visibility("default"))) void qwen4_hc_mix_dispatch(std::vector<at::Tensor>& t,
                                                                             std::vector<ScalarArg>& s) {
    mix(t[0], t[1], t[2], std::get<int64_t>(s[0]));
}
extern "C" __attribute__((visibility("default"))) void qwen4_hc_combine_dispatch(std::vector<at::Tensor>& t,
                                                                                 std::vector<ScalarArg>& s) {
    combine(t[0], t[1], t[2], t[3], t[4], std::get<int64_t>(s[0]));
}
extern "C" __attribute__((visibility("default"))) void
qwen4_hc_prepare_gate_dispatch(std::vector<at::Tensor>& t, std::vector<ScalarArg>& s) {
    prepare_gate(t[0], t[1], t[2], std::get<int64_t>(s[0]));
}
extern "C" __attribute__((visibility("default"))) void
qwen4_hc_combine_prepared_dispatch(std::vector<at::Tensor>& t, std::vector<ScalarArg>& s) {
    combine_prepared(t[0], t[1], t[2], t[3], std::get<int64_t>(s[0]));
}
extern "C" __attribute__((visibility("default"))) void qwen4_ple_gate_dispatch(std::vector<at::Tensor>& t,
                                                                               std::vector<ScalarArg>& s) {
    ple_gate(t[0], t[1], t[2], t[3], std::get<int64_t>(s[0]));
}
extern "C" __attribute__((visibility("default"))) void qwen4_ple_hash_dispatch(std::vector<at::Tensor>& t,
                                                                               std::vector<ScalarArg>& s) {
    hash(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], std::get<int64_t>(s[0]),
         std::get<bool>(s[1]));
}
extern "C" __attribute__((visibility("default"))) void qwen4_ple_conv_dispatch(std::vector<at::Tensor>& t,
                                                                               std::vector<ScalarArg>& s) {
    conv(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], std::get<int64_t>(s[0]), std::get<bool>(s[1]));
}
extern "C" __attribute__((visibility("default"))) void qwen4_ple_conv_add_dispatch(std::vector<at::Tensor>& t,
                                                                                   std::vector<ScalarArg>& s) {
    conv(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[9], std::get<int64_t>(s[0]), std::get<bool>(s[1]),
         t[8]);
}
namespace {
void expand4(at::Tensor x, at::Tensor y) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && y.is_contiguous() &&
                    y.size(0) == x.size(0) && y.size(1) == 4 * x.size(1),
                "HC expand4 layout");
    const int64_t rows = x.size(0), width = x.size(1);
    const auto* src = x.data_ptr<BF>();
    auto* dst = y.data_ptr<BF>();
    auto write = [&](int64_t lo, int64_t hi) {
        for (int64_t r = lo; r < hi; ++r)
            for (int c = 0; c < 4; ++c)
                std::memcpy(dst + (4 * r + c) * width, src + r * width, width * sizeof(BF));
    };
    if (rows <= 4)
        write(0, rows);
    else
        kutacc::parallel_for(0, rows, 1, write);
}
} // namespace
extern "C" __attribute__((visibility("default"))) void qwen4_hc_expand4_dispatch(std::vector<at::Tensor>& t,
                                                                                 std::vector<ScalarArg>&) {
    expand4(t[0], t[1]);
}
extern "C" __attribute__((visibility("default"))) void qwen4_initial_norm_dispatch(std::vector<at::Tensor>& t,
                                                                                   std::vector<ScalarArg>& s) {
    norm(t[0], t[1], t[2], t[0].size(1), std::get<double>(s[0]), true);
}
extern "C" __attribute__((visibility("default"))) void
qwen4_initial_combine_dispatch(std::vector<at::Tensor>& t, std::vector<ScalarArg>&) {
    initial_combine(t[0], t[1], t[2], t[3]);
}
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("qwen4_initial_norm(Tensor x,Tensor weight,float eps)->Tensor");
    m.def("qwen4_initial_combine(Tensor x,Tensor block,Tensor gates)->Tensor");
    m.def("qwen4_hc_expand4(Tensor x)->Tensor");
    m.def("qwen4_rope_(Tensor(a!) q,Tensor(b!) k,Tensor cache,Tensor positions,Tensor axis_map)->()");
    m.def("qwen4_qsa_norm_gate(Tensor pair, Tensor weight, float eps) -> (Tensor, Tensor)");
    m.impl("qwen4_qsa_norm_gate", [](at::Tensor x, at::Tensor w, double eps) {
        auto q = at::empty({x.size(0), x.size(1) / 2}, x.options());
        auto g = at::empty_like(q);
        qsa_pair(x, w, q, g, eps);
        return std::make_tuple(q, g);
    });
    m.def("qwen4_hc_norm(Tensor x,Tensor weight,int group,float eps)->Tensor");
    m.def("qwen4_hc_mix(Tensor normed,Tensor logits,int hc)->Tensor");
    m.def("qwen4_hc_combine(Tensor residual,Tensor normed,Tensor block,Tensor weight,int hc)->Tensor");
    m.def("qwen4_hc_prepare_gate(Tensor normed,Tensor weight,int hc)->Tensor");
    m.def("qwen4_hc_combine_prepared(Tensor residual,Tensor block,Tensor gates,int hc)->Tensor");
    m.def("qwen4_ple_gate(Tensor key,Tensor query,Tensor value,int hc)->Tensor");
    m.def("qwen4_ple_hash(Tensor ids,Tensor qsl,Tensor slots,Tensor prefix,Tensor(a!) history,Tensor(b!) "
          "checkpoints,Tensor multipliers,Tensor sizes,Tensor offsets,int eos,bool verify)->Tensor");
    m.def("qwen4_ple_conv(Tensor x,Tensor gated,Tensor weight,Tensor qsl,Tensor slots,Tensor prefix,Tensor(a!) "
          "state,Tensor(b!) checkpoints,int dilation,bool verify)->Tensor");
    m.def("qwen4_ple_conv_add(Tensor x,Tensor gated,Tensor weight,Tensor qsl,Tensor slots,Tensor "
          "prefix,Tensor(a!) state,Tensor(b!) checkpoints,Tensor residual,int dilation,bool verify)->Tensor");
}
TORCH_LIBRARY_IMPL(sgl_kernel, CPU, m) {
    m.impl("qwen4_initial_norm", [](at::Tensor x, at::Tensor w, double e) {
        auto y = at::empty({x.size(0), 4 * x.size(1)}, x.options());
        norm(x, w, y, x.size(1), e, true);
        return y;
    });
    m.impl("qwen4_initial_combine", [](at::Tensor x, at::Tensor b, at::Tensor g) {
        auto y = at::empty({x.size(0), 4 * x.size(1)}, x.options());
        initial_combine(x, b, g, y);
        return y;
    });
    m.impl("qwen4_hc_expand4", [](at::Tensor x) {
        auto y = at::empty({x.size(0), 4 * x.size(1)}, x.options());
        expand4(x, y);
        return y;
    });
    m.impl("qwen4_rope_",
           [](at::Tensor q, at::Tensor k, at::Tensor c, at::Tensor p, at::Tensor a) { rope(q, k, c, p, a); });
    m.impl("qwen4_hc_norm", [](at::Tensor x, at::Tensor w, int64_t g, double e) {
        auto y = at::empty_like(x);
        norm(x, w, y, g, e);
        return y;
    });
    m.impl("qwen4_hc_mix", [](at::Tensor x, at::Tensor g, int64_t hc) {
        auto y = at::empty({x.size(0), x.size(1) / hc}, x.options());
        mix(x, g, y, hc);
        return y;
    });
    m.impl("qwen4_hc_combine", [](at::Tensor r, at::Tensor n, at::Tensor b, at::Tensor w, int64_t hc) {
        auto y = at::empty_like(r);
        combine(r, n, b, w, y, hc);
        return y;
    });
    m.impl("qwen4_hc_prepare_gate", [](at::Tensor n, at::Tensor w, int64_t hc) {
        auto y = at::empty({n.size(0), hc}, n.options());
        prepare_gate(n, w, y, hc);
        return y;
    });
    m.impl("qwen4_hc_combine_prepared", [](at::Tensor r, at::Tensor b, at::Tensor g, int64_t hc) {
        auto y = at::empty_like(r);
        combine_prepared(r, b, g, y, hc);
        return y;
    });
    m.impl("qwen4_ple_gate", [](at::Tensor k, at::Tensor q, at::Tensor v, int64_t hc) {
        auto y = at::empty_like(k);
        ple_gate(k, q, v, y, hc);
        return y;
    });
    m.impl("qwen4_ple_hash", [](at::Tensor i, at::Tensor q, at::Tensor s, at::Tensor p, at::Tensor h,
                                at::Tensor c, at::Tensor m, at::Tensor z, at::Tensor f, int64_t e, bool v) {
        auto y = at::empty({i.numel(), z.numel()}, i.options().dtype(at::kLong));
        hash(i, q, s, p, h, c, m, z, f, y, e, v);
        return y;
    });
    m.impl("qwen4_ple_conv", [](at::Tensor x, at::Tensor g, at::Tensor w, at::Tensor q, at::Tensor s,
                                at::Tensor p, at::Tensor a, at::Tensor c, int64_t d, bool v) {
        auto y = at::empty_like(x);
        conv(x, g, w, q, s, p, a, c, y, d, v);
        return y;
    });
    m.impl("qwen4_ple_conv_add",
           [](at::Tensor x, at::Tensor g, at::Tensor w, at::Tensor q, at::Tensor s, at::Tensor p, at::Tensor a,
              at::Tensor c, at::Tensor residual, int64_t d, bool v) {
               auto y = at::empty_like(x);
               conv(x, g, w, q, s, p, a, c, y, d, v, residual);
               return y;
           });
}

#include "qwen4_fused.inc"

// FP32 sum of squares and sigmoid are produced by the existing graph ops. Never
// substitute scalar expf for Torch's vector sigmoid in the MTP verifier.
namespace {
void verify_norm(at::Tensor x, at::Tensor gate, at::Tensor w, at::Tensor var, double eps, at::Tensor y) {
    bf(x);
    bf(w);
    bf(y);
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 128 && w.numel() == x.size(1) && gate.sizes() == x.sizes() &&
                    gate.device().is_cpu() && gate.is_contiguous() && var.numel() == x.size(0) &&
                    var.device().is_cpu() && var.is_contiguous() && y.sizes() == x.sizes(),
                "Q4 verify norm layout");
    const auto *a = x.data_ptr<BF>(), *weight = w.data_ptr<BF>();
    const auto *g = gate.data_ptr<float>(), *v = var.data_ptr<float>();
    auto* d = y.data_ptr<BF>();
    kutacc::parallel_for(0, x.size(0), 1, [&](int64_t lo, int64_t hi) {
        for (int64_t i = lo; i < hi; ++i) {
            float inv = 1.f / std::sqrt(v[i] * (1.0f / 128.0f) + static_cast<float>(eps));
            for (int j = 0; j < 128; ++j) {
                auto p = i * 128 + j;
                d[p] = BF(((float(a[p]) * inv) * float(weight[j])) * g[p]);
            }
        }
    });
}
} // namespace
extern "C" __attribute__((visibility("default"))) void qwen4_verify_norm_dispatch(std::vector<at::Tensor>& t,
                                                                                  std::vector<ScalarArg>& s) {
    verify_norm(t[0], t[1], t[2], t[3], std::get<double>(s[0]), t[4]);
}
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("qwen4_verify_norm(Tensor x,Tensor gate,Tensor weight,Tensor variance,float eps)->Tensor",
          [](at::Tensor x, at::Tensor g, at::Tensor w, at::Tensor v, double eps) {
              auto out = at::empty(x.sizes(), x.options());
              verify_norm(x, g, w, v, eps, out);
              return out;
          });
}

namespace {
void q4_ssq(at::Tensor x, at::Tensor out) {
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 128 && x.scalar_type() == at::kFloat && out.size(0) == x.size(0) &&
                out.dim() == 2 && out.size(1) == 1 && out.scalar_type() == at::kFloat && x.device().is_cpu() &&
                out.device().is_cpu());
    at::sum_out(out, x, {-1}, true, at::kFloat);
}
} // namespace
extern "C" __attribute__((visibility("default"))) void qwen4_ssq_sum_dispatch(std::vector<at::Tensor>& t,
                                                                              std::vector<ScalarArg>&) {
    q4_ssq(t[0], t[1]);
}
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("qwen4_ssq_sum(Tensor x)->Tensor", [](at::Tensor x) {
        auto out = at::empty({x.size(0), 1}, x.options());
        q4_ssq(x, out);
        return out;
    });
}

// Each rank contributes the first winner of every hardware lane. Reducing
// a single winner per rank would be incorrect for equal BF16 maxima.
namespace {
void q4_vocab_lanes(const at::Tensor& x, at::Tensor& out) {
    const int64_t n = x.size(1);
    TORCH_CHECK(x.dim() == 2 && x.scalar_type()==at::kBFloat16 && x.is_cpu()
                && x.stride(1)==1 && n>0 && n%32==0 && n<=32640 && svcnth()==32);
    TORCH_CHECK(out.is_contiguous() && out.scalar_type()==x.scalar_type()
                && out.is_cpu() && out.size(0)==x.size(0) && out.size(1)==64);
    kutacc::parallel_for(0,x.size(0),1,[&](int64_t lo,int64_t hi){
        uint64_t fpcr;
        asm volatile("mrs %0, fpcr":"=r"(fpcr));
        const uint16_t zero_limit=(fpcr & ((1ULL<<24)|1ULL)) ? 128 : 1;
        const auto pg=svptrue_b16();
        for (int64_t r=lo;r<hi;++r) {
            auto src=reinterpret_cast<const uint16_t*>(x.data_ptr<BF>()+r*x.stride(0));
            auto dst=reinterpret_cast<uint16_t*>(out.data_ptr<BF>()+r*64);
            svuint16_t best=svdup_u16(0), index=svdup_u16(0), invalid=svdup_u16(0);
            for (int64_t i=0;i<n;i+=32) {
                auto bits=svld1_u16(pg,src+i);
                auto magnitude=svand_n_u16_x(pg,bits,0x7fff);
                invalid=svmax_u16_x(pg,invalid,magnitude);
                bits=svsel_u16(svcmplt_n_u16(pg,magnitude,zero_limit),svdup_u16(0),bits);
                auto key=sveor_u16_x(pg,bits,svsel_u16(svcmpge_n_u16(pg,bits,0x8000),
                                                       svdup_u16(0xffff),svdup_u16(0x8000)));
                auto take=svcmpgt_u16(pg,key,best);
                best=svsel_u16(take,key,best);
                index=svsel_u16(take,svindex_u16(i,1),index);
            }
            auto raw=sveor_u16_x(pg,best,svsel_u16(svcmpge_n_u16(pg,best,0x8000),
                                                   svdup_u16(0x8000),svdup_u16(0xffff)));
            // Local column indices use at most 15 bits. Carry as BF16 bits without
            // arithmetic. Invalid logits are explicitly rejected after the collective.
            svst1_u16(pg,dst,svsel_u16(svcmpge_n_u16(pg,invalid,0x7f80),svdup_u16(0x7fc0),raw));
            svst1_u16(pg,dst+32,index);
        }
    });
}
}
extern "C" __attribute__((visibility("default"))) void qwen4_vocab_lanes_dispatch(
        std::vector<at::Tensor>& t, const std::vector<ScalarArg>&) {
    q4_vocab_lanes(t[0],t[1]);
}
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("qwen4_vocab_lanes(Tensor x)->Tensor", [](at::Tensor x) {
        auto out=at::empty({x.size(0),64},x.options());
        q4_vocab_lanes(x,out);
        return out;
    });
}

#include "../utils/math.h"
namespace {
// One message word per original SVE vector, preserving its FP32 rounding.
// Map the two integer fragments away from BF16 infinity/NaN bit patterns.
// Allgather and graph outputs are raw BF16 storage, with no arithmetic.
inline void put_word(BF* dst, uint32_t word) {
    uint16_t bits[] = {uint16_t(word & 0x7fff),uint16_t(word >> 15)};
    for (auto& b : bits) if (b >= 0x7f80) b += 0x80;
    std::memcpy(dst,bits,4);
}
inline uint32_t get_word(const BF* src) {
    uint16_t bits[2];
    std::memcpy(bits,src,4);
    for (auto& b : bits) if (b >= 0x8000) b -= 0x80;
    return (uint32_t(bits[1])<<15) | uint32_t(bits[0]);
}
inline int64_t prob_pitch(int64_t shard) {
    return ((shard/32+1)*2+31)/32*32;
}
inline void prob_terms_row(const BF* x, const BF* winners, int64_t words, int64_t n, BF* dst) {
    int64_t token=qwen4::merge_lanes(winners,words,n);
    if (token<0) {
        put_word(dst,0x7fffffffu);
        return;
    }
    put_word(dst,uint32_t(token));
    const auto v=svdup_f32(float(winners[(token/n)*64+(token%32)]));
    const auto zero=svdup_bf16(0);
    const auto* row=reinterpret_cast<const bfloat16_t*>(x);
    const auto pg=svptrue_b32();
    for (int64_t i=0;i<n;i+=32) {
        auto z=svld1(svptrue_b16(),row+i);
        auto t0=svreinterpret_f32(svzip1(zero,z)),t1=svreinterpret_f32(svzip2(zero,z));
        t0=kmath::fast_exp(pg,svsub_x(pg,t0,v));
        t1=kmath::fast_exp(pg,svsub_x(pg,t1,v));
        const float sum=svaddv(pg,t0)+svaddv(pg,t1);
        uint32_t bits;
        std::memcpy(&bits,&sum,4);
        put_word(dst+2*(i/32+1),bits);
    }
}
inline int64_t prob_finish_row(const BF* src,int64_t shard,int64_t ranks,float& probability) {
    const uint32_t id=get_word(src);
    if (id>=shard*ranks) return -1;
    double sum=0;
    for(int64_t k=0;k<ranks;++k) {
        const auto* row=src+k*prob_pitch(shard);
        if (get_word(row)!=id) return -1;
        for(int64_t j=1;j<=shard/32;++j) {
            auto bits=get_word(row+2*j);
            float term;
            std::memcpy(&term,&bits,4);
            sum+=term;
        }
    }
    if (!(sum>0 && std::isfinite(sum))) return -1;
    probability=float(1.0/sum);
    return id;
}
void q4_draft_terms(const at::Tensor& x,const at::Tensor& lanes,at::Tensor& out) {
    TORCH_CHECK(x.dim()==2 && x.scalar_type()==at::kBFloat16 && x.is_cpu() &&
                x.stride(1)==1 && x.size(1)>0 && x.size(1)%32==0 && x.size(1)<=32640 &&
                lanes.dim()==2 && lanes.size(0)==x.size(0) && lanes.size(1)%64==0 &&
                lanes.size(1)>0 && lanes.is_cpu() && lanes.is_contiguous() &&
                lanes.scalar_type()==x.scalar_type() && svcnth()==32);
    const auto n=x.size(1),pitch=prob_pitch(n),words=lanes.size(1);
    TORCH_CHECK(out.is_cpu() && out.is_contiguous() && out.dim()==2 &&
                out.size(0)==x.size(0) && out.size(1)==pitch && out.scalar_type()==x.scalar_type());
    auto* dst=out.data_ptr<BF>();
    const auto* src=x.data_ptr<BF>();
    const auto* best=lanes.data_ptr<BF>();
    int64_t stride=x.stride(0);
    kutacc::parallel_for(0,x.size(0),1,[&](int64_t lo,int64_t hi){
        for(int64_t r=lo;r<hi;++r) {
            std::memset(dst+r*pitch,0,pitch*sizeof(BF));
            prob_terms_row(src+r*stride,best+r*words,words,n,dst+r*pitch);
        }
    });
}
}  // namespace
extern "C" __attribute__((visibility("default"))) void qwen4_draft_terms_dispatch(
        std::vector<at::Tensor>& t,const std::vector<ScalarArg>&) {
    q4_draft_terms(t[0],t[1],t[2]);
}
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("qwen4_draft_terms(Tensor x, Tensor lanes) -> Tensor",[](at::Tensor x,at::Tensor lanes) {
        auto out=at::empty({x.size(0),prob_pitch(x.size(1))},x.options());
        q4_draft_terms(x,lanes,out);
        return out;
    });
    m.def("qwen4_draft_finish(Tensor msg, int shard, int ranks) -> (Tensor, Tensor)",
          [](at::Tensor msg,int64_t shard,int64_t ranks) {
        TORCH_CHECK(msg.is_cpu() && msg.is_contiguous() && msg.dim()==2 && msg.scalar_type()==at::kBFloat16 &&
                    shard>0 && shard<=32640 && shard%32==0 && ranks>0 && ranks<=INT32_MAX/shard &&
                    msg.size(1)==ranks*prob_pitch(shard));
        auto p=at::empty({msg.size(0),1},msg.options().dtype(at::kFloat));
        auto i=at::empty({msg.size(0),1},msg.options().dtype(at::kLong));
        const auto* src=msg.data_ptr<BF>();
        auto* prob=p.data_ptr<float>();
        auto* ids=i.data_ptr<int64_t>();
        auto width=msg.size(1);
        kutacc::parallel_for(0,msg.size(0),1,[&](int64_t a,int64_t b){
            for(int64_t r=a;r<b;++r)ids[r]=prob_finish_row(src+r*width,shard,ranks,prob[r]);
        });
        for(int64_t r=0;r<msg.size(0);++r)TORCH_CHECK(ids[r]>=0,"Invalid Draft probability payload");
        return std::make_tuple(p,i);
    });
}
