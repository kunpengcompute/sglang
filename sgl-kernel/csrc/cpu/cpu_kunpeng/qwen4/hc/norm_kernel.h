#pragma once
#include <arm_sme.h>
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
namespace q4_hc_math {
inline float sig(float x)
{
    return 1.f / (1.f + std::exp(-x));
}
inline float rounded(float x)
{
    return float(BF(x));
}
inline const BF *sigmoid_bf16_table()
{
    alignas(64) static std::array<BF, 65536> table;
    static std::once_flag initialized;
    std::call_once(initialized, [] {
        for (uint32_t bits = 0; bits < table.size(); ++bits) {
            const auto raw = static_cast<uint16_t>(bits);
            BF input;
            std::memcpy(&input, &raw, sizeof(raw));
            table[bits] = BF(sig(float(input)));
        }
    });
    return table.data();
}
inline const BF *silu_bf16_table()
{
    alignas(64) static std::array<BF, 65536> table;
    static std::once_flag initialized;
    std::call_once(initialized, [] {
        for (uint32_t bits = 0; bits < table.size(); ++bits) {
            const auto raw = static_cast<uint16_t>(bits);
            BF input;
            std::memcpy(&input, &raw, sizeof(raw));
            const float cv = float(input);
            table[bits] = BF(cv * sig(cv));
        }
    });
    return table.data();
}
inline void bf(const at::Tensor &t)
{
    TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == at::kBFloat16 && t.is_contiguous(),
                "Qwen4 requires contiguous CPU BF16");
}
inline float hc_inject_dot(const BF *x, const BF *w, int64_t width)
{
    float sum = 0;
    int64_t d = 0;
#if defined(__ARM_FEATURE_SVE)
    svfloat32_t acc = svdup_f32(0);
    for (; d + svcnth() <= width; d += svcnth())
        acc = svbfdot_f32(acc, svld1_bf16(svptrue_b16(), reinterpret_cast<const bfloat16_t *>(x + d)),
                          svld1_bf16(svptrue_b16(), reinterpret_cast<const bfloat16_t *>(w + d)));
    sum = svaddv_f32(svptrue_b32(), acc);
#endif
    for (; d < width; ++d)
        sum += float(x[d]) * float(w[d]);
    return sum;
}
}  // namespace q4_hc_math
namespace hc10 {
using q4_hc_math::bf;
using q4_hc_math::hc_inject_dot;
using q4_hc_math::rounded;
using q4_hc_math::sigmoid_bf16_table;
using T = std::vector<at::Tensor>;
using S = std::vector<ScalarArg>;
constexpr int H = 2048, W = 4 * H;
inline svfloat32_t widen(svbool_t p, svuint32_t b)
{
    return svreinterpret_f32(svlsl_x(p, b, 16));
}
inline svuint32_t rne(svbool_t p, svfloat32_t f)
{
    auto b = svreinterpret_u32(svcvt_bf16_x(p, f));
    return svsel(svcmpuo(p, f, f), svdup_u32(0x7fc0u), svand_x(p, b, 0xffffu));
}
inline void branch(const BF *old, const BF *input, const BF *gamma, float gate, float eps, BF *r, BF *n)
{
    auto *a = reinterpret_cast<const uint16_t *>(old);
    auto *b = reinterpret_cast<const uint16_t *>(input);
    auto *w = reinterpret_cast<const uint16_t *>(gamma);
    auto *y = reinterpret_cast<uint16_t *>(r);
    auto *z = reinterpret_cast<uint16_t *>(n);
    auto p = svptrue_b32();
    float ss = 0.f;
#pragma unroll(4)
    for (int j = 0; j < H; j += 16) {
        {
            if (j + 128 < H) {
                svprfh(svptrue_b16(), a + j + 128, SV_PLDL1KEEP);
                svprfh(svptrue_b16(), b + j + 128, SV_PLDL1KEEP);
            }
        }
        auto v = widen(p, svld1uh_u32(p, b + j));
        auto x = widen(p, svld1uh_u32(p, a + j));
        auto prod = widen(p, rne(p, svmul_x(p, v, gate)));
        auto result = rne(p, svadd_x(p, x, prod));
        svst1h_u32(p, y + j, result);
        {
            auto u = widen(p, result);
            auto squared = svmul_x(p, u, u);
            asm volatile("" : "+w"(squared));
            ss = svadda_f32(p, ss, squared);
        }
    }
    const auto scale = 1.f / std::sqrt(ss / H + eps);
#pragma unroll(4)
    for (int j = 0; j < H; j += 16) {
        auto u = widen(p, svld1uh_u32(p, y + j));
        auto g = widen(p, svld1uh_u32(p, w + j));
        auto q = svmul_x(p, svmul_x(p, u, scale), svadd_x(p, g, 1.f));
        svst1h_u32(p, z + j, rne(p, q));
    }
}
}  // namespace hc10
