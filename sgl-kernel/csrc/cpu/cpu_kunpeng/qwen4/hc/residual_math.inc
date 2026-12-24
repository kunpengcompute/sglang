// Qwen4 HC/PLE elementwise stages. GEMMs remain in the public SME operators.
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

const BF* sigmoid_bf16_table() {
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
void bf(const at::Tensor& t) {
    TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == at::kBFloat16 && t.is_contiguous(),
                "Qwen4 requires contiguous CPU BF16");
}
void mix(at::Tensor normed, at::Tensor logits, at::Tensor out, int64_t hc) {
    bf(normed);
    bf(logits);
    bf(out);
    TORCH_CHECK(hc > 1 && normed.dim()==2 && normed.size(1)%hc==0);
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

}
