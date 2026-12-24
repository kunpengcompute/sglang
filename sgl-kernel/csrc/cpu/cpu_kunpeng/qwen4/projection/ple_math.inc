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
const BF* silu_bf16_table() {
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
void bf(const at::Tensor& t) {
    TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == at::kBFloat16 && t.is_contiguous(),
                "Qwen4 requires contiguous CPU BF16");
}
int64_t read_i(const at::Tensor& t, int64_t i) {
    return t.scalar_type() == at::kLong ? t.data_ptr<int64_t>()[i] : t.data_ptr<int32_t>()[i];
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
}
