#include <kutacc_moe_merge.h>
#include <cstdlib>
// Explicit graph dispatch. No hidden buffers, packed weights or collectives.
// Charge the same order of FP32 FMA and three separate BF16 RNE boundaries.
#include <ATen/ATen.h>
#include <algorithm>
#include <cmath>
#include <string>
#include <variant>
#include <vector>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif
#include <kutacc.h>
using ScalarArg = std::variant<bool, int64_t, double, std::string>;
namespace {
using BF = at::BFloat16;
#if defined(__ARM_FEATURE_SVE)
using Merge = kutacc::tiles::ExpertMerge<BF>;
#endif
void run(at::Tensor rows, at::Tensor pos, at::Tensor weights, at::Tensor shared, at::Tensor gate, at::Tensor out)
{
    for (auto t : {&rows, &pos, &weights, &shared, &gate, &out}) {
        TORCH_CHECK(t->device().is_cpu() && t->dim() == 2 && t->is_contiguous(), "Qwen4 merge layout");
    }
    const int64_t m = out.size(0), h = out.size(1), k = pos.size(1);
    TORCH_CHECK(m > 0 && h > 0 && k > 0 && k <= 8 && rows.size(1) == h && pos.size(0) == m &&
                    pos.sizes() == weights.sizes() && out.sizes() == shared.sizes() && gate.size(0) == m &&
                    gate.size(1) == 1,
                "Qwen4 merge extents");
    const auto *x = rows.data_ptr<BF>();
    const auto *p = pos.data_ptr<int32_t>();
    const auto *w = weights.data_ptr<float>();
    const auto *b = shared.data_ptr<BF>();
    const auto *g = gate.data_ptr<BF>();
    auto *y = out.data_ptr<BF>();
    const auto cap = rows.size(0);
    // V4 previously used at most four workers. Partition over contiguous
    // hidden slices as well. Keep larger batches one row per task.
    const auto pieces = std::min((h + 255) / 256, (32 + m - 1) / m);
    const auto width = ((h + pieces - 1) / pieces + 63) / 64 * 64;
    kutacc::parallel_for(0, m * pieces, 1, [&](int64_t lo, int64_t hi) {
        for (int64_t i = lo; i < hi; ++i) {
            const int64_t r = i / pieces, start = (i % pieces) * width, end = std::min(h, start + width);
            const BF *selected[8];
            float coeff[8];
            int n = 0;
            for (int j = 0; j < k; ++j) {
                const auto idx = p[r * k + j];
                if (idx < 0) continue;
                TORCH_CHECK(idx < cap, "Qwen4 merge row outside capacity");
                selected[n] = x + int64_t(idx) * h;
                coeff[n++] = w[r * k + j];
            }
            const auto scale = float(g[r]);
#if defined(__ARM_FEATURE_SVE)
            if (n <= 2 && (end - start) % svcntw() == 0) {
                if (m > 128 && (end - start) % svcnth() == 0) {
                    if (!n)
                        Merge::packed_chunk<0>(start, end, selected, coeff, b + r * h, y + r * h, scale);
                    else if (n == 1)
                        Merge::packed_chunk<1>(start, end, selected, coeff, b + r * h, y + r * h, scale);
                    else
                        Merge::packed_chunk<2>(start, end, selected, coeff, b + r * h, y + r * h, scale);
                } else
                    Merge::sparse(n, start, end, selected, coeff, b + r * h, y + r * h, scale);
                continue;
            }
            for (int64_t j = start; j < end; j += svcntw()) {
                const auto pg = svwhilelt_b32(j, end);
                auto acc = svdup_n_f32(0.f);
                for (int z = 0; z < n; ++z)
                    acc = svmla_n_f32_x(pg, acc, Merge::load_bf(pg, selected[z] + j), coeff[z]);
                const auto prod = svmul_n_f32_x(pg, Merge::load_bf(pg, b + r * h + j), scale);
                const auto value = svadd_f32_x(pg, Merge::round_bf(pg, acc), Merge::round_bf(pg, prod));
                svst1h_u32(pg, reinterpret_cast<uint16_t *>(y + r * h + j), Merge::rne(pg, value));
            }
#else
            for (auto j=start;j<end;++j) {
                float acc=0.f;
                for (int z=0;z<n;++z) acc=std::fma(float(selected[z][j]),coeff[z],acc);
                const BF prod(float(b[r*h+j])*scale);
                y[r*h+j]=BF(float(BF(acc))+float(prod));
            }
#endif
        }
    });
}
}  // namespace
extern "C" __attribute__((visibility("default"))) void q4_moe_merge_dispatch(std::vector<at::Tensor> &t,
                                                                             const std::vector<ScalarArg> &s)
{
    TORCH_CHECK(t.size() == 6 && s.empty(), "Qwen4 merge ABI");
    run(t[0], t[1], t[2], t[3], t[4], t[5]);
}
