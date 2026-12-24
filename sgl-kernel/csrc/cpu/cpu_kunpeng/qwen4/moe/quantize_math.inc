// Single-node EP MoE: replicated input, local experts, common SHM reduction.
// All live output/scratch tensors are declared by the Python GraphOp caller.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <kutacc.h>
#include <cstdio>
#include <cstdlib>
#include <arm_bf16.h>
#include <arm_sve.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <variant>
#include <vector>
using ScalarArg = std::variant<bool, int64_t, double, std::string>;
namespace {
void cpu(const at::Tensor& x, at::ScalarType type) {
    TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == type && x.is_contiguous(),
                "Qwen4 MoE requires contiguous CPU tensors of exact dtype");
}
void route(at::Tensor logits, at::Tensor ids, at::Tensor weights, at::Tensor token_ids, at::Tensor offsets,
           at::Tensor positions, int64_t first, int64_t owned, bool renormalize) {
    TORCH_CHECK(logits.device().is_cpu() && logits.is_contiguous() && logits.dim() == 2,
                "Qwen4 router logits layout");
    TORCH_CHECK(logits.scalar_type() == at::kBFloat16 || logits.scalar_type() == at::kFloat,
                "Qwen4 router logits dtype");
    cpu(ids, at::kInt);
    cpu(weights, at::kFloat);
    cpu(token_ids, at::kInt);
    cpu(offsets, at::kInt);
    cpu(positions, at::kInt);
    const int64_t m = logits.size(0), e = logits.size(1), top = ids.size(1);
    TORCH_CHECK(m > 0 && e <= 256 && e >= top && top > 0 && top <= 8 && owned > 0 && owned <= 18 &&
                    first >= 0 && first + owned <= e && ids.sizes() == weights.sizes() &&
                    ids.sizes() == positions.sizes() && ids.size(0) == m && token_ids.numel() >= m * top &&
                    offsets.numel() >= owned + 1,
                "Qwen4 router extents");
    auto* ip = ids.data_ptr<int32_t>();
    auto* wp = weights.data_ptr<float>();
    kutacc::parallel_for(0, m, 1, [&](int64_t begin, int64_t end) {
        for (int64_t r = begin; r < end; ++r) {
            float values[256];
            int order[256];
            float maximum = -INFINITY;
            for (int j = 0; j < e; ++j) {
                float v = logits.scalar_type() == at::kFloat
                              ? logits.data_ptr<float>()[r * e + j]
                              : float(logits.data_ptr<at::BFloat16>()[r * e + j]);
                TORCH_CHECK(std::isfinite(v), "Qwen4 router produced nonfinite logits");
                values[j] = v;
                order[j] = j;
                maximum = std::max(maximum, v);
            }
            std::partial_sort(order, order + top, order + e, [&](int a, int b) {
                return values[a] > values[b] || (values[a] == values[b] && a < b);
            });
            float denominator = 0;
            if (renormalize)
                for (int j = 0; j < top; ++j) denominator += std::exp(values[order[j]] - maximum);
            else
                for (int j = 0; j < e; ++j) denominator += std::exp(values[j] - maximum);
            for (int j = 0; j < top; ++j) {
                ip[r * top + j] = order[j];
                wp[r * top + j] = std::exp(values[order[j]] - maximum) / denominator;
            }
        }
    });
    auto* off = offsets.data_ptr<int32_t>();
    std::fill(off, off + offsets.numel(), 0);
    for (int64_t z = 0; z < m * top; ++z) {
        int local = ip[z] - first;
        if (local >= 0 && local < owned) ++off[local + 1];
    }
    for (int64_t z = 1; z < offsets.numel(); ++z) off[z] += off[z - 1];
    int32_t cursor[18];
    for (int j = 0; j < owned; ++j) cursor[j] = off[j];
    auto* tp = token_ids.data_ptr<int32_t>();
    auto* pp = positions.data_ptr<int32_t>();
    std::fill(tp, tp + token_ids.numel(), 0);
    for (int64_t r = 0; r < m; ++r)
        for (int j = 0; j < top; ++j) {
            const auto z = r * top + j;
            const int local = ip[z] - first;
            if (local >= 0 && local < owned) {
                const auto at = cursor[local]++;
                tp[at] = r;
                pp[z] = at;
            } else
                pp[z] = -1;
        }
}
}
