// Copyright 2026. Licensed under the Apache License, Version 2.0.
// Small BF16 output projections (for example a one-column shared-expert gate)
// are row-major dot products. Large projections keep the public SME GEMM path.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <kutacc.h>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif
#include "cpu_kunpeng/adapters/register_graph_kernels.h"

void qwen4_small_output_gemm(at::Tensor input, at::Tensor weight, at::Tensor out) {
    TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 && out.dim() == 2);
    TORCH_CHECK(input.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16);
    TORCH_CHECK(out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat);
    TORCH_CHECK(input.stride(1) == 1 && weight.stride(1) == 1 && out.stride(1) == 1);
    const int64_t m = input.size(0), n = weight.size(0), k = input.size(1);
    TORCH_CHECK(n < 32 && weight.size(1) == k && out.size(0) == m && out.size(1) == n);
    const auto* a = input.data_ptr<at::BFloat16>();
    const auto* w = weight.data_ptr<at::BFloat16>();
    kutacc::parallel_for(0, m * n, 1, [&](int64_t begin, int64_t end) {
        for (int64_t task = begin; task < end; ++task) {
            const int64_t row = task / n, col = task % n;
            const auto* x = a + row * input.stride(0);
            const auto* y = w + col * weight.stride(0);
            float sum = 0;
            int64_t d = 0;
#if defined(__ARM_FEATURE_SVE)
            svfloat32_t acc = svdup_f32(0);
            for (; d + svcnth() <= k; d += svcnth())
                acc = svbfdot_f32(acc, svld1_bf16(svptrue_b16(), reinterpret_cast<const bfloat16_t*>(x + d)),
                                  svld1_bf16(svptrue_b16(), reinterpret_cast<const bfloat16_t*>(y + d)));
            sum = svaddv_f32(svptrue_b32(), acc);
#endif
            for (; d < k; ++d) sum += float(x[d]) * float(y[d]);
            const int64_t offset = row * out.stride(0) + col;
            if (out.scalar_type() == at::kFloat)
                out.data_ptr<float>()[offset] = sum;
            else
                out.data_ptr<at::BFloat16>()[offset] = at::BFloat16(sum);
        }
    });
}

TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("qwen4_small_output_gemm(Tensor input, Tensor weight, Tensor(a!) out) -> ()");
    m.impl("qwen4_small_output_gemm", qwen4_small_output_gemm);
    m.def("qwen4_small_output_gemm_f32(Tensor input, Tensor weight, Tensor(a!) out) -> ()");
    m.impl("qwen4_small_output_gemm_f32", qwen4_small_output_gemm);
}
static KernelRegistrar
    small_output("qwen4_small_output_gemm",
                 make_dispatch_v<decltype(&qwen4_small_output_gemm), &qwen4_small_output_gemm>);
static KernelRegistrar
    small_output_f32("qwen4_small_output_gemm_f32",
                     make_dispatch_v<decltype(&qwen4_small_output_gemm), &qwen4_small_output_gemm>);
