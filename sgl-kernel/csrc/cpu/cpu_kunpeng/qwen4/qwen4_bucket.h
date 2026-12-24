// Fill a real Qwen4 Draft Extend bucket before graph input binding.
#pragma once
#include <ATen/ATen.h>
#include <torch/library.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace qwen4_bucket {
using at::Tensor;
static bool integral(const Tensor& x) {
    return x.scalar_type() == at::kLong || x.scalar_type() == at::kInt;
}

static Tensor pad(const Tensor& x, int64_t rows, bool negative = false) {
    // Match the original alias behavior when no padding is required.
    const auto src = x.contiguous();
    if (src.size(0) == rows) return src;
    TORCH_CHECK(src.size(0) < rows && (!negative || integral(src)));
    auto sizes = src.sizes().vec();
    sizes[0] = rows;
    auto dst = at::empty(sizes, src.options());
    const auto bytes = src.nbytes();
    TORCH_CHECK(bytes <= dst.nbytes());
    if (bytes) std::memcpy(dst.data_ptr(), src.data_ptr(), bytes);
    if (bytes < dst.nbytes())
        std::memset(static_cast<uint8_t*>(dst.data_ptr()) + bytes, negative ? 0xff : 0, dst.nbytes() - bytes);
    return dst;
}

template<bool Prepared>
std::vector<Tensor> pack(at::TensorList args, int64_t rows, int64_t count,
                         at::IntArrayRef lens) {
    TORCH_CHECK(args.size() == 9 && !lens.empty() && int64_t(lens.size()) <= count &&
                count <= std::numeric_limits<int32_t>::max() - 2 && rows > 0 &&
                rows <= std::numeric_limits<int32_t>::max());
    for (const auto& x : args)
        TORCH_CHECK(x.device().is_cpu() && x.layout() == at::kStrided && !x.is_neg() &&
                    !x.is_conj() && !x.is_quantized() && x.dim() >= 1);
    const auto b = int64_t(lens.size()), m = args[0].numel();
    TORCH_CHECK(m > 0 && m <= rows && args[0].dim() == 1 && args[0].scalar_type() == at::kLong &&
                args[1].dim() == 1 && integral(args[1]) && args[1].size(0) == m &&
                args[2].dim() == 1 && integral(args[2]) && args[2].size(0) == m &&
                args[3].dim() == 2 && args[3].size(0) == (Prepared ? rows : m) && args[3].scalar_type() == at::kBFloat16 &&
                args[4].dim() == 2 && args[4].size(0) == m && args[4].size(1) == 3 && integral(args[4]));
    for (int i = 5; i <= 6; ++i)
        TORCH_CHECK(args[i].dim() == 1 && args[i].numel() == b && args[i].scalar_type() == at::kInt);
    TORCH_CHECK(args[7].dim() == 1 && args[7].numel() == b + 1 && args[7].is_contiguous() &&
                args[7].scalar_type() == at::kInt && args[8].dim() == 1 && integral(args[8]) &&
                args[8].numel() == b);
    const auto* old = args[7].data_ptr<int32_t>();
    auto qsl = at::empty({count + 2}, args[7].options());
    auto lengths = at::empty({count}, args[8].options());
    auto* offsets = qsl.data_ptr<int32_t>();
    offsets[0] = 0;
    TORCH_CHECK(old[0] == 0);
    for (int64_t i = 0; i < count; ++i) {
        const auto n = i < b ? lens[i] : int64_t(0);
        TORCH_CHECK(n >= 0 && n <= m - offsets[i]);
        offsets[i + 1] = static_cast<int32_t>(offsets[i] + n);
        if (i < b) TORCH_CHECK(n > 0 && old[i + 1] == offsets[i + 1]);
        if (lengths.scalar_type() == at::kInt) lengths.data_ptr<int32_t>()[i] = static_cast<int32_t>(n);
        else lengths.data_ptr<int64_t>()[i] = n;
    }
    TORCH_CHECK(offsets[count] == m);
    offsets[count + 1] = static_cast<int32_t>(rows);
    return {pad(args[0], rows), pad(args[1], rows), pad(args[2], rows, true), pad(args[3], rows),
            pad(args[4], rows), pad(args[5], count + 1), pad(args[6], count + 1, true), qsl, lengths};
}
} // namespace qwen4_bucket

TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("qwen4_bucket_inputs(Tensor(a)[] args, int rows, int count, int[] lens) -> Tensor(a)[]",
          &qwen4_bucket::pack<false>);
    m.def("qwen4_bucket_prepared(Tensor(a)[] args, int rows, int count, int[] lens) -> Tensor(a)[]",
          &qwen4_bucket::pack<true>);
}
