#pragma once

#include <ATen/Tensor.h>
#include <cstdlib>
#include <cstring>

namespace qwen4 {
// Projection and activation must agree on the live prefix of the graph buffer.
inline bool use_live_prefix(const at::Tensor& offsets, int64_t rows, int64_t capacity) {
    static const bool enabled = [] {
        const char *model = std::getenv("SGLANG_KUNPENG_QWEN4");
        const char *mode = std::getenv("SGLANG_KUNPENG_QWEN4_MOE_NOSLICE");
        return model && !std::strcmp(model, "1") && mode && !std::strcmp(mode, "1");
    }();
    return enabled && offsets.dim() == 1 && offsets.is_contiguous() &&
           (offsets.size(0) == 17 || offsets.size(0) == 19) &&
           offsets.data_ptr<int32_t>()[0] == 0 && rows >= 0 && rows <= capacity &&
           capacity > 0 && capacity <= 1024 && capacity % 8 == 0;
}
}  // namespace qwen4
