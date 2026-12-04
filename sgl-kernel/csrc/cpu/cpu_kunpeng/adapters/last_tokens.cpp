/*
 * Copyright 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================
 */

#include <ATen/Tensor.h>
#include <cstring>
#include <cstdint>

#include "register_graph_kernels.h"

void last_tokens_kunpeng(at::Tensor hidden_states,
                         at::Tensor extend_seq_lens,
                         at::Tensor out)
{
    TORCH_CHECK(hidden_states.dim() == 2 && out.dim() == 2,
                "last_tokens expects 2D hidden states / output");
    TORCH_CHECK(extend_seq_lens.device().is_cpu() &&
                    extend_seq_lens.dim() == 1 &&
                    (extend_seq_lens.scalar_type() == at::kInt ||
                     extend_seq_lens.scalar_type() == at::kLong),
                "last_tokens expects a CPU int32/int64 [batch] sequence-length tensor");
    TORCH_CHECK(out.size(0) == extend_seq_lens.size(0) &&
                    out.size(1) == hidden_states.size(1),
                "last_tokens output shape mismatch");
    TORCH_CHECK(out.element_size() == hidden_states.element_size(),
                "last_tokens dtype mismatch");

    if (!hidden_states.is_contiguous() || !extend_seq_lens.is_contiguous() ||
        !out.is_contiguous()) {
        // Preserve the original ATen semantics for strided views; the memcpy
        // fast path below is valid only for tightly packed tensors.
        at::Tensor last_index = at::cumsum(extend_seq_lens, 0, at::kInt) - 1;
        out.copy_(hidden_states.index({last_index}));
        return;
    }

    const int64_t batch = extend_seq_lens.size(0);
    const int64_t row_bytes = hidden_states.size(1) * hidden_states.element_size();
    const uint8_t *src = static_cast<const uint8_t *>(hidden_states.data_ptr());
    uint8_t *dst = static_cast<uint8_t *>(out.data_ptr());

    // Only one row per request is copied; a cumsum + index_select costs far
    // more than the copy itself on this backend. The extend lengths are small
    // (one entry per request), so accumulate them serially.
    auto copy_last_rows = [&](const auto *lens) {
        int64_t end = 0;
        for (int64_t i = 0; i < batch; ++i) {
            end += static_cast<int64_t>(lens[i]);
            const int64_t last = end - 1;
            TORCH_CHECK(last >= 0 && last < hidden_states.size(0),
                        "last_tokens index out of range");
            std::memcpy(dst + i * row_bytes, src + last * row_bytes, row_bytes);
        }
    };
    if (extend_seq_lens.scalar_type() == at::kInt) {
        copy_last_rows(extend_seq_lens.data_ptr<int32_t>());
    } else {
        copy_last_rows(extend_seq_lens.data_ptr<int64_t>());
    }
}

static KernelRegistrar _r_last_tokens(
    "last_tokens",
    make_dispatch_v<decltype(&last_tokens_kunpeng),
                    &last_tokens_kunpeng>);
