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

#include "cpu_kunpeng/gems_replay/gem_plan.h"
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

// gems-aware dispatch. 受控产物为手写 triton kernel：per out-row
// 线内累加 seq_lens 求尾行 index（与 native 的 cumsum+index 语义一致），
// 行内宽拷贝。纯搬运逐位一致。3 tensors [hidden, seq_lens, out]。
static void last_tokens_native(std::vector<at::Tensor>& tensors,
                               const std::vector<ScalarArg>& scalars)
{
    (void)scalars;
    TORCH_CHECK(tensors.size() >= 3,
                "last_tokens replay: expected [hidden, seq_lens, out], got ",
                tensors.size());
    last_tokens_kunpeng(tensors[0], tensors[1], tensors[2]);
}

static void last_tokens_graph(std::vector<at::Tensor>& tensors,
                              const std::vector<ScalarArg>& scalars)
{
    if (!gems_replay::gems_replay_enabled() || tensors.size() < 3) {
        // REPLAY=0 路径不触碰 stats_for（理由见 adapters/tensor_ops.cpp）。
        return last_tokens_native(tensors, scalars);
    }
    static auto& stats = gems_replay::stats_for("last_tokens");
    const auto* plan =
        gems_replay::GemPlanCache::instance().lookup("last_tokens", tensors, scalars);
    if (plan != nullptr && gems_replay::launch_pointwise_tri_memref_p4(*plan, tensors)) {
        stats.triton.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (plan != nullptr)  // launch 失败清 last-hit memo（恢复 census 可见性）
        gems_replay::GemPlanCache::instance().invalidate_memo("last_tokens");
    stats.fallback.fetch_add(1, std::memory_order_relaxed);
    (plan == nullptr ? stats.fb_noplan : stats.fb_launch).fetch_add(1, std::memory_order_relaxed);
    last_tokens_native(tensors, scalars);
}
static KernelRegistrar _r_last_tokens_gems("last_tokens", &last_tokens_graph);
