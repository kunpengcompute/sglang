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

#include "cpu_kunpeng/gems_replay/gem_plan.h"
#include "dense_cpu.h"
#include "register_graph_kernels.h"

void cat_kunpeng(at::Tensor a, at::Tensor b, at::Tensor out, int64_t dim)
{
    if (dense_cpu::cat(a, b, out, dim)) return;
    at::cat_out(out, {a, b}, dim);
}

// gems-aware dispatch. 受控产物为手写 triton cat kernel（分段写：
// a 段 + b 段，分段边界与 b 源 stride 均为编译期特化——生产几何 b 常为
// 非连续切片）。纯搬运逐位一致。3 tensors [a, b, out]，13 参 ABI。
static void cat_kunpeng_native(std::vector<at::Tensor>& tensors,
                               const std::vector<ScalarArg>& scalars)
{
    TORCH_CHECK(tensors.size() >= 3 && scalars.size() >= 1 &&
                    std::holds_alternative<int64_t>(scalars[0]),
                "cat_kunpeng replay: expected [a, b, out] + int64 dim, got ",
                tensors.size(), " / ", scalars.size());
    cat_kunpeng(tensors[0], tensors[1], tensors[2], std::get<int64_t>(scalars[0]));
}

static void cat_kunpeng_graph(std::vector<at::Tensor>& tensors,
                              const std::vector<ScalarArg>& scalars)
{
    if (!gems_replay::gems_replay_enabled() || tensors.size() < 3 ||
        scalars.empty() || !std::holds_alternative<int64_t>(scalars[0])) {
        // REPLAY=0 路径不触碰 stats_for（理由见 adapters/tensor_ops.cpp）。
        return cat_kunpeng_native(tensors, scalars);
    }
    static auto& stats = gems_replay::stats_for("cat_kunpeng");
    const auto* plan =
        gems_replay::GemPlanCache::instance().lookup("cat_kunpeng", tensors, scalars);
    if (plan != nullptr && gems_replay::launch_pointwise_tri_memref_p4(*plan, tensors)) {
        stats.triton.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (plan != nullptr)  // launch 失败清 last-hit memo（恢复 census 可见性）
        gems_replay::GemPlanCache::instance().invalidate_memo("cat_kunpeng");
    stats.fallback.fetch_add(1, std::memory_order_relaxed);
    (plan == nullptr ? stats.fb_noplan : stats.fb_launch).fetch_add(1, std::memory_order_relaxed);
    cat_kunpeng_native(tensors, scalars);
}
static KernelRegistrar _r_cat_gems("cat_kunpeng", &cat_kunpeng_graph);
