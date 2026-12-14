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
#include "register_graph_kernels.h"

void mul_scalar_add_kunpeng(at::Tensor input, at::Tensor out, double alpha);

void mul_scalar_add_graph(at::Tensor src, at::Tensor dst, double alpha)
{
    mul_scalar_add_kunpeng(src, dst, alpha);
}

// gems-aware dispatch. 受控产物为手写 triton fused kernel
//（dst += src*alpha，12 参 ABI：fn(off_x, mr_x, off_out, mr_out, float alpha,
// n, grid×3, pid×3)）。标量 alpha 以 double 精确入 PlanKey（d0 槽）。
// 生产当前零调用——机制产物 + 单测验证。
static void mul_scalar_add_native(std::vector<at::Tensor>& tensors,
                                  const std::vector<ScalarArg>& scalars)
{
    // capture 侧 dst 是输入张量（in-place op 无分配输出）→ dispatch 只带
    // [src, dst] 两个张量 + alpha；历史 3 张量 [src,dst,dst] 形式仍兼容。
    TORCH_CHECK(tensors.size() >= 2 && scalars.size() >= 1 &&
                    std::holds_alternative<double>(scalars[0]),
                "mul_scalar_add replay: expected [src, dst]+alpha (or [src, dst, dst]), got ",
                tensors.size(), " / ", scalars.size());
    mul_scalar_add_graph(tensors[0], tensors[1], std::get<double>(scalars[0]));
}

static void mul_scalar_add_graph_wrapper(std::vector<at::Tensor>& tensors,
                                         const std::vector<ScalarArg>& scalars)
{
    if (!gems_replay::gems_replay_enabled() || tensors.size() < 2 ||
        scalars.empty() || !std::holds_alternative<double>(scalars[0])) {
        // REPLAY=0 路径不触碰 stats_for（理由见 adapters/tensor_ops.cpp）。
        return mul_scalar_add_native(tensors, scalars);
    }
    static auto& stats = gems_replay::stats_for("mul_scalar_add_kunpeng");
    // dst 既读且写：kernel tensors [src, dst, dst]（第 3 位为 out 槽几何镜像）。
    std::vector<at::Tensor> kern{tensors[0], tensors[1], tensors[1]};
    const auto* plan = gems_replay::GemPlanCache::instance().lookup(
        "mul_scalar_add_kunpeng", kern, scalars);
    if (plan != nullptr &&
        gems_replay::launch_pointwise_fused_scalar_p4(
            *plan, kern, std::get<double>(scalars[0]))) {
        stats.triton.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (plan != nullptr)  // launch 失败清 last-hit memo（恢复 census 可见性）
        gems_replay::GemPlanCache::instance().invalidate_memo("mul_scalar_add_kunpeng");
    stats.fallback.fetch_add(1, std::memory_order_relaxed);
    (plan == nullptr ? stats.fb_noplan : stats.fb_launch).fetch_add(1, std::memory_order_relaxed);
    mul_scalar_add_native(tensors, scalars);
}
static KernelRegistrar _r_mul_scalar_add_gems("mul_scalar_add_kunpeng",
                                              &mul_scalar_add_graph_wrapper);
