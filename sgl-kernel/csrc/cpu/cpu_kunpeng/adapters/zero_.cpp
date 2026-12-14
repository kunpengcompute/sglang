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

void zero__kunpeng(at::Tensor out)
{
    out.zero_();
}

// gems-aware dispatch. 受控产物为手写 triton zero kernel（9 参 ABI：
// fn(off, mr_out, n, grid×3, pid×3)，kernel 不读输入）。build_key 需要 ≥2 张量，
// wrapper 以 [out, out] 同构约定传 lookup；launcher 只用 tensors[0]。
static void zero__kunpeng_native(std::vector<at::Tensor>& tensors,
                                 const std::vector<ScalarArg>& scalars)
{
    (void)scalars;
    TORCH_CHECK(tensors.size() >= 1,
                "zero_ replay: expected [out], got ", tensors.size());
    zero__kunpeng(tensors[0]);
}

static void zero__kunpeng_graph(std::vector<at::Tensor>& tensors,
                                const std::vector<ScalarArg>& scalars)
{
    if (!gems_replay::gems_replay_enabled() || tensors.empty()) {
        // REPLAY=0 路径不触碰 stats_for（理由见 adapters/tensor_ops.cpp）。
        return zero__kunpeng_native(tensors, scalars);
    }
    static auto& stats = gems_replay::stats_for("zero_");
    // 复用线程局部 kern 缓冲，避免每次派发堆分配临时 vector。lookup/
    // launcher 均按 const 引用消费且不保留引用（gem_plan.h 契约：数据指针
    // 逐调用读取），thread_local 保证无跨线程共享。
    static thread_local std::vector<at::Tensor> kern;
    kern.assign({tensors[0], tensors[0]});
    const auto* plan =
        gems_replay::GemPlanCache::instance().lookup("zero_", kern, scalars);
    if (plan != nullptr && gems_replay::launch_pointwise_zero_p4(*plan, kern)) {
        stats.triton.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (plan != nullptr)  // launch 失败清 last-hit memo（恢复 census 可见性）
        gems_replay::GemPlanCache::instance().invalidate_memo("zero_");
    stats.fallback.fetch_add(1, std::memory_order_relaxed);
    (plan == nullptr ? stats.fb_noplan : stats.fb_launch).fetch_add(1, std::memory_order_relaxed);
    zero__kunpeng_native(tensors, scalars);
}
static KernelRegistrar _r_zero__gems("zero_", &zero__kunpeng_graph);
