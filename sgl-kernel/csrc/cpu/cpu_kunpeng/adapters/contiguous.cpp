#include "cpu_kunpeng/gems_replay/gem_plan.h"
#include "register_graph_kernels.h"
#include <ATen/Tensor.h>

static void contiguous_kunpeng(at::Tensor x, at::Tensor out)
{
    TORCH_CHECK(out.sizes() == x.sizes(), "contiguous: shape mismatch");
    TORCH_CHECK(out.dtype() == x.dtype(), "contiguous: dtype mismatch");
    out.copy_(x);
}

// gems-aware dispatch. 受控产物为手写 triton kernel（源 stride 编译期
// 特化寻址 → 任意非连续输入逐位搬运）。2 tensors [x, out]。
static void contiguous_kunpeng_native(std::vector<at::Tensor>& tensors,
                                      const std::vector<ScalarArg>& scalars)
{
    (void)scalars;
    TORCH_CHECK(tensors.size() >= 2,
                "contiguous_kunpeng replay: expected [x, out], got ", tensors.size());
    contiguous_kunpeng(tensors[0], tensors[1]);
}

static void contiguous_kunpeng_graph(std::vector<at::Tensor>& tensors,
                                     const std::vector<ScalarArg>& scalars)
{
    if (!gems_replay::gems_replay_enabled() || tensors.size() < 2) {
        // REPLAY=0 路径不触碰 stats_for（理由见 adapters/tensor_ops.cpp）。
        return contiguous_kunpeng_native(tensors, scalars);
    }
    static auto& stats = gems_replay::stats_for("contiguous_kunpeng");
    const auto* plan =
        gems_replay::GemPlanCache::instance().lookup("contiguous_kunpeng", tensors, scalars);
    if (plan != nullptr && gems_replay::launch_pointwise_unary_p4(*plan, tensors)) {
        stats.triton.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (plan != nullptr)  // launch 失败清 last-hit memo（恢复 census 可见性）
        gems_replay::GemPlanCache::instance().invalidate_memo("contiguous_kunpeng");
    stats.fallback.fetch_add(1, std::memory_order_relaxed);
    (plan == nullptr ? stats.fb_noplan : stats.fb_launch).fetch_add(1, std::memory_order_relaxed);
    contiguous_kunpeng_native(tensors, scalars);
}
static KernelRegistrar _r_contiguous_gems("contiguous_kunpeng", &contiguous_kunpeng_graph);
