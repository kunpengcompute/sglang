#include <ATen/Tensor.h>
#include <cstdlib>

#include "cpu_kunpeng/gems_replay/gem_plan.h"
#include "dense_cpu.h"
#include "register_graph_kernels.h"

void copy_kunpeng(at::Tensor dst, at::Tensor src)
{
    if (dense_cpu::copy(dst, src)) return;
    dst.copy_(src);
}

// gems-aware dispatch. 受控产物为手写 triton copy kernel（per-geometry
// dtype/shape/stride 特化，纯字节搬运天然逐位）。kernel ABI 为 11 参 2-MemRef
//（arg0=src, arg1=dst），dispatch 顺序为 [dst, src]，重排为 [src, dst]
//（out 槽 = dst，in-place）。
static void copy_kunpeng_native(std::vector<at::Tensor>& tensors,
                                const std::vector<ScalarArg>& scalars)
{
    (void)scalars;
    TORCH_CHECK(tensors.size() >= 2,
                "copy_kunpeng replay: expected [dst, src], got ", tensors.size());
    copy_kunpeng(tensors[0], tensors[1]);
}

static void copy_kunpeng_graph(std::vector<at::Tensor>& tensors,
                               const std::vector<ScalarArg>& scalars)
{
    if (!gems_replay::gems_replay_enabled() || tensors.size() < 2) {
        // REPLAY=0 路径不触碰 stats_for（mutex+map）；native 计数仅在
        // REPLAY=1 时维护（理由见 adapters/tensor_ops.cpp）。
        return copy_kunpeng_native(tensors, scalars);
    }
    static auto& stats = gems_replay::stats_for("copy_kunpeng");
    // 1K/1K 的 copy 绝大多数是 rows<4096 的几何，没有静态 plan；
    // 逐次 build PlanKey+lookup 的固定开销在 480 calls/replay 下会放大成
    // 2ms 级损耗。这里对明确小于 plan 覆盖下界的小 rows 直接走 native，
    // 不进入 stats/lookup（stats 仍只统计可替换路径）；显式 env=0 关闭。
    static const int64_t min_rows = [] {
        const char* raw = std::getenv("SGLANG_GEMS_COPY_MIN_ROWS");
        if (raw != nullptr && raw[0] != '\0') {
            char* end = nullptr;
            const long long v = std::strtoll(raw, &end, 10);
            if (end != raw && v >= 0) return static_cast<int64_t>(v);
        }
        return static_cast<int64_t>(4096);
    }();
    const at::Tensor& src = tensors[1];
    // Only row-shaped copies have a row-count lower bound. Flat 1-D copies and
    // leading-size-1 views keep their existing plans (including [1]).
    const bool row_geometry = src.dim() >= 2 && src.size(0) > 1;
    if (min_rows > 0 && row_geometry && src.size(0) < min_rows) {
        return copy_kunpeng_native(tensors, scalars);
    }
    // 复用线程局部 kern 缓冲，避免每次派发堆分配临时 vector。lookup/
    // launcher 均按 const 引用消费且不保留引用（gem_plan.h 契约：数据指针
    // 逐调用读取），thread_local 保证无跨线程共享。
    static thread_local std::vector<at::Tensor> kern;
    kern.assign({tensors[1], tensors[0]});
    const auto* plan =
        gems_replay::GemPlanCache::instance().lookup("copy_kunpeng", kern, scalars);
    if (plan != nullptr && gems_replay::launch_pointwise_unary_p4(*plan, kern)) {
        stats.triton.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (plan != nullptr)  // launch 失败清 last-hit memo（恢复 census 可见性）
        gems_replay::GemPlanCache::instance().invalidate_memo("copy_kunpeng");
    stats.fallback.fetch_add(1, std::memory_order_relaxed);
    (plan == nullptr ? stats.fb_noplan : stats.fb_launch).fetch_add(1, std::memory_order_relaxed);
    copy_kunpeng_native(tensors, scalars);
}
static KernelRegistrar _r_copy_gems("copy_kunpeng", &copy_kunpeng_graph);
