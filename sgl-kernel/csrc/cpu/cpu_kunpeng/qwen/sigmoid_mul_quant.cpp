// Opt-in typed GraphOp: fuse the verify-path output-gate chain
//   sigmoid(gate) -> mul(attn_output, gate) -> per-row dynamic INT8 quant
// into one graph node (16 attn layers per MTP verify replay; the previous
// chain was tensor_unary(kind=4) + tensor_binary(kind=1) + o_proj quant).
//
// Triton-only dispatch: replay runs the AOT artifact via the gems plan
// cache (sigmoid fp32 inline polynomial + intermediate BF16 rounding + BF16
// mul + row absmax quant, 20 rounds random x 4 scales x 4 edges bitwise vs
// the ATen reference).  There is intentionally NO C++ fallback kernel: a
// geometry miss must fail loudly so the frozen manifest gets a PLAN row
// (incremental_compile_census.py) instead of silently running a slow path.
// Eager (non-graph) execution is handled in Python
// (activation_ops._sigmoid_mul_quant_eager, pure ATen, bitwise-equal to the
// kernel).
//
// Generic activation boundary: no model, head count, feature width, or M
// policy; the caller passes equal-shape dense 2D BF16 inputs.
#include <ATen/ATen.h>
#include <atomic>
#include <cstdint>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "cpu_kunpeng/gems_replay/gem_plan.h"

using ScalarArg = std::variant<bool, int64_t, double, std::string>;

namespace {
static std::atomic<uint64_t> graph_calls{0};
}  // namespace

// Same ABI as the existing common GraphOpRegistry dispatch functions; the
// recorded node tensors are [attn, gate, q_out, scale_out].
extern "C" __attribute__((visibility("default"))) void
kunpeng_graph_sigmoid_mul_quant_dispatch(std::vector<at::Tensor> &tensors,
                                         const std::vector<ScalarArg> &scalars) {
    TORCH_CHECK(tensors.size() == 4 && scalars.empty(),
                "sigmoid_mul_quant graph ABI requires attn, gate, q_out, scale_out only");
    // gems-aware dispatch（FlagGems 独占差异化）：产物为 15 参 4-MemRef
    // ABI 单 pass 融合 kernel。launcher 复用 launch_pointwise_where_p4
    // （同为 15 参 4-MemRef ABI，tensor 顺序 [attn, gate, q, scale] 填
    // [c, x, y, out] 槽位）。
    if (gems_replay::gems_replay_enabled()) {
        static auto &stats = gems_replay::stats_for("sigmoid_mul_quant_kunpeng");
        const auto *plan = gems_replay::GemPlanCache::instance().lookup(
            "sigmoid_mul_quant_kunpeng", tensors, scalars);
        if (plan != nullptr && plan->block != 0)
            // The where-launcher derives n_elements from out.numel(); here the
            // 4th MemRef is scale_out (numel == rows) while the kernel must
            // cover rows * width — only fixed-n (block=0) PLAN rows are valid.
            TORCH_CHECK(false,
                        "sigmoid_mul_quant_kunpeng PLAN rows must be fixed-n "
                        "(no block); blocked rows would silently cover only "
                        "out.numel() == rows elements");
        if (plan != nullptr &&
            gems_replay::launch_pointwise_where_p4(*plan, tensors)) {
            stats.triton.fetch_add(1, std::memory_order_relaxed);
            graph_calls.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (plan != nullptr)  // launch 失败清 last-hit memo
            gems_replay::GemPlanCache::instance().invalidate_memo(
                "sigmoid_mul_quant_kunpeng");
        stats.fallback.fetch_add(1, std::memory_order_relaxed);
        (plan == nullptr ? stats.fb_noplan : stats.fb_launch)
            .fetch_add(1, std::memory_order_relaxed);
    }
    if (!gems_replay::gems_replay_enabled()) {
        TORCH_CHECK(false,
                    "sigmoid_mul_quant_kunpeng requires gems replay (enable "
                    "SGLANG_GEMS_REPLAY); it is triton-only by design and has "
                    "no native C++ fallback kernel");
    }
    TORCH_CHECK(false,
                "sigmoid_mul_quant_kunpeng: no gems replay plan for this "
                "geometry (attn ", tensors[0].sizes(), "); add a PLAN row to "
                "gems_replay.manifest (incremental_compile_census.py). The "
                "C++ fallback kernel was removed by design.");
}

extern "C" __attribute__((visibility("default"))) uint64_t
kunpeng_graph_sigmoid_mul_quant_calls() {
    return graph_calls.load(std::memory_order_relaxed);
}
