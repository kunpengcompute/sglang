// Opt-in typed GraphOp: preserve two installed ATen BF16 out kernels.
// Generic activation boundary; no model, head count, feature width, or M policy.
#include <ATen/ATen.h>
#include <atomic>
#include <cstdint>
#include <string>
#include <torch/library.h>
#include <variant>
#include <vector>

#include "cpu_kunpeng/gems_replay/gem_plan.h"

using ScalarArg = std::variant<bool, int64_t, double, std::string>;

namespace {
static std::atomic<uint64_t> graph_calls{0};

void check_input_pair(const at::Tensor &attn, const at::Tensor &gate) {
    for (const auto *tensor : {&attn, &gate}) {
        TORCH_CHECK(tensor->defined() && tensor->device().is_cpu() &&
                        tensor->scalar_type() == at::kBFloat16 && tensor->is_contiguous(),
                    "sigmoid_mul_bf16 requires contiguous CPU BF16 inputs");
    }
    TORCH_CHECK(attn.dim() == 2 && attn.size(0) > 0 && attn.size(1) > 0 &&
                    gate.sizes() == attn.sizes(),
                "sigmoid_mul_bf16 requires equal nonempty 2D shapes");
}

// Contiguous tensors: compare logical address ranges, not storage bases.
// Graph tensors may share one arena storage with disjoint offsets.
bool disjoint(const at::Tensor &a, const at::Tensor &b) {
    const auto ap = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto bp = reinterpret_cast<uintptr_t>(b.data_ptr());
    return ap <= bp ? a.nbytes() <= bp - ap : b.nbytes() <= ap - bp;
}

void sigmoid_mul_into(const at::Tensor &attn, const at::Tensor &gate, at::Tensor out) {
    check_input_pair(attn, gate);
    TORCH_CHECK(out.defined() && out.device().is_cpu() &&
                    out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                    out.sizes() == attn.sizes(),
                "sigmoid_mul_bf16 output must match dense CPU BF16 input shape");
    TORCH_CHECK(disjoint(out, attn) && disjoint(out, gate),
                "sigmoid_mul_bf16 output must not overlap either input");

    // First store BF16 sigmoid into the final output allocation; then read
    // that BF16 intermediate and overwrite it with the BF16 multiplication.
    // Keep the target installed ATen dispatch, conversion, and scalar/vector math.
    at::sigmoid_out(out, gate);
    at::mul_out(out, attn, out);
}

at::Tensor sigmoid_mul_eager(const at::Tensor &attn, const at::Tensor &gate) {
    check_input_pair(attn, gate);
    auto out = at::empty(attn.sizes(), attn.options());
    sigmoid_mul_into(attn, gate, out);
    return out;
}

} // namespace

// Same ABI as the existing common GraphOpRegistry dispatch functions.
extern "C" __attribute__((visibility("default"))) void
kunpeng_graph_sigmoid_mul_bf16_dispatch(std::vector<at::Tensor> &tensors,
                                        const std::vector<ScalarArg> &scalars) {
    TORCH_CHECK(tensors.size() == 3 && scalars.empty(),
                "sigmoid_mul_bf16 graph ABI requires attn, gate, output only");
    // gems-aware dispatch。产物为 13 参 tri ABI
    // 融合 kernel（sigmoid fp32 内联多项式 + 中间 BF16 舍入 + BF16 mul，
    // 逐位 = ATen sigmoid_out+mul_out（20 轮随机 bitwise ✓））。
    // 生产几何 (4,6144) n=24576：C++ 两步串行 207µs → kernel 串行 36.4µs /
    // nthreads=32 并行 7.4µs（PLAN 行标 nthreads=32 绕过 GRAIN_SERIAL，
    // silu 同款先例）。不命中/失败一律回退本函数 native 路径（语义不变）。
    if (gems_replay::gems_replay_enabled()) {
        static auto &stats = gems_replay::stats_for("sigmoid_mul_bf16_kunpeng");
        const auto *plan = gems_replay::GemPlanCache::instance().lookup(
            "sigmoid_mul_bf16_kunpeng", tensors, scalars);
        if (plan != nullptr &&
            gems_replay::launch_pointwise_tri_memref_p4(*plan, tensors)) {
            stats.triton.fetch_add(1, std::memory_order_relaxed);
            graph_calls.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (plan != nullptr)  // launch 失败清 last-hit memo（恢复 census 可见性）
            gems_replay::GemPlanCache::instance().invalidate_memo("sigmoid_mul_bf16_kunpeng");
        stats.fallback.fetch_add(1, std::memory_order_relaxed);
        (plan == nullptr ? stats.fb_noplan : stats.fb_launch)
            .fetch_add(1, std::memory_order_relaxed);
    }
    sigmoid_mul_into(tensors[0], tensors[1], tensors[2]);
    graph_calls.fetch_add(1, std::memory_order_relaxed);
}

extern "C" __attribute__((visibility("default"))) uint64_t
kunpeng_graph_sigmoid_mul_bf16_calls() {
    return graph_calls.load(std::memory_order_relaxed);
}

TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("sigmoid_mul_bf16_kunpeng(Tensor attn, Tensor gate) -> Tensor",
          &sigmoid_mul_eager);
    // Explicit destination entry for small native-pair checks; callers must
    // use a fresh/disjoint output. Graph dispatch calls the same body directly.
    m.def("sigmoid_mul_bf16_into_kunpeng(Tensor attn, Tensor gate, Tensor(a!) out) -> ()",
          &sigmoid_mul_into);
}
