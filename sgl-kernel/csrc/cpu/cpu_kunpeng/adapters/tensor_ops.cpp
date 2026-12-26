#include <cstdlib>

#include "dense_cpu.h"
#include "register_graph_kernels.h"
#include <ATen/ATen.h>
#include <cpu_kunpeng/gems_replay/gem_plan.h>

// Explicit out contracts: outputs and scratch are owned by the graph planner.
void tensor_unary(at::Tensor x, at::Tensor out, int64_t kind) {
    using namespace dense_cpu;
    if (enabled() && dense(x) && dense(out) && x.sizes()==out.sizes() &&
        x.scalar_type()==out.scalar_type() && separate(x,out)) {
        if (kind==4 && x.scalar_type()==at::kBFloat16) {
            static const auto sigmoid=[] {
                std::array<at::BFloat16,65536> table;
                for (int i=0; i<65536; ++i) {
                    at::BFloat16 v;
                    v.x=static_cast<uint16_t>(i);
                    table[i]=1.0f/(1.0f+std::exp(-float(v)));
                }
                return table;
            }();
            auto *src=x.data_ptr<at::BFloat16>(), *dst=out.data_ptr<at::BFloat16>();
            chunks(x.numel(),2048,[&](int64_t i,int64_t j) {
                for (; i<j; ++i) dst[i]=sigmoid[src[i].x];
            });
            return;
        }
        if ((kind==5 || kind==3) && x.scalar_type()==at::kFloat) {
            auto *src=x.data_ptr<float>(), *dst=out.data_ptr<float>();
            if (kind==3) {
                chunks(x.numel(),512,[&](int64_t i,int64_t j) {
                    for (; i<j; ++i) dst[i]=std::exp(src[i]);
                });
                return;
            }
            // Gated RMSNorm widens BF16 z immediately before SiLU. Keep the
            // result FP32, and never truncate a genuine FP32 operand.
            static const auto silu=[] {
                std::array<float,65536> table;
                for (int i=0; i<65536; ++i) {
                    at::BFloat16 v;
                    v.x=static_cast<uint16_t>(i);
                    const auto z=float(v);
                    table[i]=z/(1.0f+std::exp(-z));
                }
                return table;
            }();
            chunks(x.numel(),2048,[&](int64_t i,int64_t j) {
                for (; i<j; ++i) {
                    uint32_t bits;
                    std::memcpy(&bits,src+i,sizeof(bits));
                    dst[i]=(bits & 0xffffU) == 0 ? silu[bits>>16]
                                                  : src[i]/(1.0f+std::exp(-src[i]));
                }
            });
            return;
        }
    }
    switch (kind) {
    case 0: at::square_out(out, x); break;
    case 1: at::sqrt_out(out, x); break;
    case 2: at::reciprocal_out(out, x); break;
    case 3: at::exp_out(out, x); break;
    case 4: at::sigmoid_out(out, x); break;
    case 5: at::silu_out(out, x); break;
    default: TORCH_CHECK(false, "Unknown tensor_unary operation");
    }
}
void tensor_binary(at::Tensor x, at::Tensor y, at::Tensor out, int64_t kind) {
    using namespace dense_cpu;
    if (enabled() && dense(x) && dense(y) && dense(out) && x.scalar_type()==out.scalar_type() &&
        y.scalar_type()==out.scalar_type() && separate(x,out) && separate(y,out)) {
        if (kind==1 && x.scalar_type()==at::kBFloat16 && x.sizes()==y.sizes() && x.sizes()==out.sizes()) {
            auto *a=x.data_ptr<at::BFloat16>(), *b=y.data_ptr<at::BFloat16>(), *dst=out.data_ptr<at::BFloat16>();
            chunks(x.numel(),2048,[&](int64_t i,int64_t j) {
                for (; i<j; ++i) dst[i]=float(a[i])*float(b[i]);
            });
            return;
        }
        const auto &matrix=kind==0 ? x : y;
        const auto &bias=kind==0 ? y : x;
        if ((kind==0 || kind==1) && matrix.scalar_type()==at::kFloat && matrix.dim()==2 &&
            bias.dim()==1 && matrix.size(1)==bias.numel() && out.sizes()==matrix.sizes()) {
            auto *src=matrix.data_ptr<float>(), *row=bias.data_ptr<float>(), *dst=out.data_ptr<float>();
            const auto cols=bias.numel();
            chunks(matrix.size(0),128,[&](int64_t i,int64_t j) {
                for (; i<j; ++i) for (int64_t k=0; k<cols; ++k)
                    dst[i*cols+k]=kind==0 ? src[i*cols+k]+row[k] : src[i*cols+k]*row[k];
            });
            return;
        }
    }
    if (kind == 0) at::add_out(out, x, y);
    else if (kind == 1) at::mul_out(out, x, y);
    else TORCH_CHECK(false, "Unknown tensor_binary operation");
}
void tensor_scalar(at::Tensor x, at::Tensor out, double value, int64_t kind) {
    if (dense_cpu::enabled() && dense_cpu::dense(x) && dense_cpu::dense(out) &&
        x.sizes()==out.sizes() && x.numel()<128 && dense_cpu::separate(x,out)) {
        if (kind==1 && x.scalar_type()==at::kFloat && out.scalar_type()==at::kFloat) {
            auto *src=x.data_ptr<float>(), *dst=out.data_ptr<float>();
            for (int64_t i=0; i<x.numel(); ++i) dst[i]=src[i]*float(value);
            return;
        }
        if (kind==2 && value==0.0 && x.scalar_type()==at::kInt && out.scalar_type()==at::kBool) {
            auto *src=x.data_ptr<int>();
            auto *dst=out.data_ptr<bool>();
            for (int64_t i=0; i<x.numel(); ++i) dst[i]=src[i]>0;
            return;
        }
    }
    if (kind == 0) at::add_out(out, x, at::Scalar(value));
    else if (kind == 1) at::mul_out(out, x, at::Scalar(value));
    else if (kind == 2) at::gt_out(out, x, at::Scalar(value));
    else TORCH_CHECK(false, "Unknown tensor_scalar operation");
}
void tensor_mean_last(at::Tensor x, at::Tensor out) {
    at::mean_out(out, x, {-1}, true, x.scalar_type());
}
void tensor_softplus(at::Tensor x, at::Tensor out, double beta, double threshold) {
    if (dense_cpu::enabled() && beta==1.0 && x.scalar_type()==at::kFloat &&
        out.scalar_type()==at::kFloat && dense_cpu::dense(x) && dense_cpu::dense(out) &&
        x.sizes()==out.sizes() && dense_cpu::separate(x,out)) {
        auto *src=x.data_ptr<float>(), *dst=out.data_ptr<float>();
        dense_cpu::chunks(x.numel(),256,[&](int64_t i,int64_t j) {
            for (; i<j; ++i) dst[i]=src[i]>float(threshold) ? src[i] : std::log1p(std::exp(src[i]));
        });
        return;
    }
    at::softplus_out(out, x, beta, threshold);
}
void tensor_select(at::Tensor x, at::Tensor indices, at::Tensor out) {
    if (dense_cpu::state(x, indices, out, false)) return;
    at::index_select_out(out, x, 0, indices);
}
void tensor_scatter(at::Tensor x, at::Tensor indices, at::Tensor source) {
    if (dense_cpu::state(x, indices, source, true)) return;
    x.index_copy_(0, indices, source);
}
void tensor_where(at::Tensor condition, at::Tensor x, at::Tensor y, at::Tensor out) {
    at::where_out(out, condition, x, y);
}
#define GRAPH_REGISTER(name) static KernelRegistrar r_##name(#name, make_dispatch_v<decltype(&name), &name>);
// NOTE: tensor_binary 由 gems-aware wrapper 注册（r_tensor_binary_gems）——
// 此处不得再加同名 GRAPH_REGISTER（emplace 同名不覆盖）。
// tensor_where / tensor_select 同理改由下方 gems wrapper 注册。
GRAPH_REGISTER(tensor_scalar)
GRAPH_REGISTER(tensor_mean_last)
GRAPH_REGISTER(tensor_scatter)

// ---------------------------------------------------------------------------
// tensor_softplus: gems-aware dispatch.
// Same pattern as tensor_unary: keep the native entry verbatim as the
// fallback, wrap it in a static DispatchFn that consults GemPlanCache first.
// Softplus carries two fp32 scalars (beta, threshold) — exact-matched in the
// PlanKey float slots and forwarded to the kernel by value.
static void tensor_softplus_native(std::vector<at::Tensor>& tensors,
                                   const std::vector<ScalarArg>& scalars)
{
    TORCH_CHECK(tensors.size() >= 2 && scalars.size() >= 2 &&
                    std::holds_alternative<double>(scalars[0]) &&
                    std::holds_alternative<double>(scalars[1]),
                "tensor_softplus replay: expected [x, out] + double (beta, threshold), got ",
                tensors.size(), " tensors / ", scalars.size(), " scalars");
    tensor_softplus(tensors[0], tensors[1],
                    std::get<double>(scalars[0]), std::get<double>(scalars[1]));
}

static void tensor_softplus_graph(std::vector<at::Tensor>& tensors,
                                  const std::vector<ScalarArg>& scalars)
{
    if (!gems_replay::gems_replay_enabled() || scalars.size() < 2 ||
        !std::holds_alternative<double>(scalars[0]) ||
        !std::holds_alternative<double>(scalars[1])) {
        // REPLAY=0 路径不再触碰 stats_for（mutex+map，每次 gem 派发
        // µs 级锁）；native 计数仅在 REPLAY=1 时维护（三态计数只对 replay
        // 口径有意义）。
        return tensor_softplus_native(tensors, scalars);
    }
    static auto& stats = gems_replay::stats_for("tensor_softplus");
    const auto* plan =
        gems_replay::GemPlanCache::instance().lookup("tensor_softplus", tensors, scalars);
    if (plan != nullptr &&
        gems_replay::launch_pointwise_softplus(*plan, tensors,
                                               std::get<double>(scalars[0]),
                                               std::get<double>(scalars[1]))) {
        stats.triton.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (plan != nullptr)  // launch 失败清 last-hit memo（恢复 census 可见性）
        gems_replay::GemPlanCache::instance().invalidate_memo("tensor_softplus");
    stats.fallback.fetch_add(1, std::memory_order_relaxed);
    (plan == nullptr ? stats.fb_noplan : stats.fb_launch).fetch_add(1, std::memory_order_relaxed);
    tensor_softplus_native(tensors, scalars);
}
static KernelRegistrar r_tensor_softplus_gems("tensor_softplus", &tensor_softplus_graph);

// ---------------------------------------------------------------------------
// tensor_unary: gems-aware dispatch.
//   - native entry `tensor_unary` above is kept verbatim as the fallback;
//   - `tensor_unary_native` is the unwrapped DispatchFn adapter so the
//     fallback never re-enters the gems wrapper;
//   - `tensor_unary_graph` is the registered DispatchFn: static function
//     (no capturing lambdas — DispatchFn is a bare function pointer).
// The registrar below replaces the previous GRAPH_REGISTER(tensor_unary);
// same name, same KernelRegistrar slot (emplace semantics: do NOT add a
// second same-name registrar).
static void tensor_unary_native(std::vector<at::Tensor>& tensors,
                                const std::vector<ScalarArg>& scalars)
{
    TORCH_CHECK(tensors.size() >= 2 && scalars.size() >= 1 &&
                    std::holds_alternative<int64_t>(scalars[0]),
                "tensor_unary replay: expected [x, out] + int64 kind scalar, got ",
                tensors.size(), " tensors / ", scalars.size(), " scalars");
    tensor_unary(tensors[0], tensors[1], std::get<int64_t>(scalars[0]));
}

static void tensor_unary_graph(std::vector<at::Tensor>& tensors,
                               const std::vector<ScalarArg>& scalars)
{
    if (!gems_replay::gems_replay_enabled()) {
        // REPLAY=0 路径不触碰 stats_for（理由见 tensor_softplus_graph）。
        return tensor_unary_native(tensors, scalars);
    }
    static auto& stats = gems_replay::stats_for("tensor_unary");
    const auto* plan =
        gems_replay::GemPlanCache::instance().lookup("tensor_unary", tensors, scalars);
    // Explicit plans (including small exp/sigmoid geometries) always win.
    // Only small kind=3/4 shapes without a plan use the native fast path.
    if (plan == nullptr && !tensors.empty() && scalars.size() >= 1 &&
        std::holds_alternative<int64_t>(scalars[0])) {
        static const bool enable_slow_kinds = [] {
            const char* e = std::getenv("SGLANG_GEMS_ENABLE_UNARY_SLOW");
            return e != nullptr && e[0] != '\0' && e[0] != '0';
        }();
        const int64_t kind = std::get<int64_t>(scalars[0]);
        if (!enable_slow_kinds && (kind == 3 || kind == 4) &&
            tensors[0].defined() && tensors[0].numel() < 32768) {
            stats.fallback.fetch_add(1, std::memory_order_relaxed);
            stats.fb_noplan.fetch_add(1, std::memory_order_relaxed);
            return tensor_unary_native(tensors, scalars);
        }
    }
    // square/sqrt/reciprocal 产物为手写 11 参无 dead ABI（silu
    // 产物为 14 参带 dead）——按 plan 命中行区分 ABI：无 dead ABI 行（abi=p4
    // 标记）的 kernel 符号不是 silu_forward_kernel，统一走 unary_p4 launcher
    // 由 plan 挂钩的 symbol 决定；silu 行仍走 silu launcher。产物 ABI 由
    // manifest 行决定（silu/sigmoid 动态行 block>0 时也走 silu ABI）。
    if (plan != nullptr) {
        // ABI 由 manifest 解析侧决定（GemPlan::p4_abi）：p4 = 无 dead 11 参
        // 产物；否则 silu 14 参。wrapper 不再按 kind 自行猜测。
        bool ok = plan->p4_abi
                      ? gems_replay::launch_pointwise_unary_p4(*plan, tensors)
                      : gems_replay::launch_pointwise_silu(*plan, tensors);
        if (ok) {
            stats.triton.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    if (plan != nullptr)  // launch 失败清 last-hit memo（恢复 census 可见性）
        gems_replay::GemPlanCache::instance().invalidate_memo("tensor_unary");
    stats.fallback.fetch_add(1, std::memory_order_relaxed);
    (plan == nullptr ? stats.fb_noplan : stats.fb_launch).fetch_add(1, std::memory_order_relaxed);
    tensor_unary_native(tensors, scalars);
}
static KernelRegistrar r_tensor_unary_gems("tensor_unary", &tensor_unary_graph);

// ---------------------------------------------------------------------------
// tensor_binary: gems-aware dispatch. 2-in/1-out mul ABI closed
// from the mul_func llir define; same wrapper pattern as tensor_unary.
// Plan rows carry kind scalars (0=add, 1=mul) — the artifact is keyed by the
// row's own kind, so the launcher itself is kind-agnostic.
static void tensor_binary_native(std::vector<at::Tensor>& tensors,
                                 const std::vector<ScalarArg>& scalars)
{
    TORCH_CHECK(tensors.size() >= 3 && scalars.size() >= 1 &&
                    std::holds_alternative<int64_t>(scalars[0]),
                "tensor_binary replay: expected [x, y, out] + int64 kind scalar, got ",
                tensors.size(), " tensors / ", scalars.size(), " scalars");
    tensor_binary(tensors[0], tensors[1], tensors[2], std::get<int64_t>(scalars[0]));
}

static void tensor_binary_graph(std::vector<at::Tensor>& tensors,
                                const std::vector<ScalarArg>& scalars)
{
    if (!gems_replay::gems_replay_enabled()) {
        return tensor_binary_native(tensors, scalars);
    }
    // Default bypass (or explicit disable) returns before stats_for /
    // lookup, so 0%-hit wrappers pay no PlanKey/hash/memo/counter overhead.
    if (gems_replay::GemPlanCache::instance().is_bypassed("tensor_binary")) {
        return tensor_binary_native(tensors, scalars);
    }
    static auto& stats = gems_replay::stats_for("tensor_binary");
    const auto* plan =
        gems_replay::GemPlanCache::instance().lookup("tensor_binary", tensors, scalars);
    if (plan != nullptr && gems_replay::launch_pointwise_binary_mul(*plan, tensors)) {
        stats.triton.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (plan != nullptr)  // launch 失败清 last-hit memo（恢复 census 可见性）
        gems_replay::GemPlanCache::instance().invalidate_memo("tensor_binary");
    stats.fallback.fetch_add(1, std::memory_order_relaxed);
    (plan == nullptr ? stats.fb_noplan : stats.fb_launch).fetch_add(1, std::memory_order_relaxed);
    tensor_binary_native(tensors, scalars);
}
static KernelRegistrar r_tensor_binary_gems("tensor_binary", &tensor_binary_graph);

void tensor_mm(at::Tensor x, at::Tensor weight, at::Tensor out) {
    at::mm_out(out, x, weight.t());
}
GRAPH_REGISTER(tensor_mm)

// ---------------------------------------------------------------------------
// tensor_where gems-aware dispatch（15 参 ABI：
// fn(off_c, mr_c, off_x, mr_x, off_y, mr_y, off_out, mr_out, n, grid×3,
// pid×3)，cond 广播为编译期特化）。4 tensors [cond, x, y, out]。
static void tensor_where_native(std::vector<at::Tensor>& tensors,
                                const std::vector<ScalarArg>& scalars)
{
    (void)scalars;
    TORCH_CHECK(tensors.size() >= 4,
                "tensor_where replay: expected [cond, x, y, out], got ",
                tensors.size());
    tensor_where(tensors[0], tensors[1], tensors[2], tensors[3]);
}

static void tensor_where_graph(std::vector<at::Tensor>& tensors,
                               const std::vector<ScalarArg>& scalars)
{
    if (!gems_replay::gems_replay_enabled() || tensors.size() < 4) {
        return tensor_where_native(tensors, scalars);
    }
    static auto& stats = gems_replay::stats_for("tensor_where");
    const auto* plan =
        gems_replay::GemPlanCache::instance().lookup("tensor_where", tensors, scalars);
    if (plan != nullptr && gems_replay::launch_pointwise_where_p4(*plan, tensors)) {
        stats.triton.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (plan != nullptr)  // launch 失败清 last-hit memo（恢复 census 可见性）
        gems_replay::GemPlanCache::instance().invalidate_memo("tensor_where");
    stats.fallback.fetch_add(1, std::memory_order_relaxed);
    (plan == nullptr ? stats.fb_noplan : stats.fb_launch).fetch_add(1, std::memory_order_relaxed);
    tensor_where_native(tensors, scalars);
}
static KernelRegistrar r_tensor_where_gems("tensor_where", &tensor_where_graph);

// ---------------------------------------------------------------------------
// tensor_select gems-aware dispatch（13 参 3-MemRef ABI，indices 为
// 张量数据、kernel 运行时读指针；dim0 index_select）。3 tensors [x, idx, out]。
static void tensor_select_native(std::vector<at::Tensor>& tensors,
                                 const std::vector<ScalarArg>& scalars)
{
    (void)scalars;
    TORCH_CHECK(tensors.size() >= 3,
                "tensor_select replay: expected [x, indices, out], got ",
                tensors.size());
    tensor_select(tensors[0], tensors[1], tensors[2]);
}

static void tensor_select_graph(std::vector<at::Tensor>& tensors,
                                const std::vector<ScalarArg>& scalars)
{
    if (!gems_replay::gems_replay_enabled() || tensors.size() < 3) {
        return tensor_select_native(tensors, scalars);
    }
    // tensor_select has plans but 0% hits; bypass before stats_for /
    // lookup by default (explicit SGLANG_GEMS_ONLY_NODES can re-enable).
    if (gems_replay::GemPlanCache::instance().is_bypassed("tensor_select")) {
        return tensor_select_native(tensors, scalars);
    }
    static auto& stats = gems_replay::stats_for("tensor_select");
    const auto* plan =
        gems_replay::GemPlanCache::instance().lookup("tensor_select", tensors, scalars);
    if (plan != nullptr && gems_replay::launch_pointwise_tri_memref_p4(*plan, tensors)) {
        stats.triton.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (plan != nullptr)  // launch 失败清 last-hit memo（恢复 census 可见性）
        gems_replay::GemPlanCache::instance().invalidate_memo("tensor_select");
    stats.fallback.fetch_add(1, std::memory_order_relaxed);
    (plan == nullptr ? stats.fb_noplan : stats.fb_launch).fetch_add(1, std::memory_order_relaxed);
    tensor_select_native(tensors, scalars);
}
static KernelRegistrar r_tensor_select_gems("tensor_select", &tensor_select_graph);
