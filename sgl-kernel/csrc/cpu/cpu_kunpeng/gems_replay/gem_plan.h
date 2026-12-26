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

// Triton-CPU (FlagGems) kernel dispatch for the Kunpeng C++ graph replay hot
// path — single-node PoC (SiLU).
//
// Contract:
//  - Plan matching is EXACT (node + scalar args + per-tensor shape/stride/
//    dtype); a bucket only selects the compiled BLOCK variant, never the
//    launch plan. Non-matching inputs go to the native path.
//  - Plans are built from a prepared manifest and FROZEN before any graph
//    precompute; runtime re-load is not supported. Lookup after freeze is a
//    lock-free read.
//  - No data pointers are cached in plans; addresses are read from the
//    current tensors at every call.
//  - Kernel ABI: pointer args are passed as
//    (int64_t offset=0, void* -> 24B StridedMemRefType<char,0> on stack),
//    then i32 scalars (n_elements first, tail-clamped), then gridX/Y/Z and
//    program coords px/py/pz as int.

#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <string>

#include <torch/extension.h>

#include "cpu_kunpeng/graph/type_traits.h"

namespace gems_replay {

// Feature switch, read once (mirrors graph_debug_print_enabled semantics).
inline bool gems_replay_enabled()
{
    static const bool enabled = [] {
        const char* env = std::getenv("SGLANG_FLAGGEMS_REPLAY");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

// Per-node execution counters: triton hits / native (feature off)
// / fallback (feature on but the node did not route to Triton).
// REPLAY=0（feature off）路径不再触碰 stats_for（mutex+map 的
// 派发开销不可接受），因此 `native` 目前无累加点、恒为 0；REPLAY=1 下的
// native 执行已由各 adapter 计入 fallback/fb_*。恢复 `native` 语义需在
// adapters/*.cpp 的 REPLAY=0 早退路径补 stats.native.fetch_add（遗留项，
// 累加点不在 gem_plan 内）。
struct NodeStats {
    std::atomic<uint64_t> triton{0};
    std::atomic<uint64_t> native{0};
    std::atomic<uint64_t> fallback{0};
    // fallback 细分（fg 诊断）：fb_noplan = lookup 返回 nullptr（冻结前 /
    // 节点表缺失 / build_key 失败 / exact+dynamic miss），fb_launch =
    // lookup 命中但 launcher 返回 false（对齐 / 动态 n 越界等）。
    std::atomic<uint64_t> fb_noplan{0};
    std::atomic<uint64_t> fb_launch{0};
};

// Stable per-node stats storage; safe to call at static-init time and from
// multiple wrappers. Pointers stay valid for the process lifetime.
NodeStats& stats_for(const char* node);

struct StatsRow {
    std::string node;
    uint64_t triton = 0;
    uint64_t native = 0;
    uint64_t fallback = 0;
    uint64_t fb_noplan = 0;
    uint64_t fb_launch = 0;
};
std::vector<StatsRow> stats_snapshot();
void stats_reset();

// ---- launch 失败细分诊断：p4 launcher 内部分桶计数 ----
struct LaunchDiag {
    std::atomic<uint64_t> align_fail{0};   // 64B/align 对齐检查失败
    std::atomic<uint64_t> dyn_n_fail{0};   // 动态 plan n 越界/为空
};
LaunchDiag& launch_diag();

// ---- miss 几何普查（诊断工具，SGLANG_GEMS_MISS_CENSUS=1 开启）----
// exact + dynamic lookup 全部未命中时，按 canonical 几何键聚合计数。
// 经 gems_miss_census() → evidence JSON 导出，用于几何覆盖扩展的
// 真实缺失几何盘点。默认关闭，零热路径开销。
using MissCensus = std::map<std::string, std::map<std::string, uint64_t>>;
struct PlanKey;
bool miss_census_enabled();
void census_miss(const char* node, const PlanKey& key);
MissCensus miss_census_snapshot();
void miss_census_reset();

// ---- 命中几何普查（诊断工具，SGLANG_GEMS_HIT_CENSUS=1 开启）----
// lookup 命中（exact 或 dynamic）时按同一 canonical 几何键聚合计数，
// 用于命中侧几何取证（copy/contiguous 残差归因需要知道热点
// 命中的真实形状分布）。与 miss census 同构，独立计数互不混合。
// 默认关闭，零热路径开销（单 bool 读）。
bool hit_census_enabled();
void census_hit(const char* node, const PlanKey& key);
MissCensus hit_census_snapshot();

// A frozen launch plan for one exact (node, scalars, tensor geometry) combo.
struct GemPlan {
    void* kernel_fn = nullptr;  // dlsym'd C symbol from the artifact .so
    int32_t n_elements = 0;     // runtime scalar (tail-clamp bound), = numel(out)
    int32_t grid = 1;           // cdiv(n_elements, BLOCK); program count
    int nthreads = 0;           // 0 = omp_get_max_threads()
    // ABI 分流标志（tensor_unary 节点专用）：true = 无 dead 11 参
    // p4 ABI（launch_pointwise_unary_p4）；false = silu 14 参 ABI。由
    // manifest 行的 abi=p4 显式标记；旧行（无标记）按
    // block==0 && nthreads==0 && kind<=2 启发式判定（解析侧统一完成，
    // wrapper 不再自行猜测）。
    bool p4_abi = false;
    // 数据指针最小对齐（字节）。默认 64B（SVE/NEON 向量 load 安全）；标量
    // 代码产物（无向量 load/store）可在 manifest 行标记 align=2 放宽到元素
    // 对齐——奇偏移 strided 视图（如 (N,3)[6,1] 行切片）在生产里普遍存在，
    // 64B 一刀切会把它们全部推回 fallback（普查 ~1M 次/请求）。
    uint32_t min_align = 64;
    // 受控动态支持域：block > 0 表示动态 plan —— n/grid
    // 在 launch 时按当前张量重算（n = numel, grid = cdiv(n, block)），
    // n_elements/grid 字段不使用；block == 0 表示精确静态 plan。
    // 支持契约：仅预编译产物（运行期不编译/加载）；匹配条件见
    // DynamicPlan 与 GemPlanCache::lookup。
    int32_t block = 0;
};

// 动态 plan 的匹配规格（固定不可变元数据 + 支持域边界）：
//   可变：n（总元素数，运行时重算 n/grid）
//   不可变：node、scalars（含 kind）、dtype、连续布局、对齐（launcher 校验）
struct DynamicPlan {
    GemPlan plan;                 // kernel_fn / block / nthreads
    int dtype = -1;               // x 与 out 必须同为该 scalar_type
    int64_t min_numel = 1;        // 空输入走原生
    int64_t max_numel = 1;        // 上界（n_elements 为 i32，乘积不得溢出）
    // n_tensors == 3（binary）动态契约——x/y/out 同形状、同 dtype、
    // 同连续 stride 模式（编译期 stride 特化产物要求）；输出镜像 x。
    int n_tensors = 2;
    // 标量匹配槽（与 PlanKey 同语义；不匹配 → 原生回退）
    uint32_t s_kind0 = 0;         // PlanKey::ScalarKind
    int64_t s0 = 0;               // scalars[0] when int
    double d0 = 0;                // scalars[0] when double
    uint32_t s_kind1 = 0;
    int64_t s1 = 0;               // scalars[1] when int
    double d1 = 0;                // scalars[1] when double
    int n_scalars = 0;
};

// Launcher ABI shape of the plan's artifact.
// Both are pointwise 1-in/1-out with i32 n_elements tail params; softplus
// carries two fp32 kernel scalars (beta, threshold) passed by value between
// the input and output MemRef descriptors.
enum class PlanAbi : int {
    kSilu = 0,      // (off, mr_x, off, mr_out, n, dead, grid..., pid...)
    kSoftplus = 1,  // (off, mr_x, beta, threshold, off, mr_out, n, dead, grid..., pid...)
};

// Match key: exact tensor geometry + scalars. POD, memcmp-comparable.
// Scalar slots are typed: an entry is either int64 (s_kind_i == kInt, value
// in s0/s1) or double (s_kind_i == kFloat, value in d0/d1) or absent
// (kNone). Silu plans use one int scalar (kind); softplus plans use two
// float scalars (beta, threshold) recorded as doubles (exact for fp32).
// n_tensors == 3 (binary 2-in/1-out) additionally matches y_dims/
// y_strides (tensors order [x, y, out]; output mirrors x for same-shape
// pointwise mul).
// n_tensors == 4 (ternary 3-in/1-out, tensor_where) matches the
// third input via z_dims/z_strides (order [cond, x, y, out]). z_* fields
// are APPENDED at the struct tail to avoid opening new padding holes in
// the middle (PlanKeyHash is byte-wise; see the memset note below).
struct PlanKey {
    enum ScalarKind : uint32_t { kNone = 0, kInt = 1, kFloat = 2 };
    uint64_t name_hash = 0;
    int64_t s0 = 0;  // scalars[0] when int — kind sentinel when absent
    int64_t s1 = 0;  // scalars[1] when int
    double d0 = 0;   // scalars[0] when double
    double d1 = 0;   // scalars[1] when double
    uint32_t s_kind0 = kNone;
    uint32_t s_kind1 = kNone;
    int64_t n_scalars = 0;
    int n_tensors = 2;  // 2=[x,out] 3=[x,y,out] 4=[cond,x,y,out]
    int x_dtype = -1;
    int y_dtype = -1;  // valid when n_tensors == 3
    int out_dtype = -1;
    int ndim = 0;
    int y_ndim = 0;
    int out_ndim = 0;
    int64_t dims[8] = {0};
    int64_t strides[8] = {0};
    int64_t y_dims[8] = {0};
    int64_t y_strides[8] = {0};
    int64_t out_dims[8] = {0};
    int64_t out_strides[8] = {0};
    // ternary third input — struct tail, no mid-struct padding holes.
    int64_t z_dims[8] = {0};
    int64_t z_strides[8] = {0};
    int z_dtype = -1;
    int z_ndim = 0;
    bool equals(const PlanKey& o) const;
    bool operator==(const PlanKey& o) const { return equals(o); }
};

struct PlanKeyHash {
    size_t operator()(const PlanKey& k) const;
};
// 实现要点（gem_plan.cpp）：FNV-1a 遍历固定布局的全部 sizeof(PlanKey) 字节，
// **包括 padding**（binary 布局 84-87 有 4 字节 hole）。NSDMI 聚合初始化
// `PlanKey k{}` 只按成员赋值、不清 padding —— 所有构造点必须用 memset
// 显式清零，否则插入/查找两侧 padding 残留栈垃圾会导致哈希不一致，
// 语义相等（equals 忽略 padding）的 key 也会 miss。

class GemPlanCache {
public:
    static GemPlanCache& instance();

    // Load plans from a prepared text manifest; links/loads artifact .so
    // files (dlopen + dlsym). Callable only before freeze(); returns an
    // empty string on success, otherwise an error description.
    std::string load_manifest(const std::string& manifest_path);

    // Freeze: after this, lookup is a lock-free read and load_manifest
    // refuses to run. Required before any graph capture/precompute uses
    // the gems dispatch path.
    void freeze();
    bool frozen() const { return frozen_.load(std::memory_order_acquire); }

    // Fast path: true when freeze() marked the node inactive (default bypass
    // for tensor_binary/tensor_select and other no-plan non-exempt nodes) or
    // the node is explicitly disabled. Wrappers call this before
    // stats_for/lookup so bypassed nodes pay no PlanKey/hash/memo/counter cost.
    // cat_kunpeng/contiguous_kunpeng are never auto-inactived.
    bool is_bypassed(const char* node) const;

    // Exact-match lookup. Returns nullptr when the feature is off, plans
    // are not frozen, the node has no table, or no plan matches exactly.
    // On an exact miss, the node's dynamic plans (DYNAMIC_PLAN rows)
    // are consulted under the support contract — scalars/dtype/contiguity/
    // numel bounds must all match; anything outside the domain returns
    // nullptr (native path). No runtime compilation or loading.
    const GemPlan* lookup(const char* node, const std::vector<at::Tensor>& tensors,
                          const std::vector<ScalarArg>& scalars) const;

    // 清除该 node 的 last-hit memo 槽。wrapper 在
    // plan 命中但 launcher 返回 false（对齐/动态 n 越界等）时必须调用，
    // 否则失败 plan 驻留 memo → 后续调用 memo 命中 → launch 再失败 →
    // fallback 循环，census/三态计数完全无感知（诊断口径失真）。
    // 调用前提：与 lookup 同一单线程 replay 上下文（与 memo 设计同一假设）。
    void invalidate_memo(const char* node);

private:
    GemPlanCache() = default;
    struct NodeTable {
        std::unordered_map<PlanKey, GemPlan, PlanKeyHash> plans;
        std::vector<DynamicPlan> dynamic_plans;  // tiny (≤ a few entries)
        // Shape gate / allowlist resolved once in freeze() from env so the
        // hot path never parses env:
        //   SGLANG_GEMS_DISABLE_NODES=nodeA,nodeB  -> disabled (native path)
        //   SGLANG_GEMS_ONLY_NODES=nodeA,nodeB     -> non-listed disabled
        //   SGLANG_GEMS_MIN_NUMEL=<n>              -> global min numel
        //   SGLANG_GEMS_MIN_NUMEL_<NODE>=<n>       -> per-node min numel
        int64_t min_numel = 0;
        bool disabled = false;
        // Auto-inactive when freeze() finds no static/dynamic plan and the
        // node is not an exempt target or explicitly allowlisted. Unlike
        // disabled (explicit env off), inactive still keeps the manifest row
        // and census-visible state; wrappers fast-return to native.
        bool inactive = false;
        // tiny-op fast-path：last-hit memo 存放于 gem_plan.cpp 侧的
        // 静态表（以 NodeTable* 为键；PlanKey 在头文件仅前向声明，不能作
        // 值成员）。freeze 后 plan 集合不可变，memo 恒一致；同一进程的
        // replay 调用来自单线程（与下方 lock-free 读设计同一假设），
        // memo 命中可跳过 FNV 哈希与 unordered_map 查找。
    };
    std::unordered_map<std::string, NodeTable> nodes_;
    std::atomic<bool> frozen_{false};
    const GemPlan* lookup_dynamic(const NodeTable& table,
                                  const std::vector<at::Tensor>& tensors,
                                  const std::vector<ScalarArg>& scalars) const;
};

// Pointwise 1-in/1-out launcher (SiLU ABI). Requires exactly
// 2 tensors [x, out], both contiguous and 64B-aligned data pointers.
// Returns false (caller falls back to native) on any violation.
bool launch_pointwise_silu(const GemPlan& p, const std::vector<at::Tensor>& tensors);

// Binary 2-in/1-out launcher (mul_func ABI):
//   fn(off_x, mr_x, off_y, mr_y, off_out, mr_out, n, dead, grid..., pid...)
// Requires exactly 3 tensors [x, y, out], all contiguous and 64B-aligned.
bool launch_pointwise_binary_mul(const GemPlan& p, const std::vector<at::Tensor>& tensors);

// ---- launchers（ABI 由 TRITON_SHARED_DUMP_PATH main.cxx + llir define
// ---- 双闭合；手写 kernel 签名干净，均无 dead 参数；Per-geometry 静态特化，
// ---- stride/shape 寻址在编译期定死，运行时只换 base 指针）：

// 无 dead ABI（11 参）：copy/contiguous/square/sqrt/reciprocal/mean_last —— 
//   fn(off_x, mr_x, off_out, mr_out, n, grid×3, pid×3)。2 tensors [x, out]
//  （zero_ 的 kernel 不读 x，wrapper 传 [out, out] 同构复用）。
bool launch_pointwise_unary_p4(const GemPlan& p, const std::vector<at::Tensor>& tensors);

// zero_（9 参）：fn(off, mr_out, n, grid×3, pid×3)。1 tensor [out]。
bool launch_pointwise_zero_p4(const GemPlan& p, const std::vector<at::Tensor>& tensors);

// where（15 参）：fn(off_c, mr_c, off_x, mr_x, off_y, mr_y, off_out, mr_out,
//   n, grid×3, pid×3)。4 tensors [cond, x, y, out]；cond 广播为编译期特化。
bool launch_pointwise_where_p4(const GemPlan& p, const std::vector<at::Tensor>& tensors);

// mul_scalar_add（12 参）：fn(off_x, mr_x, off_out, mr_out, float alpha,
//   n, grid×3, pid×3)。3 tensors [src, dst(累积出), +dummy? ] —— 实际
//   2 tensors [src, dst]（dst 既读且写），wrapper 传 [src, dst, dst] 3 张量
//   以复用 n_tensors=3 的 key 几何；launcher 只用前两个。
bool launch_pointwise_fused_scalar_p4(const GemPlan& p, const std::vector<at::Tensor>& tensors,
                                      double alpha);

// 3-MemRef gather 类（13 参）：fn(off_a, mr_a, off_b, mr_b, off_out, mr_out,
//   n, grid×3, pid×3)。cat [a,b,out] / select [x,idx,out] /
//   last_tokens [x,seq_lens,out]（indices 为张量数据，kernel 运行时读指针）。
bool launch_pointwise_tri_memref_p4(const GemPlan& p, const std::vector<at::Tensor>& tensors);

// Pointwise 1-in/1-out launcher (Softplus ABI): fp32 beta/
// threshold passed by value between the input and output MemRef pointers.
bool launch_pointwise_softplus(const GemPlan& p, const std::vector<at::Tensor>& tensors,
                               double beta, double threshold);

}  // namespace gems_replay
