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

#include "cpu_kunpeng/gems_replay/gem_plan.h"

#include <ATen/Parallel.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <map>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <type_traits>
#include <unordered_map>

#include "kupl.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gems_replay {

namespace {

constexpr size_t kMaxDims = 8;

// 24-byte MemRef descriptor passed BY POINTER to the Triton kernel.
// Kernel loads the data pointer from +8
// (`aligned` field); launcher convention sets aligned == data.
struct MemRef0 {
    void* data;
    void* aligned;
    int64_t offset;
};

// ---------------------------------------------------------------- stats ----

std::mutex& stats_mutex()
{
    static std::mutex m;
    return m;
}

std::map<std::string, std::unique_ptr<NodeStats>>& stats_map()
{
    static std::map<std::string, std::unique_ptr<NodeStats>> m;
    return m;
}

}  // namespace

NodeStats& stats_for(const char* node)
{
    std::lock_guard<std::mutex> lock(stats_mutex());
    auto& slot = stats_map()[node];
    if (!slot) slot = std::make_unique<NodeStats>();
    return *slot;
}

std::vector<StatsRow> stats_snapshot()
{
    std::lock_guard<std::mutex> lock(stats_mutex());
    std::vector<StatsRow> out;
    for (const auto& [name, ptr] : stats_map())
        out.push_back(StatsRow{name, ptr->triton.load(std::memory_order_relaxed),
                               ptr->native.load(std::memory_order_relaxed),
                               ptr->fallback.load(std::memory_order_relaxed),
                               ptr->fb_noplan.load(std::memory_order_relaxed),
                               ptr->fb_launch.load(std::memory_order_relaxed)});
    return out;
}

void stats_reset()
{
    std::lock_guard<std::mutex> lock(stats_mutex());
    for (auto& [name, ptr] : stats_map()) {
        ptr->triton.store(0, std::memory_order_relaxed);
        ptr->native.store(0, std::memory_order_relaxed);
        ptr->fallback.store(0, std::memory_order_relaxed);
        ptr->fb_noplan.store(0, std::memory_order_relaxed);
        ptr->fb_launch.store(0, std::memory_order_relaxed);
    }
}

LaunchDiag& launch_diag()
{
    static LaunchDiag d;
    return d;
}

// ---- miss census 诊断：仅诊断开启时有热路径成本 ----

bool miss_census_enabled()
{
    static const bool enabled = [] {
        const char* env = std::getenv("SGLANG_GEMS_MISS_CENSUS");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

bool hit_census_enabled()
{
    static const bool enabled = [] {
        const char* env = std::getenv("SGLANG_GEMS_HIT_CENSUS");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

namespace {

std::mutex& census_mutex()
{
    static std::mutex m;
    return m;
}

MissCensus& census_map()
{
    static MissCensus m;
    return m;
}

MissCensus& hit_census_map()
{
    static MissCensus m;
    return m;
}

// canonical 键：与 PlanKey::equals 比较域一一对应（scalars/dtypes/全部
// dims+strides），保证普查键的粒度恰好是"能否命中一个精确 plan"。
void append_i64_list(std::string& s, const int64_t* v, int n)
{
    s.push_back('[');
    for (int i = 0; i < n; ++i) {
        if (i) s.push_back(',');
        s += std::to_string(v[i]);
    }
    s.push_back(']');
}

void append_scalar(std::string& s, uint32_t kind, int64_t iv, double dv)
{
    if (kind == PlanKey::kInt)
        s += std::to_string(iv);
    else if (kind == PlanKey::kFloat)
        s += std::to_string(dv);
    else
        s += '-';
}

std::string census_key(const PlanKey& k)
{
    std::string s;
    s.reserve(320);
    s += "dt=";
    s += std::to_string(k.x_dtype);
    s += ',';
    s += std::to_string(k.out_dtype);
    if (k.n_tensors >= 3) {
        s += ',';
        s += std::to_string(k.y_dtype);
    }
    if (k.n_tensors >= 4) {
        s += ',';
        s += std::to_string(k.z_dtype);
    }
    s += "|ns=";
    s += std::to_string(k.n_scalars);
    if (k.n_scalars > 0) {
        s += ':';
        append_scalar(s, k.s_kind0, k.s0, k.d0);
        if (k.n_scalars > 1) {
            s += ',';
            append_scalar(s, k.s_kind1, k.s1, k.d1);
        }
    }
    s += "|x=";
    s += std::to_string(k.ndim);
    append_i64_list(s, k.dims, k.ndim);
    append_i64_list(s, k.strides, k.ndim);
    if (k.n_tensors >= 3) {
        s += "|y=";
        s += std::to_string(k.y_ndim);
        append_i64_list(s, k.y_dims, k.y_ndim);
        append_i64_list(s, k.y_strides, k.y_ndim);
    }
    s += "|o=";
    s += std::to_string(k.out_ndim);
    append_i64_list(s, k.out_dims, k.out_ndim);
    append_i64_list(s, k.out_strides, k.out_ndim);
    if (k.n_tensors >= 4) {
        s += "|z=";
        s += std::to_string(k.z_ndim);
        append_i64_list(s, k.z_dims, k.z_ndim);
        append_i64_list(s, k.z_strides, k.z_ndim);
    }
    return s;
}

}  // namespace

void census_miss(const char* node, const PlanKey& key)
{
    std::string k = census_key(key);
    std::lock_guard<std::mutex> lock(census_mutex());
    ++census_map()[node][k];
}

MissCensus miss_census_snapshot()
{
    std::lock_guard<std::mutex> lock(census_mutex());
    return census_map();
}

void miss_census_reset()
{
    std::lock_guard<std::mutex> lock(census_mutex());
    census_map().clear();
}

void census_hit(const char* node, const PlanKey& key)
{
    std::string k = census_key(key);
    std::lock_guard<std::mutex> lock(census_mutex());
    ++hit_census_map()[node][k];
}

MissCensus hit_census_snapshot()
{
    std::lock_guard<std::mutex> lock(census_mutex());
    return hit_census_map();
}

// ------------------------------------------------------------------- key ----

bool PlanKey::equals(const PlanKey& o) const
{
    if (name_hash != o.name_hash || n_scalars != o.n_scalars || n_tensors != o.n_tensors ||
        s_kind0 != o.s_kind0 || s_kind1 != o.s_kind1 ||
        x_dtype != o.x_dtype || out_dtype != o.out_dtype ||
        ndim != o.ndim || out_ndim != o.out_ndim)
        return false;
    if (s_kind0 == kInt && s0 != o.s0) return false;
    if (s_kind1 == kInt && s1 != o.s1) return false;
    if (s_kind0 == kFloat && d0 != o.d0) return false;
    if (s_kind1 == kFloat && d1 != o.d1) return false;
    if (ndim > 0 && (memcmp(dims, o.dims, sizeof(int64_t) * ndim) != 0 ||
                     memcmp(strides, o.strides, sizeof(int64_t) * ndim) != 0))
        return false;
    // y 槽（输出/第二输入几何）须对 n_tensors>=3 全部参与相等比较。
    // 哈希侧（PlanKeyHash 输入串）本就按 n_tensors>=3 混入 y 字段；equals 若
    // 只在 ==3 时比较，4 张量节点（tensor_where [cond,x,y,out]）经 last-hit
    // memo（gem_memo 直接调 equals，绕过哈希）会在仅改变 y 布局的连续调用间
    // 错误复用上一个特化 plan → 错误结果/越界。与哈希字段保持完全一致。
    if (n_tensors >= 3) {
        if (y_dtype != o.y_dtype || y_ndim != o.y_ndim) return false;
        if (y_ndim > 0 && (memcmp(y_dims, o.y_dims, sizeof(int64_t) * y_ndim) != 0 ||
                           memcmp(y_strides, o.y_strides, sizeof(int64_t) * y_ndim) != 0))
            return false;
    }
    if (n_tensors == 4) {
        // ternary（tensor_where [cond,x,y,out]）：z = 第三输入。
        if (z_dtype != o.z_dtype || z_ndim != o.z_ndim) return false;
        if (z_ndim > 0 && (memcmp(z_dims, o.z_dims, sizeof(int64_t) * z_ndim) != 0 ||
                           memcmp(z_strides, o.z_strides, sizeof(int64_t) * z_ndim) != 0))
            return false;
    }
    if (out_ndim > 0 && (memcmp(out_dims, o.out_dims, sizeof(int64_t) * out_ndim) != 0 ||
                         memcmp(out_strides, o.out_strides, sizeof(int64_t) * out_ndim) != 0))
        return false;
    return true;
}

size_t PlanKeyHash::operator()(const PlanKey& k) const
{
    // FNV-1a over the fixed layout; all padding is zeroed at construction.
    const auto* p = reinterpret_cast<const uint8_t*>(&k);
    size_t h = 1469598103934665603ull;
    for (size_t i = 0; i < sizeof(PlanKey); ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

namespace {

uint64_t hash_name(const char* node)
{
    uint64_t h = 1469598103934665603ull;
    for (const char* c = node; *c; ++c) {
        h ^= static_cast<uint8_t>(*c);
        h *= 1099511628211ull;
    }
    return h;
}

bool build_key(PlanKey& key, uint64_t name_hash, const std::vector<at::Tensor>& tensors,
               const std::vector<ScalarArg>& scalars)
{
    // Zero-init so hash/compare are deterministic over the fixed layout.
    // NSDMI `k{}` does NOT clear padding bytes (binary layout has a 4-byte hole
    // at 84-87) — memset is required, see lookup() for the full story.
    PlanKey k;
    std::memset(&k, 0, sizeof(PlanKey));
    k.name_hash = name_hash;
    k.n_scalars = static_cast<int64_t>(scalars.size());
    auto set_slot = [](PlanKey& key, int idx, const ScalarArg& v) {
        uint32_t& kind = idx == 0 ? key.s_kind0 : key.s_kind1;
        if (std::holds_alternative<int64_t>(v)) {
            kind = PlanKey::kInt;
            (idx == 0 ? key.s0 : key.s1) = std::get<int64_t>(v);
        } else if (std::holds_alternative<double>(v)) {
            kind = PlanKey::kFloat;
            (idx == 0 ? key.d0 : key.d1) = std::get<double>(v);
        } else {
            kind = PlanKey::kNone;  // bool/string scalars unsupported
        }
    };
    if (k.n_scalars > 0) set_slot(k, 0, scalars[0]);
    if (k.n_scalars > 1) set_slot(k, 1, scalars[1]);
    if (tensors.size() != 2 && tensors.size() != 3 && tensors.size() != 4) return false;
    k.n_tensors = static_cast<int>(tensors.size());  // 2=[x,out] 3=[x,y,out] 4=[c,x,y,out]
    const at::Tensor& x = tensors[0];
    const at::Tensor& out = tensors[tensors.size() - 1];
    if (!x.defined() || !out.defined()) return false;
    k.x_dtype = static_cast<int>(x.scalar_type());
    k.out_dtype = static_cast<int>(out.scalar_type());
    k.ndim = static_cast<int>(x.dim());
    k.out_ndim = static_cast<int>(out.dim());
    if (k.ndim > kMaxDims || k.out_ndim > kMaxDims) return false;
    for (int i = 0; i < k.ndim; ++i) {
        k.dims[i] = x.size(i);
        k.strides[i] = x.stride(i);
    }
    if (tensors.size() >= 3) {
        // n_tensors==3：y=第二输入（binary mul [x,y,out]、cat [a,b,out]、
        // select/last_tokens [x,idx,out]）；n_tensors==4：y=第二输入
        //（where [cond,x,y,out]），第三输入进 z 槽（下方）。
        const at::Tensor& y = tensors[1];
        if (!y.defined()) return false;
        k.y_dtype = static_cast<int>(y.scalar_type());
        k.y_ndim = static_cast<int>(y.dim());
        if (k.y_ndim > kMaxDims) return false;
        for (int i = 0; i < k.y_ndim; ++i) {
            k.y_dims[i] = y.size(i);
            k.y_strides[i] = y.stride(i);
        }
    }
    if (tensors.size() == 4) {
        const at::Tensor& z = tensors[2];
        if (!z.defined()) return false;
        k.z_dtype = static_cast<int>(z.scalar_type());
        k.z_ndim = static_cast<int>(z.dim());
        if (k.z_ndim > kMaxDims) return false;
        for (int i = 0; i < k.z_ndim; ++i) {
            k.z_dims[i] = z.size(i);
            k.z_strides[i] = z.stride(i);
        }
    }
    for (int i = 0; i < k.out_ndim; ++i) {
        k.out_dims[i] = out.size(i);
        k.out_strides[i] = out.stride(i);
    }
    key = k;
    return true;
}

int dtype_from_string(const std::string& s)
{
    if (s == "bf16") return static_cast<int>(at::kBFloat16);
    if (s == "fp16") return static_cast<int>(at::kHalf);
    if (s == "fp32") return static_cast<int>(at::kFloat);
    if (s == "bool") return static_cast<int>(at::kBool);
    if (s == "i8") return static_cast<int>(at::kChar);
    if (s == "i32") return static_cast<int>(at::kInt);
    if (s == "i64") return static_cast<int>(at::kLong);
    return -1;
}

std::vector<int64_t> parse_int_list(const std::string& s)
{
    std::vector<int64_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) out.push_back(std::stoll(item));
    return out;
}

struct Artifact {
    std::string symbol;
    void* handle = nullptr;  // dlopen handle (stays loaded for process life)
};

// load_manifest 失败返回路径会留下（a）已插入 nodes_ 的部分
// plan（重试加载被脏状态污染）、（b）已 dlopen 的 artifact 句柄（进程生
// 命周期泄漏）。RAII 回滚：失败返回时清除本 load 触碰过的节点表并
// dlclose 全部句柄；成功路径显式 commit() 后不做任何事。模板形参仅为绕开
// GemPlanCache::NodeTable 私有嵌套名的访问限制，实例化类型固定。
// memo 安全性：gem_memo() 仅在 freeze 后由 lookup 写入，而冻结状态下
// load_manifest 在入口即被拒绝，回滚执行时 memo 必然为空。
template <typename NodesMap, typename ArtifactsMap>
struct ManifestLoadRollback {
    NodesMap& nodes;
    ArtifactsMap& artifacts;
    std::vector<std::string> touched;
    bool committed = false;
    ManifestLoadRollback(NodesMap& n, ArtifactsMap& a) : nodes(n), artifacts(a) {}
    void touch_node(const std::string& name) { touched.push_back(name); }
    void commit() { committed = true; }
    ~ManifestLoadRollback() {
        if (committed) return;
        for (const std::string& name : touched) nodes.erase(name);
        for (auto& kv : artifacts)
            if (kv.second.handle != nullptr) dlclose(kv.second.handle);
    }
};

}  // namespace

// ----------------------------------------------------------------- cache ----

GemPlanCache& GemPlanCache::instance()
{
    static GemPlanCache cache;
    return cache;
}

std::string GemPlanCache::load_manifest(const std::string& manifest_path)
{
    if (frozen_.load(std::memory_order_acquire))
        return "gems_plans_load: plans already frozen; runtime reload not supported";

    std::ifstream in(manifest_path);
    if (!in) return "gems_plans_load: cannot open manifest " + manifest_path;

    std::unordered_map<std::string, Artifact> artifacts;
    std::string node_name;
    uint64_t name_hash = 0;
    bool have_node = false;
    std::string loaded_so;
    // 失败返回时回滚本 load 的半成品状态并回收句柄（见
    // ManifestLoadRollback）；成功路径在函数尾部 commit()。
    ManifestLoadRollback rollback(nodes_, artifacts);

    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string tag;
        ss >> tag;
        if (tag == "NODE") {
            std::string node;
            if (!(ss >> node)) return "manifest line " + std::to_string(line_no) + ": bad NODE";
            node_name = node;
            name_hash = hash_name(node.c_str());
            have_node = true;
            rollback.touch_node(node);
            continue;
        }
        if (tag == "ARTIFACT") {
            std::string tok, id, so_path, symbol;
            while (ss >> tok) {
                auto eq = tok.find('=');
                if (eq == std::string::npos) continue;
                const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
                if (k == "id") id = v;
                else if (k == "so") so_path = v;
                else if (k == "symbol") symbol = v;
            }
            if (id.empty() || so_path.empty() || symbol.empty())
                return "manifest line " + std::to_string(line_no) + ": bad ARTIFACT";
            // A packaged manifest lives outside the build tree and stores each
            // artifact next to it by basename; resolve relative paths against
            // the manifest directory so a release stays relocatable.
            std::string resolved_so = so_path;
            if (!resolved_so.empty() && resolved_so[0] != '/') {
                const auto slash = manifest_path.find_last_of('/');
                resolved_so = (slash == std::string::npos ? std::string("./")
                                                           : manifest_path.substr(0, slash + 1)) + resolved_so;
            }
            void* handle = dlopen(resolved_so.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!handle) return "manifest line " + std::to_string(line_no) +
                                 ": dlopen failed for " + resolved_so + ": " + dlerror();
            artifacts[id] = Artifact{symbol, handle};
            loaded_so = resolved_so;
            continue;
        }
        if (tag == "DYNAMIC_PLAN") {
            // 受控动态支持域。与 PLAN 的差别：无
            // shape/strides/grid/n_elements —— n 与 grid 在 launch 时按当前
            // 张量重算；匹配走支持域契约（scalars/dtype/连续/numel 边界）。
            if (!have_node) return "manifest line " + std::to_string(line_no) +
                                     ": DYNAMIC_PLAN before NODE";
            std::string tok;
            std::string artifact_id, dtype_str;
            int64_t kind = INT64_MIN, block = -1, min_numel = 1, max_numel = 0;
            double f0 = 0, f1 = 0;
            bool have_kind = false, have_f0 = false, have_f1 = false;
            int nthreads = 0;
            std::string abi;
            while (ss >> tok) {
                auto eq = tok.find('=');
                if (eq == std::string::npos) continue;
                const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
                if (k == "kind") { kind = std::stoll(v); have_kind = true; }
                else if (k == "f0") { f0 = std::stod(v); have_f0 = true; }
                else if (k == "f1") { f1 = std::stod(v); have_f1 = true; }
                else if (k == "abi") abi = v;
                else if (k == "dtype") dtype_str = v;
                else if (k == "block") block = std::stoll(v);
                else if (k == "min_numel") min_numel = std::stoll(v);
                else if (k == "max_numel") max_numel = std::stoll(v);
                else if (k == "nthreads") nthreads = std::stoll(v);
                else if (k == "artifact") artifact_id = v;
            }
            // 标量less 动态行合法（copy/zero_ 无标量，n_scalars=0）。
            if (artifact_id.empty() || block <= 0 || dtype_str.empty())
                return "manifest line " + std::to_string(line_no) +
                       ": incomplete DYNAMIC_PLAN";
            auto ait = artifacts.find(artifact_id);
            if (ait == artifacts.end())
                return "manifest line " + std::to_string(line_no) +
                       ": unknown artifact " + artifact_id;
            void* fn = dlsym(ait->second.handle, ait->second.symbol.c_str());
            if (!fn) return "manifest line " + std::to_string(line_no) + ": dlsym(" +
                             ait->second.symbol + ") failed: " + dlerror();
            DynamicPlan dp;
            dp.plan.kernel_fn = fn;
            dp.plan.block = static_cast<int32_t>(block);
            dp.plan.nthreads = nthreads;
            dp.dtype = dtype_from_string(dtype_str);
            if (dp.dtype < 0)
                return "manifest line " + std::to_string(line_no) + ": bad dtype";
            // tensor_binary 节点的动态行走 2-in/1-out 契约（同形状连续）。
            dp.n_tensors = (node_name == "tensor_binary") ? 3 : 2;
            dp.n_scalars = (have_kind || have_f0) ? 1 + (have_f1 ? 1 : 0) : 0;
            if (have_kind) {
                dp.s_kind0 = PlanKey::kInt;
                dp.s0 = kind;
            } else if (have_f0) {
                dp.s_kind0 = PlanKey::kFloat;
                dp.d0 = f0;
            }
            if (have_f1) {
                dp.s_kind1 = PlanKey::kFloat;
                dp.s1 = f1;
            }
            // n_elements 是 i32 尾参：支持域上界不得越过 i32。
            dp.min_numel = std::max<int64_t>(min_numel, 1);
            dp.max_numel = max_numel > 0
                               ? std::min<int64_t>(max_numel, INT32_MAX)
                               : static_cast<int64_t>(INT32_MAX);
            if (dp.min_numel > dp.max_numel)
                return "manifest line " + std::to_string(line_no) +
                       ": empty dynamic numel range";
            // ABI 分流（tensor_unary 专用）：abi=p4 显式标记；旧动态行
            //（silu/sigmoid 14 参 ABI）无标记 → silu launcher。
            dp.plan.p4_abi = abi == "p4";
            nodes_[node_name].dynamic_plans.push_back(std::move(dp));
            continue;
        }
        if (tag == "PLAN") {
            if (!have_node) return "manifest line " + std::to_string(line_no) + ": PLAN before NODE";
            std::string tok;
            std::string artifact_id, dtype_str, shape_s, strides_s, out_shape_s,
                out_strides_s, y_shape_s, y_strides_s, z_shape_s, z_strides_s;
            int64_t kind = INT64_MIN, n_elements = -1, grid = -1;
            double f0 = 0, f1 = 0;
            bool have_kind = false, have_f0 = false, have_f1 = false;
            int have_z_dtype = -1;
            bool have_z_dtype_field = false;  // 区分"行未给 z_dtype"与"给了但无法识别"
            // copy_kunpeng 是跨 dtype 拷贝（src i32 → dst i64），且
            // select/last_tokens 的 y（indices/seq_lens）dtype 与 x 不同——
            // out/y dtype 默认继承 x（行为不变），行内可显式覆盖。
            bool have_out_dtype = false, have_y_dtype = false;
            int out_dtype_v = -1, y_dtype_v = -1;
            int nthreads = 0;
            std::string abi;
            int64_t align = 64;
            while (ss >> tok) {
                auto eq = tok.find('=');
                if (eq == std::string::npos) continue;
                const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
                if (k == "kind") { kind = std::stoll(v); have_kind = true; }
                else if (k == "f0") { f0 = std::stod(v); have_f0 = true; }
                else if (k == "f1") { f1 = std::stod(v); have_f1 = true; }
                else if (k == "abi") abi = v;
                else if (k == "align") align = std::stoll(v);
                else if (k == "dtype") dtype_str = v;
                else if (k == "shape") shape_s = v;
                else if (k == "strides") strides_s = v;
                else if (k == "y_shape") y_shape_s = v;
                else if (k == "y_strides") y_strides_s = v;
                else if (k == "z_shape") z_shape_s = v;
                else if (k == "z_strides") z_strides_s = v;
                else if (k == "z_dtype") { have_z_dtype = dtype_from_string(v);
                                           have_z_dtype_field = true; }
                else if (k == "y_dtype") { y_dtype_v = dtype_from_string(v);
                                           have_y_dtype = true; }
                else if (k == "out_dtype") { out_dtype_v = dtype_from_string(v);
                                             have_out_dtype = true; }
                else if (k == "out_shape") out_shape_s = v;
                else if (k == "out_strides") out_strides_s = v;
                else if (k == "n_elements") n_elements = std::stoll(v);
                else if (k == "grid") grid = std::stoll(v);
                else if (k == "nthreads") nthreads = std::stoll(v);
                else if (k == "artifact") artifact_id = v;
            }
            // copy/zero/contiguous 等节点不带任何标量——无 kind/f0/f1
            // 的 PLAN 行合法（n_scalars=0）；标量缺失的漏写行只会 lookup
            // miss → fallback（三态计数可见），不做硬报错。
            if (artifact_id.empty() || n_elements < 0 ||
                grid < 0 || dtype_str.empty() || shape_s.empty() || strides_s.empty() ||
                out_shape_s.empty() || out_strides_s.empty())
                return "manifest line " + std::to_string(line_no) + ": incomplete PLAN";
            // n_elements/grid 写入 i32 字段，>INT32_MAX 会被静默截
            // 断成错误值 —— 行级报错（与 incomplete PLAN 同语义）。
            if (n_elements > INT32_MAX || grid > INT32_MAX)
                return "manifest line " + std::to_string(line_no) +
                       ": PLAN n_elements/grid exceeds int32 range";
            // binary: y_shape/y_strides present ⇒ 3-tensor [x, y, out] row.
            // ternary: z_shape/z_strides present ⇒ 4-tensor [c,x,y,out]
            // row。注意 PlanKeyHash 是全字节 FNV：n_tensors==4 时 build_key
            // 的 y 槽（tensors[1]=x）参与哈希但不参与 equals 比较——manifest
            // 侧必须同样填充 y 槽（行内 y_shape/y_strides），否则 plan key 与
            // lookup key 字节不一致，哈希桶直接 miss。
            const bool have_y = !y_shape_s.empty();
            const bool have_z = !z_shape_s.empty();
            if (have_y != !y_strides_s.empty())
                return "manifest line " + std::to_string(line_no) +
                       ": PLAN y_shape/y_strides must come together";
            if (have_z != !z_strides_s.empty())
                return "manifest line " + std::to_string(line_no) +
                       ": PLAN z_shape/z_strides must come together";
            const int row_tensors = have_z ? 4 : (have_y ? 3 : 2);
            const int expect_tensors =
                (node_name == "tensor_where" ||
                 node_name == "sigmoid_mul_quant_kunpeng")
                    ? 4
                    : (node_name == "tensor_binary" || node_name == "cat_kunpeng" ||
                       node_name == "tensor_select" || node_name == "last_tokens" ||
                       node_name == "sigmoid_mul_bf16_kunpeng" ||
                       node_name == "mul_scalar_add_kunpeng")
                        ? 3
                        : 2;
            if (row_tensors != expect_tensors)
                return "manifest line " + std::to_string(line_no) +
                       ": PLAN row tensor-count mismatch for node " + node_name;
            auto ait = artifacts.find(artifact_id);
            if (ait == artifacts.end())
                return "manifest line " + std::to_string(line_no) + ": unknown artifact " +
                       artifact_id;

            // memset 而非 NSDMI `{}`：padding 字节参与 PlanKeyHash 全字节
            // FNV，聚合初始化不清 padding（见 lookup() 注释）。
            PlanKey key;
            std::memset(&key, 0, sizeof(PlanKey));
            key.name_hash = name_hash;
            if (!have_kind && !have_f0 && !have_f1) {
                key.n_scalars = 0;  // 无标量节点：s_kind0/1 保持 kNone（memset 0）
            } else {
                key.n_scalars = 1 + (have_f1 ? 1 : 0);
                if (have_kind) {
                    key.s_kind0 = PlanKey::kInt;
                    key.s0 = kind;
                } else {
                    key.s_kind0 = PlanKey::kFloat;
                    key.d0 = f0;
                }
                if (have_f1) {
                    key.s_kind1 = PlanKey::kFloat;
                    key.d1 = f1;
                }
            }
            key.x_dtype = dtype_from_string(dtype_str);
            // dtype 名无法识别时 dtype_from_string 返回 -1 会静默
            // 生成永不命中的 plan key —— 行级报错（DYNAMIC_PLAN 同检查）。
            if (key.x_dtype < 0)
                return "manifest line " + std::to_string(line_no) + ": bad dtype";
            if (have_out_dtype && out_dtype_v < 0)
                return "manifest line " + std::to_string(line_no) + ": bad out_dtype";
            if (have_y_dtype && y_dtype_v < 0)
                return "manifest line " + std::to_string(line_no) + ": bad y_dtype";
            if (have_z_dtype_field && have_z_dtype < 0)
                return "manifest line " + std::to_string(line_no) + ": bad z_dtype";
            key.out_dtype = have_out_dtype ? out_dtype_v : key.x_dtype;
            auto dims = parse_int_list(shape_s);
            auto strides = parse_int_list(strides_s);
            auto odims = parse_int_list(out_shape_s);
            auto ostrides = parse_int_list(out_strides_s);
            key.n_tensors = row_tensors;
            if (dims.size() > kMaxDims || odims.size() > kMaxDims ||
                dims.size() != strides.size() || odims.size() != ostrides.size())
                return "manifest line " + std::to_string(line_no) + ": bad geometry";
            if (have_z) {
                auto zdims = parse_int_list(z_shape_s);
                auto zstrides = parse_int_list(z_strides_s);
                if (zdims.size() > kMaxDims || zdims.size() != zstrides.size())
                    return "manifest line " + std::to_string(line_no) + ": bad z geometry";
                // z（where 的 cond）dtype 与 x 可以不同（bool vs bf16），
                // 由行内 z_dtype 显式给出。
                key.z_dtype = have_z_dtype;
                key.z_ndim = static_cast<int>(zdims.size());
                std::copy(zdims.begin(), zdims.end(), key.z_dims);
                std::copy(zstrides.begin(), zstrides.end(), key.z_strides);
            }
            if (have_y) {
                auto ydims = parse_int_list(y_shape_s);
                auto ystrides = parse_int_list(y_strides_s);
                if (ydims.size() > kMaxDims || ydims.size() != ystrides.size())
                    return "manifest line " + std::to_string(line_no) + ": bad y geometry";
                key.y_dtype = have_y_dtype ? y_dtype_v : key.x_dtype;
                key.y_ndim = static_cast<int>(ydims.size());
                std::copy(ydims.begin(), ydims.end(), key.y_dims);
                std::copy(ystrides.begin(), ystrides.end(), key.y_strides);
            }
            key.ndim = static_cast<int>(dims.size());
            key.out_ndim = static_cast<int>(odims.size());
            std::copy(dims.begin(), dims.end(), key.dims);
            std::copy(strides.begin(), strides.end(), key.strides);
            std::copy(odims.begin(), odims.end(), key.out_dims);
            std::copy(ostrides.begin(), ostrides.end(), key.out_strides);

            void* fn = dlsym(ait->second.handle, ait->second.symbol.c_str());
            if (!fn) return "manifest line " + std::to_string(line_no) + ": dlsym(" +
                             ait->second.symbol + ") failed: " + dlerror();
            GemPlan plan;
            plan.kernel_fn = fn;
            plan.n_elements = static_cast<int32_t>(n_elements);
            plan.grid = static_cast<int32_t>(grid);
            plan.nthreads = nthreads;
            // ABI 分流（tensor_unary 专用）：行内 abi=p4 显式标记，或旧
            // 行启发式（静态 kind<=2）。其余节点 wrapper 固定调用
            // 各自 launcher，不受此标志影响。
            plan.p4_abi =
                abi == "p4" ||
                (node_name == "tensor_unary" && have_kind && kind >= 0 && kind <= 2);
            // 标量代码产物可放宽对齐（align=2 元素对齐）；向量产物保持 64B。
            // min_align 在 launcher 里用作位掩码（(min_align-1)），
            // 必须为 ≥1 的 2 的幂，否则对齐检查失效/误拒 —— 行级报错。
            if (align < 1 || (align & (align - 1)) != 0)
                return "manifest line " + std::to_string(line_no) + ": bad align";
            plan.min_align = static_cast<uint32_t>(align);
            // Keyed by the GraphOp node name — the dispatch wrapper for that
            // node looks plans up under exactly this name.
            nodes_[node_name].plans.emplace(std::move(key), std::move(plan));
            continue;
        }
        // Unknown tags are ignored for forward compatibility.
    }
    if (nodes_.empty())
        return "gems_plans_load: manifest " + manifest_path + " contains no PLAN entries";
    rollback.commit();
    return "";
}

namespace {

std::string gate_env_suffix(const std::string& node)
{
    std::string out;
    out.reserve(node.size());
    for (unsigned char c : node) {
        if (c >= 'a' && c <= 'z')
            out.push_back(static_cast<char>(c - 'a' + 'A'));
        else if ((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'))
            out.push_back(static_cast<char>(c));
        else
            out.push_back('_');
    }
    return out;
}

// Comma separated node list; whitespace around entries is ignored.
std::vector<std::string> env_node_list(const char* name)
{
    std::vector<std::string> out;
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return out;
    std::string cur;
    auto flush = [&] {
        size_t b = cur.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) { cur.clear(); return; }
        size_t e = cur.find_last_not_of(" \t\r\n");
        out.emplace_back(cur.substr(b, e - b + 1));
        cur.clear();
    };
    for (const char* p = raw; *p != '\0'; ++p) {
        if (*p == ',' || *p == ';') flush();
        else cur.push_back(*p);
    }
    flush();
    return out;
}

bool env_has_node(const std::vector<std::string>& list, const std::string& node)
{
    return std::find(list.begin(), list.end(), node) != list.end();
}

bool is_replay_always_active(const std::string& node)
{
    return node == "cat_kunpeng" || node == "contiguous_kunpeng";
}

// Default bypass list: 0%-hit wrappers whose dispatch overhead is pure
// loss. Explicit SGLANG_GEMS_ONLY_NODES can re-enable them for diagnostics.
bool default_bypass_node(const std::string& node)
{
    return node == "tensor_binary" || node == "tensor_select";
}

int64_t env_i64(const char* name, int64_t def)
{
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return def;
    char* end = nullptr;
    const long long v = std::strtoll(raw, &end, 10);
    if (end == raw) return def;
    return static_cast<int64_t>(v);
}

}  // namespace

void GemPlanCache::freeze()
{
    // C: shape-gate / allowlist. Resolved once at freeze so lookup pays no env
    // parsing; a gated node returns nullptr and the wrapper falls back to
    // native (same path as an exact miss).
    const std::vector<std::string> disabled =
        env_node_list("SGLANG_GEMS_DISABLE_NODES");
    const std::vector<std::string> only =
        env_node_list("SGLANG_GEMS_ONLY_NODES");
    const int64_t global_min = env_i64("SGLANG_GEMS_MIN_NUMEL", 0);
    // Default-on auto bypass of no-plan / 0%-hit nodes. Set
    // SGLANG_GEMS_AUTO_INACTIVE=0 to restore the old lookup-but-fallback
    // behavior; cat/contiguous are always exempt so they keep full
    // lookup/stats visibility even before their first plan is generated.
    const char* auto_raw = std::getenv("SGLANG_GEMS_AUTO_INACTIVE");
    const bool auto_inactive = !(auto_raw != nullptr && auto_raw[0] == '0' &&
                                 auto_raw[1] == '\0');
    // Default-bypass nodes may have no manifest row at all (tensor_binary
    // currently has 0 plans). Synthesize an empty table so is_bypassed() and
    // the wrapper fast path still see them; entries are only added in freeze.
    for (const char* name : {"tensor_binary", "tensor_select"}) {
        if (nodes_.find(name) == nodes_.end()) nodes_.emplace(name, NodeTable{});
    }
    for (auto& kv : nodes_) {
        NodeTable& t = kv.second;
        const bool explicitly_only = env_has_node(only, kv.first);
        t.disabled = env_has_node(disabled, kv.first) ||
                     (!only.empty() && !explicitly_only);
        const std::string per_node_env =
            "SGLANG_GEMS_MIN_NUMEL_" + gate_env_suffix(kv.first);
        t.min_numel = env_i64(per_node_env.c_str(), global_min);
        // 1K/1K 诊断：softplus 的 SLEEF u10 kernel 在 <=6K 元素的小几何上
        // 低于 native（1K profile +106.9%，3.07->6.36ms/48 calls），
        // 而 32K/128K 的 4096x3 (12288) 命中仍有收益。默认给 softplus
        // 8192 的最小 numel 门，显式 SGLANG_GEMS_MIN_NUMEL_TENSOR_SOFTPLUS
        // 可覆盖；低于门限走 native，不再进入 kernel。
        if (t.min_numel == 0 && kv.first == "tensor_softplus") t.min_numel = 8192;
        const bool no_plan = t.plans.empty() && t.dynamic_plans.empty();
        t.inactive = auto_inactive && !t.disabled && !explicitly_only &&
                     !is_replay_always_active(kv.first) &&
                     (no_plan || default_bypass_node(kv.first));
    }
    frozen_.store(true, std::memory_order_release);
}

bool GemPlanCache::is_bypassed(const char* node) const
{
    if (!frozen_.load(std::memory_order_acquire)) return false;
    auto nit = nodes_.find(node);
    if (nit == nodes_.end()) return false;
    return nit->second.disabled || nit->second.inactive;
}

// last-hit memo 文件级存储。PlanKey 在头文件仅前向
// 声明，值成员只能放本文件（与原 lookup 内 function-local static 同构，
// 提级以便 launch 失败路径经 invalidate_memo 清槽）。
struct GemPlanCacheMemoEntry {
    PlanKey key;
    const GemPlan* plan = nullptr;
    bool valid = false;
};
static std::unordered_map<const void*, GemPlanCacheMemoEntry>& gem_memo()
{
    static std::unordered_map<const void*, GemPlanCacheMemoEntry> m;
    return m;
}

const GemPlan* GemPlanCache::lookup(const char* node, const std::vector<at::Tensor>& tensors,
                                    const std::vector<ScalarArg>& scalars) const
{
    if (!frozen_.load(std::memory_order_acquire)) return nullptr;
    auto nit = nodes_.find(node);
    if (nit == nodes_.end()) return nullptr;
    // C: shape gate / allowlist (resolved in freeze). Below threshold or
    // explicitly disabled -> nullptr -> wrapper takes the native path.
    const NodeTable& gated = nit->second;
    if (gated.disabled || gated.inactive) return nullptr;
    if (gated.min_numel > 0) {
        int64_t n = 0;
        for (const at::Tensor& t : tensors) {
            if (t.defined()) n = std::max(n, t.numel());
        }
        if (n < gated.min_numel) return nullptr;
    }
    // NSDMI 聚合初始化不清零 padding 字节（binary 布局 84-87 有 4 字节 hole），
    // 而 PlanKeyHash 对全结构体字节做 FNV —— padding 残留栈垃圾会使哈希
    // 与插入时不一致，语义相等的 key 也会 miss。必须 memset 显式清零。
    PlanKey key;
    std::memset(&key, 0, sizeof(PlanKey));
    if (!build_key(key, hash_name(node), tensors, scalars)) return nullptr;
    // tiny-op fast-path：last-hit memo（freeze 后 plan 集合不可变，
    // replay 单线程派发——与 lock-free 读同一假设）。命中时跳过 FNV 哈希
    // 与 unordered_map 查找，tiny op 派发开销降低 ~2/3。
    // memo 提为文件级 helper（gem_memo()），供 invalidate_memo
    // 在 launch 失败时清除槽位（失败 plan 驻留 memo 会造成
    // memo 命中→launch 失败→fallback 的不可见循环）。
    GemPlanCacheMemoEntry& me = gem_memo()[&nit->second];
    if (me.valid && me.key.equals(key)) {
        if (me.plan == nullptr && miss_census_enabled()) census_miss(node, key);
        return me.plan;
    }
    auto pit = nit->second.plans.find(key);
    const GemPlan* hit = nullptr;
    if (pit != nit->second.plans.end()) hit = &pit->second;
    // exact miss → 受控动态支持域（契约不满足一律回原生，无运行期编译）。
    if (hit == nullptr) hit = lookup_dynamic(nit->second, tensors, scalars);
    if (hit == nullptr) {
        if (miss_census_enabled()) census_miss(node, key);
        // Memoize no-plan misses too: 1K/1K 小几何（copy/contiguous/softplus
        // 未覆盖形状）重复走 native fallback，原先每次都重新 FNV key +
        // unordered_map + dynamic scan，固定开销约 2-5us/call；同一 geometry
        // 的 miss 在 freeze 后不可能变成 hit，缓存 nullptr 直接返回。
        me.key = key;
        me.plan = nullptr;
        me.valid = true;
    } else {
        me.key = key;
        me.plan = hit;
        me.valid = true;
        if (hit_census_enabled()) census_hit(node, key);
    }
    return hit;
}

// 见 gem_plan.h 声明。launch 失败的 wrapper 在
// fallback 分支调用；清除后下一次调用走真查找（census_hit/census_miss
// 正常记录），三态计数恢复可信。
void GemPlanCache::invalidate_memo(const char* node)
{
    auto nit = nodes_.find(node);
    if (nit == nodes_.end()) return;
    gem_memo().erase(&nit->second);
}

const GemPlan* GemPlanCache::lookup_dynamic(const NodeTable& table,
                                            const std::vector<at::Tensor>& tensors,
                                            const std::vector<ScalarArg>& scalars) const
{
    if (table.dynamic_plans.empty()) return nullptr;
    const size_t want_tensors =
        static_cast<size_t>(table.dynamic_plans[0].n_tensors);
    if (tensors.size() != want_tensors ||
        scalars.size() != static_cast<size_t>(table.dynamic_plans[0].n_scalars))
        return nullptr;
    const at::Tensor& x = tensors[0];
    const at::Tensor& out = tensors[tensors.size() - 1];
    if (!x.defined() || !out.defined()) return nullptr;
    // 支持域契约：保留类型/布局检查，不只按 node+dtype 放行。
    for (const DynamicPlan& dp : table.dynamic_plans) {
        if (tensors.size() != static_cast<size_t>(dp.n_tensors)) continue;
        if (scalars.size() != static_cast<size_t>(dp.n_scalars)) continue;
        bool scalars_ok = true;
        for (size_t i = 0; i < scalars.size() && scalars_ok; ++i) {
            const ScalarArg& s = scalars[i];
            const uint32_t want = (i == 0) ? dp.s_kind0 : dp.s_kind1;
            if (std::holds_alternative<int64_t>(s)) {
                scalars_ok = want == PlanKey::kInt &&
                             std::get<int64_t>(s) == ((i == 0) ? dp.s0 : dp.s1);
            } else if (std::holds_alternative<double>(s)) {
                scalars_ok = want == PlanKey::kFloat &&
                             std::get<double>(s) == ((i == 0) ? dp.d0 : dp.d1);
            } else {
                scalars_ok = false;  // bool/string 标量不支持
            }
        }
        if (!scalars_ok) continue;
        const int dt = static_cast<int>(x.scalar_type());
        if (dt != dp.dtype || static_cast<int>(out.scalar_type()) != dp.dtype) continue;
        if (x.dim() > static_cast<int>(kMaxDims) || out.dim() > static_cast<int>(kMaxDims))
            continue;
        if (!x.is_contiguous() || !out.is_contiguous()) continue;
        if (dp.n_tensors == 3) {
            // binary 契约：y 与 x 同形状、同 dtype、同连续 stride 模式
            //（编译期 stride 特化产物要求同形状连续；广播产物另行准入，
            // 不走动态行）。
            const at::Tensor& y = tensors[1];
            if (!y.defined()) continue;
            if (static_cast<int>(y.scalar_type()) != dp.dtype) continue;
            if (y.dim() != x.dim() || y.dim() > static_cast<int>(kMaxDims)) continue;
            if (!y.is_contiguous()) continue;
            bool same = true;
            for (int i = 0; i < x.dim(); ++i) {
                if (y.size(i) != x.size(i) || y.stride(i) != x.stride(i)) { same = false; break; }
            }
            if (!same) continue;
        }
        const int64_t n = x.numel();
        if (n != out.numel()) continue;
        if (n < dp.min_numel || n > dp.max_numel) continue;  // 空输入 → 原生
        return &dp.plan;
    }
    return nullptr;
}

// --------------------------------------------------------------- launcher ----

// 统一并行派发（wedge/回归诊断后的结构性优化）：
//  - 大工作量走 at::parallel_for → 补丁 torch 的 kupl_parallel_for 常驻线程池，
//    与 native ATen 路径完全同机制，免除裸 KMP fork/join（TP16 下 16 rank ×
//    32 线程超订阅，每次 fork ~50-100µs，decode 步 ~140 次 gem 派发 → 每步
//    8-14ms 弥散开销，即 replay 落后 native ~6-11% 的主因）；
//  - 小工作量（<32768 元素，与 at:: GRAIN_SIZE 对齐）串行内联，免任何派发；
//  - SGLANG_GEMS_GRAIN_SERIAL 关（默认）= 旧裸 OMP fork 行为（nthreads 闸门
//    兼容）；开 = 上述 kupl 统一路径。
// manifest 的 nthreads 字段在 kupl 路径生效：>0 表示该 plan
// 强制并行（绕过串行内联阈值），<=0 行为不变。
namespace {

// B: FlagGems 32-worker 并行域。threads32 wheel 的 at::parallel_for 走
// kupl_parallel_for + g_egroup（executors 0..32，33 workers，含调用线程
// executor 0），而 native kutacc::parallel_for 用 executors 1..32 的
// 32-worker egroup。SGLANG_GEMS_PARALLEL_DOMAIN=1 时 gem 派发改用与
// native 相同的 32-worker egroup；否则保持原 at::parallel_for。
struct KuplWorkerDomain {
    kupl_egroup_h egroup = nullptr;
    int nworkers = 0;
    std::vector<int> ids;
};

KuplWorkerDomain* kupl_worker_domain()
{
    static KuplWorkerDomain* dom = [] {
        // process lifetime：析构顺序不依赖 kupl fini。
        auto* d = new KuplWorkerDomain();
        const int n = kupl_get_num_executors();
        if (n > 1) {
            d->nworkers = n - 1;
            d->ids.resize(static_cast<size_t>(d->nworkers));
            for (int i = 0; i < d->nworkers; ++i) d->ids[i] = i + 1;
            d->egroup = kupl_egroup_create(d->ids.data(), d->nworkers);
            if (d->egroup == nullptr) d->nworkers = 0;
        }
        return d;
    }();
    return dom;
}

template <typename Body>
struct KuplPfArgs {
    Body* body;
    int64_t grid;
};

template <typename Body>
void kupl_pf_trampoline(kupl_nd_range_t*, void* raw, int tid, int tnum)
{
    auto* a = static_cast<KuplPfArgs<Body>*>(raw);
    if (tnum <= 0) tnum = 1;
    const int64_t chunk = (a->grid + tnum - 1) / tnum;
    const int64_t begin = static_cast<int64_t>(tid) * chunk;
    const int64_t end = std::min(a->grid, begin + chunk);
    for (int64_t i = begin; i < end; ++i) (*a->body)(i);
}

}  // namespace

template <typename Body>
static inline void gem_parallel_for(const GemPlan& p, int32_t n_elements,
                                    int64_t grid, Body&& body)
{
    static const bool grain_serial = [] {
        const char* env = std::getenv("SGLANG_GEMS_GRAIN_SERIAL");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    static const bool kupl32_domain = [] {
        const char* env = std::getenv("SGLANG_GEMS_PARALLEL_DOMAIN");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    if (grid <= 1) {
        for (int64_t i = 0; i < grid; ++i) body(i);
        return;
    }
    // nthreads>0 的 plan（manifest 显式标注）绕过串行内联，强制走池并行——
    // verify 图内 silu (4,5120)=20480 元素落入串行内联时，单 op ~330µs
    // （native at::silu_out 走 kupl 池仅 ~29µs，10x 回归）；
    // manifest 行可写 nthreads=32 修复，未标注的 plan 行为不变。
    // 1K/1K：sigmoid bf16 dynamic plan 的 nthreads=32 曾把 192..12K 元素
    // 的小张量也强行 32-worker 派发（1K unary +9.4%，verify +0.38ms）；
    // 小几何并行固定开销大于 kernel。把显式并行 plan 的内联阈值降到
    // 16384：小于该值走串行，>=16384 仍保持原强制并行（覆盖 20480 verify
    // silu 的修复场景）；未标 nthreads 的 plan 仍用 32768 阈值。
    // 另外要求 program 数很少（<=64）：copy 的 4096x3 row kernel 只有
    // 12288 元素但 grid=4096，按旧 n_elements 阈值会被串行跑 4096 个
    // program（1K copy +27% 的来源之一）；大 grid 必须并行。
    const bool few_programs = grid <= 64;
    const bool serial_inline = few_programs && (p.nthreads > 0
        ? n_elements < 16384
        : n_elements < 32768);
    if (kupl32_domain) {
        if (serial_inline) {
            for (int64_t i = 0; i < grid; ++i) body(i);
            return;
        }
        KuplWorkerDomain* dom = kupl_worker_domain();
        if (dom->egroup != nullptr && dom->nworkers > 0) {
            using Fn = std::remove_reference_t<Body>;
            KuplPfArgs<Fn> args{&body, grid};
            kupl_parallel_for_desc_t desc{};
            desc.field_mask = KUPL_PARALLEL_FOR_DESC_FIELD_DEFAULT;
            desc.range = nullptr;
            desc.egroup = dom->egroup;
            desc.concurrency = dom->nworkers;
            desc.policy = KUPL_LOOP_POLICY_STATIC;
            if (kupl_parallel_for(&desc, &kupl_pf_trampoline<Fn>, &args) == KUPL_OK)
                return;
            // kupl launch 失败：回落到原分支（不静默丢工作）。
        }
    }
    if (!grain_serial) {
        const int nthr = p.nthreads > 0
            ? std::min<int>(p.nthreads, static_cast<int>(grid))
            : omp_get_max_threads();
        #pragma omp parallel for schedule(static) num_threads(nthr)
        for (int64_t i = 0; i < grid; ++i) body(i);
        return;
    }
    if (serial_inline) {
        // 小工作量（<32768 元素，与 at:: GRAIN_SIZE 对齐）串行内联，免派发。
        for (int64_t i = 0; i < grid; ++i) body(i);
        return;
    }
    at::parallel_for(0, grid, 1, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) body(i);
    });
}

bool launch_pointwise_silu(const GemPlan& p, const std::vector<at::Tensor>& tensors)
{
    if (tensors.size() != 2) return false;
    const at::Tensor& x = tensors[0];
    const at::Tensor& out = tensors[1];
    void* xp = x.data_ptr();
    void* op = out.data_ptr();
    if ((reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(op)) &
        (p.min_align - 1))
        return false;

    // 动态 plan：n/grid 按当前张量重算（lookup 已保证 numel 有界且 ≥1）。
    int32_t n_elements = p.n_elements;
    int grid = p.grid;
    if (p.block > 0) {
        const int64_t n = x.numel();
        if (n <= 0 || n > INT32_MAX) return false;  // 双保险（lookup 已滤）
        n_elements = static_cast<int32_t>(n);
        grid = static_cast<int>((n + p.block - 1) / p.block);
    }

    using KernelFn = void (*)(int64_t, void*, int64_t, void*, int32_t, int32_t,
                              int, int, int, int, int, int);
    auto fn = reinterpret_cast<KernelFn>(p.kernel_fn);
    if (grid <= 1) {
        MemRef0 mx{xp, xp, 0};
        MemRef0 mo{op, op, 0};
        fn(0, &mx, 0, &mo, n_elements, 0, grid, 1, 1, 0, 0, 0);
        return true;
    }
    gem_parallel_for(p, n_elements, grid, [&](int64_t i) {
        MemRef0 mx{xp, xp, 0};
        MemRef0 mo{op, op, 0};
        fn(0, &mx, 0, &mo, n_elements, 0, grid, 1, 1, static_cast<int>(i), 0, 0);
    });
    return true;
}

// binary 2-in/1-out launcher (mul_func ABI):
//   fn(off_x, mr_x, off_y, mr_y, off_out, mr_out, n, dead, grid..., pid...)
// Same MemRef-pointer convention as the silu ABI, with one extra input.
bool launch_pointwise_binary_mul(const GemPlan& p, const std::vector<at::Tensor>& tensors)
{
    if (tensors.size() != 3) return false;
    const at::Tensor& x = tensors[0];
    const at::Tensor& y = tensors[1];
    const at::Tensor& out = tensors[2];
    void* xp = x.data_ptr();
    void* yp = y.data_ptr();
    void* op = out.data_ptr();
    if ((reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(yp) |
         reinterpret_cast<uintptr_t>(op)) & (p.min_align - 1))
        return false;

    // 动态 plan：n/grid 按当前张量重算（lookup 已保证 numel 有界且 ≥1）。
    int32_t n_elements = p.n_elements;
    int grid = p.grid;
    if (p.block > 0) {
        const int64_t n = x.numel();
        if (n <= 0 || n > INT32_MAX) return false;  // 双保险（lookup 已滤）
        n_elements = static_cast<int32_t>(n);
        grid = static_cast<int>((n + p.block - 1) / p.block);
    }

    using KernelFn = void (*)(int64_t, void*, int64_t, void*, int64_t, void*,
                              int32_t, int32_t, int, int, int, int, int, int);
    auto fn = reinterpret_cast<KernelFn>(p.kernel_fn);
    if (grid <= 1) {
        MemRef0 mx{xp, xp, 0};
        MemRef0 my{yp, yp, 0};
        MemRef0 mo{op, op, 0};
        fn(0, &mx, 0, &my, 0, &mo, n_elements, 0, grid, 1, 1, 0, 0, 0);
        return true;
    }
    gem_parallel_for(p, n_elements, grid, [&](int64_t i) {
        MemRef0 mx{xp, xp, 0};
        MemRef0 my{yp, yp, 0};
        MemRef0 mo{op, op, 0};
        fn(0, &mx, 0, &my, 0, &mo, n_elements, 0, grid, 1, 1, static_cast<int>(i), 0, 0);
    });
    return true;
}

// ------------------------- launchers（手写 kernel，无 dead 参数）----

bool launch_pointwise_unary_p4(const GemPlan& p, const std::vector<at::Tensor>& tensors)
{
    if (tensors.size() != 2) return false;
    const at::Tensor& x = tensors[0];
    const at::Tensor& out = tensors[1];
    void* xp = x.data_ptr();
    void* op = out.data_ptr();
    if ((reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(op)) &
        (p.min_align - 1)) {
        // launch 失败细分布桶（对齐 vs 尺寸），pybind gems_launch_diag 导出
        launch_diag().align_fail.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    int32_t n_elements = p.n_elements;
    int grid = p.grid;
    if (p.block > 0) {
        const int64_t n = out.numel();
        if (n <= 0 || n > INT32_MAX) {
            launch_diag().dyn_n_fail.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        n_elements = static_cast<int32_t>(n);
        grid = static_cast<int>((n + p.block - 1) / p.block);
    }
    using KernelFn = void (*)(int64_t, void*, int64_t, void*,
                              int32_t, int, int, int, int, int, int);
    auto fn = reinterpret_cast<KernelFn>(p.kernel_fn);
    if (grid <= 1) {
        MemRef0 mx{xp, xp, 0};
        MemRef0 mo{op, op, 0};
        fn(0, &mx, 0, &mo, n_elements, grid, 1, 1, 0, 0, 0);
        return true;
    }
    gem_parallel_for(p, n_elements, grid, [&](int64_t i) {
        MemRef0 mx{xp, xp, 0};
        MemRef0 mo{op, op, 0};
        fn(0, &mx, 0, &mo, n_elements, grid, 1, 1, static_cast<int>(i), 0, 0);
    });
    return true;
}

bool launch_pointwise_zero_p4(const GemPlan& p, const std::vector<at::Tensor>& tensors)
{
    if (tensors.empty()) return false;
    const at::Tensor& out = tensors[0];  // kernel 不读 x；tensors=[out, out] 同构约定
    void* op = out.data_ptr();
    if (reinterpret_cast<uintptr_t>(op) & (p.min_align - 1)) return false;
    int32_t n_elements = p.n_elements;
    int grid = p.grid;
    if (p.block > 0) {
        const int64_t n = out.numel();
        if (n <= 0 || n > INT32_MAX) return false;
        n_elements = static_cast<int32_t>(n);
        grid = static_cast<int>((n + p.block - 1) / p.block);
    }
    using KernelFn = void (*)(int64_t, void*, int32_t, int, int, int, int, int, int);
    auto fn = reinterpret_cast<KernelFn>(p.kernel_fn);
    if (grid <= 1) {
        MemRef0 mo{op, op, 0};
        fn(0, &mo, n_elements, grid, 1, 1, 0, 0, 0);
        return true;
    }
    gem_parallel_for(p, n_elements, grid, [&](int64_t i) {
        MemRef0 mo{op, op, 0};
        fn(0, &mo, n_elements, grid, 1, 1, static_cast<int>(i), 0, 0);
    });
    return true;
}

bool launch_pointwise_where_p4(const GemPlan& p, const std::vector<at::Tensor>& tensors)
{
    if (tensors.size() != 4) return false;
    const at::Tensor& c = tensors[0];
    const at::Tensor& x = tensors[1];
    const at::Tensor& y = tensors[2];
    const at::Tensor& out = tensors[3];
    void* cp = c.data_ptr();
    void* xp = x.data_ptr();
    void* yp = y.data_ptr();
    void* op = out.data_ptr();
    if ((reinterpret_cast<uintptr_t>(cp) | reinterpret_cast<uintptr_t>(xp) |
         reinterpret_cast<uintptr_t>(yp) | reinterpret_cast<uintptr_t>(op)) &
        (p.min_align - 1))
        return false;
    int32_t n_elements = p.n_elements;
    int grid = p.grid;
    if (p.block > 0) {
        const int64_t n = out.numel();
        if (n <= 0 || n > INT32_MAX) return false;
        n_elements = static_cast<int32_t>(n);
        grid = static_cast<int>((n + p.block - 1) / p.block);
    }
    using KernelFn = void (*)(int64_t, void*, int64_t, void*, int64_t, void*,
                              int64_t, void*, int32_t, int, int, int, int, int, int);
    auto fn = reinterpret_cast<KernelFn>(p.kernel_fn);
    if (grid <= 1) {
        MemRef0 mc{cp, cp, 0};
        MemRef0 mx{xp, xp, 0};
        MemRef0 my{yp, yp, 0};
        MemRef0 mo{op, op, 0};
        fn(0, &mc, 0, &mx, 0, &my, 0, &mo, n_elements, grid, 1, 1, 0, 0, 0);
        return true;
    }
    gem_parallel_for(p, n_elements, grid, [&](int64_t i) {
        MemRef0 mc{cp, cp, 0};
        MemRef0 mx{xp, xp, 0};
        MemRef0 my{yp, yp, 0};
        MemRef0 mo{op, op, 0};
        fn(0, &mc, 0, &mx, 0, &my, 0, &mo, n_elements, grid, 1, 1,
           static_cast<int>(i), 0, 0);
    });
    return true;
}

bool launch_pointwise_fused_scalar_p4(const GemPlan& p, const std::vector<at::Tensor>& tensors,
                                      double alpha)
{
    if (tensors.size() != 3) return false;
    const at::Tensor& x = tensors[0];
    const at::Tensor& out = tensors[1];  // dst 既读且写；tensors[2] 是 key 几何镜像
    void* xp = x.data_ptr();
    void* op = out.data_ptr();
    if ((reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(op)) &
        (p.min_align - 1))
        return false;
    int32_t n_elements = p.n_elements;
    int grid = p.grid;
    if (p.block > 0) {
        const int64_t n = out.numel();
        if (n <= 0 || n > INT32_MAX) return false;
        n_elements = static_cast<int32_t>(n);
        grid = static_cast<int>((n + p.block - 1) / p.block);
    }
    using KernelFn = void (*)(int64_t, void*, int64_t, void*, float,
                              int32_t, int, int, int, int, int, int);
    auto fn = reinterpret_cast<KernelFn>(p.kernel_fn);
    if (grid <= 1) {
        MemRef0 mx{xp, xp, 0};
        MemRef0 mo{op, op, 0};
        fn(0, &mx, 0, &mo, static_cast<float>(alpha), n_elements, grid, 1, 1, 0, 0, 0);
        return true;
    }
    gem_parallel_for(p, n_elements, grid, [&](int64_t i) {
        MemRef0 mx{xp, xp, 0};
        MemRef0 mo{op, op, 0};
        fn(0, &mx, 0, &mo, static_cast<float>(alpha), n_elements, grid, 1, 1,
           static_cast<int>(i), 0, 0);
    });
    return true;
}

bool launch_pointwise_tri_memref_p4(const GemPlan& p, const std::vector<at::Tensor>& tensors)
{
    if (tensors.size() != 3) return false;
    const at::Tensor& a = tensors[0];
    const at::Tensor& b = tensors[1];
    const at::Tensor& out = tensors[2];
    void* ap = a.data_ptr();
    void* bp = b.data_ptr();
    void* op = out.data_ptr();
    if ((reinterpret_cast<uintptr_t>(ap) | reinterpret_cast<uintptr_t>(bp) |
         reinterpret_cast<uintptr_t>(op)) & (p.min_align - 1))
        return false;
    int32_t n_elements = p.n_elements;
    int grid = p.grid;
    if (p.block > 0) {
        const int64_t n = out.numel();
        if (n <= 0 || n > INT32_MAX) return false;
        n_elements = static_cast<int32_t>(n);
        grid = static_cast<int>((n + p.block - 1) / p.block);
    }
    using KernelFn = void (*)(int64_t, void*, int64_t, void*, int64_t, void*,
                              int32_t, int, int, int, int, int, int);
    auto fn = reinterpret_cast<KernelFn>(p.kernel_fn);
    if (grid <= 1) {
        MemRef0 ma{ap, ap, 0};
        MemRef0 mb{bp, bp, 0};
        MemRef0 mo{op, op, 0};
        fn(0, &ma, 0, &mb, 0, &mo, n_elements, grid, 1, 1, 0, 0, 0);
        return true;
    }
    gem_parallel_for(p, n_elements, grid, [&](int64_t i) {
        MemRef0 ma{ap, ap, 0};
        MemRef0 mb{bp, bp, 0};
        MemRef0 mo{op, op, 0};
        fn(0, &ma, 0, &mb, 0, &mo, n_elements, grid, 1, 1, static_cast<int>(i), 0, 0);
    });
    return true;
}

// Softplus ABI: the two fp32 kernel
// scalars are passed BY VALUE between the input and output MemRef pointers.
//   fn(off_x, mr_x, beta, threshold, off_out, mr_out, n, dead, grid..., pid...)
bool launch_pointwise_softplus(const GemPlan& p, const std::vector<at::Tensor>& tensors,
                               double beta, double threshold)
{
    if (tensors.size() != 2) return false;
    const at::Tensor& x = tensors[0];
    const at::Tensor& out = tensors[1];
    void* xp = x.data_ptr();
    void* op = out.data_ptr();
    if ((reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(op)) &
        (p.min_align - 1))
        return false;

    // 与其他 launcher 对齐——动态 plan（block>0）按当前张量重算
    // n/grid。若 block>0 被忽略：动态行以默认 n_elements=0/grid=1 进入
    // 零元素发射并 return true，非空张量被静默跳过；空输入（n<=0）返回
    // false 走 native，与 ATen 空张量 no-op 语义一致。
    int32_t n_elements = p.n_elements;
    int grid = p.grid;
    if (p.block > 0) {
        const int64_t n = x.numel();
        if (n <= 0 || n > INT32_MAX) return false;  // 双保险（lookup 已滤）
        n_elements = static_cast<int32_t>(n);
        grid = static_cast<int>((n + p.block - 1) / p.block);
    }

    using KernelFn = void (*)(int64_t, void*, float, float, int64_t, void*,
                              int32_t, int32_t, int, int, int, int, int, int);
    auto fn = reinterpret_cast<KernelFn>(p.kernel_fn);
    const float beta_f = static_cast<float>(beta);
    const float threshold_f = static_cast<float>(threshold);
    if (grid <= 1) {
        MemRef0 mx{xp, xp, 0};
        MemRef0 mo{op, op, 0};
        fn(0, &mx, beta_f, threshold_f, 0, &mo, n_elements, 0,
           grid, 1, 1, 0, 0, 0);
        return true;
    }
    gem_parallel_for(p, n_elements, grid, [&](int64_t i) {
        MemRef0 mx{xp, xp, 0};
        MemRef0 mo{op, op, 0};
        fn(0, &mx, beta_f, threshold_f, 0, &mo, n_elements, 0,
           grid, 1, 1, static_cast<int>(i), 0, 0);
    });
    return true;
}

}  // namespace gems_replay
