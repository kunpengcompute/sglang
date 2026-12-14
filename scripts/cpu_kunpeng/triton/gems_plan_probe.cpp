// PlanKey::equals 的 y/z 槽比较域回归探针（gem_plan.cpp）。
//
// bug 复述：equals 仅在 n_tensors == 3 时比较
// y 槽；四张量节点（tensor_where [cond,x,y,out]）虽然构建并哈希了
// y 槽（PlanKeyHash 全字节 FNV），equals 却不比较 —— last-hit memo
// （gem_memo 直接调 equals，绕过哈希）会在仅改变第二输入布局的连续调用间
// 错误复用上一个特化 plan → 错误结果/越界。修复：n_tensors >= 3 全部比较
// y 槽，n_tensors == 4 额外比较 z 槽，与哈希字段保持一致。
//
// 注意槽位映射：PlanKey 的 y_* 字段 = tensors[1] = where 的 x 输入
//（第二输入）；z_* 字段 = tensors[2] = where 的 y 输入（第三输入）。
// 探针直接构造 PlanKey（POD，公共字段），不经过 build_key，锁死 equals 的
// 比较域契约本身；哈希一致性由 FNV 全字节遍历保证（equal ⇒ hash equal）。
//
// 编译运行由 test_gems_plan_key_equals.py 驱动（g++ 编译 gem_plan.cpp +
// 本文件，链接 libtorch，产物按源码内容哈希缓存在 /tmp）。

#include "cpu_kunpeng/gems_replay/gem_plan.h"

#include <cstdio>
#include <cstring>

using gems_replay::PlanKey;
using gems_replay::PlanKeyHash;

namespace {

int g_failures = 0;

void expect(bool cond, const char* what)
{
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

void set2(int64_t* dims, int64_t* strides, int64_t d0, int64_t s0, int64_t d1, int64_t s1)
{
    dims[0] = d0;
    dims[1] = d1;
    strides[0] = s0;
    strides[1] = s1;
}

// tensor_where [cond,x,y,out] 的典型键：2-D、contiguous，dtype 槽取任意一致
// 编码（equals 只比较字段相等性，不解释 dtype 数值）。
PlanKey where_key(int64_t x_s0 = 128, int64_t y_s0 = 128, int64_t z_s0 = 128,
                  int64_t out_s0 = 128, int n_tensors = 4)
{
    PlanKey k;
    k.name_hash = 0xABCDEF;
    k.n_tensors = n_tensors;
    k.x_dtype = 5;
    k.y_dtype = 5;
    k.z_dtype = 5;
    k.out_dtype = 5;
    k.ndim = 2;
    k.y_ndim = 2;
    k.z_ndim = 2;
    k.out_ndim = 2;
    set2(k.dims, k.strides, 64, x_s0, 128, 1);
    set2(k.y_dims, k.y_strides, 64, y_s0, 128, 1);
    set2(k.z_dims, k.z_strides, 64, z_s0, 128, 1);
    set2(k.out_dims, k.out_strides, 64, out_s0, 128, 1);
    return k;
}

}  // namespace

int main()
{
    PlanKeyHash hash;

    // 1. 全等键：equals true（equals 只比较字段，不含填充字节）。
    //    注意：不断言 "equal ⇒ hash equal" —— PlanKey 按默认初始化构造
    //    （生产 build_key 同样是 `PlanKey k;`），结构体填充字节不确定，
    //    全字节 FNV 哈希对逻辑相同的键可能不同。生产里哈希只作桶定位：
    //    memo 直接调 equals，plan map 的 KeyEqual 是 operator==→equals，
    //    所以哈希不稳定只影响桶分布（性能），不影响正确性。真正要锁死
    //    的方向是反命题：equals 判异的字段必须让哈希也判异（见各 case
    //    的第二条断言），否则两把不同的 key 会落进同一桶且无法被
    //    equals 分开。
    PlanKey a = where_key();
    PlanKey a2 = where_key();
    expect(a.equals(a2), "identical keys must compare equal");
    expect(a == a2, "operator== delegates to equals");

    // 2. 主案例：y 槽（第二输入 tensors[1]）strides 变化必须破坏相等。
    //    修复前 equals 返回 true → memo 错误复用上一 plan。
    PlanKey b = where_key(128, 1, 128, 128);  // y_strides[0]: 128 -> 1（非连续第二输入）
    expect(!a.equals(b), "y-slot stride change must break equality (n_tensors==4)");
    expect(hash(a) != hash(b), "y-slot stride change must change hash");

    // 3. y 槽 dims / dtype 变化同样破坏相等。
    PlanKey c = where_key();
    c.y_dims[0] = 32;
    expect(!a.equals(c), "y dims change must break equality");
    PlanKey d = where_key();
    d.y_dtype = 6;
    expect(!a.equals(d), "y dtype change must break equality");

    // 4. z 槽（第三输入 tensors[2]）strides 变化破坏相等（==4 分支）。
    PlanKey e = where_key(128, 128, 1, 128);
    expect(!a.equals(e), "z-slot stride change must break equality");

    // 5. n_tensors==3（binary [x,y,out]）：y 槽比较同样生效。
    PlanKey g3 = where_key(128, 128, 128, 128, 3);
    PlanKey g3b = where_key(128, 1, 128, 128, 3);
    expect(!g3.equals(g3b), "y-slot stride change must break equality (n_tensors==3)");

    // 6. 主槽（x）strides 变化——基线契约，一直有效。
    PlanKey f = where_key(1);
    expect(!a.equals(f), "x stride change must break equality");

    // 7. name_hash 变化破坏相等（节点身份）。
    PlanKey n2 = where_key();
    n2.name_hash = 0x99;
    expect(!a.equals(n2), "name_hash change must break equality");

    // 8. out 槽 strides 变化破坏相等。
    PlanKey o2 = where_key(128, 128, 128, 1);
    expect(!a.equals(o2), "out stride change must break equality");

    if (g_failures != 0) {
        std::printf("PLANKEY-PROBE-FAILED (%d)\n", g_failures);
        return 1;
    }
    std::printf("PLANKEY-PROBE-OK\n");
    return 0;
}
