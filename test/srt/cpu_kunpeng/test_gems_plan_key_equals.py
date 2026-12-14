# PlanKey::equals 的 y/z 槽比较域回归（gem_plan.cpp，四张量 memo）。
#
# bug 复述：equals 仅在 n_tensors == 3 时比较
# y 槽；四张量节点（tensor_where [cond,x,y,out]）经 last-hit memo（直接调
# equals、绕过哈希）会在仅改变第二输入（tensors[1]）布局的连续调用间错误
# 复用上一个特化 plan → 错误结果/越界。修复后 n_tensors >= 3 全部比较 y 槽，
# ==4 额外比较 z 槽。
#
# PlanKey 是纯 POD 契约（公共字段 + equals + FNV 全字节哈希），其行为与
# torch 无关，因此用 C++ 探针直接锁 equals 比较域：编译 gems_plan_probe.cpp
# + 生产实现 gem_plan.cpp（链接 libtorch/libkupl/libomp/libpython），运行并
# 断言 PLANKEY-PROBE-OK。
#
# 编译器必须与生产构建一致：env-kutacc 设 CXX=毕升 clang++（sgl-kernel 实际
# 构建链）；gcc 10.3.1（/usr/lib64/ccache）仅作回退，系统 /usr/bin/g++ 不在
# 候选内。目标文件与最终二进制按（编译器身份 + 源内容）哈希缓存在 /tmp，
# 源码不变时重跑为秒级。
#
# Run:
#   source ${SGLANG_KUNPENG_KUTACC_ENV}
#   python -m pytest test_gems_plan_key_equals.py -q

import hashlib
import os
import subprocess
import sys

import pytest

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(TEST_DIR, "..", "..", ".."))
CSRC = os.path.join(REPO, "sgl-kernel", "csrc")
GEM_PLAN_CPP = os.path.join(CSRC, "cpu", "cpu_kunpeng", "gems_replay", "gem_plan.cpp")
GEM_PLAN_H = os.path.join(CSRC, "cpu", "cpu_kunpeng", "gems_replay", "gem_plan.h")
PROBE_CPP = os.path.join(TEST_DIR, "gems_plan_probe.cpp")
CACHE_DIR = os.path.join("/tmp", "gems_plan_probe_cache")

SOURCES = [PROBE_CPP, GEM_PLAN_CPP]
REQUIRES = SOURCES + [GEM_PLAN_H]


def _cxx():
    """生产工具链优先：env-kutacc 的 CXX（毕升 clang++），否则 ccache g++。
    返回 (编译器名, 解析后的绝对路径或 None)。"""
    cxx = os.environ.get("CXX")
    if cxx:
        resolved = subprocess.run(["sh", "-c", f"command -v {cxx}"],
                                  capture_output=True, text=True).stdout.strip()
        return cxx, (resolved or None)
    for c in ("/usr/lib64/ccache/g++", "g++"):
        resolved = subprocess.run(["sh", "-c", f"command -v {c}"],
                                  capture_output=True, text=True).stdout.strip()
        if resolved:
            return c, resolved
    return None, None


def _sha(objs):
    h = hashlib.sha256()
    for p in objs:
        h.update(p.encode())
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


@pytest.fixture(scope="module")
def probe_bin():
    cxx, cxxpath = _cxx()
    if cxx is None:
        pytest.skip("no compiler (source ${SGLANG_KUNPENG_KUTACC_ENV} for CXX)")
    for p in REQUIRES:
        if not os.path.isfile(p):
            pytest.skip(f"missing {p}")

    import sysconfig

    import torch.utils.cpp_extension as ce

    pyinc = sysconfig.get_paths()["include"]
    envlib = os.path.abspath(os.path.join(
        os.path.dirname(sys.executable), "..", "lib"))  # libpython/libkupl
    torchlib = ce.library_paths()[0]                  # libtorch*
    inc = [CSRC, os.path.join(CSRC, "cpu"), pyinc] + list(ce.include_paths())

    # libomp 随编译器走：毕升 clang 的 libomp 在 <compiler>/../lib；gcc 用
    # -fopenmp 自带 libgomp，无需额外 -L/-lomp。
    is_clang = "clang" in os.path.basename(cxxpath or cxx)
    cxxdir = os.path.dirname(cxxpath or cxx)
    omplib = os.path.abspath(os.path.join(cxxdir, "..", "lib"))

    os.makedirs(CACHE_DIR, exist_ok=True)
    objfiles = []
    for src in SOURCES:
        key = hashlib.sha256(
            ((cxxpath or cxx) + _sha_key(src) + _sha_key(GEM_PLAN_H)).encode()
        ).hexdigest()[:16]
        obj = os.path.join(CACHE_DIR, f"gp_{key}.o")
        if not (os.path.isfile(obj) and os.access(obj, os.R_OK)):
            cmd = [cxx, "-O0", "-std=c++17", "-fopenmp"] + [f"-I{p}" for p in inc] + \
                  ["-c", src, "-o", obj]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if r.returncode != 0:
                pytest.fail(f"compile failed ({os.path.basename(src)}):\n"
                            f"{r.stdout}\n{r.stderr[-4000:]}")
        objfiles.append(obj)

    link_key = hashlib.sha256(
        ("|".join(objfiles) + (cxxpath or cxx) + str(is_clang)).encode()
    ).hexdigest()[:16]
    binary = os.path.join(CACHE_DIR, f"gp_probe_{link_key}")
    if os.path.isfile(binary) and os.access(binary, os.X_OK):
        return binary

    libs = [f"-L{torchlib}", f"-Wl,-rpath,{torchlib}",
            f"-L{envlib}", f"-Wl,-rpath,{envlib}",
            "-ltorch", "-ltorch_cpu", "-lc10", "-lkupl", "-lpython3.11"]
    if is_clang:
        libs += [f"-L{omplib}", f"-Wl,-rpath,{omplib}", "-lomp"]
    cmd = [cxx] + objfiles + ["-o", binary] + libs
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        pytest.fail(f"probe link failed:\n{r.stdout}\n{r.stderr[-4000:]}")
    return binary


def _sha_key(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_plan_key_equals_y_z_slots(probe_bin):
    r = subprocess.run([probe_bin], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"{r.stdout}\n{r.stderr}"
    assert "PLANKEY-PROBE-OK" in r.stdout
    assert "FAILED" not in r.stdout
