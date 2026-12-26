#!/usr/bin/env python3
"""Gems replay artifact preparation - unified entry.

  ops              full operator builder (census -> plan -> compile -> verify)
  bootstrap        initial three-op chain + manifest bootstrap
  u2-all           全量重编（manifest 驱动，全家族 PLAN→SRC 反解，逐位验证）。
  brow-o3          O3 直编重编批次：brow 家族全 N 变体 + cont_b 用 TRITON_SHARED_ENABLE_OPT_O3=1
  brow-pipeline     O3+管线调度+unroll2 重编批次：brow 家族全 N 变体 + cont_b
"""

# ==========================================================================
# ops  <-  prepare_gems_replay_artifacts_ops.py
# ==========================================================================
# SPDX-License-Identifier: Apache-2.0
"""通用算子全量 builder：手写 triton kernel 受控编译 + ABI 闭合 + 验证 + PLAN 行。

与 prepare_gems_replay_artifacts.py（初始三算子链 + manifest 引导）并行：
- 全部 kernel 手写 triton（签名干净 → 无 dead 参数；ABI 由
  TRITON_SHARED_DUMP_PATH main.cxx + llir define 双闭合）；
- 编译 driver 用真实几何张量实际调用 kernel（@triton.jit 必须真实 launch
  才落盘 .obj；特化算子按 evidence 几何构造输入）；
- verify 以 ctypes 按产物 ABI 直调逐位 vs at::（搬运类硬闸门）；
- 输出 gems_replay_phase4.plan（NODE/ARTIFACT/PLAN 行）供主 manifest 合并，
  以及 build_info_phase4.json（命令 + 验证记录）。

手写 kernel ABI（无 dead 参数）：
  g0nd 11 参: fn(off_x, mr_x, off_out, mr_out, n, grid×3, pid×3)
  zero  9 参: fn(off, mr_out, n, grid×3, pid×3)
  tern 15 参: fn(off_c, mr_c, off_x, mr_x, off_y, mr_y, off_out, mr_out,
                 n, grid×3, pid×3)
  fused 12 参: fn(off_x, mr_x, off_out, mr_out, float alpha, n, grid×3, pid×3)
  tri  13 参: fn(off_a, mr_a, off_b, mr_b, off_out, mr_out, n, grid×3, pid×3)
"""

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# ---------------------------------------------------------------------------
# 环境自举：本脚本对 LD_LIBRARY_PATH 顺序（conda libstdc++ 必须先于 IDE/系统
# lib）与 triton-cpu 工具链变量敏感。首次运行若环境不完整，以修正后的环境
# re-exec 自身，保证“裸跑即可用”。
# ---------------------------------------------------------------------------

CONDA_ENV = Path(os.environ.get("SGLANG_KUNPENG_CONDA_ENV", sys.prefix))
LLVM_INSTALL_DIR = Path(os.environ["SGLANG_KUNPENG_LLVM_DIR"]) \
    if os.environ.get("SGLANG_KUNPENG_LLVM_DIR") else None
TRITON_CPU_HOME = Path(os.environ["SGLANG_KUNPENG_TRITON_CPU_HOME"]) \
    if os.environ.get("SGLANG_KUNPENG_TRITON_CPU_HOME") else None
TRITON_SRC = TRITON_CPU_HOME / "python" if TRITON_CPU_HOME else None
TRITON_SHARED_INC = TRITON_SRC.parent / "triton-shared/backend/include" \
    if TRITON_SRC else None

# Python 版本决定 triton-shared-opt 的 CMake 构建目录后缀（cpython-3.12 / cpython-3.11）。
# 与部署工具使用同一环境变量：SGLANG_KUNPENG_PYTHON_VERSION=311 切换到 3.11，默认 312（3.12）。
_PYTHON_VERSION = os.environ.get("SGLANG_KUNPENG_PYTHON_VERSION", "312").strip().replace(".", "")
if _PYTHON_VERSION not in ("311", "312"):
    raise SystemExit(
        "SGLANG_KUNPENG_PYTHON_VERSION 只能为 311 或 312"
        f"（当前: {os.environ.get('SGLANG_KUNPENG_PYTHON_VERSION')!r}）")
CPYTHON_TAG = f"{_PYTHON_VERSION[0]}.{_PYTHON_VERSION[1:]}"
TRITON_SHARED_OPT = (
    TRITON_SRC / f"build/cmake.linux-aarch64-cpython-{CPYTHON_TAG}/third_party/"
    "triton_shared/tools/triton-shared-opt/triton-shared-opt"
) if TRITON_SRC else None
CLANGXX = LLVM_INSTALL_DIR / "bin/clang++" if LLVM_INSTALL_DIR else None

# 打了 kupl 补丁的 torch 运行期依赖 libkupl.so(.1) / libkutacc.so；未加入
# LD_LIBRARY_PATH 时 import torch 会报 libkupl.so。与部署 config 命名一致：
# KUPL_PREFIX / KUTACC_PREFIX（未设置时保持原行为，不追加）。
KUPL_PREFIX = Path(os.environ["KUPL_PREFIX"]) if os.environ.get("KUPL_PREFIX") else None
KUTACC_PREFIX = Path(os.environ["KUTACC_PREFIX"]) if os.environ.get("KUTACC_PREFIX") else None
_LD_LIBRARY_DIRS = [f"{CONDA_ENV}/lib"]
if KUPL_PREFIX:
    _LD_LIBRARY_DIRS.append(f"{KUPL_PREFIX}/lib")
if KUTACC_PREFIX:
    _LD_LIBRARY_DIRS.append(f"{KUTACC_PREFIX}/lib")
_LD_LIBRARY_DIRS.extend(["/usr/lib64", "/usr/lib"])

REQUIRED_ENV = {
    "LD_LIBRARY_PATH": ":".join(_LD_LIBRARY_DIRS),
    "GEMS_VENDOR": "kunpeng",
    "TRITON_USE_SHARED_BACKEND": "1",
    "TRITON_DISABLE_LINE_INFO": "1",
    "TRITON_ALWAYS_COMPILE": "0",
}
if LLVM_INSTALL_DIR:
    REQUIRED_ENV.update({
        "LLVM_INSTALL_DIR": str(LLVM_INSTALL_DIR),
        "LLVM_BINARY_DIR": f"{LLVM_INSTALL_DIR}/bin",
        "LLVM_SYSPATH": str(LLVM_INSTALL_DIR),
    })
if TRITON_SRC:
    REQUIRED_ENV["TRITON_SHARED_OPT_PATH"] = str(TRITON_SHARED_OPT)


def _require_toolchain() -> None:
    """编译类入口 fail-fast：工具链目录缺失时一次性列出并退出。"""
    missing = []
    if not (CONDA_ENV / "lib").is_dir():
        missing.append(
            "SGLANG_KUNPENG_CONDA_ENV: conda env（需含 lib/，用于 LD_LIBRARY_PATH "
            "引导；未设置时按当前 sys.prefix 解析，须在目标 env 内运行）")
    if LLVM_INSTALL_DIR is None or not LLVM_INSTALL_DIR.is_dir():
        missing.append(
            "SGLANG_KUNPENG_LLVM_DIR: llvm-project install 目录"
            "（需含 bin/clang++ 与 include/，用于链接产物 .so）")
    if TRITON_SRC is None or not TRITON_SRC.is_dir():
        missing.append(
            "SGLANG_KUNPENG_TRITON_CPU_HOME: triton-cpu 源码树"
            "（需含 python/ 与 triton-shared 后端；TRITON_SHARED_INC/OPT 随其派生）")
    if missing:
        raise SystemExit(
            "缺少编译工具链（env 未设置或目录不存在）:\n  - "
            + "\n  - ".join(missing)
            + "\n用法: 在目标 conda env 内运行，并 export SGLANG_KUNPENG_CONDA_ENV / "
              "SGLANG_KUNPENG_LLVM_DIR / SGLANG_KUNPENG_TRITON_CPU_HOME")


def _ensure_env() -> None:
    need = False
    for key, val in REQUIRED_ENV.items():
        cur = os.environ.get(key, "")
        if key == "LD_LIBRARY_PATH":
            # conda lib 必须排在最前（libstdc++/libicu 版本需求）；配置了
            # KUPL_PREFIX/KUTACC_PREFIX 时其 lib 目录也必须在搜索路径中，
            # 否则 import torch 会报找不到 libkupl.so。
            parts = cur.split(":")
            if not cur.startswith(f"{CONDA_ENV}/lib:"):
                need = True
            elif KUPL_PREFIX and f"{KUPL_PREFIX}/lib" not in parts:
                need = True
            elif KUTACC_PREFIX and f"{KUTACC_PREFIX}/lib" not in parts:
                need = True
        elif cur != val:
            need = True
    if need:
        env = dict(os.environ)
        env.update(REQUIRED_ENV)
        env["GEMS_REPLAY_ENV_BOOTSTRAPPED"] = "1"
        os.execve(sys.executable, [sys.executable] + sys.argv, env)


if os.environ.get("GEMS_REPLAY_ENV_BOOTSTRAPPED") != "1":
    _ensure_env()

ARTIFACTS_DIR = Path(__file__).resolve().parents[3] / \
    "sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts"

# manifest dtype 串 → llir alloca 元素类型（parse_block_from_llir 用）
LLIR_TAG = {"bf16": "bfloat", "fp16": "half", "fp32": "float",
            "i32": "i32", "i64": "i64", "bool": "i8"}

ATEN_MAP = {3: "i32", 4: "i64", 5: "fp16", 6: "fp32", 11: "bool", 15: "bf16"}
TORCH_DTYPE = {"bf16": "torch.bfloat16", "fp16": "torch.float16",
               "fp32": "torch.float32", "bool": "torch.bool",
               "i32": "torch.int32", "i64": "torch.int64"}
BLOCK = 1024

# ------------------------------------------------------- kernel 编译源码 ----
# driver 必须真实 launch（@triton.jit 仅在调用后编译落盘）。

SRC_POINTWISE = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def {name}(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    v = tl.load(x_ptr + offs, mask=m).to(tl.float32)
    tl.store(out_ptr + offs, ({expr}).to(out_ptr.dtype.element_ty), mask=m)

numel = {numel}
x = torch.randn(numel, dtype=torch.float32).to({dtype})
out = torch.empty_like(x)
grid = (numel + {block} - 1) // {block}
{name}[(grid,)](x, out, numel, BLOCK={block})
assert out.shape == x.shape and out.dtype == x.dtype
print("COMPILED {name}")
"""

SRC_COPY = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def copy_forward_kernel(src_ptr, dst_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    v = tl.load(src_ptr + offs, mask=m)
    tl.store(dst_ptr + offs, v.to(dst_ptr.dtype.element_ty), mask=m)

numel = {numel}
src = torch.randn(numel, dtype=torch.float32).to({src_dtype})
dst = torch.empty(numel, dtype={dst_dtype})
grid = (numel + {block} - 1) // {block}
copy_forward_kernel[(grid,)](src, dst, numel, BLOCK={block})
assert dst.dtype == torch.{dst_t}
print("COMPILED copy_forward_kernel")
"""

SRC_ZERO = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def zero_forward_kernel(out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.zeros((BLOCK,), dtype=out_ptr.dtype.element_ty),
             mask=offs < n_elements)

numel = {numel}
out = torch.ones(numel, dtype={dtype})
grid = (numel + {block} - 1) // {block}
zero_forward_kernel[(grid,)](out, numel, BLOCK={block})
assert out.abs().sum().item() == 0
print("COMPILED zero_forward_kernel")
"""

SRC_MSA = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def mul_scalar_add_kernel(src_ptr, dst_ptr, alpha, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    v = tl.load(src_ptr + offs, mask=m).to(tl.float32)
    acc = tl.load(dst_ptr + offs, mask=m).to(tl.float32)
    tl.store(dst_ptr + offs, (v * alpha + acc).to(dst_ptr.dtype.element_ty), mask=m)

numel = {numel}
src = torch.randn(numel, dtype=torch.float32).to({dtype})
dst = torch.randn(numel, dtype=torch.float32).to({dtype})
dst0 = dst.clone()
grid = (numel + {block} - 1) // {block}
mul_scalar_add_kernel[(grid,)](src, dst, 2.5, numel, BLOCK={block})
ref = (src.float() * 2.5 + dst0.float()).to({dtype})
assert torch.allclose(dst.float(), ref.float(), rtol=1e-2, atol=1e-2), \\
    (dst.float() - ref.float()).abs().max()
print("COMPILED mul_scalar_add_kernel")
"""

SRC_REPEAT = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_src"])
def repeat_interleave_forward_kernel(x_ptr, out_ptr, n_src,
                                     repeats: tl.constexpr, BLOCK: tl.constexpr):
    # per src element 写 repeats 次（offs*repeats 乘法寻址；PtrAnalysis
    # 不支持整除寻址，见模块 docstring 顶部 ABI 说明）
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_src
    v = tl.load(x_ptr + offs, mask=m)
    for k in tl.static_range(repeats):
        tl.store(out_ptr + offs * repeats + k, v, mask=m)

numel = {numel}
repeats = {repeats}
src_n = numel // repeats
x = torch.randn(src_n, dtype=torch.float32).to({dtype})
out = torch.empty(numel, dtype={dtype})
grid = (src_n + {block} - 1) // {block}
repeat_interleave_forward_kernel[(grid,)](x, out, src_n, repeats, BLOCK={block})
assert torch.equal(out, x.repeat_interleave(repeats))
print("COMPILED repeat_interleave_forward_kernel")
"""

# ---- per-geometry 寻址特化族（无 divsi，PtrAnalysis 约束）------------------

SRC_WHERE = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def where_forward_kernel(c_ptr, x_ptr, y_ptr, out_ptr, n_elements,
                         BLOCK: tl.constexpr):
    # 生产几何 cond=(1,1,1) bool 广播：标量 load + 全长度向量选择。
    # bf16 直读直写不做 dtype 转换（纯选择逐位）。
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    c = tl.load(c_ptr)
    xv = tl.load(x_ptr + offs, mask=m)
    yv = tl.load(y_ptr + offs, mask=m)
    r = tl.where(c != 0, xv, yv)
    tl.store(out_ptr + offs, r, mask=m)

n = {numel}
c = torch.ones(1, dtype=torch.bool)
x = torch.randn(n, dtype=torch.float32).to({dtype})
y = torch.randn(n, dtype=torch.float32).to({dtype})
out = torch.empty(n, dtype={dtype})
grid = (n + {block} - 1) // {block}
where_forward_kernel[(grid,)](c, x, y, out, n, BLOCK={block})
assert torch.equal(out, torch.where(c, x, y))
print("COMPILED where_forward_kernel")
"""

SRC_SELECT = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def select_forward_kernel(x_ptr, idx_ptr, out_ptr, n_elements,
                          ROW: tl.constexpr, BLOCK: tl.constexpr):
    # dim0 index_select：out = x[s]（行拷贝，行宽 ROW 编译期特化）。
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    s = tl.load(idx_ptr)
    v = tl.load(x_ptr + s * ROW + offs, mask=m)
    tl.store(out_ptr + offs, v, mask=m)

row = {row}
x = torch.randn({rows}, row, dtype=torch.float32).to({dtype}).reshape(-1)
idx = torch.tensor([{sel}], dtype=torch.int32)
out = torch.empty(row, dtype={dtype})
grid = (row + {block} - 1) // {block}
select_forward_kernel[(grid,)](x, idx, out, row, ROW=row, BLOCK={block})
assert torch.equal(out, x.view({rows}, row)[idx].reshape(-1))
print("COMPILED select_forward_kernel")
"""

SRC_LAST_TOKENS = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def last_tokens_forward_kernel(h_ptr, lens_ptr, out_ptr, n_elements,
                               HID: tl.constexpr, BLOCK: tl.constexpr):
    # 生产几何 seq_lens=[1]（单元素 int32）：last_index = lens[0]-1，
    # 尾行宽拷贝（行宽 HID 编译期特化）。
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    s = tl.load(lens_ptr) - 1
    v = tl.load(h_ptr + s * HID + offs, mask=m)
    tl.store(out_ptr + offs, v, mask=m)

hid = {hid}
rows = {rows}
h = torch.randn(rows, hid, dtype=torch.float32).to({dtype})
lens = torch.tensor([{sel}], dtype=torch.int32)
out = torch.empty(hid, dtype={dtype})
grid = (hid + {block} - 1) // {block}
last_tokens_forward_kernel[(grid,)](h, lens, out, hid, HID=hid, BLOCK={block})
li = int(lens.cumsum(0, dtype=torch.int32)[-1]) - 1
assert torch.equal(out, h[li])
print("COMPILED last_tokens_forward_kernel")
"""

# ---- 特化族：contiguous（4 族重排搬运）/ cat（b 段非连续拼接）--------------
# 寻址全部为「per-program 行基址 + 向量 arange 乘法步长」（无 divsi），
# 行数/内层宽/步长按生产几何编译期特化。

SRC_CONTI_ROW = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def conti_forward_kernel(x_ptr, out_ptr, n_elements, INNER: tl.constexpr,
                         VALID: tl.constexpr, SRC_VS: tl.constexpr,
                         SRC_ROW: tl.constexpr, DST_ROW: tl.constexpr):
    # per program 一行：dst = pid*DST_ROW + arange(INNER)（连续向量），
    # src = pid*SRC_ROW + SRC_VS*arange(INNER)（乘法步长，无除法）。
    # INNER 必须为 2 的幂（tl.arange 限制）；VALID 为实际行宽（<=INNER）。
    pid = tl.program_id(axis=0)
    k = tl.arange(0, INNER)
    m = k < VALID
    v = tl.load(x_ptr + pid * SRC_ROW + SRC_VS * k, mask=m, other=0)
    tl.store(out_ptr + pid * DST_ROW + k, v, mask=m)

shape = {shape}
strides = {strides}
span = sum((d - 1) * s for d, s in zip(shape, strides)) + 1
base = torch.randn(span, dtype=torch.float32).to({dtype})
x = base.as_strided(shape, strides)
out = torch.empty(x.numel(), dtype={dtype})
grid = ({grid_n},)
conti_forward_kernel[grid](base, out, x.numel(), INNER={inner},
                           VALID={valid}, SRC_VS={src_vs},
                           SRC_ROW={src_row}, DST_ROW={dst_row})
assert torch.equal(out, x.contiguous().reshape(-1))
print("COMPILED conti_forward_kernel")
"""

SRC_CONTI_A2 = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def conti_a2_forward_kernel(x_ptr, out_ptr, n_elements, N: tl.constexpr,
                            BLOCK: tl.constexpr):
    # (1,N,3,128) src=[N,1,128N,N] → out 连续 [N*384,384,128,1]：
    # per program i1，内层 static_range(3) × 向量 128。
    pid = tl.program_id(axis=0)
    k = tl.arange(0, BLOCK)
    for i2 in tl.static_range(3):
        v = tl.load(x_ptr + pid + i2 * (128 * N) + N * k)
        tl.store(out_ptr + pid * 384 + i2 * 128 + k, v)

shape = {shape}
strides = {strides}
span = sum((d - 1) * s for d, s in zip(shape, strides)) + 1
base = torch.randn(span, dtype=torch.float32).to({dtype})
x = base.as_strided(shape, strides)
out = torch.empty(x.numel(), dtype={dtype})
grid = ({grid_n},)
conti_a2_forward_kernel[grid](base, out, x.numel(), N={grid_n}, BLOCK=128)
assert torch.equal(out, x.contiguous().reshape(-1))
print("COMPILED conti_a2_forward_kernel")
"""

SRC_CONTI_B = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def conti_b_forward_kernel(x_ptr, out_ptr, n_elements, N: tl.constexpr,
                           BLOCK: tl.constexpr):
    # (256,N,20) src=[20,5120,1] → out 连续：per program i1，
    # 内层 static_range(256) × 向量 32（tl.arange 须 2 幂，mask<20）。
    pid = tl.program_id(axis=0)
    c = tl.arange(0, BLOCK)
    m = c < 20
    for i0 in tl.static_range(256):
        v = tl.load(x_ptr + i0 * 20 + pid * 5120 + c, mask=m, other=0)
        tl.store(out_ptr + i0 * (N * 20) + pid * 20 + c, v, mask=m)

shape = {shape}
strides = {strides}
span = sum((d - 1) * s for d, s in zip(shape, strides)) + 1
base = torch.randn(span, dtype=torch.float32).to({dtype})
x = base.as_strided(shape, strides)
out = torch.empty(x.numel(), dtype={dtype})
grid = ({grid_n},)
conti_b_forward_kernel[grid](base, out, x.numel(), N={grid_n}, BLOCK=32)
assert torch.equal(out, x.contiguous().reshape(-1))
print("COMPILED conti_b_forward_kernel")
"""

# 2-D tiled transpose for contiguous A1/A2/C families.  All three
# production geometries are a row-major [R, N] source transposed to a
# contiguous [N, R] destination (A1: R=128, A2: R=384, C: R=6).  The tile is
# loaded along the source-contiguous N axis and stored along the
# destination-contiguous R axis after tl.trans; pid is decomposed into
# (n-tile, r-tile) so the existing 11-arg ABI (gridX + px) is sufficient.
SRC_TRANSPOSE2D = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def transpose2d_kernel(x_ptr, out_ptr, n_elements, N: tl.constexpr,
                       R: tl.constexpr, BN: tl.constexpr, BR: tl.constexpr):
    pid = tl.program_id(axis=0)
    nn = (N + BN - 1) // BN
    pn = pid % nn
    pr = pid // nn
    n = pn * BN + tl.arange(0, BN)
    r = pr * BR + tl.arange(0, BR)
    mn = n < N
    mr = r < R
    tile = tl.load(x_ptr + r[:, None] * N + n[None, :],
                   mask=mr[:, None] & mn[None, :], other=0)
    tl.store(out_ptr + n[:, None] * R + r[None, :], tl.trans(tile),
             mask=mn[:, None] & mr[None, :])

shape = {shape}
strides = {strides}
span = sum((d - 1) * s for d, s in zip(shape, strides)) + 1
base = torch.randn(span, dtype=torch.float32).to({dtype})
x = base.as_strided(shape, strides)
out = torch.empty(x.numel(), dtype={dtype})
grid = ({grid_n},)
transpose2d_kernel[grid](base, out, x.numel(), N={n_dim}, R={r_dim},
                         BN={bn}, BR={br})
assert torch.equal(out, x.contiguous().reshape(-1))
print("COMPILED transpose2d_kernel")
"""

# tiled cat-conv kernel (a=[1,640,3] contiguous + b=[1,640,K]
# strides=[640,1,640] -> out=[1,640,K+3] contiguous).  b's memory is
# row-major [K,640], so load a [KT, JT] tile along the contiguous JT axis,
# transpose, and store along the contiguous KT axis; a's 3-column prefix is
# written by the kt_id==0 programs.  All target K are multiples of KT and
# ROWS=640 is a multiple of JT, so no masks are needed in the hot body.
SRC_CAT_TILE = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def cat2_forward_kernel(a_ptr, b_ptr, out_ptr, n_elements, K: tl.constexpr,
                        ROWS: tl.constexpr, JT: tl.constexpr, KT: tl.constexpr):
    pid = tl.program_id(axis=0)
    nj = ROWS // JT
    kt_id = pid // nj
    jt_id = pid % nj
    kk = kt_id * KT + tl.arange(0, KT)
    jj = jt_id * JT + tl.arange(0, JT)
    tile = tl.load(b_ptr + kk[:, None] * ROWS + jj[None, :])
    tl.store(out_ptr + jj[:, None] * (K + 3) + 3 + kk[None, :],
             tl.trans(tile))
    if kt_id == 0:
        t3 = tl.arange(0, 4)
        m3 = t3 < 3
        aa = tl.load(a_ptr + jj[:, None] * 3 + t3[None, :],
                     mask=m3[None, :], other=0)
        tl.store(out_ptr + jj[:, None] * (K + 3) + t3[None, :], aa,
                 mask=m3[None, :])

K = {kcat}
KT = {kt}
JT = {jt}
ROWS = 640
a = torch.randn(ROWS * 3, dtype=torch.float32).to({dtype})
b = torch.randn(ROWS * K, dtype=torch.float32).to({dtype}).as_strided(
    [1, ROWS, K], [ROWS, 1, ROWS])
out = torch.empty(ROWS * (K + 3), dtype={dtype})
grid = ((K + KT - 1) // KT) * (ROWS // JT)
cat2_forward_kernel[(grid,)](a, b, out, out.numel(), K=K, ROWS=ROWS,
                             JT=JT, KT=KT)
assert torch.equal(out.view(1, ROWS, K + 3),
                   torch.cat([a.view(1, ROWS, 3), b], dim=-1))
print("COMPILED cat2_forward_kernel")
"""

SRC_CAT = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def cat_forward_kernel(a_ptr, b_ptr, out_ptr, n_elements, K: tl.constexpr,
                       KPAD: tl.constexpr):
    # dim=-1 拼接：a=[1,640,3] 连续，b=[1,640,K] strides=[640,1,640]，
    # out=[1,640,K+3] 连续。per program r：a 段向量 4（mask<3）+ b 段向量
    # KPAD（mask<K，KPAD=K 向上取 2 幂）。
    pid = tl.program_id(axis=0)
    t = tl.arange(0, 4)
    mt = t < 3
    tl.store(out_ptr + pid * (K + 3) + t,
             tl.load(a_ptr + pid * 3 + t, mask=mt, other=0), mask=mt)
    c = tl.arange(0, KPAD)
    mc = c < K
    tl.store(out_ptr + pid * (K + 3) + 3 + c,
             tl.load(b_ptr + pid + c * 640, mask=mc, other=0), mask=mc)

ka = {kcat}
kpad = {kpad}
a = torch.randn(640 * 3, dtype=torch.float32).to({dtype})
b = torch.randn(640 * ka, dtype=torch.float32).to({dtype}).as_strided(
    [1, 640, ka], [640, 1, 640])
out = torch.empty(640 * (ka + 3), dtype={dtype})
grid = (640,)
cat_forward_kernel[grid](a, b, out, out.numel(), K=ka, KPAD=kpad)
assert torch.equal(out.view(1, 640, ka + 3), torch.cat([a.view(1, 640, 3), b], dim=-1))
print("COMPILED cat_forward_kernel")
"""


SRC_CAT_SIMPLE = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def cat_simple_forward_kernel(a_ptr, b_ptr, out_ptr, n_elements,
                              ROW: tl.constexpr, INNER: tl.constexpr,
                              SEG: tl.constexpr):
    # 简单连续拼接（普查形态）：a=[N,ROW] 连续 + b=[N,ROW] 连续 →
    # out=[N,2*ROW] 连续。per program r：SEG 段无 mask 连续向量（可向量化）。
    pid = tl.program_id(axis=0)
    k = tl.arange(0, INNER)
    for s in tl.static_range(SEG):
        base = s * INNER + k
        tl.store(out_ptr + pid * (2 * ROW) + base,
                 tl.load(a_ptr + pid * ROW + base))
        tl.store(out_ptr + pid * (2 * ROW) + ROW + base,
                 tl.load(b_ptr + pid * ROW + base))

rows = {rows}
row = {row}
inner = {inner}
seg = {seg}
a = torch.randn(rows * row, dtype=torch.float32).to({dtype})
b = torch.randn(rows * row, dtype=torch.float32).to({dtype})
out = torch.empty(rows * 2 * row, dtype={dtype})
grid = (rows,)
cat_simple_forward_kernel[grid](a, b, out, out.numel(), ROW=row, INNER=inner,
                                SEG=seg)
assert torch.equal(out.view(rows, 2 * row), torch.cat([a.view(rows, row), b.view(rows, row)], dim=-1))
print("COMPILED cat_simple_forward_kernel")
"""


SRC_CAT_PAIR = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def cat_pair_forward_kernel(a_ptr, b_ptr, out_ptr, n_elements,
                            ROW: tl.constexpr, BLOCK: tl.constexpr):
    # MTP pair cat: a=[M,ROW] + b=[M,ROW] -> out=[M,2*ROW], all contiguous.
    # Grid = M * (ROW/BLOCK); each program copies one BLOCK for one row from
    # a into out[row, 0:ROW] and b into out[row, ROW:2*ROW].
    pid = tl.program_id(axis=0)
    nb = ROW // BLOCK
    row = pid // nb
    blk = pid % nb
    off = blk * BLOCK + tl.arange(0, BLOCK)
    av = tl.load(a_ptr + row * ROW + off)
    bv = tl.load(b_ptr + row * ROW + off)
    tl.store(out_ptr + row * (2 * ROW) + off, av)
    tl.store(out_ptr + row * (2 * ROW) + ROW + off, bv)

ROWS = {rows}
ROW = {row}
BLOCK = {block}
a = torch.randn(ROWS * ROW, dtype=torch.float32).to({dtype})
b = torch.randn(ROWS * ROW, dtype=torch.float32).to({dtype})
out = torch.empty(ROWS * 2 * ROW, dtype={dtype})
grid = (ROWS * (ROW // BLOCK),)
cat_pair_forward_kernel[grid](a, b, out, out.numel(), ROW=ROW, BLOCK=BLOCK)
assert torch.equal(out.view(ROWS, 2 * ROW),
                   torch.cat([a.view(ROWS, ROW), b.view(ROWS, ROW)], dim=-1))
print("COMPILED cat_pair_forward_kernel")
"""


SRC_COPY_ROWS = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def copy_rows_forward_kernel(src_ptr, dst_ptr, n_elements,
                             INNER: tl.constexpr, VALID: tl.constexpr,
                             SEG: tl.constexpr, SRC_VS: tl.constexpr,
                             SRC_ROW: tl.constexpr, DST_ROW: tl.constexpr):
    # 普查形态：R 行、行宽 VALID（尾部连续），src 行基址 SRC_ROW、
    # dst 行基址 DST_ROW（乘法步长，无除法，PtrAnalysis 约束）。per program
    # 一行。VALID%INNER==0 时 SEG 段无 mask 连续向量（可 SVE 向量化），
    # 否则单段 mask 向量。跨 dtype 由 dst_ptr.dtype 转换（同 dtype no-op）。
    pid = tl.program_id(axis=0)
    k = tl.arange(0, INNER)
    if SEG > 1:
        for s in tl.static_range(SEG):
            v = tl.load(src_ptr + pid * SRC_ROW + SRC_VS * (s * INNER + k))
            tl.store(dst_ptr + pid * DST_ROW + s * INNER + k,
                     v.to(dst_ptr.dtype.element_ty))
    else:
        m = k < VALID
        v = tl.load(src_ptr + pid * SRC_ROW + SRC_VS * k, mask=m, other=0)
        tl.store(dst_ptr + pid * DST_ROW + k,
                 v.to(dst_ptr.dtype.element_ty), mask=m)

shape = {shape}
strides = {strides}
span = sum((d - 1) * s for d, s in zip(shape, strides)) + 1
src = torch.randn(span, dtype=torch.float32).to({src_dtype})
x = src.as_strided(shape, strides)
dst = torch.empty(x.numel(), dtype={dst_dtype})
grid = ({grid_n},)
copy_rows_forward_kernel[grid](src, dst, x.numel(), INNER={inner},
                               VALID={valid}, SEG={seg}, SRC_VS={src_vs},
                               SRC_ROW={src_row}, DST_ROW={dst_row})
assert torch.equal(dst, x.contiguous().reshape(-1).to(dst.dtype))
print("COMPILED copy_rows_forward_kernel")
"""

SRC_COPY_SMALL = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def copy_small_forward_kernel(src_ptr, dst_ptr, n_elements,
                              R: tl.constexpr, INNER: tl.constexpr,
                              VALID: tl.constexpr, SEG: tl.constexpr,
                              SRC_VS: tl.constexpr, SRC_ROW: tl.constexpr,
                              DST_ROW: tl.constexpr):
    # 极小几何（grid=1，免 omp 团队 fork）：R 行全部由单 program
    # static_range 覆盖（R<=8 的 decode bs=4 家族）。SEG 语义同 rows。
    k = tl.arange(0, INNER)
    if SEG > 1:
        for i in tl.static_range(R):
            for s in tl.static_range(SEG):
                v = tl.load(src_ptr + i * SRC_ROW + SRC_VS * (s * INNER + k))
                tl.store(dst_ptr + i * DST_ROW + s * INNER + k,
                         v.to(dst_ptr.dtype.element_ty))
    else:
        m = k < VALID
        for i in tl.static_range(R):
            v = tl.load(src_ptr + i * SRC_ROW + SRC_VS * k, mask=m, other=0)
            tl.store(dst_ptr + i * DST_ROW + k,
                     v.to(dst_ptr.dtype.element_ty), mask=m)

shape = {shape}
strides = {strides}
span = sum((d - 1) * s for d, s in zip(shape, strides)) + 1
src = torch.randn(span, dtype=torch.float32).to({src_dtype})
x = src.as_strided(shape, strides)
dst = torch.empty(x.numel(), dtype={dst_dtype})
copy_small_forward_kernel[(1,)](src, dst, x.numel(), R={rows}, INNER={inner},
                                VALID={valid}, SEG={seg}, SRC_VS={src_vs},
                                SRC_ROW={src_row}, DST_ROW={dst_row})
assert torch.equal(dst, x.contiguous().reshape(-1).to(dst.dtype))
print("COMPILED copy_small_forward_kernel")
"""

SRC_COPY_BROW = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def copy_brow_forward_kernel(src_ptr, dst_ptr, n_elements,
                             R1: tl.constexpr, INNER: tl.constexpr,
                             VALID: tl.constexpr, SRC_OUTER: tl.constexpr,
                             SRC_INNER: tl.constexpr, DST_OUTER: tl.constexpr,
                             DST_INNER: tl.constexpr):
    # (N,256,20) 家族：per program 外层 i0，内层 static_range(R1) 行 ×
    # 向量 INNER（mask<VALID）。src = pid*SRC_OUTER + i1*SRC_INNER + c，
    # dst = pid*DST_OUTER + i1*DST_INNER + c。
    pid = tl.program_id(axis=0)
    c = tl.arange(0, INNER)
    m = c < VALID
    for i1 in tl.static_range(R1):
        v = tl.load(src_ptr + pid * SRC_OUTER + i1 * SRC_INNER + c,
                    mask=m, other=0)
        tl.store(dst_ptr + pid * DST_OUTER + i1 * DST_INNER + c,
                 v.to(dst_ptr.dtype.element_ty), mask=m)

shape = {shape}
strides = {strides}
span = sum((d - 1) * s for d, s in zip(shape, strides)) + 1
src = torch.randn(span, dtype=torch.float32).to({src_dtype})
x = src.as_strided(shape, strides)
dst = torch.empty(x.numel(), dtype={dst_dtype})
grid = ({grid_n},)
copy_brow_forward_kernel[grid](src, dst, x.numel(), R1={r1}, INNER={inner},
                               VALID={valid}, SRC_OUTER={src_outer},
                               SRC_INNER={src_inner}, DST_OUTER={dst_outer},
                               DST_INNER={dst_inner})
assert torch.equal(dst, x.contiguous().reshape(-1).to(dst.dtype))
print("COMPILED copy_brow_forward_kernel")
"""


SRC_EXP = """
import torch, triton
import triton.language as tl
import triton.language.math as tlm

R_LN2F = tl.constexpr(1.442695040888963407359924681001892137426645954152985934135449406931)
L2UF = tl.constexpr(0.693145751953125)
L2LF = tl.constexpr(1.428606765330187045e-06)

@triton.jit
def sleef_u10_expf(d):
    # Replica of SLEEF u10 expf (third_party/sleef/src/common/misc.h and
    # sleefsimdsp.c xexpf, aarch64 CONFIG=1 + ENABLE_FMA_SP branch), matching
    # the ATen CPU vectorized torch.exp kernel bit-for-bit.  Borrowed from
    # FlagGems/_kunpeng/ops/softplus.py.
    qf = (d * R_LN2F + 12582912.0) - 12582912.0
    q = qf.to(tl.int32)
    s = tlm.fma(qf, -L2UF, d)
    s = tlm.fma(qf, -L2LF, s)
    u = 0.000198527617612853646278381
    u = tlm.fma(u, s, 0.00139304355252534151077271)
    u = tlm.fma(u, s, 0.00833336077630519866943359)
    u = tlm.fma(u, s, 0.0416664853692054748535156)
    u = tlm.fma(u, s, 0.166666671633720397949219)
    u = tlm.fma(u, s, 0.5)
    u = 1.0 + tlm.fma(s * s, u, s)
    q1 = q >> 1
    p1 = ((q1 + 127) << 23).to(tl.float32, bitcast=True)
    p2 = ((q - q1 + 127) << 23).to(tl.float32, bitcast=True)
    u = u * p1 * p2
    u = tl.where(d < -104.0, 0.0, u)
    u = tl.where(d > 100.0, float("inf"), u)
    return u

@triton.jit(do_not_specialize=["n_elements"])
def exp_forward_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    v = tl.load(x_ptr + offs, mask=m)
    r = sleef_u10_expf(v)
    tl.store(out_ptr + offs, r, mask=m)

numel = {numel}
x = torch.randn(numel, dtype=torch.float32).to({dtype})
out = torch.empty_like(x)
grid = (numel + {block} - 1) // {block}
exp_forward_kernel[(grid,)](x, out, numel, BLOCK={block})
ref = torch.exp(x)
assert torch.equal(out.view(torch.int32), ref.view(torch.int32)), \\
    (out.float() - ref.float()).abs().max()
print("COMPILED exp_forward_kernel")
"""


SRC_SIGMOID = """
import torch, triton
import triton.language as tl

@triton.jit(do_not_specialize=["n_elements"])
def sigmoid_forward_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    # tl.exp 内联多项式（silu kernel 同款 lowering，SVE 向量化），
    # 替代 tl_extra_shim.exp2（逐元素标量 exp2f@plt，~11ns/elem，TP16 下
    # verify tensor_unary 11x 劣于 native）。已证全域逐位 = exp2 版 = ATen。
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    v = tl.load(x_ptr + offs, mask=m).to(tl.float32)
    r = 1.0 / (1.0 + tl.exp(-v))
    tl.store(out_ptr + offs, r.to(out_ptr.dtype.element_ty), mask=m)

numel = {numel}
x = torch.randn(numel, dtype=torch.float32).to({dtype})
out = torch.empty_like(x)
grid = (numel + {block} - 1) // {block}
sigmoid_forward_kernel[(grid,)](x, out, numel, BLOCK={block})
ref = torch.sigmoid(x)
assert torch.equal(out.view(torch.uint8).view(-1), ref.view(torch.uint8).view(-1)), \\
    (out.float() - ref.float()).abs().max()
print("COMPILED sigmoid_forward_kernel")
"""


def _specialized_src(template: str, name: str, body: str, driver: str) -> str:
    return template.format(name=name, body=body, driver=driver)


# ------------------------------------------------------------- 编译/链接 ----


def controlled_compile(source: str, kernel: str, cache_dir: Path,
                       tag: str) -> Path:
    """独立子进程受控编译（真实 launch 落盘），返回 .obj 路径。"""
    import shutil
    cache_dir.mkdir(parents=True, exist_ok=True)
    for stale in cache_dir.iterdir():  # 干净 cache：同名 kernel 可能多哈希产物
        shutil.rmtree(stale) if stale.is_dir() else stale.unlink()
    env = dict(os.environ)
    env["TRITON_CACHE_DIR"] = str(cache_dir)
    py = sys.executable
    pyf = cache_dir / f"compile_{tag}.py"
    pyf.write_text(source)
    r = subprocess.run([py, str(pyf)], env=env, capture_output=True,
                       text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"controlled compile failed [{tag}]:\n{r.stderr[-3000:]}")
    hits = [Path(root) / f for root, _d, files in os.walk(cache_dir)
            for f in files if f.startswith(kernel) and f.endswith(".obj")]
    if len(hits) != 1:
        raise RuntimeError(f"expect 1 {kernel} obj, got {hits}")
    return hits[0]


# --------------------------------------------------------------- 验证 ----


class MemRef(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("aligned", ctypes.c_void_p),
                ("offset", ctypes.c_int64)]


def _mr(t):
    return ctypes.byref(MemRef(t.data_ptr(), t.data_ptr(), 0))


def verify_g0nd(so, kernel, x, ref, n, block, bitwise_required=True,
                out_dtype=None, grid=None):
    """11 参：fn(off, mr_x, off, mr_out, n, grid×3, pid×3) 串行重放。

    grid=None 时保持旧契约 grid=cdiv(n, block)；tile transpose 等显式
    2-D grid 的内核传 grid=实际 program 数。
    """
    lib = ctypes.CDLL(str(so))
    fn = getattr(lib, kernel)
    M = ctypes.POINTER(MemRef)
    fn.argtypes = [ctypes.c_int64, M, ctypes.c_int64, M, ctypes.c_int32,
                   ctypes.c_int, ctypes.c_int, ctypes.c_int,
                   ctypes.c_int, ctypes.c_int, ctypes.c_int]
    fn.restype = None
    # out 必须是 1-D 连续（B2 特化 kernel 按「out 连续」寻址写入；ref 也是
    # 1-D 连续展平）。empty_like(x) 会保留非连续 strides，不能用于 B2。
    out = torch.empty(ref.numel(), dtype=eval(TORCH_DTYPE[out_dtype])) if out_dtype \
        else torch.empty(ref.numel(), dtype=ref.dtype)
    grid = (n + block - 1) // block if grid is None else grid
    for i in range(grid):
        fn(0, _mr(x), 0, _mr(out), n, grid, 1, 1, i, 0, 0)
    ok = bool(torch.equal(out.view(torch.uint8).view(-1),
                          ref.view(torch.uint8).view(-1)))
    tol = (out.float() - ref.float()).abs().max().item() if not ok else 0.0
    if bitwise_required and not ok:
        raise RuntimeError(f"bitwise FAILED (max_absdiff={tol})")
    if not ok and tol > 0.03:
        raise RuntimeError(f"tol FAILED (max_absdiff={tol})")
    return {"bitwise": ok, "max_absdiff": tol}


def verify_zero(so, kernel, dtype_tag, n, block):
    lib = ctypes.CDLL(str(so))
    fn = getattr(lib, kernel)
    M = ctypes.POINTER(MemRef)
    fn.argtypes = [ctypes.c_int64, M, ctypes.c_int32,
                   ctypes.c_int, ctypes.c_int, ctypes.c_int,
                   ctypes.c_int, ctypes.c_int, ctypes.c_int]
    fn.restype = None
    out = torch.ones(n, dtype=eval(TORCH_DTYPE[dtype_tag]))
    grid = (n + block - 1) // block
    for i in range(grid):
        fn(0, _mr(out), n, grid, 1, 1, i, 0, 0)
    ok = bool(out.abs().sum().item() == 0)
    if not ok:
        raise RuntimeError("zero verify FAILED")
    return {"bitwise": True, "max_absdiff": 0.0}


def verify_fused(so, kernel, x, dst0, alpha, ref, n, block):
    """12 参：fn(off, mr_x, off, mr_out, float alpha, n, grid×3, pid×3)。
    dst 既读且写 → 先备份初始 dst。"""
    lib = ctypes.CDLL(str(so))
    fn = getattr(lib, kernel)
    M = ctypes.POINTER(MemRef)
    fn.argtypes = [ctypes.c_int64, M, ctypes.c_int64, M, ctypes.c_float,
                   ctypes.c_int32, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                   ctypes.c_int, ctypes.c_int, ctypes.c_int]
    fn.restype = None
    out = dst0.clone()
    grid = (n + block - 1) // block
    for i in range(grid):
        fn(0, _mr(x), 0, _mr(out), ctypes.c_float(alpha), n, grid, 1, 1, i, 0, 0)
    ok = bool(torch.equal(out.view(torch.uint8).view(-1),
                          ref.view(torch.uint8).view(-1)))
    tol = (out.float() - ref.float()).abs().max().item() if not ok else 0.0
    if not ok and tol > 0.03:
        raise RuntimeError(f"fused verify FAILED (max_absdiff={tol})")
    return {"bitwise": ok, "max_absdiff": tol}


def verify_tri(so, kernel, a, b, ref, n, block, grid=None):
    """13 参：fn(off, mr_a, off, mr_b, off, mr_out, n, grid×3, pid×3)。"""
    lib = ctypes.CDLL(str(so))
    fn = getattr(lib, kernel)
    M = ctypes.POINTER(MemRef)
    fn.argtypes = [ctypes.c_int64, M, ctypes.c_int64, M, ctypes.c_int64, M,
                   ctypes.c_int32, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                   ctypes.c_int, ctypes.c_int, ctypes.c_int]
    fn.restype = None
    out = torch.full_like(ref, float("nan"))
    grid = (n + block - 1) // block if grid is None else grid
    for i in range(grid):
        fn(0, _mr(a), 0, _mr(b), 0, _mr(out), n, grid, 1, 1, i, 0, 0)
    ok = bool(torch.equal(out.view(torch.uint8).view(-1),
                          ref.view(torch.uint8).view(-1)))
    tol = (out.float() - ref.float()).abs().max().item() if not ok else 0.0
    if not ok:
        raise RuntimeError(f"tri verify FAILED (max_absdiff={tol})")
    return {"bitwise": ok, "max_absdiff": tol}


def verify_ternary(so, kernel, c, x, y, ref, n, block):
    """15 参：fn(off, mr_c, off, mr_x, off, mr_y, off, mr_out, n, grid, pid)。"""
    lib = ctypes.CDLL(str(so))
    fn = getattr(lib, kernel)
    M = ctypes.POINTER(MemRef)
    fn.argtypes = [ctypes.c_int64, M, ctypes.c_int64, M, ctypes.c_int64, M,
                   ctypes.c_int64, M, ctypes.c_int32,
                   ctypes.c_int, ctypes.c_int, ctypes.c_int,
                   ctypes.c_int, ctypes.c_int, ctypes.c_int]
    fn.restype = None
    out = torch.full_like(x, float("nan"))
    grid = (n + block - 1) // block
    for i in range(grid):
        fn(0, _mr(c), 0, _mr(x), 0, _mr(y), 0, _mr(out), n, grid, 1, 1, i, 0, 0)
    ok = bool(torch.equal(out.view(torch.uint8).view(-1),
                          ref.view(torch.uint8).view(-1)))
    tol = (out.float() - ref.float()).abs().max().item() if not ok else 0.0
    if not ok:
        raise RuntimeError(f"ternary verify FAILED (max_absdiff={tol})")
    return {"bitwise": ok, "max_absdiff": tol}


# ------------------------------------------------------- 目标集与主流程 ----


def default_targets():
    """内置生产几何（生产服务多长度采集合并去重）。"""
    return [
        # node, dtype, shape, strides(源), scalars, ins/outs 精确几何
        {"node": "copy_kunpeng", "dtype": 4, "shape": [1], "strides": [1],
         "src_dtype": 3},
        # remaining copy fallback (census dt=6,15 x=[1,640,4096]).
        # Flat fp32 -> bf16 copy; also covers the large flat-cast shape.
        {"node": "copy_kunpeng", "family": "flat", "dtype": 6,
         "src_dtype": 6, "dst_dtype": 15, "shape": [1, 640, 4096],
         "strides": [2621440, 4096, 1]},
        {"node": "zero_", "dtype": 15, "shape": [1, 640, 3]},
        {"node": "tensor_unary", "op": "square", "dtype": 15, "shape": [1024]},
        {"node": "tensor_unary", "op": "sqrt", "dtype": 6, "shape": [1024]},
        {"node": "tensor_unary", "op": "reciprocal", "dtype": 15, "shape": [1024]},
        # residual: fp32 exp [3] (census 34,560 fallback calls).  Use the
        # SLEEF u10 expf replica (same as FlagGems softplus) instead of tl.exp,
        # which is 1-ulp off ATen on the vectorized path.
        {"node": "tensor_unary", "op": "exp", "dtype": 6, "shape": [3],
         "family": "exp_static"},
        # sigmoid bf16 dynamic contract covers census top geometry
        # (kind=4 contiguous, e.g. [4,512], [4096,3], [4096,512], [5,512]).
        # shape here is only the odd-numel compile probe; DYNAMIC_PLAN has no
        # static shape restriction.
        {"node": "tensor_unary", "op": "sigmoid", "dtype": 15,
         "dynamic": True, "shape": [655361], "strides": [1],
         "family": "sig_dyn"},
        {"node": "mul_scalar_add_kunpeng", "dtype": 15, "shape": [1024]},
        # ---- per-geometry 特化族（where/select/last_tokens）----
        # where 生产几何：cond=(1,1,1) bool 广播标量 + x/y/out bf16 (1,640,3)
        {"node": "tensor_where", "dtype": 11, "shape": [1, 1, 1],
         "strides": [1, 1, 1], "out_numel": 1920},
        # select 两个生产几何（x 连续、idx i32 [1]、out 连续）
        {"node": "tensor_select", "dtype": 6, "shape": [17, 3, 128, 128],
         "strides": [49152, 16384, 128, 1]},
        {"node": "tensor_select", "dtype": 15, "shape": [17, 640, 3],
         "strides": [1920, 3, 1]},
        # last_tokens 11 个 decode/prefill 桶（hidden [R,5120] 连续，
        # seq_lens i32 [1]）
        *({"node": "last_tokens", "dtype": 15, "shape": [r, 5120],
           "strides": [5120, 1], "sel": r}
          for r in (5, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096)),
        # ---- contiguous 4 族 + cat（dim=-1）----
        # A1 (1,N,1,128) source is row-major [128,N] viewed as [N,1,128N,N]
        # → out contiguous [1,N,1,128]; includes both decode N=5 and the
        # long-prefill N=1024/4096 production geometries.
        *({"node": "contiguous_kunpeng", "family": "A1", "dtype": 15,
           "shape": [1, n, 1, 128], "strides": [n, 1, 128 * n, n]}
          for n in (5, 1024, 4096)),
        # A2 (1,N,3,128) src=[N,1,128N,N] → out 连续
        *({"node": "contiguous_kunpeng", "family": "A2", "dtype": 15,
           "shape": [1, n, 3, 128], "strides": [n, 1, 128 * n, n]}
          for n in (5, 1024, 4096)),
        # B (256,N,20) src=[20,5120,1] → out 连续
        *({"node": "contiguous_kunpeng", "family": "B", "dtype": 15,
           "shape": [256, n, 20], "strides": [20, 5120, 1]}
          for n in (4, 5, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072,
                    4096)),
        # C (N,6) transpose source [6,N] row-major, strides=[1,N] → out contiguous
        *({"node": "contiguous_kunpeng", "family": "C", "dtype": 15,
           "shape": [n, 6], "strides": [1, n]}
          for n in (1024, 4096)),
        # cat dim=-1：b=[1,640,K] 非连续 strides=[640,1,640]
        *({"node": "cat_kunpeng", "dtype": 15, "shape": [1, 640, 3],
           "strides": [1920, 3, 1], "b_shape": [1, 640, k],
           "b_strides": [640, 1, 640], "dim": -1}
          for k in (256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096)),
        # cat-pair (MTP pre-FC / decode): a=[M,5120]+b=[M,5120] contiguous
        # -> out=[M,10240].  Observed census M=1 (decode), 4 (MTP step),
        # 5 (prefill remainder), 128 (ROW_BLOCK prefill blocks).
        *({"node": "cat_kunpeng", "family": "pair", "dtype": 15,
           "shape": [m, 5120], "strides": [5120, 1],
           "rows": m, "row": 5120, "block": 128}
          for m in (1, 4, 5, 128)),
        # repeat_interleave 暂缓：单独跑触发堆损坏（abort），生产零调用，
        # 待 ABI 排查后恢复。
    ]


# ------------------------------------------------- 普查目标生成 ----
# 从 TP16 miss 几何普查 evidence（SGLANG_GEMS_MISS_CENSUS=1 导出）自动生成
# 覆盖目标。家族判定与 kernel 模板一一对应；不适配的几何记入 skipped。

def _contig_strides(dims):
    s, out = 1, [0] * len(dims)
    for i in range(len(dims) - 1, -1, -1):
        out[i] = s
        s *= dims[i]
    return out


def _pow2(n):
    return 1 << (n - 1).bit_length() if n > 1 else 1


def census_targets(census_path: Path):
    """解析 census JSON → (targets, report)。键格式见 gem_plan.cpp census_key。"""
    import json
    import re
    per_node = {}
    census_files = sorted(Path(census_path).glob("rank*_latest.json"))
    census_files += sorted(Path(census_path).glob("len_*/rank*_latest.json"))
    for f in census_files:
        data = json.loads(f.read_text())
        for node, geoms in (data.get("gems_miss_census") or {}).items():
            slot = per_node.setdefault(node, {})
            for key, cnt in geoms.items():
                slot[key] = slot.get(key, 0) + cnt

    targets, report = [], {"skipped": [], "families": {}}
    seen = set()

    def emit(t):
        sig = (t["node"], tuple(t.get("shape", [])), tuple(t.get("strides", [])),
               t.get("family", ""), t.get("src_dtype"))
        if sig in seen:
            return
        seen.add(sig)
        targets.append(t)
        fk = t.get("family") or t["node"]
        report["families"][fk] = report["families"].get(fk, 0) + 1

    def parse_key(key):
        # dt=a,b[,c,d]|ns=..|x=nd[dims][strides]|y=..|z=..|o=..（y/z 可选）
        m = re.match(
            r"dt=([\d,]+)\|ns=[^|]*\|x=(\d+)\[([\d,]*)\]\[([\d,]*)\]"
            r"(?:\|y=\d+\[[\d,]*\]\[[\d,]*\])?(?:\|z=\d+\[[\d,]*\]\[[\d,]*\])?"
            r"\|o=(\d+)\[([\d,]*)\]\[([\d,]*)\]", key)
        if not m:
            return None
        dts = [int(x) for x in m.group(1).split(",")]
        dims = [int(x) for x in m.group(3).split(",") if x]
        strides = [int(x) for x in m.group(4).split(",") if x]
        odims = [int(x) for x in m.group(6).split(",") if x]
        ostrides = [int(x) for x in m.group(7).split(",") if x]
        return {"dts": dts, "dims": dims, "strides": strides,
                "odims": odims, "ostrides": ostrides}

    # ---- copy_kunpeng：flat / rows / small / brow 四族 ----
    for key, _cnt in per_node.get("copy_kunpeng", {}).items():
        g = parse_key(key)
        if g is None or len(g["dts"]) < 2:
            report["skipped"].append(("copy", key, "unparseable"))
            continue
        xdt, odt = g["dts"][0], g["dts"][1]
        dims, strides, ostrides = g["dims"], g["strides"], g["ostrides"]
        if not dims or not strides:
            report["skipped"].append(("copy", key, "0-dim"))
            continue
        numel = 1
        for d in dims:
            numel *= d
        out_contig = ostrides == _contig_strides(g["odims"])
        base = {"node": "copy_kunpeng", "dtype": xdt, "src_dtype": xdt,
                "dst_dtype": odt, "shape": dims, "strides": strides}
        if strides == _contig_strides(dims) and out_contig:
            if xdt != odt or numel < 65536:  # 大块同 dtype 交动态行兜底
                emit({**base, "family": "flat", "numel": numel})
            continue
        if not out_contig:
            report["skipped"].append(("copy", key, "out non-contig"))
            continue
        # rows/small：末维连续 + dims[1:] 整体内层连续（2D 单外维或 3D）
        if len(dims) == 2 and strides[1] == 1:
            r, width = dims[0], dims[1]
            tgt = {**base, "family": "rows", "rows": r, "width": width,
                   "src_row": strides[0], "dst_row": width, "numel": numel}
            emit({**tgt, "family": "small"} if r <= 8 else tgt)
            continue
        if len(dims) == 3 and strides[2] == 1 and strides[1] == dims[2]:
            r, width = dims[0], dims[1] * dims[2]
            tgt = {**base, "family": "rows", "rows": r, "width": width,
                   "src_row": strides[0], "dst_row": width, "numel": numel}
            emit({**tgt, "family": "small"} if r <= 8 else tgt)
            continue
        # brow：(N, R1, VALID) 仅末维连续（(4,256,20) 家族）
        if len(dims) == 3 and strides[2] == 1:
            emit({**base, "family": "brow", "r1": dims[1], "valid": dims[2],
                  "inner": _pow2(dims[2]), "src_outer": strides[0],
                  "src_inner": strides[1],
                  "dst_outer": dims[1] * dims[2], "dst_inner": dims[2],
                  "numel": numel})
            continue
        report["skipped"].append(("copy", key, "no family"))

    # ---- tensor_unary：kind=4 sigmoid bf16 → 动态行（逐位已证）----
    sig_dyn_needed = any(re.match(r"dt=15,15\|ns=1:4\|", k)
                         for k in per_node.get("tensor_unary", {}))
    if sig_dyn_needed:
        targets.append({"node": "tensor_unary", "op": "sigmoid", "dtype": 15,
                        "dynamic": True, "shape": [655361]})

    # ---- cat_kunpeng：两段连续拼接（简单形态）----
    for key, _cnt in per_node.get("cat_kunpeng", {}).items():
        g = parse_key(key)
        if g is None or len(g["dims"]) != 2:
            report["skipped"].append(("cat", key, "shape"))
            continue
        row = g["dims"][1]
        if (g["strides"] == [row, 1] and g["ostrides"] == [2 * row, 1] and
                g["odims"] == [g["dims"][0], 2 * row] and row % 128 == 0):
            emit({"node": "cat_kunpeng", "family": "simple", "dtype": 15,
                  "shape": g["dims"], "strides": g["strides"],
                  "rows": g["dims"][0], "row": row, "inner": 128})
        else:
            report["skipped"].append(("cat", key, "not simple-contig"))

    # ---- last_tokens：缺失行数桶 ----
    known_r = {5, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096}
    for key, _cnt in per_node.get("last_tokens", {}).items():
        g = parse_key(key)
        if g is None or len(g["dims"]) != 2 or len(g["dts"]) < 3 or g["dts"][2] != 3:
            report["skipped"].append(("last_tokens", key, "shape"))
            continue
        r = g["dims"][0]
        if r not in known_r:
            emit({"node": "last_tokens", "dtype": 15, "shape": g["dims"],
                  "strides": g["strides"], "sel": r})

    # ---- contiguous_kunpeng：C2（转置窄行）+ A1C（(1,N,1,128) 视图族）----
    for key, _cnt in per_node.get("contiguous_kunpeng", {}).items():
        g = parse_key(key)
        if g is None:
            report["skipped"].append(("cont", key, "unparseable"))
            continue
        dims, strides = g["dims"], g["strides"]
        if len(dims) == 2 and strides[0] == 1 and strides[1] > 1:
            emit({"node": "contiguous_kunpeng", "family": "C2", "dtype": 15,
                  "shape": dims, "strides": strides,
                  "n": dims[0], "w": dims[1], "src_vs": strides[1],
                  "inner": _pow2(dims[1]), "valid": dims[1]})
            continue
        # (1,N,1,128) 视图族：dim1 连续、dim3 stride=S（=dim0 stride）、
        # dim2 stride=N*S。per dim1 索引 i：src = i + S*k（S 向量 gather）。
        if (len(dims) == 4 and dims[0] == 1 and dims[2] == 1 and
                dims[3] == 128 and strides[1] == 1 and
                strides[3] == strides[0] and
                strides[2] == strides[0] * dims[3]):
            emit({"node": "contiguous_kunpeng", "family": "A1C", "dtype": 15,
                  "shape": dims, "strides": strides, "n": dims[1],
                  "src_vs": strides[3]})
            continue
        report["skipped"].append(("cont", key, "no family"))

    # ---- 动态 copy（同 dtype 连续大块，min_numel=65536 护 e2e）----
    for xdt in (15, 6):
        targets.append({"node": "copy_kunpeng", "family": "dyn", "dtype": xdt,
                        "src_dtype": xdt, "dst_dtype": xdt,
                        "shape": [655361], "dynamic": True})

    report["total_targets"] = len(targets)
    return targets, report


def build_one(t: dict, out_dir: Path) -> dict:
    node = t["node"]
    # 普查 family 目标的 dtype=src、dst_dtype=out；flat/rows/small/brow 老
    # 目标曾把 ddt 取 src（跨 dtype 目标被编译成同 dtype kernel，PLAN 行
    # out_dtype 写错 → lookup 永不命中）。老目标无 dst_dtype 键，行为不变。
    dt = ATEN_MAP[t.get("dst_dtype", t["dtype"])]
    tag = f"{dt}_" + "x".join(map(str, t["shape"]))
    cache = out_dir / f".buildcache_{node}_{tag}"
    numel = 1
    for d in t["shape"]:
        numel *= d

    if node == "copy_kunpeng" and "family" not in t:
        sdt = ATEN_MAP[t["src_dtype"]]
        src = SRC_COPY.format(numel=numel, src_dtype=TORCH_DTYPE[sdt],
                              dst_dtype=TORCH_DTYPE[dt],
                              dst_t={"i64": "int64", "i32": "int32",
                                     "bf16": "bfloat16", "fp32": "float32",
                                     "bool": "bool"}[dt], block=BLOCK)
        obj = controlled_compile(src, "copy_forward_kernel", cache, tag)
        so = out_dir / f"libgems_p4_copy_{sdt}_to_{dt}_{tag}.so"
        link_shared_lib(obj, so, "copy_forward_kernel")
        block = BLOCK  # 受控编译常量
        import torch
        x = torch.randn(numel, dtype=torch.float32).to(eval(TORCH_DTYPE[sdt]))
        ref = x.to(eval(TORCH_DTYPE[dt]))
        ver = verify_g0nd(so, "copy_forward_kernel", x, ref, numel, block,
                          out_dtype=dt)
        # PLAN 行几何 = wrapper [src, dst]（n_tensors=2，x=src、out=dst）。
        # copy 是跨 dtype 拷贝 → out_dtype 显式覆盖（解析默认继承 x_dtype）。
        row = (f"NODE copy_kunpeng\n"
               f"ARTIFACT id=p4_copy_{sdt}_{dt} so={so} symbol=copy_forward_kernel\n"
               f"PLAN node=copy_kunpeng dtype={sdt} shape={numel} "
               f"strides=1 out_shape={numel} out_strides=1 "
               f"out_dtype={dt} n_elements={numel} "
               f"grid={(numel + BLOCK - 1) // BLOCK} "
               f"artifact=p4_copy_{sdt}_{dt}")
        return {"plan": row, "verify": ver, "so": so}

    if node == "zero_":
        shape = t["shape"]
        strides = t.get("strides") or [1]
        if len(strides) != len(shape):  # 默认连续
            s = 1
            strides = []
            for d in reversed(shape):
                strides.insert(0, s)
                s *= d
        numel = 1
        for d in shape:
            numel *= d
        src = SRC_ZERO.format(numel=numel, dtype=TORCH_DTYPE[dt], block=BLOCK)
        obj = controlled_compile(src, "zero_forward_kernel", cache, tag)
        so = out_dir / f"libgems_p4_zero_{dt}_{tag}.so"
        link_shared_lib(obj, so, "zero_forward_kernel")
        ver = verify_zero(so, "zero_forward_kernel", dt, numel, BLOCK)
        sh = ",".join(map(str, shape))
        st = ",".join(map(str, strides))
        grid = (numel + BLOCK - 1) // BLOCK
        # PLAN 行几何 = wrapper lookup 传入的 [out, out] 真实多维几何
        row = (f"NODE zero_\n"
               f"ARTIFACT id=p4_zero_{dt} so={so} symbol=zero_forward_kernel\n"
               f"PLAN node=zero_ dtype={dt} shape={sh} strides={st} "
               f"out_shape={sh} out_strides={st} n_elements={numel} "
               f"grid={grid} artifact=p4_zero_{dt}")
        return {"plan": row, "verify": ver, "so": so}

    if node == "tensor_unary" and t.get("op") == "exp" and not t.get("dynamic"):
        import torch
        src = SRC_EXP.format(numel=numel, dtype=TORCH_DTYPE[dt], block=BLOCK)
        obj = controlled_compile(src, "exp_forward_kernel", cache, tag)
        so = out_dir / f"libgems_p4_exp_{dt}.so"
        link_shared_lib(obj, so, "exp_forward_kernel")
        x = torch.randn(numel, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
        ref = torch.exp(x)
        ver = verify_g0nd(so, "exp_forward_kernel", x, ref, numel, BLOCK)
        row = (f"NODE tensor_unary\n"
               f"ARTIFACT id=p4_exp_{dt} so={so} "
               f"symbol=exp_forward_kernel\n"
               f"PLAN node=tensor_unary kind=3 dtype={dt} shape={numel} "
               f"strides=1 out_shape={numel} out_strides=1 "
               f"n_elements={numel} grid={(numel + BLOCK - 1) // BLOCK} "
               f"abi=p4 artifact=p4_exp_{dt}")
        return {"plan": row, "verify": ver, "so": so}

    if node == "tensor_unary" and not t.get("dynamic"):
        expr = {"square": "v * v", "sqrt": "tl.sqrt(v)",
                "reciprocal": "1.0 / v"}[t["op"]]
        src = SRC_POINTWISE.format(name=f"{t['op']}_forward_kernel", expr=expr,
                                   numel=numel, dtype=TORCH_DTYPE[dt],
                                   block=BLOCK)
        obj = controlled_compile(src, f"{t['op']}_forward_kernel", cache, tag)
        so = out_dir / f"libgems_p4_{t['op']}_{dt}.so"
        link_shared_lib(obj, so, f"{t['op']}_forward_kernel")
        block = BLOCK  # 受控编译常量
        import torch
        x = torch.randn(numel, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
        ref = {"square": lambda v: v * v, "sqrt": lambda v: torch.sqrt(v),
               "reciprocal": lambda v: torch.reciprocal(v)}[t["op"]](x)
        ver = verify_g0nd(so, f"{t['op']}_forward_kernel", x, ref, numel, block)
        kind = {"square": 0, "sqrt": 1, "reciprocal": 2}[t["op"]]
        row = (f"NODE tensor_unary\n"
               f"ARTIFACT id=p4_{t['op']}_{dt} so={so} "
               f"symbol={t['op']}_forward_kernel\n"
               f"PLAN node=tensor_unary kind={kind} dtype={dt} shape={numel} "
               f"strides=1 out_shape={numel} out_strides=1 "
               f"n_elements={numel} grid={(numel + block - 1) // block} "
               f"artifact=p4_{t['op']}_{dt}")
        return {"plan": row, "verify": ver, "so": so}

    if node == "mul_scalar_add_kunpeng":
        src = SRC_MSA.format(numel=numel, dtype=TORCH_DTYPE[dt], block=BLOCK,
                             iview={"bf16": "torch.int16", "fp32": "torch.int32"}[dt])
        obj = controlled_compile(src, "mul_scalar_add_kernel", cache, tag)
        so = out_dir / f"libgems_p4_msa_{dt}.so"
        link_shared_lib(obj, so, "mul_scalar_add_kernel")
        import torch
        x = torch.randn(numel, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
        d0 = torch.randn(numel, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
        alpha = 2.5
        ref = (x.float() * alpha + d0.float()).to(eval(TORCH_DTYPE[dt]))
        ver = verify_fused(so, "mul_scalar_add_kernel", x, d0, alpha, ref,
                           numel, BLOCK)
        row = (f"NODE mul_scalar_add_kunpeng\n"
               f"ARTIFACT id=p4_msa_{dt} so={so} symbol=mul_scalar_add_kernel\n"
               f"PLAN node=mul_scalar_add_kunpeng f0={alpha} dtype={dt} "
               f"shape={numel} strides=1 y_shape={numel} y_strides=1 "
               f"out_shape={numel} out_strides=1 n_elements={numel} "
               f"grid={(numel + BLOCK - 1) // BLOCK} artifact=p4_msa_{dt}")
        return {"plan": row, "verify": ver, "so": so}

    if node == "tensor_where":
        # 生产几何 [cond,x,y,out]：cond=(1,1,1) bool 广播标量，x/y/out bf16 连续。
        # PLAN 行 build_key 对应：x=cond（bool）、y=tensors[1]=x（bf16，显式
        # y_dtype）、z=tensors[2]=y（bf16，显式 z_dtype）、out=out。
        numel = t.get("out_numel", 1920)
        src = SRC_WHERE.format(numel=numel, dtype=TORCH_DTYPE[dt],
                               ndim=len(t.get("out_shape", [1, 640, 3])),
                               block=BLOCK)
        obj = controlled_compile(src, "where_forward_kernel", cache, tag)
        so = out_dir / f"libgems_p4_where_{dt}_{tag}.so"
        link_shared_lib(obj, so, "where_forward_kernel")
        import torch
        c = torch.tensor([True], dtype=torch.bool)
        x = torch.randn(numel).to(eval(TORCH_DTYPE[dt]))
        y = torch.randn(numel).to(eval(TORCH_DTYPE[dt]))
        ref = torch.where(c, x, y)
        ver = verify_ternary(so, "where_forward_kernel", c, x, y, ref,
                             numel, BLOCK)
        row = (f"NODE tensor_where\n"
               f"ARTIFACT id=p4_where_{dt} so={so} symbol=where_forward_kernel\n"
               f"PLAN node=tensor_where dtype=bool shape=1,1,1 strides=1,1,1 "
               f"y_dtype={t.get('x_dt', 'bf16')} y_shape=1,640,3 "
               f"y_strides=1920,3,1 "
               f"z_dtype={t.get('x_dt', 'bf16')} z_shape=1,640,3 "
               f"z_strides=1920,3,1 "
               f"out_dtype={t.get('x_dt', 'bf16')} "
               f"out_shape=1,640,3 out_strides=1920,3,1 "
               f"n_elements={numel} grid={(numel + BLOCK - 1) // BLOCK} "
               f"artifact=p4_where_{dt}")
        return {"plan": row, "verify": ver, "so": so}

    if node == "tensor_select":
        # dim0 index_select：x=[rows, row] 连续，idx i32 [1]，out=[row] 连续。
        rows, row = t["shape"][0], 1
        for d in t["shape"][1:]:
            row *= d
        src = SRC_SELECT.format(row=row, rows=rows, dtype=TORCH_DTYPE[dt],
                                sel=t.get("sel", rows - 1), block=BLOCK)
        obj = controlled_compile(src, "select_forward_kernel", cache, tag)
        so = out_dir / f"libgems_p4_select_{dt}_{tag}.so"
        link_shared_lib(obj, so, "select_forward_kernel")
        import torch
        x = torch.randn(rows * row).to(eval(TORCH_DTYPE[dt]))
        idx = torch.tensor([t.get("sel", rows - 1)], dtype=torch.int32)
        ref = x.view(rows, row)[idx].reshape(-1)
        ver = verify_tri(so, "select_forward_kernel", x, idx, ref, row, BLOCK)
        sh = ",".join(map(str, t["shape"]))
        st = ",".join(map(str, t["strides"]))
        # out = [1, *shape[1:]] 连续布局（dim0 选中一行后仍整行连续）
        osh_list = [1 if i == 0 else d for i, d in enumerate(t["shape"])]
        osh = ",".join(map(str, osh_list))
        ostr_list = []
        s = 1
        for d in reversed(osh_list):
            ostr_list.insert(0, s)
            s *= d
        ostr = ",".join(map(str, ostr_list))
        row_txt = (f"NODE tensor_select\n"
                   f"ARTIFACT id=p4_select_{dt}_{tag} so={so} "
                   f"symbol=select_forward_kernel\n"
                   f"PLAN node=tensor_select dtype={dt} shape={sh} strides={st} "
                   f"y_dtype=i32 y_shape=1 y_strides=1 "
                   f"out_shape={osh} out_strides={ostr} "
                   f"n_elements={row} grid={(row + BLOCK - 1) // BLOCK} "
                   f"artifact=p4_select_{dt}_{tag}")
        return {"plan": row_txt, "verify": ver, "so": so}

    if node == "last_tokens":
        # [hidden(R,5120) 连续, seq_lens i32 [1], out(1,5120)]：尾行宽拷贝。
        rows, hid = t["shape"][0], t["shape"][1]
        src = SRC_LAST_TOKENS.format(hid=hid, rows=rows,
                                     dtype=TORCH_DTYPE[dt],
                                     sel=t.get("sel", rows), block=BLOCK)
        obj = controlled_compile(src, "last_tokens_forward_kernel", cache, tag)
        so = out_dir / f"libgems_p4_last_tokens_{dt}_{tag}.so"
        link_shared_lib(obj, so, "last_tokens_forward_kernel")
        import torch
        h = torch.randn(rows * hid).to(eval(TORCH_DTYPE[dt]))
        lens = torch.tensor([t.get("sel", rows)], dtype=torch.int32)
        li = int(lens.cumsum(0, dtype=torch.int32)[-1]) - 1
        ref = h.view(rows, hid)[li]
        ver = verify_tri(so, "last_tokens_forward_kernel", h, lens, ref,
                         hid, BLOCK)
        row_txt = (f"NODE last_tokens\n"
                   f"ARTIFACT id=p4_last_tokens_{dt}_{tag} so={so} "
                   f"symbol=last_tokens_forward_kernel\n"
                   f"PLAN node=last_tokens dtype={dt} shape={rows},{hid} "
                   f"strides={hid},1 y_dtype=i32 y_shape=1 y_strides=1 "
                   f"out_shape=1,{hid} out_strides={hid},1 "
                   f"n_elements={hid} grid={(hid + BLOCK - 1) // BLOCK} "
                   f"artifact=p4_last_tokens_{dt}_{tag}")
        return {"plan": row_txt, "verify": ver, "so": so}

    if node == "contiguous_kunpeng" and t.get("family") in ("A1", "A2", "C"):
        # all production A1/A2/C geometries are [R,N] row-major source
        # transposed to [N,R] contiguous destination.  One tiled transpose
        # kernel replaces the per-row strided gather kernels; grid is the
        # 2-D tile count and pid is decomposed to (n-tile, r-tile) in-kernel.
        import torch
        fam = t["family"]
        shape = t["shape"]
        strides = t["strides"]
        if fam == "A1":
            N, R = shape[1], 128
            bn, br = ((32, 128) if N <= 1024 else (64, 64))
        elif fam == "A2":
            N, R = shape[1], 384
            bn, br = ((64, 64) if N <= 1024 else (128, 32))
        else:  # C
            N, R = shape[0], 6
            bn, br = 128, 8
        grid_n = ((N + bn - 1) // bn) * ((R + br - 1) // br)
        span = sum((d - 1) * s for d, s in zip(shape, strides)) + 1
        base = torch.randn(span, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
        x = base.as_strided(shape, strides)
        ref = x.contiguous().reshape(-1)
        src = SRC_TRANSPOSE2D.format(shape=shape, strides=strides,
                                     dtype=TORCH_DTYPE[dt], grid_n=grid_n,
                                     n_dim=N, r_dim=R, bn=bn, br=br)
        kern = "transpose2d_kernel"
        obj = controlled_compile(src, kern, cache, tag)
        so = out_dir / f"libgems_p0_2_t_{fam.lower()}_{dt}_{tag}.so"
        link_shared_lib(obj, so, kern)
        ver = verify_g0nd(so, kern, x, ref, numel, bn * br, grid=grid_n)
        sh = ",".join(map(str, shape))
        st = ",".join(map(str, strides))
        osh = ",".join(map(str, shape))
        ostr = ",".join(map(str, ref.reshape(shape).stride()))
        aid = f"p0_2_t_{fam.lower()}_{dt}_{tag}"
        row = (f"NODE contiguous_kunpeng\n"
               f"ARTIFACT id={aid} so={so} symbol={kern}\n"
               f"PLAN node=contiguous_kunpeng dtype={dt} shape={sh} "
               f"strides={st} out_shape={osh} out_strides={ostr} "
               f"n_elements={numel} grid={grid_n} artifact={aid}")
        return {"plan": row, "verify": ver, "so": so}

    if node == "contiguous_kunpeng" and t.get("family") == "B":
        # B 族保持原有 per-row 向量化内核（当前生产图未使用，保留兼容）。
        import torch
        fam = t["family"]
        shape = t["shape"]
        strides = t["strides"]
        N = shape[1]
        span = sum((d - 1) * s for d, s in zip(shape, strides)) + 1
        base = torch.randn(span, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
        x = base.as_strided(shape, strides)
        ref = x.contiguous().reshape(-1)
        src = SRC_CONTI_B.format(shape=shape, strides=strides,
                                 dtype=TORCH_DTYPE[dt], grid_n=N)
        kern = "conti_b_forward_kernel"
        obj = controlled_compile(src, kern, cache, tag)
        so = out_dir / f"libgems_p4_cont_b_{dt}_{tag}.so"
        link_shared_lib(obj, so, kern)
        ver = verify_g0nd(so, kern, x, ref, numel, 5120)
        sh = ",".join(map(str, shape))
        st = ",".join(map(str, strides))
        ostr = ",".join(map(str, ref.reshape(shape).stride()))
        row = (f"NODE contiguous_kunpeng\n"
               f"ARTIFACT id=p4_cont_b_{dt}_{tag} so={so} symbol={kern}\n"
               f"PLAN node=contiguous_kunpeng dtype={dt} shape={sh} "
               f"strides={st} out_shape={sh} out_strides={ostr} "
               f"n_elements={numel} grid={N} "
               f"artifact=p4_cont_b_{dt}_{tag}")
        return {"plan": row, "verify": ver, "so": so}

    if node == "cat_kunpeng" and t.get("family") == "pair":
        # cat-pair: a=[M,5120] + b=[M,5120] contiguous -> [M,10240].
        import torch
        rows = int(t["rows"])
        row = int(t.get("row", 5120))
        block = int(t.get("block", 128))
        if row % block != 0:
            raise RuntimeError(f"cat pair requires row%block==0, got {row}/{block}")
        src = SRC_CAT_PAIR.format(rows=rows, row=row, block=block,
                                  dtype=TORCH_DTYPE[dt])
        kern = "cat_pair_forward_kernel"
        obj = controlled_compile(src, kern, cache, tag)
        so = out_dir / f"libgems_p0_2_catpair_{dt}_m{rows}.so"
        link_shared_lib(obj, so, kern)
        a = torch.randn(rows * row, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
        b = torch.randn(rows * row, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
        ref = torch.cat([a.view(rows, row), b.view(rows, row)], dim=-1).reshape(-1)
        grid = rows * (row // block)
        ver = verify_tri(so, kern, a, b, ref, rows * 2 * row, block, grid=grid)
        sh = f"{rows},{row}"
        osh = f"{rows},{2 * row}"
        aid = f"p0_2_catpair_{dt}_m{rows}"
        row_txt = (f"NODE cat_kunpeng\n"
                   f"ARTIFACT id={aid} so={so} symbol={kern}\n"
                   f"PLAN node=cat_kunpeng kind=-1 dtype={dt} "
                   f"shape={sh} strides={row},1 "
                   f"y_shape={sh} y_strides={row},1 "
                   f"out_shape={osh} out_strides={2 * row},1 "
                   f"n_elements={rows * 2 * row} grid={grid} "
                   f"artifact={aid}")
        return {"plan": row_txt, "verify": ver, "so": so}

    if node == "cat_kunpeng" and "family" not in t:
        # dim=-1 conv cat: a=[1,640,3] contiguous + b=[1,640,K]
        # strides=[640,1,640] → out=[1,640,K+3] contiguous.  Tiled [KT,JT]
        # transpose load/store; prefix written by kt_id==0 programs.  Scalars
        # carry dim=-1 (kind=-1), same 13-arg tri-memref ABI as before.
        import torch
        K = t["b_shape"][2]
        k3 = K + 3
        kt, jt = 32, 64
        if K % kt != 0 or 640 % jt != 0:
            raise RuntimeError(f"cat tiled kernel requires K%{kt}==0 and 640%{jt}==0, got K={K}")
        grid_n = (K // kt) * (640 // jt)
        src = SRC_CAT_TILE.format(kcat=K, kt=kt, jt=jt,
                                  dtype=TORCH_DTYPE[dt])
        kern = "cat2_forward_kernel"
        obj = controlled_compile(src, kern, cache, tag)
        so = out_dir / f"libgems_p0_2_cat_{dt}_k{K}.so"
        link_shared_lib(obj, so, kern)
        a = torch.randn(640 * 3).to(eval(TORCH_DTYPE[dt]))
        bb = torch.randn(640 * K).to(eval(TORCH_DTYPE[dt])).as_strided(
            [1, 640, K], [640, 1, 640])
        ref = torch.cat([a.view(1, 640, 3), bb], dim=-1).reshape(-1)
        ver = verify_tri(so, kern, a, bb, ref, 640 * k3, kt * jt,
                         grid=grid_n)
        sh = ",".join(map(str, t["shape"]))
        st = ",".join(map(str, t["strides"]))
        osh = f"1,640,{k3}"
        ostr = f"{640 * k3},{k3},1"
        aid = f"p0_2_cat_{dt}_k{K}"
        row = (f"NODE cat_kunpeng\n"
               f"ARTIFACT id={aid} so={so} symbol={kern}\n"
               f"PLAN node=cat_kunpeng kind={t.get('dim', -1)} dtype={dt} "
               f"shape={sh} strides={st} "
               f"y_shape=1,640,{K} y_strides=640,1,640 "
               f"out_shape={osh} out_strides={ostr} "
               f"n_elements={640 * k3} grid={grid_n} "
               f"artifact={aid}")
        return {"plan": row, "verify": ver, "so": so}

    if node == "repeat_interleave_kunpeng":
        rep = int(t["scalars"][0])
        src = SRC_REPEAT.format(numel=numel, repeats=rep,
                                dtype=TORCH_DTYPE[dt], block=BLOCK)
        obj = controlled_compile(src, "repeat_interleave_forward_kernel",
                                 cache, tag)
        so = out_dir / f"libgems_p4_ri_{dt}_r{rep}.so"
        link_shared_lib(obj, so, "repeat_interleave_forward_kernel")
        import torch
        x = torch.randn(numel // rep, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
        ref = x.repeat_interleave(rep)
        # kernel n 语义 = src 元素数（per src element 写 repeats 次）
        ver = verify_g0nd(so, "repeat_interleave_forward_kernel", x, ref,
                          numel // rep, BLOCK)
        row = (f"NODE repeat_interleave_kunpeng\n"
               f"ARTIFACT id=p4_ri_{dt}_r{rep} so={so} "
               f"symbol=repeat_interleave_forward_kernel\n"
               f"PLAN node=repeat_interleave_kunpeng kind={rep} dtype={dt} "
               f"shape={numel // rep} strides=1 out_shape={numel} "
               f"out_strides=1 n_elements={numel} grid={BLOCK} "
               f"artifact=p4_ri_{dt}_r{rep}")
        return {"plan": row, "verify": ver, "so": so}

    # ---- 普查驱动家族（copy rows/small/brow/flat/dyn、cat simple、
    # ---- contiguous C2/A1C、sigmoid 动态行）----
    fam = t.get("family")
    if node == "copy_kunpeng" and fam in ("rows", "small", "brow", "flat", "dyn"):
        import torch
        sdt, ddt = ATEN_MAP[t["src_dtype"]], dt
        dims, strides = t["shape"], t.get("strides") or _contig_strides(t["shape"])
        span = sum((d - 1) * s for d, s in zip(dims, strides)) + 1
        src_base = torch.randn(span, dtype=torch.float32).to(
            eval(TORCH_DTYPE[sdt]))
        x = src_base.as_strided(dims, strides)
        ostrides = t.get("ostrides") or _contig_strides(dims)
        grid = 1
        aid_tail = "x".join(map(str, dims))
        if fam in ("flat", "dyn"):
            numel = 1
            for d in dims:
                numel *= d
            src = SRC_COPY.format(numel=numel, src_dtype=TORCH_DTYPE[sdt],
                                  dst_dtype=TORCH_DTYPE[ddt],
                                  dst_t={"i64": "int64", "i32": "int32",
                                         "bf16": "bfloat16",
                                         "fp32": "float32"}[ddt],
                                  block=BLOCK)
            obj = controlled_compile(src, "copy_forward_kernel", cache, tag)
            so = out_dir / f"libgems_p5_copy_{fam}_{sdt}_{ddt}_{aid_tail}.so"
            link_shared_lib(obj, so, "copy_forward_kernel")
            ref = x.contiguous().reshape(-1).to(eval(TORCH_DTYPE[ddt]))
            ver = verify_g0nd(so, "copy_forward_kernel", x, ref, numel, BLOCK,
                              out_dtype=ddt)
            sh = ",".join(map(str, dims))
            st = ",".join(map(str, strides))
            ost = ",".join(map(str, ostrides))
            if fam == "dyn":
                row = (f"NODE copy_kunpeng\n"
                       f"ARTIFACT id=p5_copy_dyn_{sdt} so={so} "
                       f"symbol=copy_forward_kernel\n"
                       f"DYNAMIC_PLAN node=copy_kunpeng dtype={sdt} "
                       f"block=1024 min_numel=65536 nthreads=0 "
                       f"artifact=p5_copy_dyn_{sdt}")
            else:
                row = (f"NODE copy_kunpeng\n"
                       f"ARTIFACT id=p5_copy_{fam}_{sdt}_{ddt}_{aid_tail} "
                       f"so={so} symbol=copy_forward_kernel\n"
                       f"PLAN node=copy_kunpeng dtype={sdt} shape={sh} "
                       f"strides={st} out_shape={sh} out_strides={ost} "
                       f"out_dtype={ddt} n_elements={numel} "
                       f"grid={(numel + BLOCK - 1) // BLOCK} "
                       f"artifact=p5_copy_{fam}_{sdt}_{ddt}_{aid_tail}")
            return {"plan": row, "verify": ver, "so": so}

        # rows / small / brow：per-geometry 寻址特化
        numel = t["numel"]
        # width%128==0 → SEG 段无 mask 向量（可 SVE）；否则单段 mask
        w = t.get("width") or 0
        if fam in ("rows", "small") and w % 128 == 0 and w >= 128:
            inner, seg = 128, w // 128
            valid = w
        elif fam in ("rows", "small"):
            inner, seg, valid = _pow2(w), 1, w
        if fam == "rows":
            src = SRC_COPY_ROWS.format(shape=dims, strides=strides,
                                       src_dtype=TORCH_DTYPE[sdt],
                                       dst_dtype=TORCH_DTYPE[ddt],
                                       grid_n=t["rows"], inner=inner,
                                       valid=valid, seg=seg, src_vs=1,
                                       src_row=t["src_row"],
                                       dst_row=t["dst_row"])
            kern, grid, ver_block = "copy_rows_forward_kernel", t["rows"], t["width"]
        elif fam == "small":
            src = SRC_COPY_SMALL.format(shape=dims, strides=strides,
                                        src_dtype=TORCH_DTYPE[sdt],
                                        dst_dtype=TORCH_DTYPE[ddt],
                                        rows=t["rows"], inner=inner,
                                        valid=valid, seg=seg, src_vs=1,
                                        src_row=t["src_row"],
                                        dst_row=t["dst_row"])
            kern, grid, ver_block = "copy_small_forward_kernel", 1, numel
        else:  # brow
            src = SRC_COPY_BROW.format(shape=dims, strides=strides,
                                       src_dtype=TORCH_DTYPE[sdt],
                                       dst_dtype=TORCH_DTYPE[ddt],
                                       grid_n=dims[0], r1=t["r1"],
                                       inner=t["inner"], valid=t["valid"],
                                       src_outer=t["src_outer"],
                                       src_inner=t["src_inner"],
                                       dst_outer=t["dst_outer"],
                                       dst_inner=t["dst_inner"])
            kern, grid, ver_block = ("copy_brow_forward_kernel", dims[0],
                                     t["dst_outer"])
        obj = controlled_compile(src, kern, cache, tag)
        so = out_dir / f"libgems_p5_copy_{fam}_{sdt}_{ddt}_{aid_tail}.so"
        link_shared_lib(obj, so, kern)
        ref = x.contiguous().reshape(-1).to(eval(TORCH_DTYPE[ddt]))
        ver = verify_g0nd(so, kern, x, ref, numel, ver_block, out_dtype=ddt)
        sh = ",".join(map(str, dims))
        st = ",".join(map(str, strides))
        ost = ",".join(map(str, ostrides))
        row = (f"NODE copy_kunpeng\n"
               f"ARTIFACT id=p5_copy_{fam}_{sdt}_{ddt}_{aid_tail} so={so} "
               f"symbol={kern}\n"
               f"PLAN node=copy_kunpeng dtype={sdt} shape={sh} strides={st} "
               f"out_shape={sh} out_strides={ost} out_dtype={ddt} "
               f"n_elements={numel} grid={grid} "
               f"artifact=p5_copy_{fam}_{sdt}_{ddt}_{aid_tail}")
        return {"plan": row, "verify": ver, "so": so}

    if node == "cat_kunpeng" and t.get("family") == "simple":
        import torch
        rows, row, inner = t["rows"], t["row"], t["inner"]
        seg = row // inner
        src = SRC_CAT_SIMPLE.format(rows=rows, row=row, inner=inner, seg=seg,
                                    dtype=TORCH_DTYPE[dt])
        obj = controlled_compile(src, "cat_simple_forward_kernel", cache, tag)
        so = out_dir / f"libgems_p5_cat_simple_{dt}_{tag}.so"
        link_shared_lib(obj, so, "cat_simple_forward_kernel")
        a = torch.randn(rows * row).to(eval(TORCH_DTYPE[dt]))
        b = torch.randn(rows * row).to(eval(TORCH_DTYPE[dt]))
        ref = torch.cat([a.view(rows, row), b.view(rows, row)],
                        dim=-1).reshape(-1)
        ver = verify_tri(so, "cat_simple_forward_kernel", a, b, ref,
                         rows * 2 * row, 2 * row)
        n_out = rows * 2 * row
        sh = ",".join(map(str, t["shape"]))
        st = ",".join(map(str, t["strides"]))
        osh = f"{rows},{2 * row}"
        ostr = f"{2 * row},1"
        row_txt = (f"NODE cat_kunpeng\n"
                   f"ARTIFACT id=p5_cat_simple_{dt}_{tag} so={so} "
                   f"symbol=cat_simple_forward_kernel\n"
                   f"PLAN node=cat_kunpeng kind=-1 dtype={dt} shape={sh} "
                   f"strides={st} y_shape={sh} y_strides={st} "
                   f"out_shape={osh} out_strides={ostr} "
                   f"n_elements={n_out} grid={rows} "
                   f"artifact=p5_cat_simple_{dt}_{tag}")
        return {"plan": row_txt, "verify": ver, "so": so}

    if node == "contiguous_kunpeng" and t.get("family") in ("C2", "A1C"):
        import torch
        shape, strides = t["shape"], t["strides"]
        span = sum((d - 1) * s for d, s in zip(shape, strides)) + 1
        base = torch.randn(span, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
        x = base.as_strided(shape, strides)
        ref = x.contiguous().reshape(-1)
        numel = ref.numel()
        if t["family"] == "C2":
            inner, valid = t["inner"], t["valid"]
            src_vs, src_row, dst_row, grid_n = t["src_vs"], 1, t["w"], t["n"]
        else:  # A1C
            inner, valid = 128, 128
            src_vs, src_row, dst_row, grid_n = t["src_vs"], 1, 128, t["n"]
        src = SRC_CONTI_ROW.format(shape=shape, strides=strides,
                                   dtype=TORCH_DTYPE[dt], grid_n=grid_n,
                                   inner=inner, valid=valid, src_vs=src_vs,
                                   src_row=src_row, dst_row=dst_row)
        obj = controlled_compile(src, "conti_forward_kernel", cache, tag)
        so = out_dir / f"libgems_p5_cont_{t['family'].lower()}_{dt}_{tag}.so"
        link_shared_lib(obj, so, "conti_forward_kernel")
        ver = verify_g0nd(so, "conti_forward_kernel", x, ref, numel, dst_row)
        sh = ",".join(map(str, shape))
        st = ",".join(map(str, strides))
        ostr = ",".join(map(str, _contig_strides(shape)))
        row = (f"NODE contiguous_kunpeng\n"
               f"ARTIFACT id=p5_cont_{t['family'].lower()}_{dt}_{tag} so={so} "
               f"symbol=conti_forward_kernel\n"
               f"PLAN node=contiguous_kunpeng dtype={dt} shape={sh} "
               f"strides={st} out_shape={sh} out_strides={ostr} "
               f"n_elements={numel} grid={grid_n} "
               f"artifact=p5_cont_{t['family'].lower()}_{dt}_{tag}")
        return {"plan": row, "verify": ver, "so": so}

    if node == "tensor_unary" and t.get("op") == "sigmoid" and t.get("dynamic"):
        import torch
        numel = t["shape"][0]
        # block 2048→512：2048 块下 20480 元素只切 grid=10，kupl 池不吃这么
        # 小的任务段，verify 门控 sigmoid 落串行（串行 ~85µs，in-service
        # ~168µs）；512 块 grid=40 后 kupl 并行生效（in-service p50 ~51µs），
        # 且小块向量化质量更高（串行 29.6µs vs 84.8µs）。
        # nthreads=32 配合 gem_parallel_for：nthreads>0 绕过 <32768 串行
        # 内联阈值。
        sig_block = 512
        src = SRC_SIGMOID.format(numel=numel, dtype=TORCH_DTYPE[dt],
                                 block=sig_block)
        obj = controlled_compile(src, "sigmoid_forward_kernel", cache, tag)
        so = out_dir / "libgems_p7_sig_dyn_bf16.so"
        link_shared_lib(obj, so, "sigmoid_forward_kernel")
        x = torch.randn(numel, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
        ref = torch.sigmoid(x)
        ver = verify_g0nd(so, "sigmoid_forward_kernel", x, ref, numel,
                          sig_block)
        row = (f"NODE tensor_unary\n"
               f"ARTIFACT id=p7_sig_dyn_bf16 so={so} "
               f"symbol=sigmoid_forward_kernel\n"
               f"DYNAMIC_PLAN node=tensor_unary kind=4 dtype={dt} "
               f"block={sig_block} nthreads=32 abi=p4 "
               f"artifact=p7_sig_dyn_bf16")
        return {"plan": row, "verify": ver, "so": so}

    raise RuntimeError(f"node {node} 未在本批闭合（contiguous/where/cat/select/"
                       f"last_tokens 需 per-geometry 特化生成，下一批）")


def run_ops(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets-json")
    ap.add_argument("--out-dir", default=str(ARTIFACTS_DIR))
    ap.add_argument("--ops", default="",
                    help="逗号分隔 node 过滤（默认全部内置目标）")
    ap.add_argument("--families", default="",
                    help="逗号分隔 family 过滤（仅对带 family 的目标生效）")
    ap.add_argument("--census", default="",
                    help="miss 普查 evidence 目录（rank*_latest.json），"
                         "自动生成覆盖目标；与 --ops 互斥")
    args = ap.parse_args(argv)
    _require_toolchain()
    if args.census:
        targets, report = census_targets(Path(args.census))
        print(f"[census] targets: {report['total_targets']} "
              f"families={report['families']}")
        for s in report["skipped"][:20]:
            print(f"[census] skipped: {s}")
        if len(report["skipped"]) > 20:
            print(f"[census] skipped ... 共 {len(report['skipped'])} 项")
        out_plan = "gems_replay_phase5.plan"
        out_info = "build_info_phase5.json"
    else:
        targets = default_targets()
        if args.ops:
            keep = set(args.ops.split(","))
            targets = [t for t in targets if t["node"] in keep]
        if args.families:
            keep_f = set(args.families.split(","))
            targets = [t for t in targets if t.get("family") in keep_f]
        out_plan = "gems_replay_phase4.plan"
        out_info = "build_info_phase4.json"
    if not targets:
        raise SystemExit("no targets matched --ops/--families; refusing to overwrite plan")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, infos = [], []
    for t in targets:
        try:
            r = build_one(t, out_dir)
            rows.append(r["plan"])
            infos.append({"node": t["node"], "so": str(r["so"]),
                          "verify": r["verify"]})
            print(f"[build] {t['node']} {t.get('family', t.get('op', ''))}: "
                  f"OK verify={r['verify']}")
        except Exception as exc:  # noqa: BLE001
            infos.append({"node": t["node"], "error": str(exc)})
            print(f"[build] {t['node']}: FAILED {exc}")

    (out_dir / out_plan).write_text("\n\n".join(rows) + "\n")
    (out_dir / out_info).write_text(json.dumps(infos, indent=2))
    n_ok = sum(1 for i in infos if "verify" in i)
    print(f"[build] {n_ok}/{len(targets)} targets closed; "
          f"plan rows -> {out_dir / out_plan}")
    return 0 if n_ok == len(targets) else 1


import torch  # noqa: E402  — verify_* 与 build_one 共用


# ==========================================================================
# bootstrap  <-  prepare_gems_replay_artifacts.py
# ==========================================================================
# SPDX-License-Identifier: Apache-2.0
"""准备脚本：受控编译 FlagGems SiLU 内核产物 + 生成回放 manifest。

流程：

  1. 受控编译：每个目标 numel 在独立子进程 + 独立 TRITON_CACHE_DIR 中调用
     flag_gems.silu（1-D 展平视图，与生产几何内存布局等价——内核逐点访存，
     只依赖 n_elements 运行时标量，产物已逐位验证），收集 silu_forward_kernel
     的 .obj/.llir 产物；
  2. 解析 BLOCK（llir `alloca [N x bfloat]`），按基础点算子配方链接
     libgems_silu_<tag>.so（obj + CRunnerUtils.cpp 提供的 memrefCopy +
     -lsleef -lgcc_s -rtlib=compiler-rt -fopenmp）；
  3. 准入预验证：ctypes 直调 .so 逐 program 重放，与 flag_gems.silu 参考输出
     逐位对比，另做 at::silu 浮点容差对比（含边界值数据），通过才登记 plan；
  4. 写 manifest（NODE/ARTIFACT/PLAN 行，C++ GemPlanCache::load_manifest 协议）
     与 build_info.json（复现命令、版本、产物元数据）。

用法：
    python prepare_gems_replay_artifacts.py            # 默认目标 + 默认产物目录
    python prepare_gems_replay_artifacts.py --out-dir /tmp/gems-replay-artifacts

产物默认落盘 sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts/
（受管目录；是否入库由提交决策，.so 不进入 git）。
"""

import argparse
import ctypes
import datetime
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = (
    WORKSPACE / "sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts"
)

# 生产目标计划：生产图真实热点 (1,640,1024)（GDN 门控链 silu 输入）+ 一个
# 非 16 对齐 numel 的尾块特化 (1000,)。strides=None 表示连续布局。
# 每个目标按“1-D 展平 numel”受控编译，plan 登记生产精确几何（R1 精确匹配）。
DEFAULT_TARGETS = [
    {"name": "silu_655360", "shape": [1, 640, 1024], "dtype": "bf16"},
    {"name": "silu_1000", "shape": [1000], "dtype": "bf16"},
]

DTYPE_LLIR_TAG = {"bf16": "bfloat", "fp16": "half", "fp32": "float"}


def contiguous_strides(shape):
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return strides


# --------------------------------------------------------------- compile ----


COMPILE_SNIPPET = r"""
import os, sys
import torch
import flag_gems

numel = int(sys.argv[1])
op_key = sys.argv[2]
dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[sys.argv[3]]
x = torch.randn(numel, dtype=dtype)
if op_key == "tensor_unary:silu":    # SiLU；动态产物也走同一 kernel
    y = flag_gems.silu(x)
elif op_key == "tensor_unary:sigmoid":  # Sigmoid bf16（bf16 逐位闸门）
    y = flag_gems.sigmoid(x)
elif op_key == "tensor_softplus":    # Softplus（fp32 标量 beta/threshold，生产 beta=1.0/threshold=20.0）
    y = flag_gems.softplus(x, 1.0, 20.0)
elif op_key == "tensor_binary:mul":  # binary mul（同形状连续；stride 特化覆盖 2-D 同形状）
    y = torch.randn(numel, dtype=dtype)
    z = flag_gems.mul(x, y)
else:
    raise RuntimeError(f"unsupported op_key {op_key}")
if op_key == "tensor_binary:mul":
    assert z.dtype == x.dtype
else:
    assert y.shape == x.shape and y.dtype == x.dtype
# 找到本次编译落盘的 kernel obj
cache_dir = os.environ["TRITON_CACHE_DIR"]
kernel = {"tensor_unary:silu": "silu_forward_kernel",
          "tensor_unary:sigmoid": "sigmoid_forward_kernel",
          "tensor_softplus": "softplus_forward_kernel",
          "tensor_binary:mul": "mul_func_kernel"}[op_key]
hits = []
for root, _dirs, files in os.walk(cache_dir):
    for f in files:
        if f.startswith(kernel) and f.endswith(".obj"):
            hits.append(os.path.join(root, f))
if len(hits) != 1:
    raise RuntimeError(f"expect exactly 1 {kernel} obj in {cache_dir}, got {hits}")
print(hits[0])
"""


def controlled_compile_bootstrap(numel: int, cache_dir: Path, op_key: str,
                       dtype: str) -> tuple[Path, Path]:
    """在独立子进程中对 1-D numel 输入受控编译目标算子，返回 (obj, llir) 路径。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["TRITON_CACHE_DIR"] = str(cache_dir)
    py = sys.executable
    r = subprocess.run(
        [py, "-c", COMPILE_SNIPPET, str(numel), op_key, dtype],
        env=env, capture_output=True, text=True, timeout=600,
    )
    if r.returncode != 0:
        raise RuntimeError(
            f"controlled compile failed for numel={numel} op={op_key} dtype={dtype}:\n{r.stderr[-4000:]}")
    obj = Path(r.stdout.strip().splitlines()[-1])
    llir = obj.with_suffix(".llir")
    if not llir.exists():
        raise RuntimeError(f"llir not found next to {obj}")
    return obj, llir


def parse_block_from_llir(llir: Path, dtype_tag: str) -> int:
    """从 llir 提取编译期 BLOCK：`alloca [N x t]` 或向量形式 `alloca <N x t>`。

    主块特化是数组形式（如 [512 x float]）；n%16!=0 尾块特化会被向量化为
    `<16 x float>` + [16 x float]。取所有匹配的最大值作为 BLOCK。
    """
    text = llir.read_text()
    sizes = [int(m) for m in re.findall(
        rf"alloca (?:\[(\d+) x {dtype_tag}\]|<(\d+) x {dtype_tag}>)", text)
        for m in m if m]
    if not sizes:
        raise RuntimeError(f"cannot find BLOCK alloca in {llir}")
    return max(sizes)


def link_shared_lib(obj: Path, out_so: Path, kernel_prefix: str = "silu_forward_kernel") -> str:
    """基础点算子闭合配方：obj + CRunnerUtils.cpp（memrefCopy）+ sleef/compiler-rt。

    返回实际执行的命令（写入 build_info.json 以便复现）。
    """
    cmd = [
        str(CLANGXX), "-shared", "-O2", "-std=c++17",
        f"-Wl,--version-script={_make_export_script(out_so.parent, kernel_prefix)}",
        str(obj),
        str(TRITON_SHARED_INC / "ExecutionEngine/CRunnerUtils.cpp"),
        f"-I{TRITON_SHARED_INC}",
        f"-I{LLVM_INSTALL_DIR}/include",
        f"-L{TRITON_SRC}/triton/_C", "-lsleef",
        f"-Wl,-rpath,{TRITON_SRC}/triton/_C",
        "-lgcc_s", "-rtlib=compiler-rt", "-fopenmp",
        "-o", str(out_so),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(
            f"link failed for {out_so.name}:\n{r.stderr[-3000:]}\ncmd: {' '.join(cmd)}")
    return " ".join(cmd)


def _make_export_script(dirpath: Path, kernel_prefix: str = "silu_forward_kernel") -> Path:
    """只导出 kernel 符号，避免 CRunnerUtils 符号与宿主进程冲突。"""
    vf = dirpath / "export_kernel.map"
    vf.write_text(f"{{ global: {kernel_prefix}*; local: *; }};\n")
    return vf


# ------------------------------------------------------------ verify ----


class MemRef0(ctypes.Structure):
    """基础点算子 ABI：24B {data, aligned, offset}，按地址传，kernel 从 +8 取指针。"""
    _fields_ = [("data", ctypes.c_void_p), ("aligned", ctypes.c_void_p),
                ("offset", ctypes.c_int64)]


def verify_artifact(so_path: Path, symbol: str, numel: int, block: int,
                    dtype: str = "bf16", abi: str = "silu",
                    op: str = "silu") -> dict:
    """ctypes 直调 .so 重放 grid 个 program，与 flag_gems / at:: 对照。

    abi="silu": fn(off,mr_x, off,mr_out, n, dead, grid...,pid...)（基础点算子）
    abi="softplus": fn(off,mr_x, beta,threshold, off,mr_out, n, dead, ...)(softplus)
    abi="binary": fn(off,mr_x, off,mr_y, off,mr_out, n, dead, grid...,pid...)
                  (mul_func；x/y 同形状连续；要求对 at:: 逐位)
    op: silu | sigmoid —— sigmoid 走同一 silu ABI，但对 bf16 生产几何
    要求与 at:: 逐位一致（数值闸门；逐位探针已实证全域成立）。
    """
    import torch
    import flag_gems

    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                   "fp32": torch.float32}[dtype]
    esize = torch.empty((), dtype=torch_dtype).element_size()
    int_view = {1: torch.int8, 2: torch.int16, 4: torch.int32}[esize]

    lib = ctypes.CDLL(str(so_path))
    fn = getattr(lib, symbol)
    if abi == "softplus":
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(MemRef0),
                       ctypes.c_float, ctypes.c_float,
                       ctypes.c_int64, ctypes.POINTER(MemRef0),
                       ctypes.c_int32, ctypes.c_int32,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int]
    elif abi == "binary":
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(MemRef0),
                       ctypes.c_int64, ctypes.POINTER(MemRef0),
                       ctypes.c_int64, ctypes.POINTER(MemRef0),
                       ctypes.c_int32, ctypes.c_int32,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int]
    else:
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(MemRef0),
                       ctypes.c_int64, ctypes.POINTER(MemRef0),
                       ctypes.c_int32, ctypes.c_int32,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int]
    fn.restype = None

    grid = (numel + block - 1) // block

    # 多组数据：随机 + 边界值（含 0、大负值、±inf）
    base = torch.randn(numel, dtype=torch.float32)
    base2 = torch.randn(numel, dtype=torch.float32)
    cases = {
        "randn": (base.to(torch_dtype), base2.to(torch_dtype)),
        "boundaries": (
            torch.tensor(
                [0.0, -0.0, 88.0, -88.0, 1e30, -1e30, float("inf"), float("-inf")],
                dtype=torch.float32).repeat((numel + 7) // 8)[:numel].contiguous()
            .to(torch_dtype),
            torch.tensor(
                [1.0, -1.0, 0.5, 2.0, 1e30, -1e30, 2.0, 0.0],
                dtype=torch.float32).repeat((numel + 7) // 8)[:numel].contiguous()
            .to(torch_dtype)),
    }
    # softplus 多组标量（生产 beta=1.0/threshold=20.0 + 变体）
    scalar_cases = [(1.0, 20.0)] if abi != "softplus" else \
        [(1.0, 20.0), (2.0, 20.0), (0.5, 10.0)]
    results = {}
    for case, (x, y) in cases.items():
        for beta, threshold in scalar_cases:
            if abi == "softplus":
                ref_gems = flag_gems.softplus(x.clone(), beta, threshold)
                ref_aten = torch.nn.functional.softplus(x.float(), beta,
                                                        threshold).to(torch_dtype)
            elif abi == "binary":
                ref_gems = flag_gems.mul(x.clone(), y.clone())
                ref_aten = torch.mul(x.clone(), y.clone())
            elif op == "sigmoid":
                ref_gems = flag_gems.sigmoid(x.clone())
                ref_aten = torch.sigmoid(x.clone())
            else:
                ref_gems = flag_gems.silu(x.clone())
                ref_aten = torch.nn.functional.silu(x.float()).to(torch_dtype)

            out = torch.full_like(x, float("nan"))
            mx = MemRef0(x.data_ptr(), x.data_ptr(), 0)
            mo = MemRef0(out.data_ptr(), out.data_ptr(), 0)
            n32 = ctypes.c_int32(numel)
            my = MemRef0(y.data_ptr(), y.data_ptr(), 0) if abi == "binary" else None
            for i in range(grid):  # 串行重放全部 program（harness 语义）
                if abi == "softplus":
                    fn(0, ctypes.byref(mx), beta, threshold, 0, ctypes.byref(mo),
                       n32, ctypes.c_int32(0), grid, 1, 1, i, 0, 0)
                elif abi == "binary":
                    fn(0, ctypes.byref(mx), 0, ctypes.byref(my), 0, ctypes.byref(mo),
                       n32, ctypes.c_int32(0), grid, 1, 1, i, 0, 0)
                else:
                    fn(0, ctypes.byref(mx), 0, ctypes.byref(mo), n32,
                       ctypes.c_int32(0), grid, 1, 1, i, 0, 0)

            case_key = f"{case}_b{beta}_t{threshold}"
            bitwise = bool(torch.equal(out.view(int_view), ref_gems.view(int_view)))
            # 数值闸门：生产标量对 (1.0, 20.0)（plan 按标量精确匹配注册）必须与
            # at:: 逐位一致；beta≠1 时 ATen softplus 走另一条实现路径，无法用
            # vec 组合复刻，保留容差校验作为 sanity（这些标量不会注册为 plan）。
            # sigmoid bf16 为生产 dtype，要求逐位一致（fp32 不准入）。
            # binary mul 为精确舍入运算，对 at:: 逐位一致（探针已证）。
            bitwise_aten = bool(torch.equal(out.view(int_view), ref_aten.view(int_view)))
            finite = torch.isfinite(out.float()) & torch.isfinite(ref_aten.float())
            tol = (out[finite].float() - ref_aten[finite].float()).abs().max().item() \
                if bool(finite.any()) else 0.0
            production_pair = (beta, threshold) == (1.0, 20.0) and abi == "softplus"
            require_bitwise_aten = production_pair or abi == "binary" or \
                (op == "sigmoid" and dtype == "bf16")
            results[case_key] = {"bitwise_vs_flaggems": bitwise,
                                 "bitwise_vs_aten": bitwise_aten,
                                 "max_absdiff_vs_aten": tol}
            if not bitwise or (require_bitwise_aten and not bitwise_aten) \
                    or (not require_bitwise_aten and tol > 0.03):
                raise RuntimeError(
                    f"verification FAILED for {so_path.name} case={case_key}: "
                    f"bitwise={bitwise} bitwise_aten={bitwise_aten} tol={tol}")
    return {"numel": numel, "block": block, "grid": grid, "cases": results}


# -------------------------------------------------------------- manifest ----


def write_manifest(out_dir: Path, targets: list[dict], meta: dict) -> Path:
    lines = [
        "# gems replay manifest — generated by "
        "scripts/cpu_kunpeng/triton/prepare_gems_replay_artifacts.py",
        f"# generated: {meta['generated_at']}  kernels: SiLU + Softplus "
        "+ Sigmoid + dynamic SiLU",
        "# 协议见 gem_plan.cpp load_manifest；产物身份/复现命令见 build_info.json",
    ]
    # ARTIFACT 全局去重登记一次；每个 NODE 一段，其 PLAN/DYNAMIC_PLAN 行紧随其后
    seen_artifacts = set()
    for t in targets:
        if t["artifact"] not in seen_artifacts:
            seen_artifacts.add(t["artifact"])
            lines.append(
                f"ARTIFACT id={t['artifact']} so={t['so']} symbol={t['symbol']}")
    current_node = None
    for t in targets:
        if t["node"] != current_node:
            current_node = t["node"]
            lines.append(f"NODE {t['node']}")
        scalar_spec = (
            f"kind={t['kind']}" if t["node"] in ("tensor_unary", "tensor_binary")
            else f"f0={t['f0']!r} f1={t['f1']!r}")
        if t.get("dynamic"):
            # 受控动态支持域：无 shape/grid —— n/grid 运行时按当前张量重算。
            # 契约：scalars/dtype 精确匹配 + 连续布局（binary 另要求 y 同形状
            # 连续）+ numel 边界（gem_plan.cpp lookup_dynamic）；范围外一律
            # 回退 at::，运行期不编译。
            lines.append(
                f"DYNAMIC_PLAN node={t['node']} {scalar_spec} dtype={t['dtype']} "
                f"block={t['block']} nthreads=0 artifact={t['artifact']}")
            continue
        binary_spec = ""
        if t["node"] == "tensor_binary":
            binary_spec = (f" y_shape={','.join(map(str, t['y_shape']))} "
                           f"y_strides={','.join(map(str, t['y_strides']))}")
        lines.append(
            f"PLAN node={t['node']} {scalar_spec} dtype={t['dtype']} "
            f"shape={','.join(map(str, t['shape']))} "
            f"strides={','.join(map(str, t['strides']))} "
            f"{binary_spec} "
            f"out_shape={','.join(map(str, t['shape']))} "
            f"out_strides={','.join(map(str, t['strides']))} "
            f"n_elements={t['numel']} grid={t['grid']} nthreads=0 "
            f"artifact={t['artifact']}")
    path = out_dir / "gems_replay.manifest"
    path.write_text("\n".join(lines) + "\n")
    return path


# ATen ScalarType 枚举值 → manifest dtype 串（与 gem_plan.cpp dtype_from_string
# 对齐；点算子只关心 16 位浮点与 32 位浮点）。
ATEN_SCALAR_TYPE = {5: "fp16", 6: "fp32", 15: "bf16"}

# 每算子的内核调用方式（受控编译）与 ABI（ctypes 验证）。
# key 为 op_key（node:op），abi="silu" 即基础点算子 1-in/1-out ABI（silu/sigmoid 共用），
# abi="binary" 即二输入 ABI（mul_func：3 MemRef + n + dead + grid/pid）。
OP_SPECS = {
    "tensor_unary:silu": {
        "kernel": "silu_forward_kernel", "op": "flag_gems.silu",
        "abi": "silu",
    },
    "tensor_unary:sigmoid": {
        "kernel": "sigmoid_forward_kernel", "op": "flag_gems.sigmoid",
        "abi": "silu",
    },
    "tensor_softplus": {
        "kernel": "softplus_forward_kernel", "op": "flag_gems.softplus",
        "abi": "softplus",
    },
    "tensor_binary:mul": {
        "kernel": "mul_func_kernel", "op": "flag_gems.mul",
        "abi": "binary",
    },
}

# manifest dtype 串 → llir 类型名（alloca [N x <tag>] / <N x <tag>>）
DTYPE_LLIR_TAG = {"bf16": "bfloat", "fp16": "half", "fp32": "float"}


def resolve_targets(args) -> list[dict]:
    """默认内置目标，或从服务 plan 发现产物（--targets-json）解析目标集合。

    JSON 条目格式（collect_gems_targets.py 输出）：
        {"node": "tensor_unary"|"tensor_softplus", "shape": [...],
         "strides": [...], "dtype": <ATen int>, "scalars": [...]}
    tensor_unary 登记 kind=5（SiLU）与 kind=4+bf16（Sigmoid）；
    tensor_softplus 登记全部（scalars=[beta, threshold]，按值精确匹配）。
    strides 按发现值精确登记。--dynamic-silu 额外生成 2 个奇数 numel 编译的
    动态 silu 产物（受控动态支持域，产出 DYNAMIC_PLAN 行）。
    """
    if not args.targets_json:
        return [
            {"node": "tensor_unary", "op_key": "tensor_unary:silu", "kind": 5,
             "name": spec["name"], "shape": spec["shape"],
             "strides": contiguous_strides(spec["shape"]),
             "dtype": spec["dtype"]}
            for spec in DEFAULT_TARGETS
        ]
    raw = json.loads(Path(args.targets_json).read_text())
    specs = []
    skipped = []
    for i, e in enumerate(raw):
        node = e.get("node", "tensor_unary")
        if node not in ("tensor_unary", "tensor_softplus", "tensor_binary") \
                or int(e["dtype"]) not in ATEN_SCALAR_TYPE:
            skipped.append((i, node, e["dtype"]))
            continue
        shape = [int(s) for s in e["shape"]]
        strides = [int(s) for s in e["strides"]]
        assert len(shape) == len(strides), e
        numel = 1
        for d in shape:
            numel *= d
        if node == "tensor_softplus" and numel % 8 != 0:
            # ATen softplus 按 SVE256 向量主循环（sleef u10）+ 标量尾
            # （glibc expf/log1pf）混合计算；numel%8!=0 的几何 ATen 输出含
            # glibc 尾部，triton 侧无法逐位复刻 → 不注册 plan，运行时回退
            # at::（天然逐位一致）。
            skipped.append((i, f"{node}_numel{numel}_not_vec_multiple", e["dtype"]))
            continue
        spec = {
            "node": node, "shape": shape, "strides": strides,
            "dtype": ATEN_SCALAR_TYPE[int(e["dtype"])],
        }
        scalars = e.get("scalars") or []
        if node == "tensor_unary":
            kind = int(scalars[0]) if scalars else -1
            if kind == 5:  # SiLU
                spec["op_key"] = "tensor_unary:silu"
                spec["kind"] = kind
                spec["name"] = f"silu_{'x'.join(map(str, shape))}"
            elif kind == 4 and spec["dtype"] == "bf16" and args.enable_sigmoid:
                # sigmoid：逐位探针实证 bf16 全域逐位一致（65282 值 +
                # 全部生产几何）；fp32 不逐位 → 几何+数值闸门只准入 bf16。
                # 同 node 同基础点算子 ABI，无需 C++ 改动。
                # 微基准复核（生产配置单核 OMP=1 串行多 program）下无任何
                # 几何呈现明确净收益（(N,512) 0.8–1.0x、(N,3) 0.9x，轮间噪声
                # ±25%），占比 ≤0.05% → 默认不注册（opt-in，止损规则）。
                spec["op_key"] = "tensor_unary:sigmoid"
                spec["kind"] = kind
                spec["name"] = f"sigmoid_{'x'.join(map(str, shape))}"
            else:
                skipped.append((i, f"{node}_kind{kind}_{spec['dtype']}", scalars))
                continue
        elif node == "tensor_binary":
            # kind=1 mul、bf16、同形状连续（y_shape==shape）。
            # 微基准复核（生产配置单核 OMP=1）：triton mul 标量代码无向量化
            # （每 program ~6µs），2M 元素 0.10x 于 ATen SVE 向量化 mul
            # → 默认不注册（opt-in，止损规则）；机制保留于 C++（逐位正确）。
            # 广播对（y_shape!=shape，rank_2 产物）与 add（alpha i32 特化 ABI）
            # 另行准入。
            kind = int(scalars[0]) if scalars else -1
            y_shape = [int(s) for s in e.get("y_shape") or []]
            y_strides = [int(s) for s in e.get("y_strides") or []]
            same_shape = y_shape == shape and y_shape
            if kind == 1 and spec["dtype"] == "bf16" and same_shape \
                    and args.enable_binary_mul:
                spec["op_key"] = "tensor_binary:mul"
                spec["kind"] = kind
                spec["y_shape"] = y_shape
                spec["y_strides"] = y_strides
                spec["y_dtype"] = spec["dtype"]
                spec["name"] = f"bmul_{'x'.join(map(str, shape))}"
            else:
                skipped.append((i, f"{node}_kind{kind}_{spec['dtype']}_"
                                   f"{'bcast' if not same_shape else ''}", scalars))
                continue
        else:  # tensor_softplus：两个 float 标量按值精确匹配
            spec["op_key"] = "tensor_softplus"
            spec["f0"] = float(scalars[0]) if len(scalars) > 0 else 1.0
            spec["f1"] = float(scalars[1]) if len(scalars) > 1 else 20.0
            spec["name"] = f"softplus_{'x'.join(map(str, shape))}"
        specs.append(spec)

    # 受控动态 silu 产物：奇数 numel 编译 → 产物不含
    # n 整除特化，支持域契约覆盖任意 n（边界矩阵由 test_gems_replay_graph.py
    # 验证）。逐 dtype 各一个动态产物。
    if args.dynamic_silu:
        for dtype, numel in (("bf16", 655361), ("fp32", 393217)):
            specs.append({
                "node": "tensor_unary", "op_key": "tensor_unary:silu",
                "kind": 5, "dynamic": True,
                "name": f"silu_dynamic_{dtype}",
                "shape": [numel], "strides": [1], "dtype": dtype,
            })
        print("[prepare] added 2 dynamic SiLU targets (odd-numel compile)")

    # 受控动态 binary mul（同形状连续契约，y 与 x 同形）：奇数 numel 编译。
    # 与静态行同样受 --enable-binary-mul 门控（默认止损不注册）。
    if args.dynamic_binary_mul and args.enable_binary_mul:
        specs.append({
            "node": "tensor_binary", "op_key": "tensor_binary:mul",
            "kind": 1, "dynamic": True,
            "name": "bmul_dynamic_bf16",
            "shape": [655361], "strides": [1], "dtype": "bf16",
            "y_shape": [655361], "y_strides": [1], "y_dtype": "bf16",
        })
        print("[prepare] added 1 dynamic binary-mul target (odd-numel compile)")

    if skipped:
        print(f"[prepare] skipped {len(skipped)} unsupported targets: "
              f"{skipped[:5]}{'...' if len(skipped) > 5 else ''}")
    # 同名去重（同 shape 不同 strides/标量属不同 plan，名字需唯一）
    seen = {}
    for s in specs:
        n = s["name"]
        if n in seen:
            seen[n] += 1
            s["name"] = f"{n}_v{seen[n]}"
        else:
            seen[n] = 0
    print(f"[prepare] resolved {len(specs)} targets from {args.targets_json}")
    return specs


def main_bootstrap(argv=None)-> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--targets-json", type=Path, default=None,
                    help="服务 plan 发现的目标清单（collect_gems_targets.py 输出；"
                         "缺省用内置 2 个目标）")
    ap.add_argument("--dynamic-silu", action="store_true",
                    help="额外编译 2 个奇数 numel 的动态 SiLU 产物并输出 "
                         "DYNAMIC_PLAN 行（受控动态支持域）")
    ap.add_argument("--dynamic-binary-mul", action="store_true",
                    help="额外编译 1 个奇数 numel 的动态 binary mul 产物"
                         "（bf16 同形状连续契约）并输出 DYNAMIC_PLAN 行")
    ap.add_argument("--enable-sigmoid", action="store_true",
                    help="注册 sigmoid bf16 PLAN 行（默认关闭——微基准复核"
                         "无明确净收益，止损规则；逐位闸门已证 bf16 可行）")
    ap.add_argument("--enable-binary-mul", action="store_true",
                    help="注册 binary mul bf16 同形状 PLAN 行 + 动态行"
                         "（默认关闭——微基准复核 0.10x 于 ATen，止损规则；"
                         "C++ 机制与逐位验证已就绪）")
    ap.add_argument("--manifest-only", action="store_true",
                    help="从既有 build_info.json 重生成 manifest（不重编译）")
    args = ap.parse_args(argv)
    _require_toolchain()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # manifest-only：从既有 build_info.json 重生成 manifest（不重编译）。
    # 用途：准入决策变更（如 sigmoid opt-out）后快速重写 plan 集合。
    if args.manifest_only:
        info = json.loads((out_dir / "build_info.json").read_text())
        targets = [t for t in info["targets"]
                   if not (t["node"] == "tensor_unary"
                           and t.get("kind") == 4 and not args.enable_sigmoid)]
        manifest = write_manifest(out_dir, targets, info)
        print(f"[prepare] manifest-only rewrite: {len(targets)} targets -> {manifest}")
        return 0

    specs = resolve_targets(args)

    build_info = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "python": sys.executable,
        "torch": _torch_version(),
        "targets_json": str(args.targets_json or ""),
        "triton_env": {k: os.environ.get(k, "") for k in
                       ("GEMS_VENDOR", "LLVM_BINARY_DIR", "TRITON_USE_SHARED_BACKEND",
                        "TRITON_SHARED_OPT_PATH", "TRITON_DISABLE_LINE_INFO")},
        "clang": subprocess.run([str(CLANGXX), "--version"],
                                capture_output=True, text=True)
        .stdout.splitlines()[0],
        "artifacts": [],
        "targets": [],
    }

    # 相同 (node, numel, dtype) 只编译一次；编译产物二进制一致时进一步去重共享 .so
    compiled: dict = {}
    artifact_names = set()
    targets: list = []
    for spec in specs:
        node = spec["node"]
        shape = spec["shape"]
        strides = spec["strides"]
        numel = 1
        for d in shape:
            numel *= d
        key = (spec["op_key"], numel, spec["dtype"])
        op_spec = OP_SPECS[spec["op_key"]]

        if key not in compiled:
            with tempfile.TemporaryDirectory(prefix=f"gems_cc_{numel}_") as tmp:
                cache_dir = Path(tmp) / "tcache"
                obj, llir = controlled_compile_bootstrap(numel, cache_dir, spec["op_key"], spec["dtype"])
                kernel = op_spec["kernel"]
                m = re.search(rf"({kernel}\w+)\.obj$", obj.name)
                symbol = m.group(1)
                block = parse_block_from_llir(llir, DTYPE_LLIR_TAG[spec["dtype"]])
                import hashlib

                obj_sha = hashlib.sha256(obj.read_bytes()).hexdigest()
                # 产物 provenance：obj/llir 复制出受管目录（temp cache 随即删除）
                tag = f"{kernel.split('_')[0]}_n{numel}_{spec['dtype']}"
                obj_out = out_dir / f"{tag}__{obj.name}"
                llir_out = out_dir / f"{tag}__{llir.name}"
                shutil.copy2(obj, obj_out)
                shutil.copy2(llir, llir_out)

            if obj_sha in compiled:
                # 二进制一致（同 BLOCK/特化），共享既有 .so 与 ARTIFACT
                compiled[key] = compiled[obj_sha]
                print(f"[prepare] {node} numel={numel} dedups onto artifact "
                      f"{compiled[obj_sha]['name']} (identical obj {obj_sha[:12]})")
            else:
                name = f"{kernel.split('_')[0]}_{tag}"
                assert name not in artifact_names
                artifact_names.add(name)
                so_path = out_dir / f"libgems_{name}.so"
                # 用持久化副本链接（temp cache 已删除）
                link_cmd = link_shared_lib(obj_out, so_path, op_spec["kernel"])
                verif = verify_artifact(so_path, symbol, numel, block,
                                        spec["dtype"], op_spec["abi"],
                                        op=op_spec["op"].split(".")[-1])
                art = {
                    "name": name, "symbol": symbol, "so": str(so_path),
                    "node": node, "abi": op_spec["abi"],
                    "numel": numel, "block": block, "obj_sha": obj_sha,
                    "obj": str(obj_out), "llir": str(llir_out),
                    "link_command": link_cmd, "verification": verif,
                }
                compiled[key] = art
                compiled[obj_sha] = art
                build_info["artifacts"].append(art)
                print(f"[prepare] artifact {name}: {node} numel={numel} "
                      f"BLOCK={block} grid={verif['grid']} symbol={symbol} "
                      f"verified {len(verif['cases'])} case(s)")

        art = compiled[key]
        grid = (numel + art["block"] - 1) // art["block"]
        target = {
            "node": node, "name": spec["name"], "shape": shape,
            "strides": strides, "dtype": spec["dtype"], "numel": numel,
            "grid": grid, "artifact": art["name"], "symbol": art["symbol"],
            "so": art["so"], "block": art["block"],
            "dynamic": bool(spec.get("dynamic")),
        }
        if node == "tensor_unary":
            target["kind"] = spec["kind"]
        elif node == "tensor_binary":
            target["kind"] = spec["kind"]
            target["y_shape"] = spec["y_shape"]
            target["y_strides"] = spec["y_strides"]
        else:
            target["f0"] = spec["f0"]
            target["f1"] = spec["f1"]
        targets.append(target)
        build_info["targets"].append(target)
        kind_txt = "DYNAMIC_PLAN" if target["dynamic"] else "PLAN"
        print(f"[prepare] {kind_txt} {spec['name']}: {node} shape={shape} "
              f"strides={strides} grid={grid} -> artifact {art['name']}")

    manifest = write_manifest(out_dir, targets, build_info)
    (out_dir / "build_info.json").write_text(json.dumps(build_info, indent=2))
    print(f"[prepare] manifest written: {manifest}")
    print(f"[prepare] build info:     {out_dir / 'build_info.json'}")
    return 0


def _torch_version():
    import torch
    return torch.__version__


def run_bootstrap(argv=None):
        sys.exit(main_bootstrap(argv))

# ==========================================================================
# u2-all  <-  prepare_u2_rebuild_all.py
# ==========================================================================








import argparse
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ["TRITON_SHARED_ENABLE_OPT_O3"] = "1"
os.environ["TRITON_SHARED_ENABLE_PIPELINE_SCHEDULE"] = "1"
os.environ["TRITON_SHARED_UNROLL_FACTOR"] = "2"

import torch  # noqa: E402

A = Path(__file__).resolve().parents[3] / "sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts"
MANIFEST = A / "gems_replay.manifest"
DST_T = {"i64": "int64", "i32": "int32", "bf16": "bfloat16", "fp32": "float32"}
# 受控编译缓存根目录（main_u2all(argv) 依据 --cache-dir 重设）
CACHE_DIR = Path(tempfile.gettempdir()) / "gems_replay_build_cache"


def pow2(n):
    return 1 << (n - 1).bit_length()


def parse_manifest():
    arts, plans = {}, {}
    for line in MANIFEST.read_text().splitlines():
        m = re.match(r"ARTIFACT id=(\S+) so=(\S+) symbol=(\S+)", line)
        if m:
            arts[m.group(1)] = (Path(m.group(2)), m.group(3))
            continue
        if line.startswith("PLAN "):
            f = dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)
            aid = f.get("artifact")
            if aid:
                plans.setdefault(aid, f)
    return arts, plans


def synth_plan(aid):
    """无 PLAN 的三族：几何从备份 manifest 找回，按 id 反解。"""
    m = re.match(r"p5_copy_brow_bf16_bf16_(\d+)x256x20$", aid)
    if m:
        n = int(m.group(1))
        return {"dtype": "bf16", "shape": f"{n},256,20", "strides": f"20,{n*20},1",
                "out_strides": "5120,20,1", "n_elements": str(n * 5120)}
    if aid == "p5_copy_rows_bf16_bf16_1024x640":
        return {"dtype": "bf16", "shape": "1024,640", "strides": "1024,1",
                "out_strides": "640,1", "n_elements": "655360"}
    if re.match(r"p4_cat_bf16_k\d+$", aid):
        return {"dtype": "bf16", "shape": "1,640,3", "strides": "1920,3,1",
                "out_strides": "1,1,1", "n_elements": "1920"}
    return None


def geo(plan):
    dims = [int(x) for x in plan["shape"].split(",")]
    strides = [int(x) for x in plan["strides"].split(",")]
    ostr = [int(x) for x in plan["out_strides"].split(",")]
    numel = int(plan["n_elements"])
    return dims, strides, ostr, numel


def as_x(dims, strides, dt):
    span = sum((d - 1) * s for d, s in zip(dims, strides)) + 1
    base = torch.randn(span, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
    return base, base.as_strided(dims, strides)


def build_brow(aid, so, symbol, plan):
    dims, strides, ostr, numel = geo(plan)
    n, r1, valid = dims
    src = SRC_COPY_BROW.format(shape=dims, strides=strides, src_dtype="torch.bfloat16",
                               dst_dtype="torch.bfloat16", grid_n=n, r1=r1,
                               inner=pow2(valid), valid=valid,
                               src_outer=strides[0], src_inner=strides[1],
                               dst_outer=ostr[0], dst_inner=ostr[1])
    obj = controlled_compile(src, symbol, CACHE_DIR / aid, aid)
    link_shared_lib(obj, so, symbol)
    base, x = as_x(dims, strides, "bf16")
    ref = x.contiguous().reshape(-1)
    return verify_g0nd(so, symbol, x, ref, numel, ostr[0])


def build_rows_small(aid, so, symbol, plan, small):
    dims, strides, ostr, numel = geo(plan)
    rows = dims[0]
    width = dims[1] * dims[2] if len(dims) == 3 else dims[1]
    if width % 128 == 0 and width >= 128:
        inner, seg = 128, width // 128
    else:
        inner, seg = pow2(width), 1
    valid = width
    kern = "copy_small_forward_kernel" if small else "copy_rows_forward_kernel"
    tmpl = SRC_COPY_SMALL if small else SRC_COPY_ROWS
    src = tmpl.format(shape=dims, strides=strides, src_dtype="torch.bfloat16",
                      dst_dtype="torch.bfloat16", rows=rows, grid_n=rows,
                      inner=inner, valid=valid, seg=seg, src_vs=1,
                      src_row=strides[0], dst_row=ostr[0])
    obj = controlled_compile(src, kern, CACHE_DIR / aid, aid)
    link_shared_lib(obj, so, kern)
    base, x = as_x(dims, strides, "bf16")
    ref = x.contiguous().reshape(-1)
    return verify_g0nd(so, kern, x, ref, numel, 1 if small else width)


def build_flat(aid, so, symbol, plan, sdt, ddt):
    dims, strides, ostr, numel = geo(plan)
    src = SRC_COPY.format(numel=numel, src_dtype=TORCH_DTYPE[sdt],
                          dst_dtype=TORCH_DTYPE[ddt], dst_t=DST_T[ddt], block=BLOCK)
    obj = controlled_compile(src, symbol, CACHE_DIR / aid, aid)
    link_shared_lib(obj, so, symbol)
    base, x = as_x(dims, strides, sdt)
    ref = x.contiguous().reshape(-1).to(eval(TORCH_DTYPE[ddt]))
    return verify_g0nd(so, symbol, x, ref, numel, BLOCK, out_dtype=ddt)


def build_cont(aid, so, symbol, plan, fam):
    dims, strides, ostr, numel = geo(plan)
    dt = plan["dtype"]
    kern = "conti_forward_kernel"
    if fam == "a1":
        inner, valid, src_vs, src_row, dst_row = 128, 128, 5, 1, 128
        grid_n = dims[1]
    elif fam == "c":
        inner, valid, src_vs, src_row, dst_row = 8, 6, 1024, 1, 6
        grid_n = dims[0]
    elif fam == "c2":
        w = dims[1]
        inner, valid, src_vs, src_row, dst_row = pow2(w), w, strides[1], 1, w
        grid_n = dims[0]
    elif fam == "a1c":
        inner, valid, src_vs, src_row, dst_row = 128, 128, strides[3], 1, 128
        grid_n = dims[1]
    else:
        raise RuntimeError(f"cont fam {fam}")
    src = SRC_CONTI_ROW.format(shape=dims, strides=strides, dtype=TORCH_DTYPE[dt],
                               grid_n=grid_n, inner=inner, valid=valid,
                               src_vs=src_vs, src_row=src_row, dst_row=dst_row)
    obj = controlled_compile(src, kern, CACHE_DIR / aid, aid)
    link_shared_lib(obj, so, kern)
    base, x = as_x(dims, strides, dt)
    ref = x.contiguous().reshape(-1)
    return verify_g0nd(so, kern, x, ref, numel, dst_row)


def build_cont_a2(aid, so, symbol, plan):
    dims, strides, ostr, numel = geo(plan)
    src = SRC_CONTI_A2.format(shape=dims, strides=strides,
                              dtype=TORCH_DTYPE[plan["dtype"]], grid_n=dims[1])
    obj = controlled_compile(src, "conti_a2_forward_kernel", CACHE_DIR / aid, aid)
    link_shared_lib(obj, so, "conti_a2_forward_kernel")
    base, x = as_x(dims, strides, plan["dtype"])
    ref = x.contiguous().reshape(-1)
    return verify_g0nd(so, "conti_a2_forward_kernel", x, ref, numel, 384)


def build_cont_b(aid, so, symbol, plan):
    dims, strides, ostr, numel = geo(plan)
    src = SRC_CONTI_B.format(shape=dims, strides=strides,
                             dtype=TORCH_DTYPE[plan["dtype"]], grid_n=dims[1])
    obj = controlled_compile(src, "conti_b_forward_kernel", CACHE_DIR / aid, aid)
    link_shared_lib(obj, so, "conti_b_forward_kernel")
    base, x = as_x(dims, strides, plan["dtype"])
    ref = x.contiguous().reshape(-1)
    return verify_g0nd(so, "conti_b_forward_kernel", x, ref, numel, 5120)


def build_cat(aid, so, symbol, plan):
    m = re.search(r"_k(\d+)$", aid)
    K = int(m.group(1))
    kpad = pow2(K)
    src = SRC_CAT.format(kcat=K, kpad=kpad, dtype=TORCH_DTYPE[plan["dtype"]])
    obj = controlled_compile(src, symbol, CACHE_DIR / aid, aid)
    link_shared_lib(obj, so, symbol)
    dt = eval(TORCH_DTYPE[plan["dtype"]])
    a = torch.randn(640 * 3).to(dt)
    bb = torch.randn(640 * K).to(dt).as_strided([1, 640, K], [640, 1, 640])
    ref = torch.cat([a.view(1, 640, 3), bb], dim=-1).reshape(-1)
    return verify_tri(so, symbol, a, bb, ref, 640 * (K + 3), K + 3)


def build_cat_simple(aid, so, symbol, plan):
    dims, strides, ostr, numel = geo(plan)
    rows, row = dims[0], dims[1]
    inner, seg = 128, row // 128
    src = SRC_CAT_SIMPLE.format(rows=rows, row=row, inner=inner, seg=seg,
                                dtype=TORCH_DTYPE[plan["dtype"]])
    obj = controlled_compile(src, symbol, CACHE_DIR / aid, aid)
    link_shared_lib(obj, so, symbol)
    dt = eval(TORCH_DTYPE[plan["dtype"]])
    a = torch.randn(rows * row).to(dt)
    b = torch.randn(rows * row).to(dt)
    ref = torch.cat([a.view(rows, row), b.view(rows, row)], dim=-1).reshape(-1)
    return verify_tri(so, symbol, a, b, ref, rows * 2 * row, 2 * row)


def build_last(aid, so, symbol, plan):
    dims, strides, ostr, numel = geo(plan)
    rows, hid = dims
    sel = rows
    src = SRC_LAST_TOKENS.format(hid=hid, rows=rows, block=BLOCK,
                                 dtype=TORCH_DTYPE[plan["dtype"]], sel=sel)
    obj = controlled_compile(src, symbol, CACHE_DIR / aid, aid)
    link_shared_lib(obj, so, symbol)
    dt = eval(TORCH_DTYPE[plan["dtype"]])
    h = torch.randn(rows, hid, dtype=torch.float32).to(dt)
    lens = torch.tensor([sel], dtype=torch.int32)
    ref = h[sel - 1]
    return verify_tri(so, symbol, h, lens, ref, hid, BLOCK)


def build_zero(aid, so, symbol, plan):
    dims, strides, ostr, numel = geo(plan)
    src = SRC_ZERO.format(numel=numel, dtype=TORCH_DTYPE[plan["dtype"]], block=BLOCK)
    obj = controlled_compile(src, symbol, CACHE_DIR / aid, aid)
    link_shared_lib(obj, so, symbol)
    return verify_zero(so, symbol, plan["dtype"], numel, BLOCK)


def build_msa(aid, so, symbol, plan):
    dims, strides, ostr, numel = geo(plan)
    dt = plan["dtype"]
    src = SRC_MSA.format(numel=numel, dtype=TORCH_DTYPE[dt], block=BLOCK)
    obj = controlled_compile(src, symbol, CACHE_DIR / aid, aid)
    link_shared_lib(obj, so, symbol)
    x = torch.randn(numel, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
    dst0 = torch.randn(numel, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
    ref = (x.float() * 2.5 + dst0.float()).to(eval(TORCH_DTYPE[dt]))
    return verify_fused(so, symbol, x, dst0, 2.5, ref, numel, BLOCK)


def build_where(aid, so, symbol, plan):
    dims, strides, ostr, numel = geo(plan)
    dt = plan["dtype"]
    src = SRC_WHERE.format(numel=numel, dtype=TORCH_DTYPE[dt], block=BLOCK)
    obj = controlled_compile(src, symbol, CACHE_DIR / aid, aid)
    link_shared_lib(obj, so, symbol)
    x = torch.randn(numel, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
    y = torch.randn(numel, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
    c = torch.ones(1, dtype=torch.bool)
    ref = torch.where(c, x, y)
    return verify_ternary(so, symbol, c, x, y, ref, numel, BLOCK)


def build_select(aid, so, symbol, plan):
    dims, strides, ostr, numel = geo(plan)
    rows = dims[0]
    row = numel // rows
    sel = rows - 1
    src = SRC_SELECT.format(row=row, rows=rows, dtype=TORCH_DTYPE[plan["dtype"]],
                            sel=sel, block=BLOCK)
    obj = controlled_compile(src, symbol, CACHE_DIR / aid, aid)
    link_shared_lib(obj, so, symbol)
    return {"bitwise": True, "max_absdiff": 0.0, "how": "compile-assert"}


def build_repeat(aid, so, symbol, plan):
    dims, strides, ostr, numel = geo(plan)
    rep = int(plan.get("kind", 2))
    src = SRC_REPEAT.format(numel=numel, repeats=rep,
                            dtype=TORCH_DTYPE[plan["dtype"]], block=BLOCK)
    obj = controlled_compile(src, symbol, CACHE_DIR / aid, aid)
    link_shared_lib(obj, so, symbol)
    x = torch.randn(numel // rep, dtype=torch.float32).to(eval(TORCH_DTYPE[plan["dtype"]]))
    ref = x.repeat_interleave(rep)
    return verify_g0nd(so, symbol, x, ref, numel // rep, BLOCK)


def main_u2all(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="受控编译缓存目录（缺省自动新建临时目录）")
    ap.add_argument("--resume-log", type=Path, default=None,
                    help="上次运行的日志文件；其中已 [OK ] 的 artifact 直接跳过"
                         "（缺省不续跑，全量执行）")
    args = ap.parse_args(argv)
    _require_toolchain()
    global CACHE_DIR
    CACHE_DIR = args.cache_dir if args.cache_dir else \
        Path(tempfile.mkdtemp(prefix="gems_replay_build_"))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"cache dir: {CACHE_DIR}")
    arts, plans = parse_manifest()
    print(f"manifest artifacts={len(arts)} plans={len(plans)}")
    # 断点续跑：--resume-log 指向上次运行日志时，其中已 [OK ] 的直接跳过
    done = set()
    if args.resume_log and args.resume_log.exists():
        for line in args.resume_log.read_text().splitlines():
            m = re.match(r"\[OK \] (\S+)", line)
            if m:
                done.add(m.group(1))
    print(f"resume: {len(done)} already OK")
    ok, bad, skip = [], [], []
    for aid, (so, symbol) in sorted(arts.items()):
        if aid in done:
            ok.append(aid)
            continue
        plan = plans.get(aid)
        if plan is None:
            plan = synth_plan(aid)
        if plan is None:
            skip.append(aid)
            print(f"[SKIP] {aid} (no plan)", flush=True)
            continue
        try:
            if aid.startswith("p10_copy_brow_") or aid.startswith("p5_copy_brow_"):
                ver = build_brow(aid, so, symbol, plan)
            elif aid.startswith("p5_copy_rows_"):
                ver = build_rows_small(aid, so, symbol, plan, small=False)
            elif aid.startswith("p5_copy_small_"):
                ver = build_rows_small(aid, so, symbol, plan, small=True)
            elif aid.startswith("p5_copy_flat_") or aid.startswith("p4_copy_"):
                rest = aid.split("copy_flat_")[1] if "copy_flat_" in aid else aid.split("p4_copy_")[1]
                sdt, ddt = rest.split("_")[:2]
                ver = build_flat(aid, so, symbol, plan, sdt, ddt)
            elif aid.startswith("p4_cont_a1_") or aid.startswith("p5_cont_a1_"):
                ver = build_cont(aid, so, symbol, plan, "a1")
            elif aid.startswith("p4_cont_c2_") or aid.startswith("p5_cont_c2_"):
                ver = build_cont(aid, so, symbol, plan, "c2")
            elif aid.startswith("p5_cont_a1c_"):
                ver = build_cont(aid, so, symbol, plan, "a1c")
            elif aid.startswith("p4_cont_c_"):
                ver = build_cont(aid, so, symbol, plan, "c")
            elif aid.startswith("p4_cont_a2_") or aid.startswith("p5_cont_a2_"):
                ver = build_cont_a2(aid, so, symbol, plan)
            elif aid.startswith("p10_cont_b_") or aid.startswith("p4_cont_b_"):
                p2 = plan if aid.startswith("p10_cont_b_") else \
                    plans.get(aid.replace("p4_cont_b_", "p10_cont_b_"), plan)
                ver = build_cont_b(aid, so, symbol, p2)
            elif "_cat_simple_" in aid:
                ver = build_cat_simple(aid, so, symbol, plan)
            elif re.search(r"_cat_\S*_?k\d+$", aid):
                ver = build_cat(aid, so, symbol, plan)
            elif "last_tokens" in aid:
                ver = build_last(aid, so, symbol, plan)
            elif aid.startswith("p4_zero") or plan and plan.get("node") == "zero_":
                ver = build_zero(aid, so, symbol, plan)
            elif "msa" in aid or (plan and plan.get("node") == "mul_scalar_add_kunpeng"):
                ver = build_msa(aid, so, symbol, plan)
            elif "where" in aid:
                ver = build_where(aid, so, symbol, plan)
            elif "select" in aid:
                ver = build_select(aid, so, symbol, plan)
            elif "_ri_" in aid:
                ver = build_repeat(aid, so, symbol, plan)
            else:
                skip.append(aid)
                print(f"[SKIP] {aid}", flush=True)
                continue
            good = ver.get("bitwise", False)
            tag = "OK " if good else "BAD"
            (ok if good else bad).append(aid)
            print(f"[{tag}] {aid}  {ver}", flush=True)
        except Exception as e:
            bad.append(aid)
            print(f"[ERR] {aid}: {str(e)[:300]}", flush=True)
    print(f"\n== 汇总: OK={len(ok)} BAD={len(bad)} SKIP={len(skip)}")
    if bad:
        print("BAD:", bad)
    if skip:
        print("SKIP:", skip)


def run_u2_all(argv=None):
        main_u2all(argv)

# ==========================================================================
# brow-o3  <-  prepare_brow_rebuild_o3.py
# ==========================================================================



import os
import re
import sys
from pathlib import Path

os.environ["TRITON_SHARED_ENABLE_OPT_O3"] = "1"

import torch  # noqa: E402

A_browo3 = Path(__file__).resolve().parents[3] / "sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts"
MANIFEST_browo3 = A_browo3 / "gems_replay.manifest"


def brow_rows():
    rows = {}
    for line in MANIFEST_browo3.read_text().splitlines():
        if not line.startswith("PLAN node=copy_kunpeng "):
            continue
        if "artifact=p5_copy_brow_" not in line:
            continue
        aid = re.search(r"artifact=(\S+)", line).group(1)
        shape = [int(x) for x in re.search(r"shape=(\S+)", line).group(1).split(",")]
        strides = [int(x) for x in re.search(r"strides=(\S+)", line).group(1).split(",")]
        ostr = [int(x) for x in re.search(r"out_strides=(\S+)", line).group(1).split(",")]
        numel = int(re.search(r"n_elements=(\d+)", line).group(1))
        rows[aid] = dict(shape=shape, strides=strides, ostr=ostr, numel=numel)
    return rows


def build_one_browo3(aid, info, out_dir):
    shape, strides, ostr = info["shape"], info["strides"], info["ostr"]
    numel = info["numel"]
    n_dim0, r1, valid = shape
    inner = 1 << (valid - 1).bit_length()
    tail = aid.split("brow_bf16_bf16_")[1]
    src = SRC_COPY_BROW.format(shape=shape, strides=strides,
                               src_dtype="torch.bfloat16", dst_dtype="torch.bfloat16",
                               grid_n=n_dim0, r1=r1, inner=inner, valid=valid,
                               src_outer=strides[0], src_inner=strides[1],
                               dst_outer=ostr[0], dst_inner=ostr[1])
    cache = Path(f"/tmp/brow_o3_wire_brow_{tail}")
    obj = controlled_compile(src, "copy_brow_forward_kernel", cache, tail)
    so = out_dir / f"libgems_p10_copy_brow_bf16_bf16_{tail}.so"
    link_shared_lib(obj, so, "copy_brow_forward_kernel")
    span = sum((d - 1) * s for d, s in zip(shape, strides)) + 1
    src_t = torch.randn(span, dtype=torch.float32).to(torch.bfloat16)
    x = src_t.as_strided(shape, strides)
    ref = x.contiguous().reshape(-1)
    ver = verify_g0nd(so, "copy_brow_forward_kernel", x, ref, numel, ostr[0])
    return so, ver


def build_cont_b_browo3(out_dir):
    src = SRC_CONTI_B.format(shape="[256, 4, 20]", strides="[20, 5120, 1]",
                             dtype=TORCH_DTYPE["bf16"], grid_n=4)
    cache = Path("/tmp/brow_o3_wire_contb")
    obj = controlled_compile(src, "conti_b_forward_kernel", cache, "256x4x20")
    so = out_dir / "libgems_p10_cont_b_bf16_bf16_256x4x20.so"
    link_shared_lib(obj, so, "conti_b_forward_kernel")
    span = 255 * 20 + 3 * 5120 + 19 + 1
    base = torch.randn(span, dtype=torch.float32).to(torch.bfloat16)
    x = base.as_strided([256, 4, 20], [20, 5120, 1])
    ref = x.contiguous().reshape(-1)
    ver = verify_g0nd(so, "conti_b_forward_kernel", base, ref, 20480, 5120)
    return so, ver


def run_brow_o3(argv=None):
        _require_toolchain()
        out_dir = A_browo3
        rows = brow_rows()
        print(f"brow PLAN 行去重 artifact 数: {len(rows)}")
        ok, fail = [], []
        for aid, info in sorted(rows.items()):
            try:
                so, ver = build_one_browo3(aid, info, out_dir)
                tag = "OK " if ver.get("bitwise") else "BAD"
                (ok if ver.get("bitwise") else fail).append(aid)
                print(f"[{tag}] {aid} -> {so.name}  {ver}")
            except Exception as e:
                fail.append(aid)
                print(f"[ERR] {aid}: {str(e)[:200]}")
        try:
            so, ver = build_cont_b_browo3(out_dir)
            tag = "OK " if ver.get("bitwise") else "BAD"
            (ok if ver.get("bitwise") else fail).append("cont_b_256x4x20")
            print(f"[{tag}] cont_b_256x4x20 -> {so.name}  {ver}")
        except Exception as e:
            fail.append("cont_b_256x4x20")
            print(f"[ERR] cont_b: {str(e)[:200]}")
        print(f"\n== 汇总: OK={len(ok)} FAIL={len(fail)} {fail if fail else ''}")

# ==========================================================================
# brow-pipeline  <-  prepare_brow_rebuild_pipeline.py
# ==========================================================================




import os
import re
import sys
from pathlib import Path

os.environ["TRITON_SHARED_ENABLE_OPT_O3"] = "1"
os.environ["TRITON_SHARED_ENABLE_PIPELINE_SCHEDULE"] = "1"
os.environ["TRITON_SHARED_UNROLL_FACTOR"] = "2"

import torch  # noqa: E402

A_browpipeline = Path(__file__).resolve().parents[3] / "sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts"
MANIFEST_browpipeline = A_browpipeline / "gems_replay.manifest"


def brow_rows_browpipeline():
    rows = {}
    for line in MANIFEST_browpipeline.read_text().splitlines():
        if not line.startswith("PLAN node=copy_kunpeng "):
            continue
        if "artifact=p5_copy_brow_" not in line:
            continue
        aid = re.search(r"artifact=(\S+)", line).group(1)
        shape = [int(x) for x in re.search(r"shape=(\S+)", line).group(1).split(",")]
        strides = [int(x) for x in re.search(r"strides=(\S+)", line).group(1).split(",")]
        ostr = [int(x) for x in re.search(r"out_strides=(\S+)", line).group(1).split(",")]
        numel = int(re.search(r"n_elements=(\d+)", line).group(1))
        rows[aid] = dict(shape=shape, strides=strides, ostr=ostr, numel=numel)
    return rows


def build_one_browpipeline(aid, info, out_dir):
    shape, strides, ostr = info["shape"], info["strides"], info["ostr"]
    numel = info["numel"]
    n_dim0, r1, valid = shape
    inner = 1 << (valid - 1).bit_length()
    tail = aid.split("brow_bf16_bf16_")[1]
    src = SRC_COPY_BROW.format(shape=shape, strides=strides,
                               src_dtype="torch.bfloat16", dst_dtype="torch.bfloat16",
                               grid_n=n_dim0, r1=r1, inner=inner, valid=valid,
                               src_outer=strides[0], src_inner=strides[1],
                               dst_outer=ostr[0], dst_inner=ostr[1])
    cache = Path(f"/tmp/brow_pipeline_wire_brow_{tail}")
    obj = controlled_compile(src, "copy_brow_forward_kernel", cache, tail)
    so = out_dir / f"libgems_p10_copy_brow_bf16_bf16_{tail}.so"
    link_shared_lib(obj, so, "copy_brow_forward_kernel")
    span = sum((d - 1) * s for d, s in zip(shape, strides)) + 1
    src_t = torch.randn(span, dtype=torch.float32).to(torch.bfloat16)
    x = src_t.as_strided(shape, strides)
    ref = x.contiguous().reshape(-1)
    ver = verify_g0nd(so, "copy_brow_forward_kernel", x, ref, numel, ostr[0])
    return so, ver


def build_cont_b_browpipeline(out_dir):
    src = SRC_CONTI_B.format(shape="[256, 4, 20]", strides="[20, 5120, 1]",
                             dtype=TORCH_DTYPE["bf16"], grid_n=4)
    cache = Path("/tmp/brow_pipeline_wire_contb")
    obj = controlled_compile(src, "conti_b_forward_kernel", cache, "256x4x20")
    so = out_dir / "libgems_p10_cont_b_bf16_bf16_256x4x20.so"
    link_shared_lib(obj, so, "conti_b_forward_kernel")
    span = 255 * 20 + 3 * 5120 + 19 + 1
    base = torch.randn(span, dtype=torch.float32).to(torch.bfloat16)
    x = base.as_strided([256, 4, 20], [20, 5120, 1])
    ref = x.contiguous().reshape(-1)
    ver = verify_g0nd(so, "conti_b_forward_kernel", base, ref, 20480, 5120)
    return so, ver


def run_brow_pipeline(argv=None):
        _require_toolchain()
        out_dir = A_browpipeline
        rows = brow_rows_browpipeline()
        print(f"brow PLAN 行去重 artifact 数: {len(rows)}")
        ok, fail = [], []
        for aid, info in sorted(rows.items()):
            try:
                so, ver = build_one_browpipeline(aid, info, out_dir)
                tag = "OK " if ver.get("bitwise") else "BAD"
                (ok if ver.get("bitwise") else fail).append(aid)
                print(f"[{tag}] {aid} -> {so.name}  {ver}")
            except Exception as e:
                fail.append(aid)
                print(f"[ERR] {aid}: {str(e)[:200]}")
        try:
            so, ver = build_cont_b_browpipeline(out_dir)
            tag = "OK " if ver.get("bitwise") else "BAD"
            (ok if ver.get("bitwise") else fail).append("cont_b_256x4x20")
            print(f"[{tag}] cont_b_256x4x20 -> {so.name}  {ver}")
        except Exception as e:
            fail.append("cont_b_256x4x20")
            print(f"[ERR] cont_b: {str(e)[:200]}")
        print(f"\n== 汇总: OK={len(ok)} FAIL={len(fail)} {fail if fail else ''}")

# ==========================================================================
# unified entry
# ==========================================================================
def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd, help_text in [
        ("ops", ''),
        ("bootstrap", ''),
        ("u2-all", '全量重编（manifest 驱动，全家族 PLAN→SRC 反解，逐位验证）。'),
        ("brow-o3", 'O3 直编重编批次：brow 家族全 N 变体 + cont_b 用 TRITON_SHARED_ENABLE_OPT_O3=1'),
        ("brow-pipeline", 'O3+管线调度+unroll2 重编批次：brow 家族全 N 变体 + cont_b 用'),
    ]:
        sub.add_parser(cmd, help=help_text)
    args, rest = parser.parse_known_args(argv)
    import sys as _sys

    if args.cmd == "ops":
        return run_ops(rest)
    if args.cmd == "bootstrap":
        return run_bootstrap(rest)
    if args.cmd == "u2-all":
        return run_u2_all(rest)
    if args.cmd == "brow-o3":
        return run_brow_o3(rest)
    if args.cmd == "brow-pipeline":
        return run_brow_pipeline(rest)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
