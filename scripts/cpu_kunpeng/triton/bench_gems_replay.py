#!/usr/bin/env python3
"""Gems replay benchmark - unified entry.

  kernels          microbench compiled kernel .so directly   (was bench_gems_replay_kernels.py)
  launcher         生产口径微基准（OMP-faithful）：复刻 gem_plan launcher 调度语义   (was bench_gems_replay_launcher.py)
  serving          end-to-end serving benchmark against a live server   (was bench_gems_replay_serving.py)
"""

# ==========================================================================
# kernels  <-  bench_gems_replay_kernels.py
# ==========================================================================
# SPDX-License-Identifier: Apache-2.0
"""微基准：全量接入算子的回放产物 kernel vs at:: native。

对 manifest 中全部 p4_* PLAN 行（生产精确几何）：
  - triton 路径：ctypes 按无 dead 11 参 ABI 直调产物 kernel（单 program 串行，
    对应 OMP=1 生产口径）；
  - native 路径：等价 at:: 语义调用；
  - 3 轮取中位，每轮 INNER 次迭代。

用法（生产配置单核）：
  OMP_NUM_THREADS=1 taskset -c 8 python bench_gems_replay_kernels.py \
      [--manifest <manifest>] [--inner 50] [--repeats 3]

输出：per-plan 一行 `node geometry triton_us native_us ratio`，ratio<1 表示
回放产物慢于 native（后续 triton-cpu / FlagGems 原生 / LLVM 三层优化的对象）。
"""

import argparse
import ctypes
import re
import statistics
import time
from pathlib import Path

import torch

import sgl_kernel  # noqa: F401 — 注册 torch.ops.sgl_kernel 自定义算子

ARTIFACTS = Path(__file__).resolve().parents[3] / \
    "sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts"

ATEN = {3: torch.int32, 4: torch.int64, 6: torch.float32, 11: torch.bool,
        15: torch.bfloat16}
STR2DT = {"bf16": torch.bfloat16, "fp16": torch.float16,
          "fp32": torch.float32, "bool": torch.bool,
          "i32": torch.int32, "i64": torch.int64}


class MemRef(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("aligned", ctypes.c_void_p),
                ("offset", ctypes.c_int64)]


def _mr(t):
    return ctypes.byref(MemRef(t.data_ptr(), t.data_ptr(), 0))


def _loads(mani_text):
    """解析 manifest：[(node, {field: str}, so_path, symbol), ...] for p4 rows."""
    rows = []
    art = {}
    node = None
    for line in mani_text.splitlines():
        if not line or line.startswith("#"):
            continue
        tok = line.split()
        if tok[0] == "NODE":
            node = tok[1]
        elif tok[0] == "ARTIFACT":
            d = dict(kv.split("=", 1) for kv in tok[1:] if "=" in kv)
            art[d["id"]] = (d["so"], d["symbol"])
        elif tok[0] == "PLAN":
            d = dict(kv.split("=", 1) for kv in tok[1:] if "=" in kv)
            rows.append((node, d, *art[d["artifact"]]))
    return rows


def _shape(s):
    return [int(x) for x in s.split(",")]


def _t(shape, strides, dtype):
    numel = max(1, sum((d - 1) * s for d, s in zip(shape, strides)) + 1) \
        if strides else 1
    base = torch.randn(numel, dtype=torch.float32).to(dtype)
    return base.as_strided(shape, strides), base


class Bench:
    def __init__(self, so, symbol):
        self.lib = ctypes.CDLL(str(so))
        self.fn = getattr(self.lib, symbol)

    def call_g0nd(self, x, out, n, grid):
        for i in range(grid):
            self.fn(0, _mr(x), 0, _mr(out), n, grid, 1, 1, i, 0, 0)

    def call_zero(self, out, n, grid):
        for i in range(grid):
            self.fn(0, _mr(out), n, grid, 1, 1, i, 0, 0)

    def call_fused(self, x, out, alpha, n, grid):
        for i in range(grid):
            self.fn(0, _mr(x), 0, _mr(out), ctypes.c_float(alpha), n,
                    grid, 1, 1, i, 0, 0)

    def call_tri(self, a, b, out, n, grid):
        for i in range(grid):
            self.fn(0, _mr(a), 0, _mr(b), 0, _mr(out), n, grid, 1, 1, i, 0, 0)

    def call_tern(self, c, x, y, out, n, grid):
        for i in range(grid):
            self.fn(0, _mr(c), 0, _mr(x), 0, _mr(y), 0, _mr(out), n,
                    grid, 1, 1, i, 0, 0)


def bench(fn):
    fn()
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for _ in range(INNER):
            fn()
        times.append((time.perf_counter() - t0) / INNER * 1e6)
    return statistics.median(times)


def run_kernels(argv=None):
    global REPEATS, INNER
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ARTIFACTS / "gems_replay.manifest"))
    ap.add_argument("--inner", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--filter", default="p4_")
    args = ap.parse_args(argv)
    REPEATS, INNER = args.repeats, args.inner

    rows = [r for r in _loads(Path(args.manifest).read_text())
            if r[1]["artifact"].startswith(args.filter)]
    print(f"[bench] {len(rows)} plan rows, OMP={torch.get_num_threads()}")

    print(f"{'node':22s} {'geometry':34s} {'triton':>10s} {'native':>10s} "
          f"{'ratio':>7s}  verdict")
    results = []
    for node, p, so, sym in rows:
        dt = STR2DT[p["dtype"]]
        shape = _shape(p["shape"])
        strides = _shape(p["strides"])
        n = int(p["n_elements"])
        grid = int(p["grid"])
        try:
            x, _ = _t(shape, strides, dt)
            out_shape = _shape(p["out_shape"])
            out_str = _shape(p["out_strides"])
            onumel = 1
            for d in out_shape:
                onumel *= d
            out = torch.empty(onumel, dtype=dt)
            b = Bench(so, sym)  # 只构造一次：CDLL/argtypes 开销不入计时

            if node == "copy_kunpeng":
                dt_out = STR2DT[p.get("out_dtype", p["dtype"])]
                out = torch.empty(onumel, dtype=dt_out)
                src_x = x
                tr = bench(lambda: b.call_g0nd(src_x, out, n, grid))
                nt = bench(lambda: out.copy_(src_x))
            elif node == "zero_":
                out = torch.randn(onumel).to(dt)
                tr = bench(lambda: b.call_zero(out, n, grid))
                nt = bench(lambda: out.zero_())
            elif node == "tensor_unary":
                kind = int(p.get("kind", 0))
                ref = {0: torch.square, 1: torch.sqrt,
                       2: torch.reciprocal}[kind]
                tr = bench(lambda: b.call_g0nd(x, out, n, grid))
                nt = bench(lambda: ref(x))
            elif node == "mul_scalar_add_kunpeng":
                alpha = float(p.get("f0", 2.5))
                tr = bench(lambda: b.call_fused(x, out, alpha, n, grid))
                nt = bench(lambda: torch.ops.sgl_kernel.mul_scalar_add_kunpeng(
                    x, out.view(shape), alpha))
            elif node == "tensor_where":
                c = torch.tensor([True], dtype=torch.bool)
                xx = torch.randn(n).to(dt)
                yy = torch.randn(n).to(dt)
                tr = bench(lambda: b.call_tern(c, xx, yy, out, n, grid))
                nt = bench(lambda: torch.where(c, xx, yy))
            elif node == "tensor_select":
                idx = torch.tensor([shape[0] - 1], dtype=torch.int32)
                b_in = x
                tr = bench(lambda: b.call_tri(b_in, idx, out, n, grid))
                nt = bench(lambda: torch.index_select(b_in, 0, idx))
            elif node == "last_tokens":
                lens = torch.tensor([shape[0]], dtype=torch.int32)
                tr = bench(lambda: b.call_tri(x, lens, out, n, grid))
                # native 语义（adapters.py last_tokens eager）：cumsum-1 取尾行
                def _nt_last():
                    li = torch.cumsum(lens, dim=0, dtype=torch.int32) - 1
                    return x.view(shape)[li]
                nt = bench(_nt_last)
            elif node == "contiguous_kunpeng":
                tr = bench(lambda: b.call_g0nd(x, out, n, grid))
                nt = bench(lambda: out.view(out_shape).copy_(x))
            elif node == "cat_kunpeng":
                K = _shape(p["y_shape"])[2]
                b_base = torch.randn(640 * K, dtype=torch.float32).to(dt)
                b_in = b_base.as_strided([1, 640, K], [640, 1, 640])
                a = x
                tr = bench(lambda: b.call_tri(a, b_in, out, n, grid))
                nt = bench(lambda: torch.cat(
                    [a.view(1, 640, 3), b_in], dim=-1))
            else:
                continue
            r = nt / tr
            verdict = ("SLOWER" if r < 0.8 else
                       "faster" if r > 1.25 else "parity")
            geo = f"{p['shape']} n={n} g={grid}"
            print(f"{node:22s} {geo:34s} {tr:9.2f}us {nt:9.2f}us "
                  f"x{r:5.2f}  {verdict}")
            results.append((node, tr, nt, r))
        except Exception as exc:  # noqa: BLE001
            print(f"{node:22s} {p['shape']!s:34s} FAILED: {exc}")

    if results:
        slower = [(nd, r) for nd, _t2, _n2, r in results if r < 0.8]
        print(f"\n[summary] total={len(results)} slower(<0.8x)={len(slower)}")
        for nd, r in slower:
            print(f"  {nd}: x{r:.2f}")



# ==========================================================================
# launcher  <-  bench_gems_replay_launcher.py
# ==========================================================================









import argparse
import ctypes as C
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ARTIFACTS_launcher = Path(__file__).resolve().parents[3] / \
    "sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts"
HARNESS_C = Path("/tmp/gems_omp_bench.c")
HARNESS_SO = Path("/tmp/gems_omp_bench.so")
NTHR = 32
WARMUP = 10
ITERS = 100
ROUNDS = 3

TORCH_DTYPE = {1: "torch.int8", 3: "torch.int32", 4: "torch.int64",
               5: "torch.float16", 6: "torch.float32",
               11: "torch.bool", 15: "torch.bfloat16"}


def build_harness() -> C.CDLL:
    if not HARNESS_SO.exists() or HARNESS_SO.stat().st_mtime < \
            HARNESS_C.stat().st_mtime:
        llvm_dir = os.environ.get("SGLANG_KUNPENG_LLVM_DIR")
        if not llvm_dir:
            raise SystemExit(
                "SGLANG_KUNPENG_LLVM_DIR 未设置（llvm-project install 目录，"
                "需含 bin/clang，用于编译 OMP bench harness）")
        cc = Path(llvm_dir) / "bin" / "clang"
        if not cc.exists():
            raise SystemExit(f"clang 不存在: {cc}（检查 SGLANG_KUNPENG_LLVM_DIR）")
        subprocess.run([str(cc), "-O2", "-fopenmp", "-shared", "-fPIC",
                        str(HARNESS_C), "-o", str(HARNESS_SO)], check=True)
    h = C.CDLL(str(HARNESS_SO))
    # harness bench_* 均返回 double（秒）；ctypes 默认按 int 解读会得到垃圾值
    for name in ("bench_g0nd", "bench_zero", "bench_tri", "bench_ternary",
                 "bench_fused"):
        getattr(h, name).restype = C.c_double
    return h


DT_NUM = {"bf16": 15, "fp16": 5, "fp32": 6, "i32": 3, "i64": 4, "bool": 11,
          "i8": 1}


def parse_manifest(path: Path):
    """返回 rows: [{node, kind, dtype, y_dtype, z_dtype, out_dtype, dims,
    strides, odims, ostrides, n, grid, block, so, symbol}]"""
    rows, arts = [], {}
    node = None
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("NODE "):
            node = line.split()[1]
            continue
        if line.startswith("ARTIFACT "):
            d = dict(kv.split("=", 1) for kv in line.split()[1:])
            arts[d["id"]] = (d["so"], d["symbol"])
            continue
        if line.startswith("PLAN ") or line.startswith("DYNAMIC_PLAN "):
            dyn = line.startswith("DYNAMIC_PLAN")
            d = dict(kv.split("=", 1) for kv in line.split()[1:])
            d["node"] = d.get("node", node)
            d["dyn"] = dyn
            rows.append(d)
    out = []
    def dnum(v, default=None):
        if v is None:
            return default
        return DT_NUM[v] if v in DT_NUM else int(v)
    for d in rows:
        if d.get("node") in ("tensor_unary",) and "abi" not in d and \
                not d["dyn"] and int(d.get("kind", -1)) > 2:
            continue  # 旧 14 参 silu ABI 行不进生产口径基准
        so, sym = arts[d["artifact"]]
        ints = lambda s: [int(x) for x in s.split(",") if x != ""]
        dims = ints(d["shape"]) if "shape" in d else []
        strides = ints(d["strides"]) if "strides" in d else []
        odims = ints(d["out_shape"]) if "out_shape" in d else dims
        ostrides = ints(d["out_strides"]) if "out_strides" in d else strides
        ydims = ints(d["y_shape"]) if "y_shape" in d else []
        ystrides = ints(d["y_strides"]) if "y_strides" in d else []
        zdims = ints(d["z_shape"]) if "z_shape" in d else []
        zstrides = ints(d["z_strides"]) if "z_strides" in d else []
        out.append({
            "node": d["node"], "kind": int(d["kind"]) if "kind" in d else None,
            "dyn": d["dyn"],
            "f0": float(d["f0"]) if "f0" in d else None,
            "f1": float(d["f1"]) if "f1" in d else None,
            "dtype": dnum(d.get("dtype"), 15),
            "y_dtype": dnum(d.get("y_dtype")),
            "z_dtype": dnum(d.get("z_dtype")),
            "out_dtype": dnum(d.get("out_dtype")),
            "dims": dims, "strides": strides, "odims": odims,
            "ostrides": ostrides, "ydims": ydims, "ystrides": ystrides,
            "zdims": zdims, "zstrides": zstrides,
            "n": int(d.get("n_elements", 0)),
            "grid": int(d.get("grid", 0)),
            "block": int(d["block"]) if d.get("block") else 0,
            "min_numel": int(d.get("min_numel", 1)),
            "so": so, "symbol": sym,
        })
    return out


def numel(dims):
    n = 1
    for d in dims:
        n *= d
    return n


def contig_strides(dims):
    s, out = 1, [0] * len(dims)
    for i in range(len(dims) - 1, -1, -1):
        out[i] = s
        s *= dims[i]
    return out


def make_mr(t):
    class MR(C.Structure):
        _fields_ = [("data", C.c_void_p), ("aligned", C.c_void_p),
                    ("offset", C.c_int64)]
    return MR(t.data_ptr(), t.data_ptr(), 0)


def bench_row(h, row, tns, n_built=None):
    """tns: dict of tensors; n_built: build_tensors 返回的元素数（动态行用）；
    returns (triton_us, native_us)."""
    import torch
    n = n_built or row["n"] or numel(row["odims"])
    grid = row["grid"] or (n + row["block"] - 1) // row["block"]
    nthr = min(NTHR, grid) if grid > 1 else 1
    lib = C.CDLL(row["so"])
    fn = getattr(lib, row["symbol"])

    # 按 ABI 分派（与 gem_plan launcher 相同签名）
    if row["node"] == "zero_":
        fn.argtypes = [C.c_int64, C.c_void_p, C.c_int32,
                       C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int]
        mo = make_mr(tns["out"])
        triton_s = min(
            h.bench_zero(C.cast(fn, C.c_void_p), C.byref(mo), n, grid, nthr,
                         ITERS) for _ in range(ROUNDS))
        native_s = bench_native(row, tns)
        return triton_s * 1e6, native_s * 1e6
    if row["node"] in ("tensor_select", "last_tokens", "cat_kunpeng"):
        fn.argtypes = [C.c_int64, C.c_void_p, C.c_int64, C.c_void_p,
                       C.c_int64, C.c_void_p, C.c_int32,
                       C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int]
        ma = make_mr(tns["x"]); mb = make_mr(tns["y"]); mo = make_mr(tns["out"])
        triton_s = min(
            h.bench_tri(C.cast(fn, C.c_void_p), C.byref(ma), C.byref(mb),
                        C.byref(mo), n, grid, nthr, ITERS)
            for _ in range(ROUNDS))
        native_s = bench_native(row, tns)
        return triton_s * 1e6, native_s * 1e6
    if row["node"] in ("tensor_where",):
        fn.argtypes = [C.c_int64, C.c_void_p, C.c_int64, C.c_void_p,
                       C.c_int64, C.c_void_p, C.c_int64, C.c_void_p,
                       C.c_int32,
                       C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int]
        mc = make_mr(tns["cond"]); mx = make_mr(tns["x"])
        my = make_mr(tns["y"]); mo = make_mr(tns["out"])
        triton_s = min(
            h.bench_ternary(C.cast(fn, C.c_void_p), C.byref(mc), C.byref(mx),
                            C.byref(my), C.byref(mo), n, grid, nthr, ITERS)
            for _ in range(ROUNDS))
        native_s = bench_native(row, tns)
        return triton_s * 1e6, native_s * 1e6
    if row["node"] in ("mul_scalar_add_kunpeng", "tensor_softplus"):
        fn.argtypes = [C.c_int64, C.c_void_p, C.c_float, C.c_float,
                       C.c_int64, C.c_void_p, C.c_int32,
                       C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int]
        mx = make_mr(tns["x"]); mo = make_mr(tns["out"])
        s0 = row["f0"] if row["node"] == "mul_scalar_add_kunpeng" else 1.0
        s1 = row["f1"] if row["node"] == "mul_scalar_add_kunpeng" else 20.0
        triton_s = min(
            h.bench_fused(C.cast(fn, C.c_void_p), C.byref(mx),
                          C.c_float(s0), C.c_float(s1), C.byref(mo), n, grid,
                          nthr, ITERS) for _ in range(ROUNDS))
        native_s = bench_native(row, tns)
        return triton_s * 1e6, native_s * 1e6
    # 默认 g0nd 11 参（copy/square/sqrt/reciprocal/sigmoid/contiguous）
    fn.argtypes = [C.c_int64, C.c_void_p, C.c_int64, C.c_void_p, C.c_int32,
                   C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int]
    mx = make_mr(tns["x"]); mo = make_mr(tns["out"])
    triton_s = min(
        h.bench_g0nd(C.cast(fn, C.c_void_p), C.byref(mx), C.byref(mo), n,
                     grid, nthr, ITERS) for _ in range(ROUNDS))
    native_s = bench_native(row, tns)
    return triton_s * 1e6, native_s * 1e6


def bench_native(row, tns):
    import torch
    import torch.nn.functional as F

    def timeit(f):
        for _ in range(WARMUP):
            f()
        torch.xpu = None
        import time
        best = float("inf")
        for _ in range(ROUNDS):
            t0 = time.perf_counter()
            for _ in range(ITERS):
                f()
            best = min(best, (time.perf_counter() - t0) / ITERS)
        return best

    node = row["node"]
    x, out = tns.get("x"), tns.get("out")
    if node == "copy_kunpeng":
        return timeit(lambda: out.copy_(x))
    if node == "zero_":
        return timeit(lambda: out.zero_())
    if node == "tensor_unary":
        op = {0: torch.square, 1: torch.sqrt, 2: torch.reciprocal,
              3: torch.exp, 4: torch.sigmoid,
              5: torch.ops.aten.silu.out}[row["kind"]]
        return timeit(lambda: op(x, out=out))
    if node == "mul_scalar_add_kunpeng":
        return timeit(lambda: torch.add(x, out, alpha=row["f0"], out=out))
    if node == "tensor_where":
        return timeit(lambda: torch.where(tns["cond"], x, tns["y"], out=out))
    if node == "tensor_select":
        return timeit(lambda: torch.index_select(x, 0, tns["y"], out=out))
    if node == "last_tokens":
        li = int(tns["y"][0]) - 1
        return timeit(lambda: out.copy_(x[li]))
    if node == "cat_kunpeng":
        a = tns["x"].reshape(row["dims"])
        b = tns["y"].reshape(row["ydims"])
        o = out.reshape(row["odims"])
        return timeit(lambda: torch.cat([a, b], dim=-1, out=o))
    if node == "contiguous_kunpeng":
        return timeit(lambda: out.copy_(x))
    if node == "tensor_softplus":
        return timeit(lambda: F.softplus(x, 1.0, 20.0))
    raise NotImplementedError(node)


def build_tensors(row, dynamic_numel=1 << 20):
    import torch
    dims = row["dims"]
    strides = row["strides"]
    node = row["node"]
    dt = row["dtype"]
    odt = row["out_dtype"] if row["out_dtype"] is not None else dt
    tns = {}
    if node == "zero_":
        n = numel(dims)
        out = torch.empty(n, dtype=eval(TORCH_DTYPE[dt]))
        tns["out"] = out
        return tns, n
    if node in ("copy_kunpeng", "contiguous_kunpeng") and dims:
        span = sum((d - 1) * s for d, s in zip(dims, strides)) + 1
        base = torch.randn(span, dtype=torch.float32).to(
            eval(TORCH_DTYPE[dt]))
        tns["x"] = base.as_strided(dims, strides)
        n = numel(dims)
        # out 用真实 out_shape（native 口径 out.copy_(x) 需要形状一致；
        # kernel 按 flat 连续写 → 内存布局等价）
        tns["out"] = torch.empty(row.get("odims") or dims,
                                 dtype=eval(TORCH_DTYPE[odt]))
        return tns, n
    if node in ("copy_kunpeng", "contiguous_kunpeng"):
        # 动态行（min_numel 门控的标量less plan）：连续 flat 大张量
        n = dynamic_numel
        x = torch.randn(n, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
        tns["x"] = x
        tns["out"] = torch.empty(n, dtype=eval(TORCH_DTYPE[odt]))
        return tns, n
    if node == "tensor_unary":
        n = dynamic_numel if row["dyn"] else numel(dims)
        x = torch.randn(n, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
        out = torch.empty(n, dtype=eval(TORCH_DTYPE[dt]))
        tns["x"], tns["out"] = x, out
        return tns, n
    if node == "mul_scalar_add_kunpeng":
        n = numel(dims)
        x = torch.randn(n, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
        out = torch.randn(n, dtype=torch.float32).to(eval(TORCH_DTYPE[dt]))
        tns["x"], tns["out"] = x, out
        return tns, n
    if node == "tensor_where":
        n = numel(row["odims"])
        cond = torch.ones(1, dtype=torch.bool)
        x = torch.randn(n).to(torch.bfloat16)
        y = torch.randn(n).to(torch.bfloat16)
        out = torch.empty(n, dtype=torch.bfloat16)
        tns.update(cond=cond, x=x, y=y, out=out)
        return tns, n
    if node == "tensor_select":
        dims = row["dims"]
        x = torch.randn(numel(dims)).to(eval(TORCH_DTYPE[dt]))
        y = torch.tensor([dims[0] - 1], dtype=torch.int32)
        out = torch.empty(numel(dims[1:]), dtype=eval(TORCH_DTYPE[dt]))
        tns.update(x=x, y=y, out=out)
        return tns, numel(dims[1:])
    if node == "last_tokens":
        rows_, hid = dims
        x = torch.randn(rows_ * hid).to(torch.bfloat16).view(rows_, hid)
        y = torch.tensor([rows_], dtype=torch.int32)
        out = torch.empty(hid, dtype=torch.bfloat16)
        tns.update(x=x, y=y, out=out)
        return tns, hid
    if node == "cat_kunpeng":
        a = torch.randn(numel(row["dims"])).to(torch.bfloat16)
        # b is the production strided view [1,640,K] strides [640,1,640],
        # i.e. row-major [K,640]; build the same view (not a dense tensor).
        ybase = torch.randn(numel(row["ydims"])).to(torch.bfloat16)
        b = ybase.as_strided(row["ydims"], row["ystrides"])
        out = torch.empty(numel(row["odims"]), dtype=torch.bfloat16)
        tns.update(x=a, y=b, out=out)
        return tns, numel(row["odims"])
    if node == "tensor_softplus":
        n = numel(dims)
        x = torch.randn(n, dtype=torch.float32).abs()
        out = torch.empty(n, dtype=torch.float32)
        tns.update(x=x, out=out)
        return tns, n
    raise NotImplementedError(node)


def main_launcher(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ARTIFACTS_launcher / "gems_replay.manifest"))
    ap.add_argument("--nodes", default="")
    ap.add_argument("--launcher-only", action="store_true")
    args = ap.parse_args(argv)
    import torch
    torch.set_num_threads(NTHR)

    h = build_harness()
    rows = parse_manifest(Path(args.manifest))
    if args.launcher_only:
        rows = [r for r in rows if r["so"].find("p5_") >= 0 or
                "sig_dyn" in r["so"]]
    if args.nodes:
        keep = set(args.nodes.split(","))
        rows = [r for r in rows if r["node"] in keep]

    print(f"{'node':<24}{'geometry':<34}{'triton_us':>10}{'native_us':>10}"
          f"{'ratio':>8}")
    for row in rows:
        try:
            tns, n = build_tensors(row)
            tu, nu = bench_row(h, row, tns, n_built=n)
            geom = "x".join(map(str, row["dims"])) or "dyn"
            ratio = (tu / nu) if nu > 0 else 0
            print(f"{row['node']:<24}{geom:<34}{tu:>10.2f}{nu:>10.2f}"
                  f"{ratio:>8.2f}")
        except Exception as exc:
            print(f"{row['node']:<24}FAILED {exc}")


def run_launcher(argv=None):
        main_launcher(argv)

# ==========================================================================
# serving  <-  bench_gems_replay_serving.py
# ==========================================================================
# SPDX-License-Identifier: Apache-2.0
"""End-to-end A/B benchmark client for the gems replay validation.

Fixed-seed deterministic workload against the sglang /generate endpoint:
  - input token ids drawn from a fixed RNG seed (identical across A/B runs);
  - greedy decoding (temperature 0), fixed max_new_tokens;
  - streaming responses so TTFT (first chunk) and TPOT (inter-chunk mean)
    are measured per request.

报告 TTFT / TPOT / 每请求时延 / 吞吐（output tokens/s）/ 请求数，并落盘
JSON（--result-json）供 A/B 对比。两侧除 SGLANG_FLAGGEMS_REPLAY 开关外
一切配置一致（负载/模型/线程绑核/量化一致，无 profiler 干预）。

用法：
    python bench_gems_replay_serving.py --host 127.0.0.1 --port 30001 \
        --num-requests 64 --concurrency 16 --input-len 1024 --output-len 256 \
        --rounds 3 --result-json /tmp/gems_ab_on.json
"""

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def run_one(url: str, input_ids: list, output_len: int) -> dict:
    body = {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": output_len,
            "ignore_eos": True,
        },
        "stream": True,
    }
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    with requests.post(url, json=body, stream=True, timeout=3600) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_content(chunk_size=None, decode_unicode=False):
            if not chunk:
                continue
            if ttft is None:
                ttft = time.perf_counter() - t0
            chunks += 1
    t_total = time.perf_counter() - t0
    # 流式输出按 \0\0 分隔 token 增量；chunk 数近似输出 token 数
    n_out = max(chunks - 1, 1)
    return {
        "ttft_s": ttft if ttft is not None else t_total,
        "tpot_s": (t_total - (ttft or t0 + 0.0)) / max(n_out - 1, 1)
        if ttft is not None and chunks > 2 else None,
        "total_s": t_total,
        "output_tokens": n_out,
    }


def percentile(values, p):
    if not values:
        return None
    vs = sorted(values)
    idx = min(int(len(vs) * p), len(vs) - 1)
    return vs[idx]


def summarize(rows: list, makespan_s: float) -> dict:
    ttfts = [r["ttft_s"] for r in rows]
    tpots = [r["tpot_s"] for r in rows if r["tpot_s"]]
    totals = [r["total_s"] for r in rows]
    out_tokens = sum(r["output_tokens"] for r in rows)
    return {
        "requests": len(rows),
        "output_tokens": out_tokens,
        "makespan_s": makespan_s,
        "throughput_tok_s": out_tokens / makespan_s if makespan_s else None,
        "req_per_s": len(rows) / makespan_s if makespan_s else None,
        "ttft_mean_s": sum(ttfts) / len(ttfts),
        "ttft_p50_s": percentile(ttfts, 0.50),
        "ttft_p99_s": percentile(ttfts, 0.99),
        "tpot_mean_s": sum(tpots) / len(tpots) if tpots else None,
        "tpot_p50_s": percentile(tpots, 0.50),
        "total_p50_s": percentile(totals, 0.50),
        "total_mean_s": sum(totals) / len(totals),
    }


def main_serving(argv=None)-> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30001)
    ap.add_argument("--num-requests", type=int, default=64)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--input-len", type=int, default=1024)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--seed", type=int, default=77101)
    ap.add_argument("--result-json", type=Path, default=None)
    args = ap.parse_args(argv)

    url = f"http://{args.host}:{args.port}/generate"
    rng = random.Random(args.seed)
    prompts = [
        rng.sample(range(1000, 100000), args.input_len)
        for _ in range(args.num_requests)
    ]

    def execute(idx_list):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            rows = list(pool.map(lambda i: run_one(url, prompts[i], args.output_len),
                                 idx_list))
        return rows, time.perf_counter() - t0

    if args.warmup:
        print(f"[bench] warmup {args.warmup} requests ...")
        execute(list(range(min(args.warmup, args.num_requests))))

    rounds = []
    for r in range(args.rounds):
        rows, makespan = execute(list(range(args.num_requests)))
        summary = summarize(rows, makespan)
        rounds.append(summary)
        print(f"[bench] round {r + 1}/{args.rounds}: "
              f"ttft_p50={summary['ttft_p50_s'] * 1000:.0f}ms "
              f"tpot_p50={summary['tpot_p50_s'] * 1000:.1f}ms "
              f"throughput={summary['throughput_tok_s']:.1f} tok/s "
              f"req/s={summary['req_per_s']:.2f}")

    result = {
        "config": {k: (str(v) if isinstance(v, Path) else v)
                   for k, v in vars(args).items()} | {"url": url},
        "rounds": rounds,
        "aggregate_mean": {
            k: sum(r[k] for r in rounds if r[k] is not None)
            / max(sum(1 for r in rounds if r[k] is not None), 1)
            for k in rounds[0]
            if k not in ("requests", "output_tokens")
        },
    }
    print(f"[bench] aggregate mean: "
          f"ttft_p50={result['aggregate_mean']['ttft_p50_s'] * 1000:.0f}ms "
          f"tpot_p50={result['aggregate_mean']['tpot_p50_s'] * 1000:.1f}ms "
          f"throughput={result['aggregate_mean']['throughput_tok_s']:.1f} tok/s")
    if args.result_json:
        args.result_json.write_text(json.dumps(result, indent=2) + "\n")
        print(f"[bench] result written: {args.result_json}")
    return 0


def run_serving(argv=None):
        sys.exit(main_serving(argv))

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
        ("kernels", ''),
        ("launcher", '生产口径微基准（OMP-faithful）：复刻 gem_plan launcher 调度语义'),
        ("serving", ''),
    ]:
        sub.add_parser(cmd, help=help_text)
    args, rest = parser.parse_known_args(argv)
    import sys as _sys

    if args.cmd == "kernels":
        return run_kernels(rest)
    if args.cmd == "launcher":
        return run_launcher(rest)
    if args.cmd == "serving":
        return run_serving(rest)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
