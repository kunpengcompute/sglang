# gqa split-KV driver unit tests (qwen36_gqa_splitkv.cpp).
#
# Opt-in driver over libkunpeng_llm.so kunpeng_flash_attention_varlen_forward
# (SME) implementing flash-decoding on top of the existing varlen entry:
# page-aligned KV chunks -> partial (bf16 O, fp32 lse) -> fp32 combine.
#
# Acceptance:
#   1. split output within bf16 tolerance of an fp32 reference AND of the
#      legacy kuTACC batch path output (different numerics, tolerance gate);
#   2. fallback contract: disabled by default (rc != 0 -> caller uses legacy);
#      misaligned page-base slots -> rc != 0.
#
# Run:
#   source 仓库 scripts/cpu_kunpeng/env.sh（或等效环境）
#   source ${SGLANG_KUNPENG_KUTACC_ENV}
#   python -m pytest test_gqa_splitkv.py -q
#
# NOTE: legacy batch path requires SGLANG_KUNPENG_GQA_SPLITKV unset for the
# fallback test (it runs in a subprocess).

import ctypes
import math
import os
import subprocess
import sys

import pytest
import torch

# The driver caches the switch once per process (static in C++); every
# in-process test therefore runs with the opt-in enabled.  The disabled /
# fallback behavior is covered by subprocess tests below.
os.environ["SGLANG_KUNPENG_GQA_SPLITKV"] = "1"
# Split-coverage tests use rows up to 4; lift the contention gate (default 2,
# the decode geometry) here.  The gate's default behavior is covered by a
# subprocess test below.
os.environ["SGLANG_KUNPENG_SPLITKV_MAX_ROWS"] = "32"
# dev-machine triton is an editable install (site-packages/triton does not
# exist), so point the driver's dlopen probe at triton.__file__ explicitly;
# production wiring does the same in qwen ops register_primitives.
import importlib

import triton as _triton

os.environ.setdefault(
    "SGLANG_KUNPENG_LLM_SO",
    os.path.join(os.path.dirname(_triton.__file__), "_C", "libkunpeng_llm.so"),
)

HQ, D, PAGE = 2, 256, 16
SCALE = 0.0625

LIB = None


def load_lib():
    global LIB
    if LIB is not None:
        return LIB
    from sgl_kernel import common_ops

    LIB = ctypes.CDLL(common_ops.__file__)
    # splitkv: (q, k, v, table, requests, lengths, output, batch, heads,
    #           capacity, cache_tokens, request_slots, scale)
    f = LIB.qwen36_gqa_decode_splitkv_bf16
    f.argtypes = (
        [ctypes.c_void_p] * 7
        + [ctypes.c_int64] * 5
        + [ctypes.c_float]
    )
    f.restype = ctypes.c_int
    # legacy batch: (q, k, v, table, requests, lengths, output, scratch,
    #                batch, heads, capacity, cache_tokens, request_slots,
    #                scale, parallel_rows, pv, pv_numel)
    g = LIB.qwen36_gqa_decode_batch_with_workspace
    g.argtypes = (
        [ctypes.c_void_p] * 8
        + [ctypes.c_int64] * 5
        + [ctypes.c_float, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64]
    )
    g.restype = ctypes.c_int
    return LIB


def bf16_of(t):
    return t.float().to(torch.bfloat16)


def build(rows, L, page_aligned=True, seed=0, permute_pages=True):
    """Synthetic paged pool + token table.  Pool slots are page-aligned runs;
    `permute_pages` shuffles page ids so the page-table mapping is exercised."""
    g = torch.Generator().manual_seed(seed)
    npages_per_row = (L + PAGE - 1) // PAGE
    S = rows * npages_per_row * PAGE + PAGE
    k = torch.randn(S, 1, D, dtype=torch.float32, generator=g).to(torch.bfloat16)
    v = torch.randn(S, 1, D, dtype=torch.float32, generator=g).to(torch.bfloat16)
    q = torch.randn(rows, HQ, D, dtype=torch.float32, generator=g).to(torch.bfloat16)
    cap = npages_per_row * PAGE
    table = torch.zeros(rows, cap, dtype=torch.int32)
    for r in range(rows):
        nperm = S // PAGE
        perm = torch.randperm(nperm, generator=torch.Generator().manual_seed(seed * 31 + r))
        for p in range(npages_per_row):
            pid = int(perm[p % nperm])
            if not permute_pages:
                pid = p % nperm
            base = pid * PAGE
            for j in range(PAGE):
                tok = p * PAGE + j
                if tok < cap:
                    table[r, tok] = base + (j if page_aligned else j + 1)
    requests = torch.arange(rows, dtype=torch.int32)
    lengths = torch.full((rows,), L, dtype=torch.int32)
    return q, k, v, table, requests, lengths


def ref_fp32(q, k, v, table, L):
    rows = q.shape[0]
    ref = torch.empty(rows, HQ, D)
    for r in range(rows):
        idx = table[r, :L].long()
        K, V = k.float()[idx, 0], v.float()[idx, 0]
        for h in range(HQ):
            s = (q[r, h].float() @ K.T) * SCALE
            ref[r, h] = torch.softmax(s, -1) @ V
    return ref


def legacy_batch(lib, q, k, v, table, requests, lengths):
    rows = q.shape[0]
    L = int(lengths[0])
    out = torch.empty_like(q)
    scratch = torch.zeros(rows * HQ * (cap_of(table) + 256), dtype=torch.float32)
    rc = lib.qwen36_gqa_decode_batch_with_workspace(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), table.data_ptr(),
        requests.data_ptr(), lengths.data_ptr(), out.data_ptr(),
        scratch.data_ptr(),
        rows, HQ, cap_of(table), k.shape[0], table.shape[0], SCALE,
        0, scratch.data_ptr() + rows * HQ * cap_of(table), rows * HQ * 256)
    assert rc == 0, rc
    return out


def cap_of(table):
    return table.shape[1]


@pytest.fixture(scope="module")
def lib():
    return load_lib()


TOL = 3e-2


def run_split(lib, q, k, v, table, requests, lengths):
    out = torch.empty_like(q)
    rc = lib.qwen36_gqa_decode_splitkv_bf16(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), table.data_ptr(),
        requests.data_ptr(), lengths.data_ptr(), out.data_ptr(),
        q.shape[0], HQ, table.shape[1], k.shape[0], table.shape[0], SCALE)
    return rc, out


@pytest.mark.parametrize("rows,L", [(1, 1024), (1, 2048), (2, 2048), (4, 1024)])
def test_split_matches_reference_and_legacy(lib, rows, L):
    q, k, v, table, requests, lengths = build(rows, L, seed=rows * 7)
    ref = ref_fp32(q, k, v, table, L)
    legacy = legacy_batch(lib, q, k, v, table, requests, lengths)

    rc, out = run_split(lib, q, k, v, table, requests, lengths)
    assert rc == 0, rc
    err_ref = (out.float() - ref).abs().max().item()
    err_leg = (out.float() - legacy.float()).abs().max().item()
    denom = max(ref.abs().max().item(), 1e-3)
    assert err_ref < TOL * denom, (rows, L, err_ref, denom)
    assert err_leg < TOL * denom, (rows, L, err_leg, denom)


def test_split_disabled_by_default(lib):
    """Without SGLANG_KUNPENG_GQA_SPLITKV the driver declines (rc != 0);
    subprocess because the C++ switch is cached on first use."""
    code = f"""
import os
exec(open("{os.path.abspath(__file__)}").read().split("def build(")[0])
os.environ.pop("SGLANG_KUNPENG_GQA_SPLITKV", None)  # pop after exec re-sets it
lib = load_lib()
import torch
rows, L = 1, 1024
npr = (L + PAGE - 1) // PAGE
S = rows * npr * PAGE + PAGE
k = torch.randn(S, 1, D).float().to(torch.bfloat16)
v = torch.randn(S, 1, D).float().to(torch.bfloat16)
q = torch.randn(rows, HQ, D).float().to(torch.bfloat16)
cap = npr * PAGE
table = torch.zeros(rows, cap, dtype=torch.int32)
for p in range(npr):
    for j in range(PAGE):
        table[0, p * PAGE + j] = p * PAGE + j
requests = torch.tensor([0], dtype=torch.int32)
lengths = torch.tensor([L], dtype=torch.int32)
out = torch.empty_like(q)
rc = lib.qwen36_gqa_decode_splitkv_bf16(
    q.data_ptr(), k.data_ptr(), v.data_ptr(), table.data_ptr(),
    requests.data_ptr(), lengths.data_ptr(), out.data_ptr(),
    rows, HQ, cap, k.shape[0], table.shape[0], 0.0625)
assert rc == 1, rc  # switch off -> decline
print("SUBTEST-OK", flush=True)
"""
    env = dict(os.environ)
    env.pop("SGLANG_KUNPENG_GQA_SPLITKV", None)
    r = subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"{r.stdout}\n{r.stderr}"
    assert "SUBTEST-OK" in r.stdout


def test_split_rows_gate_default(lib):
    """Contention gate: with the default SGLANG_KUNPENG_SPLITKV_MAX_ROWS=2,
    rows=4 (the MTP verify geometry) must decline rc=6 so the caller falls
    back to the legacy per-row kernel.  Subprocess because the gate is read
    once per process."""
    code = f"""
import os
exec(open("{os.path.abspath(__file__)}").read().split("def build(")[0])
os.environ.pop("SGLANG_KUNPENG_SPLITKV_MAX_ROWS", None)  # default gate = 2
lib = load_lib()
import torch
rows, L = 4, 1024
npr = (L + PAGE - 1) // PAGE
S = rows * npr * PAGE + PAGE
k = torch.randn(S, 1, D).float().to(torch.bfloat16)
v = torch.randn(S, 1, D).float().to(torch.bfloat16)
q = torch.randn(rows, HQ, D).float().to(torch.bfloat16)
cap = npr * PAGE
table = torch.zeros(rows, cap, dtype=torch.int32)
for r in range(rows):
    for p in range(npr):
        for j in range(PAGE):
            table[r, p * PAGE + j] = r * cap + p * PAGE + j
requests = torch.arange(rows, dtype=torch.int32)
lengths = torch.full((rows,), L, dtype=torch.int32)
out = torch.empty_like(q)
rc = lib.qwen36_gqa_decode_splitkv_bf16(
    q.data_ptr(), k.data_ptr(), v.data_ptr(), table.data_ptr(),
    requests.data_ptr(), lengths.data_ptr(), out.data_ptr(),
    rows, HQ, cap, k.shape[0], table.shape[0], 0.0625)
assert rc == 6, rc  # rows above the gate -> decline
print("SUBTEST-OK", flush=True)
"""
    env = dict(os.environ)
    r = subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"{r.stdout}\n{r.stderr}"
    assert "SUBTEST-OK" in r.stdout


def test_split_enabled_fallback_metrics(lib):
    """Enabled: runs, and rc==0; perf smoke vs legacy on rows=1 (informative)."""
    code = f"""
import ctypes, os, torch, time, sys
sys.path.insert(0, "{os.path.dirname(__file__)}")
os.environ["SGLANG_KUNPENG_GQA_SPLITKV"] = "1"
os.environ["SGLANG_KUNPENG_LLM_SO"] = os.environ.get("SGLANG_KUNPENG_LLM_SO", "")
import importlib
import triton as _triton
if not os.environ["SGLANG_KUNPENG_LLM_SO"]:
    os.environ["SGLANG_KUNPENG_LLM_SO"] = os.path.join(
        os.path.dirname(_triton.__file__), "_C", "libkunpeng_llm.so")
import ctypes as _ct
from sgl_kernel import common_ops as _co

lib = _ct.CDLL(_co.__file__)
lib.qwen36_gqa_decode_splitkv_bf16.argtypes = (
    [_ct.c_void_p] * 7 + [_ct.c_int64] * 5 + [_ct.c_float])
lib.qwen36_gqa_decode_splitkv_bf16.restype = _ct.c_int
lib.qwen36_gqa_decode_batch_with_workspace.argtypes = (
    [_ct.c_void_p] * 8 + [_ct.c_int64] * 5
    + [_ct.c_float, _ct.c_int64, _ct.c_void_p, _ct.c_int64])
lib.qwen36_gqa_decode_batch_with_workspace.restype = _ct.c_int
HQ, D, PAGE, SCALE = 2, 256, 16, 0.0625

def build2(rows, L, seed):
    g = torch.Generator().manual_seed(seed)
    npr = (L + PAGE - 1) // PAGE
    S = rows * npr * PAGE + PAGE
    k = torch.randn(S, 1, D, dtype=torch.float32, generator=g).to(torch.bfloat16)
    v = torch.randn(S, 1, D, dtype=torch.float32, generator=g).to(torch.bfloat16)
    q = torch.randn(rows, HQ, D, dtype=torch.float32, generator=g).to(torch.bfloat16)
    cap = npr * PAGE
    table = torch.zeros(rows, cap, dtype=torch.int32)
    for r in range(rows):
        perm = torch.randperm(S // PAGE, generator=torch.Generator().manual_seed(seed * 31 + r))
        for p in range(npr):
            base = int(perm[p]) * PAGE
            for j in range(PAGE):
                table[r, p * PAGE + j] = base + j
    requests = torch.arange(rows, dtype=torch.int32)
    lengths = torch.full((rows,), L, dtype=torch.int32)
    return q, k, v, table, requests, lengths

import statistics
for rows, L in ((1, 1024), (1, 2048), (2, 2048)):
    q, k, v, table, requests, lengths = build2(rows, L, rows * 11)
    cap = table.shape[1]
    out = torch.empty_like(q)
    scratch = torch.zeros(rows * HQ * (cap + 256), dtype=torch.float32)
    times = {{}}
    for name in ("split", "legacy"):
        best = 1e30
        for i in range(35):
            t0 = time.perf_counter_ns()
            if name == "split":
                rc = lib.qwen36_gqa_decode_splitkv_bf16(
                    q.data_ptr(), k.data_ptr(), v.data_ptr(), table.data_ptr(),
                    requests.data_ptr(), lengths.data_ptr(), out.data_ptr(),
                    rows, HQ, cap, k.shape[0], table.shape[0], SCALE)
                assert rc == 0, rc
            else:
                rc = lib.qwen36_gqa_decode_batch_with_workspace(
                    q.data_ptr(), k.data_ptr(), v.data_ptr(), table.data_ptr(),
                    requests.data_ptr(), lengths.data_ptr(), out.data_ptr(),
                    scratch.data_ptr(), rows, HQ, cap, k.shape[0],
                    table.shape[0], SCALE, 0,
                    scratch.data_ptr() + rows * HQ * cap, rows * HQ * 256)
                assert rc == 0, rc
            dt = (time.perf_counter_ns() - t0) / 1e3
            if i >= 5 and dt < best:
                best = dt
        times[name] = best
    print(f"PERF rows={{rows}} L={{L}} split={{times['split']:.1f}}us "
          f"legacy={{times['legacy']:.1f}}us speedup={{times['legacy']/times['split']:.2f}}x",
          flush=True)
print("SUBTEST-OK", flush=True)
"""
    env = dict(os.environ)
    r = subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"{r.stdout}\n{r.stderr}"
    assert "SUBTEST-OK" in r.stdout
    for line in r.stdout.splitlines():
        if line.startswith("PERF "):
            print(line)


def test_split_misaligned_pages_fallback(lib):
    code = f"""
import os
os.environ["SGLANG_KUNPENG_GQA_SPLITKV"] = "1"
exec(open("{os.path.abspath(__file__)}").read().split("def build(")[0])
lib = load_lib()
HQ, D, PAGE = 2, 256, 16
rows, L = 1, 1024
import torch
q, k, v, table, requests, lengths = None, None, None, None, None, None
# misaligned page-base slot (base %% PAGE != 0)
npr = (L + PAGE - 1) // PAGE
S = rows * npr * PAGE + PAGE
k = torch.randn(S, 1, D).float().to(torch.bfloat16)
v = torch.randn(S, 1, D).float().to(torch.bfloat16)
q = torch.randn(rows, HQ, D).float().to(torch.bfloat16)
cap = npr * PAGE
table = torch.zeros(rows, cap, dtype=torch.int32)
for p in range(npr):
    for j in range(PAGE):
        table[0, p * PAGE + j] = p * PAGE + j + 1  # offset by 1: misaligned
requests = torch.tensor([0], dtype=torch.int32)
lengths = torch.tensor([L], dtype=torch.int32)
out = torch.empty_like(q)
rc = lib.qwen36_gqa_decode_splitkv_bf16(
    q.data_ptr(), k.data_ptr(), v.data_ptr(), table.data_ptr(),
    requests.data_ptr(), lengths.data_ptr(), out.data_ptr(),
    rows, HQ, cap, k.shape[0], table.shape[0], 0.0625)
assert rc == 4, rc  # misaligned -> decline
print("SUBTEST-OK", flush=True)
"""
    env = dict(os.environ)
    r = subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"{r.stdout}\n{r.stderr}"
    assert "SUBTEST-OK" in r.stdout


# ---------------------------------------------------------------------------
# 空 chunk 合并 + 持久工作区复用残留回归（qwen36_gqa_splitkv.cpp）。
#
# 几何：P = clamp(max_len/128, 4, 32)，ppc = ceil(npages_max/P) pages/chunk；
# 页数不足 P*ppc 的行尾部 chunk 为空：combine 只写过 plse=-inf（w=0），
# pout 未写入。合并循环读取全部 P 个 chunk 的 pout —— 首次 mmap 的
# 零内容会掩盖问题，但持久工作区复用后空 chunk 残留上一轮的部分和旧比特
# （有限值/Inf/NaN 图案），IEEE 下 0×stale 污染 attention 输出。
# 修复：w==0 的 chunk 直接 continue 跳过 pout 读取。
#
# 下述用例在同一进程内反复驱动同一持久工作区（不同数据、不同长度、混合
# 批），每个调用都与自己的 fp32 参考比对；修复前残留部分和会经由空 chunk
# 泄漏进后续输出。

def build_lens(lens, seed=0, permute_pages=True):
    """build() 的逐行长度变体（混合长度批）。池按 max(lens) 分配；
    每行页表独立 permute，token<cap 的位置全部填映射（与 build 一致），
    注意力只消费前 lens[r] 个 token。"""
    rows = len(lens)
    g = torch.Generator().manual_seed(seed)
    npages = [(L + PAGE - 1) // PAGE for L in lens]
    npages_max = max(npages)
    S = rows * npages_max * PAGE + PAGE
    k = torch.randn(S, 1, D, dtype=torch.float32, generator=g).to(torch.bfloat16)
    v = torch.randn(S, 1, D, dtype=torch.float32, generator=g).to(torch.bfloat16)
    q = torch.randn(rows, HQ, D, dtype=torch.float32, generator=g).to(torch.bfloat16)
    cap = npages_max * PAGE
    table = torch.zeros(rows, cap, dtype=torch.int32)
    for r in range(rows):
        nperm = S // PAGE
        perm = torch.randperm(nperm, generator=torch.Generator().manual_seed(seed * 31 + r))
        npr = npages[r]
        for p in range(npr):
            pid = int(perm[p % nperm])
            if not permute_pages:
                pid = p % nperm
            base = pid * PAGE
            for j in range(PAGE):
                tok = p * PAGE + j
                if tok < cap:
                    table[r, tok] = base + j
    requests = torch.arange(rows, dtype=torch.int32)
    lengths = torch.tensor(lens, dtype=torch.int32)
    return q, k, v, table, requests, lengths


def ref_fp32_lens(q, k, v, table, lengths):
    rows = q.shape[0]
    ref = torch.empty(rows, HQ, D)
    for r in range(rows):
        L = int(lengths[r])
        idx = table[r, :L].long()
        K, V = k.float()[idx, 0], v.float()[idx, 0]
        for h in range(HQ):
            s = (q[r, h].float() @ K.T) * SCALE
            ref[r, h] = torch.softmax(s, -1) @ V
    return ref


def run_split_lens_and_check(lib, q, k, v, table, lengths, tag):
    rows = q.shape[0]
    requests = torch.arange(rows, dtype=torch.int32)
    ref = ref_fp32_lens(q, k, v, table, lengths)
    rc, out = run_split(lib, q, k, v, table, requests, lengths)
    assert rc == 0, (tag, rc)
    denom = max(ref.abs().max().item(), 1e-3)
    err = (out.float() - ref).abs().max().item()
    assert err < TOL * denom, (tag, err, denom)


def test_split_empty_chunks_short_len(lib):
    """L=32（2 页）：P=4、ppc=1 页 → 每行 chunk 2/3 为空。两组不同数据
    复用同一持久工作区，各自都必须精确匹配参考。"""
    for seed in (11, 23):
        q, k, v, table, requests, lengths = build_lens([32, 32], seed=seed)
        run_split_lens_and_check(lib, q, k, v, table, lengths, f"empty32/seed{seed}")


def test_split_empty_chunks_mixed_lengths(lib):
    """混合批 [32, 32, 512, 1024]：max_len=1024 → P=8、ppc=8 页；
    行 0/1 只有 2 页 → chunk 1..7 全空。两组数据复用同一工作区。"""
    lens = [32, 32, 512, 1024]
    for seed in (7, 41):
        q, k, v, table, requests, lengths = build_lens(lens, seed=seed)
        run_split_lens_and_check(lib, q, k, v, table, lengths, f"mixed/seed{seed}")


def test_split_workspace_reuse_sequence(lib):
    """不同形状/数据交替穿过持久工作区（含回到先前内容的三次复现）：
    修复前，前序调用的部分和残留会经由后续调用的空 chunk 泄漏。"""
    plan = (
        ([1024], 101),
        ([32, 32], 202),
        ([1024], 101),   # 与第一次相同的内容：残留若存在必然显形
        ([512, 32], 303),
        ([32, 32], 202), # 再次复现
    )
    for lens, seed in plan:
        q, k, v, table, requests, lengths = build_lens(lens, seed=seed)
        run_split_lens_and_check(lib, q, k, v, table, lengths, f"reuse/{lens}/seed{seed}")
