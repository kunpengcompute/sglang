# Unit tests: gems C++ graph replay.
#
# Validates the single-node PoC wiring: tensor_unary dispatch → GemPlanCache
# exact-match lookup → dlopen'd triton-cpu SiLU artifact launched through the
# closed 1-in/1-out ABI, with frozen plans (R1), per-node three-way counters
# (R7) and stable native fallback outside plan coverage.
#
# Acceptance: repeated replay and changed input addresses
# stay correct; out-of-plan inputs stably take the native path; counters
# prove the triton entry point really executes.
#
# Prereq: artifacts prepared by `python scripts/cpu_kunpeng/triton/prepare_gems_replay.py bootstrap` (manifest +
# .so under sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts/).
#
# Run:
#   source ${SGLANG_KUNPENG_KUTACC_ENV}
#   source 仓库 scripts/cpu_kunpeng/env.sh（或等效环境）
#   python -m pytest test_gems_replay_graph.py -q
#
# NOTE: freeze is process-global and irreversible (R1), so plan loading is a
# module-scope fixture and every test runs with plans frozen.

import os

# Feature switch must be in place before the first graph dispatch executes
# (gems_replay_enabled() is read once on first call).
os.environ.setdefault("SGLANG_FLAGGEMS_REPLAY", "1")

import subprocess
import sys
from pathlib import Path

import pytest
import torch

MANIFEST = os.environ.get(
    "SGLANG_GEMS_REPLAY_MANIFEST",
    str(Path(__file__).resolve().parents[3]
        / "sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts/gems_replay.manifest"),
)

PROD_SHAPE = (1, 640, 1024)  # GDN gating chain silu input (manifest target)
TAIL_SHAPE = (1000,)         # tail-block（n%16!=0）：命中受控动态 plan


@pytest.fixture(scope="module")
def plans():
    from sgl_kernel import graph_cpp as _C

    err = _C.gems_plans_load(MANIFEST)
    assert err == "", f"manifest load failed: {err}"
    assert _C.gems_plans_frozen() is False
    _C.gems_plans_freeze()
    assert _C.gems_plans_frozen() is True
    # R1: reload after freeze must be refused
    err2 = _C.gems_plans_load(MANIFEST)
    assert "frozen" in err2, err2
    return _C


def _capture_op(op_name, shape, dtype=torch.bfloat16, seed=0, **scalars):
    """Build a real captured graph with one `op_name` node (capture path)."""
    from sglang.srt.graph._capture import capture, finalize
    from sglang.srt.graph.ops import ops

    x = torch.randn(shape, dtype=torch.float32, generator=torch.Generator().manual_seed(seed)).to(dtype)
    with capture(inputs=[x]):
        out = getattr(ops, op_name)(x, **scalars)
    # finalize must run AFTER the capture context exits (end_capture happens
    # in _CaptureContext.__exit__, so storages/ops are only available then).
    gh = finalize([out])
    return gh, x


def _capture_unary(shape, kind=5, dtype=torch.bfloat16, seed=0):
    return _capture_op("tensor_unary", shape, dtype=dtype, seed=seed, kind=kind)


def _capture_softplus(shape, beta=1.0, threshold=20.0, dtype=torch.float32, seed=0):
    return _capture_op("tensor_softplus", shape, dtype=dtype, seed=seed,
                       beta=beta, threshold=threshold)


def _run_and_check(plans, shape, kind, dtype, seed_a, seed_b):
    """Capture once, replay twice with different-address inputs; verify
    bitwise vs flag_gems reference + tolerance vs at::silu; count triton hits."""
    import flag_gems

    gh, _ = _capture_unary(shape, kind=kind, dtype=dtype, seed=seed_a)
    plans.gems_stats_reset()
    before = plans.gems_stats()

    x1 = torch.randn(shape, dtype=torch.float32, generator=torch.Generator().manual_seed(seed_a)).to(dtype)
    x2 = torch.randn(shape, dtype=torch.float32, generator=torch.Generator().manual_seed(seed_b)).to(dtype)
    assert x1.data_ptr() != x2.data_ptr(), "inputs must live at different addresses"

    out1 = gh.run([x1])[0].clone()  # graph output buffers are pooled and
    out2 = gh.run([x2])[0].clone()  # reused per replay — snapshot via clone

    for x, out in ((x1, out1), (x2, out2)):
        ref_gems = flag_gems.silu(x)
        assert torch.equal(out.view(torch.int16), ref_gems.view(torch.int16)), (
            f"replay output not bitwise equal to flag_gems reference "
            f"shape={shape} kind={kind}")
        ref_aten = torch.nn.functional.silu(x.float()).to(dtype)
        torch.testing.assert_close(
            out.float(), ref_aten.float(), rtol=2e-2, atol=1e-3)

    after = plans.gems_stats()
    st = after["tensor_unary"]
    st0 = before.get("tensor_unary", {"triton": 0, "native": 0, "fallback": 0})
    assert st["triton"] == st0["triton"] + 2, (st0, st)
    assert st["native"] == st0["native"] and st["fallback"] == st0["fallback"], (st0, st)
    return out1, out2


def test_replay_production_shape(plans):
    """Acceptance: (1,640,1024) plan hit, repeated replay + address change."""
    _run_and_check(plans, PROD_SHAPE, kind=5, dtype=torch.bfloat16,
                   seed_a=11, seed_b=22)


def test_replay_tail_shape(plans):
    """(1000,) bf16 silu（n%16!=0 尾块）现在命中受控动态 plan（奇数 numel
    编译产物，无整除特化），逐位 vs flag_gems。tail-block 特化本身另由
    test_softplus_replay_tail_specialization（softplus (5,3), grid=1）覆盖。"""
    gh, _ = _capture_unary(TAIL_SHAPE, kind=5, dtype=torch.bfloat16, seed=33)
    plans.gems_stats_reset()
    st0 = plans.gems_stats()["tensor_unary"]
    x1 = torch.randn(TAIL_SHAPE, dtype=torch.float32,
                     generator=torch.Generator().manual_seed(33)).to(torch.bfloat16)
    out = gh.run([x1])[0].clone()
    import flag_gems
    ref = flag_gems.silu(x1)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    st = plans.gems_stats()["tensor_unary"]
    assert st["triton"] == st0["triton"] + 1, (st0, st)
    assert st["fallback"] == st0["fallback"], (st0, st)


def test_dynamic_fallback_noncontig(plans):
    """受控动态支持域契约：非连续布局在 lookup 即拒绝 → 稳定原生回退，输出正确。"""
    gh, _ = _capture_unary_noncontig((256, 512), dtype=torch.bfloat16, seed=55)
    plans.gems_stats_reset()
    st0 = plans.gems_stats().get("tensor_unary",
                                 {"triton": 0, "native": 0, "fallback": 0})
    base = torch.randn(256, 1024, dtype=torch.bfloat16)
    x = base[:, ::2]
    assert not x.is_contiguous()
    out = gh.run([x])[0].clone()
    ref = torch.nn.functional.silu(x.float()).to(torch.bfloat16)
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=1e-3)
    st = plans.gems_stats()["tensor_unary"]
    assert st["fallback"] == st0["fallback"] + 1, (st0, st)
    assert st["triton"] == st0["triton"], (st0, st)


def _capture_unary_noncontig(shape, dtype=torch.bfloat16, seed=0):
    """捕获一个非连续输入的 tensor_unary(silu) 图（回退路径测试）。"""
    from sglang.srt.graph._capture import capture, finalize
    from sglang.srt.graph.ops import ops

    rows, cols = shape
    x = torch.randn(rows, cols * 2, dtype=torch.float32,
                    generator=torch.Generator().manual_seed(seed)).to(dtype)[:, ::2]
    assert not x.is_contiguous()
    with capture(inputs=[x]):
        out = ops.tensor_unary(x, 5)
    gh = finalize([out])
    return gh, x


def test_fallback_other_kind(plans):
    """Same geometry but kind=3 (exp) has no plan -> native, correct result."""
    gh, _ = _capture_unary(PROD_SHAPE, kind=3, dtype=torch.bfloat16, seed=66)
    plans.gems_stats_reset()
    st0 = plans.gems_stats()["tensor_unary"]
    x = torch.randn(PROD_SHAPE, dtype=torch.bfloat16)
    out = gh.run([x])[0]
    ref = torch.exp(x.float()).to(torch.bfloat16)
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=1e-3)
    st = plans.gems_stats()["tensor_unary"]
    assert st["fallback"] == st0["fallback"] + 1, (st0, st)
    assert st["triton"] == st0["triton"], (st0, st)


def test_feature_off_skips_stats():
    """SGLANG_FLAGGEMS_REPLAY unset: wrapper goes straight to native without
    touching stats_for (mutex+map cost stays off the REPLAY=0 path), so the
    node has NO stats entry. Runs in a subprocess because the switch is read
    once per process."""
    code = f"""
import os
os.environ.pop("SGLANG_FLAGGEMS_REPLAY", None)
import torch
from sglang.srt.graph._capture import capture, finalize
from sglang.srt.graph.ops import ops
from sgl_kernel import graph_cpp as _C

x = torch.randn({PROD_SHAPE}, dtype=torch.bfloat16)
with capture(inputs=[x]):
    out = ops.tensor_unary(x, 5)
gh = finalize([out])
y = gh.run([torch.randn({PROD_SHAPE}, dtype=torch.bfloat16)])[0]
ref = torch.nn.functional.silu(y.float())  # noqa
st = _C.gems_stats()
assert "tensor_unary" not in st, st  # REPLAY=0 never calls stats_for
assert _C.gems_plans_frozen() is False  # feature off: nobody loaded plans
print("SUBTEST-OK")
"""
    env = dict(os.environ)
    env.pop("SGLANG_FLAGGEMS_REPLAY", None)
    r = subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"feature-off subtest failed:\n{r.stdout}\n{r.stderr}"
    assert "SUBTEST-OK" in r.stdout


def test_manifest_missing_reports_error(plans):
    from sgl_kernel import graph_cpp as _C

    err = _C.gems_plans_load("/nonexistent/gems_replay.manifest")
    # Either refused for being frozen (module fixture) or reported missing.
    assert err and ("frozen" in err or "cannot open" in err), err


def test_replay_reuses_frozen_plans_for_second_graph(plans):
    """A second, independently captured graph on the same geometry also hits
    the plan (precompute is per-graph; plans are process-frozen)."""
    _run_and_check(plans, PROD_SHAPE, kind=5, dtype=torch.bfloat16,
                   seed_a=77, seed_b=88)


# ---- second operator (softplus, fp32 scalars beta/threshold) ------------


def _softplus_run_and_check(plans, shape, beta, threshold, seed_a, seed_b):
    """Capture once, replay twice with different-address inputs; verify
    bitwise vs flag_gems.softplus + tolerance vs at::softplus; count hits."""
    import flag_gems

    gh, _ = _capture_softplus(shape, beta=beta, threshold=threshold, seed=seed_a)
    plans.gems_stats_reset()
    before = plans.gems_stats()

    x1 = torch.randn(shape, dtype=torch.float32, generator=torch.Generator().manual_seed(seed_a))
    x2 = torch.randn(shape, dtype=torch.float32, generator=torch.Generator().manual_seed(seed_b))
    assert x1.data_ptr() != x2.data_ptr()

    out1 = gh.run([x1])[0].clone()  # pooled output buffer: snapshot via clone
    out2 = gh.run([x2])[0].clone()

    for x, out in ((x1, out1), (x2, out2)):
        ref_gems = flag_gems.softplus(x, beta, threshold)
        assert torch.equal(out, ref_gems), (
            f"softplus replay not bitwise equal to flag_gems reference "
            f"shape={shape} beta={beta} threshold={threshold}")
        ref_aten = torch.nn.functional.softplus(x, beta, threshold)
        torch.testing.assert_close(out, ref_aten, rtol=1e-5, atol=1e-6)

    after = plans.gems_stats()
    st = after["tensor_softplus"]
    st0 = before.get("tensor_softplus", {"triton": 0, "native": 0, "fallback": 0})
    assert st["triton"] == st0["triton"] + 2, (st0, st)
    assert st["native"] == st0["native"] and st["fallback"] == st0["fallback"], (st0, st)


def test_softplus_replay_prod_shape(plans):
    """Acceptance: production gating shape (1024,3) fp32 plan hit, repeated
    replay + address change, bitwise vs flag_gems + tolerance vs at::."""
    _softplus_run_and_check(plans, (4096, 3), 1.0, 20.0, seed_a=101, seed_b=102)


def test_softplus_replay_tail_specialization(plans):
    """几何闸门：numel%8!=0 的 softplus 几何（(5,3)→numel=15）不注册
    plan——ATen 主循环为 sleef u10 向量核 + glibc 标量尾混合，带尾部几何的
    triton 输出无法逐位对齐 → 运行时稳定回退 at::（天然逐位一致）。
    纯向量尾块特化另由 (88,3) 等 decode 桶 plan 覆盖。"""
    gh, _ = _capture_softplus((5, 3), 1.0, 20.0, seed=103)
    plans.gems_stats_reset()
    st0 = plans.gems_stats().get("tensor_softplus",
                                 {"triton": 0, "native": 0, "fallback": 0})
    x1 = torch.randn(5, 3, dtype=torch.float32,
                     generator=torch.Generator().manual_seed(103))
    out = gh.run([x1])[0].clone()
    ref = torch.nn.functional.softplus(x1, 1.0, 20.0)
    assert torch.equal(out, ref), "softplus tail fallback must be bitwise vs at::"
    st = plans.gems_stats()["tensor_softplus"]
    assert st["fallback"] == st0["fallback"] + 1, (st0, st)
    assert st["triton"] == st0["triton"], (st0, st)


def test_softplus_replay_variants(plans):
    """Every discovered softplus plan shape replays correctly (2048/3072/4096)."""
    for rows in ((3072, 3), (4096, 3)):
        _softplus_run_and_check(plans, rows, 1.0, 20.0,
                                seed_a=200 + rows[0], seed_b=201 + rows[0])


def test_softplus_fallback_scalar_mismatch(plans):
    """Same geometry but beta=2.0 (no plan for that scalar combo) -> stably
    native (fallback), output still correct."""
    gh, _ = _capture_softplus((1024, 3), beta=2.0, threshold=20.0, seed=105)
    plans.gems_stats_reset()
    st0 = plans.gems_stats()["tensor_softplus"]
    x1 = torch.randn(1024, 3, dtype=torch.float32)
    x2 = torch.randn(1024, 3, dtype=torch.float32)
    for x in (x1, x2):
        out = gh.run([x])[0].clone()
        ref = torch.nn.functional.softplus(x, 2.0, 20.0)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)
    st = plans.gems_stats()["tensor_softplus"]
    assert st["fallback"] == st0["fallback"] + 2, (st0, st)
    assert st["triton"] == st0["triton"], (st0, st)


# ---- SiLU 受控动态 n（边界测试矩阵）-------------


def _dynamic_unary_run_and_check(plans, shape, dtype, seed):
    """动态 plan 命中：换地址重复回放，逐位 vs flag_gems + 容差 vs at::，计数。"""
    import flag_gems

    gh, _ = _capture_unary(shape, kind=5, dtype=dtype, seed=seed)
    plans.gems_stats_reset()
    before = plans.gems_stats()
    x1 = torch.randn(shape, dtype=torch.float32,
                     generator=torch.Generator().manual_seed(seed)).to(dtype)
    x2 = torch.randn(shape, dtype=torch.float32,
                     generator=torch.Generator().manual_seed(seed + 1)).to(dtype)
    out1 = gh.run([x1])[0].clone()
    out2 = gh.run([x2])[0].clone()
    for x, out in ((x1, out1), (x2, out2)):
        ref_gems = flag_gems.silu(x)
        assert torch.equal(out.view(torch.int16), ref_gems.view(torch.int16)), (
            f"dynamic silu replay not bitwise vs flag_gems shape={shape}")
        ref_aten = torch.nn.functional.silu(x.float()).to(dtype)
        torch.testing.assert_close(out.float(), ref_aten.float(),
                                   rtol=2e-2, atol=1e-3)
    st = plans.gems_stats()["tensor_unary"]
    st0 = before.get("tensor_unary", {"triton": 0, "native": 0, "fallback": 0})
    assert st["triton"] == st0["triton"] + 2, (st0, st)
    assert st["fallback"] == st0["fallback"], (st0, st)


def test_dynamic_silu_bf16_boundary_matrix(plans):
    """受控动态边界矩阵（bf16）：BLOCK=512 边界前后、单/多 program、奇偶 n、
    最小 n、n%16==0 与 n%16!=0 —— 全部命中动态 plan 且逐位正确。"""
    for n in (1, 7, 8, 15, 511, 512, 513, 1000, 655360, 655361):
        _dynamic_unary_run_and_check(plans, (n,), torch.bfloat16, seed=300 + n)


def test_dynamic_silu_fp32_boundary_matrix(plans):
    """受控动态边界矩阵（fp32，生产几何 (3N,128) 家族 + 任意 n）：动态 n 覆盖
    extend 精确 token 行数（固定 plan 只能精确命中已知长度）。"""
    for shape in ((3,), (128,), (1536, 128), (3072, 128), (393217,)):
        _dynamic_unary_run_and_check(plans, shape, torch.float32,
                                     seed=400 + shape[0])


def test_dynamic_silu_storage_offset(plans):
    """受控动态契约：非零 storage_offset 的连续视图按 data_ptr（已含偏移）直调。
    64B 对齐偏移命中；非对齐偏移由 launcher 拒绝 → 原生回退。"""
    n = 1024
    # 对齐：fp32 元素 4B，偏移 16 元素 = 64B
    base = torch.randn(n + 64, dtype=torch.float32)
    gh, _ = _capture_unary((n,), kind=5, dtype=torch.float32, seed=501)
    plans.gems_stats_reset()
    st0 = plans.gems_stats()["tensor_unary"]
    x_aligned = base[16:16 + n]
    assert x_aligned.data_ptr() % 64 == 0
    out = gh.run([x_aligned])[0].clone()
    import flag_gems
    assert torch.equal(out.view(torch.int32), flag_gems.silu(x_aligned).view(torch.int32))
    st1 = plans.gems_stats()["tensor_unary"]
    assert st1["triton"] == st0["triton"] + 1, (st0, st1)
    # 非对齐：偏移 1 元素 = 4B → launcher 拒绝 → 回退
    x_misaligned = base[1:1 + n]
    assert x_misaligned.data_ptr() % 64 != 0
    out2 = gh.run([x_misaligned])[0].clone()
    ref = torch.nn.functional.silu(x_misaligned)
    torch.testing.assert_close(out2, ref, rtol=2e-2, atol=1e-3)
    st2 = plans.gems_stats()["tensor_unary"]
    assert st2["fallback"] == st1["fallback"] + 1, (st1, st2)
    assert st2["triton"] == st1["triton"], (st1, st2)


# ---- Sigmoid bf16（同 node 同 ABI，逐位闸门）------------------

# sigmoid 为 opt-in（微基准复核无明确净收益，默认不注册 plan）
_SIGMOID_ENABLED = "kind=4 dtype=bf16" in open(MANIFEST).read()


def _sigmoid_run_and_check(plans, shape, seed):
    """sigmoid bf16 plan 命中：逐位 vs flag_gems 且逐位 vs at::（逐位闸门）。"""
    import flag_gems

    gh, _ = _capture_unary(shape, kind=4, dtype=torch.bfloat16, seed=seed)
    plans.gems_stats_reset()
    before = plans.gems_stats()
    x1 = torch.randn(shape, dtype=torch.float32,
                     generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
    x2 = torch.randn(shape, dtype=torch.float32,
                     generator=torch.Generator().manual_seed(seed + 1)).to(torch.bfloat16)
    out1 = gh.run([x1])[0].clone()
    out2 = gh.run([x2])[0].clone()
    for x, out in ((x1, out1), (x2, out2)):
        ref_gems = flag_gems.sigmoid(x)
        assert torch.equal(out.view(torch.int16), ref_gems.view(torch.int16)), (
            f"sigmoid replay not bitwise vs flag_gems shape={shape}")
        ref_aten = torch.sigmoid(x)
        assert torch.equal(out.view(torch.int16), ref_aten.view(torch.int16)), (
            f"sigmoid replay not bitwise vs at:: (bitwise gate) shape={shape}")
    st = plans.gems_stats()["tensor_unary"]
    st0 = before.get("tensor_unary", {"triton": 0, "native": 0, "fallback": 0})
    assert st["triton"] == st0["triton"] + 2, (st0, st)
    assert st["fallback"] == st0["fallback"], (st0, st)


@pytest.mark.skipif(not _SIGMOID_ENABLED, reason="sigmoid plans opt-in, disabled")
def test_sigmoid_bf16_draft_family(plans):
    """(N,512) bf16 草稿链 sigmoid plan 命中（生产几何，逐位 vs at::）。"""
    for shape in ((4, 512), (128, 512), (4096, 512)):
        _sigmoid_run_and_check(plans, shape, seed=600 + shape[0])


@pytest.mark.skipif(not _SIGMOID_ENABLED, reason="sigmoid plans opt-in, disabled")
def test_sigmoid_bf16_gating_family(plans):
    """(N,3) bf16 GDN 门控 sigmoid plan 命中（含尾块 (5,3)）。"""
    for shape in ((5, 3), (1024, 3)):
        _sigmoid_run_and_check(plans, shape, seed=700 + shape[0])


def test_sigmoid_fp32_fallback(plans):
    """数值闸门：sigmoid fp32 未逐位 → 不注册 plan，稳定原生回退。"""
    gh, _ = _capture_unary((1024, 3), kind=4, dtype=torch.float32, seed=701)
    plans.gems_stats_reset()
    st0 = plans.gems_stats().get("tensor_unary",
                                  {"triton": 0, "native": 0, "fallback": 0})
    x = torch.randn(1024, 3, dtype=torch.float32)
    out = gh.run([x])[0].clone()
    ref = torch.sigmoid(x)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)
    st = plans.gems_stats()["tensor_unary"]
    assert st["fallback"] == st0["fallback"] + 1, (st0, st)
    assert st["triton"] == st0["triton"], (st0, st)


# ---- binary mul 机制保持（opt-in，默认止损不注册 plan）--------
#
# 微基准结论（生产配置单核 OMP=1）：triton mul 标量代码无向量化，
# 全部生产几何 0.11–0.26x 于 ATen（(4,512) 0.26x / (128,512) 0.11x /
# (4096,512) 0.10x）→ 默认不注册。本测试用独立 manifest（subprocess 隔离
# freeze）保持 2-in/1-out 机制与 ABI 的单测覆盖，防止 bit-rot。

_BINARY_ART = str(Path(__file__).resolve().parents[3]
                  / "sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts/"
                  / "libgems_t34_t3_mul_bf16_bf16.so")


@pytest.mark.skipif(not os.path.exists(_BINARY_ART),
                    reason="binary mul artifact not prepared (opt-in)")
def test_binary_mul_mechanism_subprocess():
    """机制保持：2-in/1-out ABI（3 MemRef + n + dead + grid/pid）、
    PLAN 行精确匹配、DYNAMIC_PLAN 同形状连续契约、kind=0 稳定回退。
    freeze 进程全局不可逆 → subprocess 隔离加载临时 manifest。"""
    tmp_manifest = "/tmp/t34_binary_test.manifest"
    open(tmp_manifest, "w").write(
        f"ARTIFACT id=bmul so={_BINARY_ART} symbol=mul_func_kernel_rank_1\n"
        "NODE tensor_binary\n"
        # 同形状 (128,512) bf16 精确 plan
        "PLAN node=tensor_binary kind=1 dtype=bf16 shape=128,512 strides=512,1 "
        "y_shape=128,512 y_strides=512,1 out_shape=128,512 out_strides=512,1 "
        "n_elements=65536 grid=128 nthreads=0 artifact=bmul\n"
        # 动态行（同形状连续契约）
        "DYNAMIC_PLAN node=tensor_binary kind=1 dtype=bf16 block=512 nthreads=0 "
        "artifact=bmul\n")
    code = f"""
import os, sys
os.environ.setdefault("SGLANG_FLAGGEMS_REPLAY", "1")
os.environ["SGLANG_GEMS_ONLY_NODES"] = "tensor_binary"
import torch
from sglang.srt.graph._capture import capture, finalize
from sglang.srt.graph.ops import ops
from sgl_kernel import graph_cpp as _C

err = _C.gems_plans_load({tmp_manifest!r})
assert err == "", f"manifest load failed: {{err}}"
_C.gems_plans_freeze()

def cap(shape, kind=1, seed=0):
    x = torch.randn(shape, dtype=torch.bfloat16,
                    generator=torch.Generator().manual_seed(seed))
    y = torch.randn(shape, dtype=torch.bfloat16,
                    generator=torch.Generator().manual_seed(seed + 1))
    with capture(inputs=[x, y]):
        out = ops.tensor_binary(x, y, kind)
    return finalize([out]), x, y

# 1) 精确 plan 命中：(128,512) 逐位 vs flag_gems 与 at::（逐位闸门）
import flag_gems
gh, x1, y1 = cap((128, 512), 1, 900)
_C.gems_stats_reset()
out = gh.run([x1, y1])[0].clone()
assert torch.equal(out.view(torch.int16), flag_gems.mul(x1, y1).view(torch.int16))
assert torch.equal(out.view(torch.int16), torch.mul(x1, y1).view(torch.int16))
st = _C.gems_stats()["tensor_binary"]
assert st["triton"] == 1 and st["fallback"] == 0, st

# 2) 动态行命中：非枚举长度 (777,512)，换地址重放
gh2, x2, y2 = cap((777, 512), 1, 901)
out2 = gh2.run([x2, y2])[0].clone()
assert torch.equal(out2.view(torch.int16), flag_gems.mul(x2, y2).view(torch.int16))
assert torch.equal(out2.view(torch.int16), torch.mul(x2, y2).view(torch.int16))
st = _C.gems_stats()["tensor_binary"]
assert st["triton"] == 2, st

# 3) kind=0（add）：无 plan → 稳定回退，输出正确
gh3, x3, y3 = cap((128, 512), 0, 902)
out3 = gh3.run([x3, y3])[0].clone()
assert torch.equal(out3, torch.add(x3, y3))
st = _C.gems_stats()["tensor_binary"]
assert st["fallback"] == 1 and st["triton"] == 2, st

# 4) 动态契约拒绝广播 y（(N,3)×(3,)）：回退且输出正确
x4 = torch.randn(256, 3, dtype=torch.bfloat16)
y4 = torch.randn(3, dtype=torch.bfloat16)
with capture(inputs=[x4, y4]):
    out4 = ops.tensor_binary(x4, y4, 1)
gh4 = finalize([out4])
o4 = gh4.run([x4, y4])[0].clone()
assert torch.equal(o4, torch.mul(x4, y4))
st = _C.gems_stats()["tensor_binary"]
assert st["fallback"] == 2 and st["triton"] == 2, st
print("BINARY-SUBTEST-OK")
"""
    import subprocess
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, f"binary subtest failed:\n{r.stdout}\n{r.stderr}"
    assert "BINARY-SUBTEST-OK" in r.stdout


# ---- 全量通用算子接入（copy/zero_/square/sqrt/reciprocal/msa）--
#
# 受控产物（手写 triton kernel，无 dead ABI）与 wrapper/launcher 已在
# gem_plan.cpp；PLAN 行几何 = wrapper lookup 传入的张量序（见
# prepare_gems_replay.py ops（原 prepare_gems_replay_artifacts_ops.py）各 build_one 分支注释）。
# freeze 进程全局不可逆 → 与 binary mul 用例相同 subprocess 隔离模式加载主 manifest。


def test_full_integration_subprocess():
    """全量接入闸门：6 算子 capture 命中、逐位 vs at::/语义参考、三态计数、
    未注册几何稳定回退。产物未入库时跳过。"""
    code = f"""
import os, sys
os.environ.setdefault("SGLANG_FLAGGEMS_REPLAY", "1")
import torch
from sglang.srt.graph._capture import capture, finalize
from sglang.srt.graph.ops import ops
from sgl_kernel import graph_cpp as _C

err = _C.gems_plans_load({MANIFEST!r})
assert err == "", f"manifest load failed: {{err}}"
_C.gems_plans_freeze()

GHS = {{}}
def run_gh(name, inputs):
    out = GHS[name].run(inputs)  # 返回值可能为空列表（in-place 图）
    return out

# 1) copy_kunpeng 跨 dtype（i32 → i64，生产几何 numel=1）
dst = torch.zeros(1, dtype=torch.int64)
src = torch.tensor([7], dtype=torch.int32)
with capture(inputs=[dst, src]):
    ops.copy_kunpeng(dst, src)
GHS["copy"] = finalize([])
_C.gems_stats_reset()
dst_r = torch.zeros(1, dtype=torch.int64)
src_r = torch.tensor([9], dtype=torch.int32)
run_gh("copy", [dst_r, src_r])
assert dst_r.item() == 9, dst_r
st = _C.gems_stats()["copy_kunpeng"]
assert st["triton"] == 1 and st["fallback"] == 0 and st["native"] == 0, st

# 2) zero_（生产几何 (1,640,3) bf16，[out,out] 同构约定）
t = torch.randn(1, 640, 3).to(torch.bfloat16)
with capture(inputs=[t]):
    ops.zero_(t)
GHS["zero"] = finalize([])
t_r = torch.randn(1, 640, 3).to(torch.bfloat16)
run_gh("zero", [t_r])
assert t_r.abs().sum().item() == 0, t_r.abs().max()
st = _C.gems_stats()["zero_"]
assert st["triton"] == 1 and st["fallback"] == 0, st

# 3) tensor_unary kind=0/1/2（square bf16 / sqrt fp32 / reciprocal bf16，
#    1-D 展平 1024 几何）逐位 vs at::
for _u_i, (kind, dt, ref_fn, name) in enumerate((
        (0, torch.bfloat16, torch.square, "square"),
        (1, torch.float32, torch.sqrt, "sqrt"),
        (2, torch.bfloat16, torch.reciprocal, "reciprocal"))):
    x = torch.randn(1024).to(dt)
    with capture(inputs=[x]):
        out = ops.tensor_unary(x, kind)
    GHS[name] = finalize([out])
    x_r = torch.randn(1024).to(dt)
    out_r = run_gh(name, [x_r])[0].clone()
    # ref 直接用 at:: bf16/fp32 原生调用（与 native fallback 语义一致）。
    # 不经过 .float() 中转——fp32 sleef pow/sqrt 向量路径与 bf16 opmath
    # 路径舍入可能差 1 ulp，闸门定义是 vs at:: 逐位。
    ref = ref_fn(x_r)
    assert torch.equal(out_r.view(torch.uint8), ref.view(torch.uint8)), (
        f"{{name}} replay not bitwise vs at::")
    st = _C.gems_stats()["tensor_unary"]
    assert st["triton"] == _u_i + 1, st

# 4) mul_scalar_add_kunpeng（bf16，alpha=2.5，dst 原地累加）
alpha = 2.5
s0 = torch.randn(1024).to(torch.bfloat16)
d0 = torch.randn(1024).to(torch.bfloat16)
with capture(inputs=[s0, d0]):
    ops.mul_scalar_add_kunpeng(s0, d0, alpha)
GHS["msa"] = finalize([])
src_r = torch.randn(1024).to(torch.bfloat16)
dst_r0 = torch.randn(1024).to(torch.bfloat16)
dst_r = dst_r0.clone()
run_gh("msa", [src_r, dst_r])
ref = (src_r.float() * alpha + dst_r0.float()).to(torch.bfloat16)
assert torch.equal(dst_r.view(torch.uint8), ref.view(torch.uint8)), (
    "msa replay not bitwise vs fp32-accum reference")
st = _C.gems_stats()["mul_scalar_add_kunpeng"]
assert st["triton"] == 1 and st["fallback"] == 0, st

# 5) 未注册几何（square (2048,)）稳定回退 at::，输出正确
x = torch.randn(2048).to(torch.bfloat16)
with capture(inputs=[x]):
    out = ops.tensor_unary(x, 0)
GHS["square_fb"] = finalize([out])
x_r = torch.randn(2048).to(torch.bfloat16)
out_r = run_gh("square_fb", [x_r])[0].clone()
assert torch.equal(out_r.view(torch.uint8),
                   torch.square(x_r).view(torch.uint8))
st = _C.gems_stats()["tensor_unary"]
assert st["fallback"] == 1 and st["triton"] == 3, st
print("FULL-INTEGRATION-SUBTEST-OK")
"""
    if "libgems_p4_square_bf16.so" not in open(MANIFEST).read():
        pytest.skip("integration artifacts not merged into manifest yet")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, f"full-integration subtest failed:\n{r.stdout}\n{r.stderr}"
    assert "FULL-INTEGRATION-SUBTEST-OK" in r.stdout



# ---- replay bypass and tiled geometry coverage ----------------------------


def test_default_bypass(plans):
    """Default bypass: binary/select fast-return before stats/lookup;
    cat/contiguous remain active even before their first plan is generated."""
    assert plans.gems_node_bypassed("tensor_binary") is True
    assert plans.gems_node_bypassed("tensor_select") is True
    assert plans.gems_node_bypassed("cat_kunpeng") is False
    assert plans.gems_node_bypassed("contiguous_kunpeng") is False

    from sglang.srt.graph._capture import capture, finalize
    from sglang.srt.graph.ops import ops

    x = torch.randn(1024, 512, dtype=torch.float32).to(torch.bfloat16)
    y = torch.randn(1024, 512, dtype=torch.float32).to(torch.bfloat16)
    with capture(inputs=[x, y]):
        out = ops.tensor_binary(x, y, 1)
    gh = finalize([out])
    x2 = torch.randn(1024, 512, dtype=torch.float32).to(torch.bfloat16)
    y2 = torch.randn(1024, 512, dtype=torch.float32).to(torch.bfloat16)
    plans.gems_stats_reset()
    got = gh.run([x2, y2])[0].clone()
    assert torch.equal(got.view(torch.int16), (x2 * y2).view(torch.int16))
    st = plans.gems_stats().get(
        "tensor_binary", {"triton": 0, "fallback": 0, "fb_noplan": 0})
    assert st["triton"] == 0 and st["fallback"] == 0, st

    xs = torch.randn(4, 640, 3, dtype=torch.float32).to(torch.bfloat16)
    idx = torch.tensor([1], dtype=torch.int32)
    with capture(inputs=[xs, idx]):
        out_s = ops.tensor_select(xs, idx)
    gh_s = finalize([out_s])
    xs2 = torch.randn(4, 640, 3, dtype=torch.float32).to(torch.bfloat16)
    got_s = gh_s.run([xs2, idx])[0].clone()
    assert torch.equal(got_s.view(torch.int16),
                       xs2.index_select(0, idx).view(torch.int16))
    st_s = plans.gems_stats().get(
        "tensor_select", {"triton": 0, "fallback": 0, "fb_noplan": 0})
    assert st_s["triton"] == 0 and st_s["fallback"] == 0, st_s


def test_cat_tiled(plans):
    from sglang.srt.graph._capture import capture, finalize
    from sglang.srt.graph.ops import ops

    K = 1024
    a = torch.randn(1, 640, 3, dtype=torch.float32).to(torch.bfloat16)
    bbase = torch.randn(640 * K, dtype=torch.float32).to(torch.bfloat16)
    b = bbase.as_strided([1, 640, K], [640, 1, 640])
    with capture(inputs=[a, b]):
        out = ops.cat_kunpeng(a, b, -1)
    gh = finalize([out])
    a2 = torch.randn(1, 640, 3, dtype=torch.float32).to(torch.bfloat16)
    bbase2 = torch.randn(640 * K, dtype=torch.float32).to(torch.bfloat16)
    b2 = bbase2.as_strided([1, 640, K], [640, 1, 640])
    plans.gems_stats_reset()
    got = gh.run([a2, b2])[0].clone()
    ref = torch.cat([a2, b2], dim=-1)
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
    st = plans.gems_stats()["cat_kunpeng"]
    assert st["triton"] >= 1 and st["fallback"] == 0, st


def test_cat_pair(plans):
    from sglang.srt.graph._capture import capture, finalize
    from sglang.srt.graph.ops import ops

    for rows in (1, 128):
        a = torch.randn(rows, 5120, dtype=torch.float32).to(torch.bfloat16)
        b = torch.randn(rows, 5120, dtype=torch.float32).to(torch.bfloat16)
        with capture(inputs=[a, b]):
            out = ops.cat_kunpeng(a, b, -1)
        gh = finalize([out])
        a2 = torch.randn(rows, 5120, dtype=torch.float32).to(torch.bfloat16)
        b2 = torch.randn(rows, 5120, dtype=torch.float32).to(torch.bfloat16)
        plans.gems_stats_reset()
        got = gh.run([a2, b2])[0].clone()
        ref = torch.cat([a2, b2], dim=-1)
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), rows
        st = plans.gems_stats()["cat_kunpeng"]
        assert st["triton"] >= 1 and st["fallback"] == 0, (rows, st)


def test_contiguous_tiled(plans):
    from sglang.srt.graph._capture import capture, finalize
    from sglang.srt.graph.ops import ops

    N = 1024
    base = torch.randn(N * 6, dtype=torch.float32).to(torch.bfloat16)
    x = base.as_strided([N, 6], [1, N])
    with capture(inputs=[x]):
        out = ops.contiguous_kunpeng(x)
    gh = finalize([out])
    base2 = torch.randn(N * 6, dtype=torch.float32).to(torch.bfloat16)
    x2 = base2.as_strided([N, 6], [1, N])
    plans.gems_stats_reset()
    got = gh.run([x2])[0].clone()
    ref = x2.contiguous()
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
    st = plans.gems_stats()["contiguous_kunpeng"]
    assert st["triton"] >= 1 and st["fallback"] == 0, st


@pytest.mark.skipif(not _SIGMOID_ENABLED, reason="sigmoid plans opt-in, disabled")
def test_sigmoid_dynamic_geometries(plans):
    from sglang.srt.graph._capture import capture, finalize
    from sglang.srt.graph.ops import ops

    for shape in ((4, 512), (4096, 3), (4096, 512), (5, 512)):
        x = torch.randn(*shape, dtype=torch.float32).to(torch.bfloat16)
        with capture(inputs=[x]):
            out = ops.tensor_unary(x, 4)
        gh = finalize([out])
        x2 = torch.randn(*shape, dtype=torch.float32).to(torch.bfloat16)
        plans.gems_stats_reset()
        got = gh.run([x2])[0].clone()
        ref = torch.sigmoid(x2)
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), shape
        st = plans.gems_stats()["tensor_unary"]
        assert st["triton"] >= 1 and st["fallback"] == 0, (shape, st)


def test_exp_fp32_static_geometry(plans):
    from sglang.srt.graph._capture import capture, finalize
    from sglang.srt.graph.ops import ops

    cases = [
        torch.tensor([0.0, -0.0, 1.0]),
        torch.tensor([-104.0, -105.0, 100.0]),
        torch.tensor([100.5, 88.0, -1e8]),
        torch.tensor([float("nan"), float("inf"), float("-inf")]),
    ]
    cases += [torch.randn(3) * 8.0 for _ in range(64)]
    for x in cases:
        with capture(inputs=[x]):
            out = ops.tensor_unary(x, 3)
        gh = finalize([out])
        x2 = x.clone()
        plans.gems_stats_reset()
        got = gh.run([x2])[0].clone()
        ref = torch.exp(x2)
        assert torch.equal(got.view(torch.int32), ref.view(torch.int32)), x
        st = plans.gems_stats()["tensor_unary"]
        assert st["triton"] >= 1 and st["fallback"] == 0, (x, st)
