# Bitwise validation for the fused sigmoid_mul_quant_kunpeng graph op.
#
# 参照 = 生产三连链的精确构件（同进程内已装 kernels）：
#   tmp = sigmoid_out(gate)         (ATen bf16, qwen/sigmoid_mul_bf16.cpp 同款)
#   tmp = mul_out(attn, tmp)        (ATen bf16 两步舍入)
#   (q, scale) = quant_kunpeng(tmp) (kutacc::quant per-row f16-舍入对称量化)
# 融合算子逐位复用这三个构件，仅省两个图节点派发 —— 判据：q/scale 逐位一致。
#
# Run (不起 sglang):
#   source 仓库 scripts/cpu_kunpeng/env.sh（或等效环境）
#   source ${SGLANG_KUNPENG_KUTACC_ENV}
#   export TRITON_USE_SHARED_BACKEND=1
#   python3 -m pytest test_sigmoid_mul_quant.py -q
#
# 需先重编 sgl-kernel（sgl-kernel/build.sh）提供新符号。

import torch

import sgl_kernel  # noqa: F401  加载扩展，注册 torch.ops.sgl_kernel.* 符号
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

GEOMETRIES = [
    (4, 512),    # MTP verify（每 rank 2 q 头 ×256）
    (1, 512),    # decode bs=1
    (2, 512),    # decode bs=2
    (8, 512),    # 大 batch decode
    (3, 256),    # 非生产奇异几何（泛化性）
    (5, 513),    # 奇数宽（tail 路径）
]
SCALES = [1.0, 0.01, 64.0, 1e-3]
ROUNDS = 20
SEED = 2027


def reference_chain(attn, gate):
    """生产三连链，全部用已装 out kernels（与图回放同一组构件）。"""
    tmp = torch.ops.sgl_kernel.sigmoid_mul_bf16_kunpeng(attn, gate)
    m, k = tmp.shape
    q = torch.empty((m, k), dtype=torch.int8)
    scale = torch.empty((m, 1), dtype=torch.float32)
    torch.ops.sgl_kernel.quant_kunpeng(tmp, q, scale)
    return q, scale


def test_bitwise_vs_three_node_chain():
    g = torch.Generator().manual_seed(SEED)
    for m, k in GEOMETRIES:
        for sc in SCALES:
            for r in range(ROUNDS):
                attn = (torch.randn((m, k), generator=g) * sc).to(torch.bfloat16)
                gate = (torch.randn((m, k), generator=g) * sc).to(torch.bfloat16)

                q_ref, s_ref = reference_chain(attn, gate)
                q_f, s_f = torch.ops.sgl_kernel.sigmoid_mul_quant_kunpeng(attn, gate)

                assert q_f.dtype == torch.int8 and s_f.dtype == torch.float32
                assert torch.equal(q_f, q_ref), (
                    f"q mismatch geometry=({m},{k}) scale={sc} round={r}"
                )
                assert torch.equal(s_f, s_ref), (
                    f"scale mismatch geometry=({m},{k}) scale={sc} round={r}"
                )


def test_zero_row_and_edge_cases():
    # 全零行：zero-safe 语义（scale=1, q=0）
    attn = torch.randn((4, 512)).to(torch.bfloat16)
    attn[0] = 0.0  # 第 0 行 tmp 恒为 0 → zero-row (scale=1, q=0) 路径
    gate = torch.zeros((4, 512)).to(torch.bfloat16)
    gate[2] = float("nan")  # sigmoid(nan)=nan → mul=nan → quant 的非有限路径
    gate[3] = 0.0  # sigmoid(0)=0.5，但 attn[3] 非零 → 正常量化行

    q_ref, s_ref = reference_chain(attn, gate)
    q_f, s_f = torch.ops.sgl_kernel.sigmoid_mul_quant_kunpeng(attn, gate)
    # scale[2] 为 nan：torch.equal 的 NaN!=NaN 语义不适用，用 equal_nan 比较
    assert torch.equal(q_f, q_ref)
    assert q_f.shape == q_ref.shape
    assert ((s_f == s_ref) | (s_f.isnan() & s_ref.isnan())).all()


def test_rejects_malformed_inputs():
    attn = torch.randn((4, 512)).to(torch.bfloat16)
    gate = torch.randn((4, 256)).to(torch.bfloat16)  # shape mismatch
    try:
        torch.ops.sgl_kernel.sigmoid_mul_quant_kunpeng(attn, gate)
        raise AssertionError("expected shape-mismatch rejection")
    except (RuntimeError, ValueError):
        pass

    gate_nc = torch.randn((4, 512)).to(torch.bfloat16).t().contiguous().t()  # 非连续
    assert not gate_nc.is_contiguous()
    try:
        torch.ops.sgl_kernel.sigmoid_mul_quant_kunpeng(attn, gate_nc)
        raise AssertionError("expected non-contiguous rejection")
    except (RuntimeError, ValueError):
        pass
