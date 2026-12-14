# 三合一 sigmoid_mul_quant triton 产物 gems-aware dispatch 独立验证。
# capture/replay ×2（不同地址输入）逐位 vs kutacc::quant 参照；
# stats 三态计数证明 triton 入口真执行（验收模式，参照
# test_gems_replay_graph.py）。
#
# Run:
#   前置：设置 kutacc/triton-cpu 环境（source ${SGLANG_KUNPENG_KUTACC_ENV}）后 pytest 本文件 -q
import os
from pathlib import Path

os.environ.setdefault("SGLANG_FLAGGEMS_REPLAY", "1")

import sys

import torch

MANIFEST = os.environ.get(
    "SGLANG_GEMS_REPLAY_MANIFEST",
    str(Path(__file__).resolve().parents[3]
        / "sgl-kernel/csrc/cpu/cpu_kunpeng/"
        / "gems_replay/artifacts/gems_replay.manifest"))


def torch_ref(attn, gate):
    sig = torch.sigmoid(gate)
    tmp = attn * sig
    t32 = tmp.float()
    mx = t32.abs().amax(dim=1)
    scale = torch.where(mx == 0, torch.ones_like(mx), mx / 127.0)
    scale = torch.where(scale == 0, torch.full_like(scale, 1.40129846e-45), scale)
    inv = 1.0 / scale
    v_div = torch.clamp(t32 / scale.unsqueeze(1), -127.0, 127.0)
    v_mul = t32 * inv.unsqueeze(1)
    v = torch.where(torch.isfinite(inv).unsqueeze(1), v_mul, v_div)
    r = torch.round(v.half().float()).float()
    return r.to(torch.int8), scale


def main():
    import sgl_kernel  # noqa: F401
    from sgl_kernel import graph_cpp as _C

    err = _C.gems_plans_load(MANIFEST)
    assert err == "", f"manifest load failed: {err}"
    _C.gems_plans_freeze()
    assert _C.gems_plans_frozen() is True

    from sglang.srt.hardware_backend.cpu_kunpeng.activation_ops import (
        register_sigmoid_mul_quant,
    )
    register_sigmoid_mul_quant()

    from sglang.srt.graph._capture import capture, finalize
    from sglang.srt.graph import ops

    M, K = 4, 512
    gen = torch.Generator().manual_seed(2027)
    attn = torch.randn(M, K, generator=gen).to(torch.bfloat16)
    gate = (torch.randn(M, K, generator=gen) * 3).to(torch.bfloat16)
    with capture(inputs=[attn, gate]):
        q, scale = ops.sigmoid_mul_quant_kunpeng(attn, gate)
    gh = finalize([q, scale])

    _C.gems_stats_reset()
    before = _C.gems_stats()
    a2 = torch.randn(M, K, generator=gen).to(torch.bfloat16)
    g2 = (torch.randn(M, K, generator=gen) * 3).to(torch.bfloat16)
    assert a2.data_ptr() != attn.data_ptr()

    for a, g in ((attn, gate), (a2, g2)):
        qr, sr = gh.run([a, g])
        qt, st = torch_ref(a, g)
        qk, sk = torch.ops.sgl_kernel.sigmoid_mul_quant_kunpeng(a, g)
        ok = (torch.equal(qr.reshape(-1).view(torch.uint8),
                          qk.reshape(-1).view(torch.uint8))
              and torch.equal(sr.reshape(-1), sk.reshape(-1))
              and torch.equal(qr.reshape(-1).view(torch.uint8),
                              qt.reshape(-1).view(torch.uint8))
              and torch.equal(sr.reshape(-1), st))
        print(f"replay {a.data_ptr()}: {'OK' if ok else 'MISMATCH'}")
        if not ok:
            return 1

    after = _C.gems_stats()
    print(f"full stats keys: {sorted(after.keys())}")
    st = after.get("sigmoid_mul_quant_kunpeng",
                   {"triton": 0, "native": 0, "fallback": 0})
    st0 = before.get("sigmoid_mul_quant_kunpeng",
                     {"triton": 0, "native": 0, "fallback": 0,
                      "fb_noplan": 0, "fb_launch": 0})
    print(f"stats delta: {dict((k, st[k] - st0[k]) for k in st)}")
    assert st["triton"] - st0["triton"] == 2, "triton 入口未命中"
    assert st["fallback"] == st0["fallback"] and st.get("native", 0) == st0.get("native", 0)
    print("GEMS DISPATCH: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
