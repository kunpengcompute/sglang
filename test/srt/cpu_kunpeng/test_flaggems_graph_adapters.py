# Unit tests: FlagGems-backed GraphOp adapters.
#
# Validates the FlagGems integration at the GraphOp/adapters layer
# (sglang/srt/graph/flaggems_adapters.py): for every first-round small op
# that has no kuTACC C++ kernel, the gems-backed eager_fn must be numerically
# equivalent to the original torch implementation, produce exactly the shape
# the capture-time shape_infer predicts (so graph structure is unchanged),
# and fall back to the torch impl at runtime when the triton path fails.
#
# Single-process, no rendezvous. Run:
#   source ${SGLANG_KUNPENG_KUTACC_ENV}
#   source 仓库 scripts/cpu_kunpeng/env.sh（或等效环境）
#   export GEMS_VENDOR=kunpeng          # must precede first flag_gems import
#   python -m pytest test_flaggems_graph_adapters.py -q

import logging
import os

import pytest
import torch

from sglang.srt.graph import ops as ops_module
from sglang.srt.graph.ops import ops, _registry
from sglang.srt.graph.flaggems_adapters import (
    FLAGGEMS_GRAPH_OPS,
    _GEMS_IMPLS,
    apply_flaggems_graph_adapters,
    revert_flaggems_graph_adapters,
)

SHAPES = [
    (17,),           # odd 1-D
    (1, 17),         # thin 2-D
    (64, 128),       # typical 2-D
    (4, 8, 33),      # 3-D
    (4096, 5120),    # production-like hidden size
]

DTYPES = [torch.float32, torch.bfloat16]

# bf16 kernels promote internally per flag_gems promotion_methods; compare
# against an fp32 ground truth with a generous relative tolerance.
BF16_RTOL = 2e-2


def _assert_close(actual, expected, dtype):
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    else:
        torch.testing.assert_close(
            actual.to(torch.float32),
            expected.to(torch.float32),
            rtol=BF16_RTOL,
            atol=1e-3,
        )


@pytest.fixture(scope="module", autouse=True)
def _apply_adapters():
    # Force the gems path for correctness tests: route every registered op to
    # FlagGems (ignore POLICY) with a 1-element threshold. Routing-policy
    # behaviour is covered separately in test_policy_routing.
    os.environ["SGLANG_FLAGGEMS_GRAPH_POLICY"] = "all"
    os.environ["SGLANG_FLAGGEMS_GRAPH_MIN_NUMEL"] = "1"
    applied = apply_flaggems_graph_adapters(verbose=True)
    assert set(applied) == set(FLAGGEMS_GRAPH_OPS), applied
    yield applied
    revert_flaggems_graph_adapters(verbose=True)
    os.environ.pop("SGLANG_FLAGGEMS_GRAPH_POLICY", None)
    os.environ.pop("SGLANG_FLAGGEMS_GRAPH_MIN_NUMEL", None)


def _gem(name, *args, **kwargs):
    """Invoke through the GraphOp registry (GraphOp.__call__ -> gems eager_fn)."""
    return getattr(ops, name)(*args, **kwargs)


# ---- torch reference implementations (mirror adapters.py originals) ---------

def _orig_tensor_unary(x, kind):
    unary = (torch.square, torch.sqrt, torch.reciprocal, torch.exp,
             torch.sigmoid, torch.nn.functional.silu)
    return unary[int(kind)](x)


def _orig_tensor_binary(x, y, kind):
    return x + y if int(kind) == 0 else x * y


def _orig_tensor_scalar(x, value, kind):
    return (x + value if int(kind) == 0 else
            x * value if int(kind) == 1 else x > value)


def _orig_tensor_mean_last(x):
    return x.mean(-1, keepdim=True)


def _orig_tensor_softplus(x, beta, threshold):
    return torch.nn.functional.softplus(x, beta, threshold)


def _orig_tensor_where(cond, x, y):
    return torch.where(cond, x, y)


def _orig_tensor_select(x, indices):
    return x.index_select(0, indices)


def _orig_last_tokens(hidden_states, extend_seq_lens):
    last_index = torch.cumsum(extend_seq_lens, dim=0) - 1
    return hidden_states[last_index]


def _orig_cat(a, b, dim):
    return torch.cat([a, b], dim=dim)


def _orig_contiguous(x):
    return x.contiguous()


_ORIG_IMPLS = {
    "tensor_unary": _orig_tensor_unary,
    "tensor_binary": _orig_tensor_binary,
    "tensor_scalar": _orig_tensor_scalar,
    "tensor_mean_last": _orig_tensor_mean_last,
    "tensor_softplus": _orig_tensor_softplus,
    "tensor_where": _orig_tensor_where,
    "tensor_select": _orig_tensor_select,
    "last_tokens": _orig_last_tokens,
    "cat_kunpeng": _orig_cat,
    "contiguous_kunpeng": _orig_contiguous,
}


# ---- registry wiring --------------------------------------------------------


def test_registry_replaced_and_shape_infer_unchanged():
    for name in FLAGGEMS_GRAPH_OPS:
        op = _registry[name]
        assert op.eager_fn is not None
        # gems-backed fn must differ from the bare torch implementation
        assert op.eager_fn.__name__ == "eager_fn"
        assert _GEMS_IMPLS[name] is not None


def test_apply_idempotent():
    applied = apply_flaggems_graph_adapters(verbose=False)
    assert set(applied) == set(FLAGGEMS_GRAPH_OPS)


# ---- tensor_unary: 6 kinds x shapes x dtypes --------------------------------


@pytest.mark.parametrize("kind", range(6))
@pytest.mark.parametrize("dtype", DTYPES)
def test_tensor_unary(kind, dtype):
    for shape in SHAPES:
        if kind == 1:  # sqrt: non-negative domain (NaN payload differs across impls)
            x = torch.rand(shape, dtype=torch.float32).to(dtype)
        else:
            x = torch.randn(shape, dtype=torch.float32).to(dtype)
        got = _gem("tensor_unary", x, kind)
        want = _orig_tensor_unary(x, kind)
        assert got.shape == want.shape and got.dtype == want.dtype
        _assert_close(got, want, dtype)


# ---- tensor_binary: add/mul incl. broadcast ---------------------------------


@pytest.mark.parametrize("kind", [0, 1])
@pytest.mark.parametrize("dtype", DTYPES)
def test_tensor_binary(kind, dtype):
    for shape in SHAPES:
        x = torch.randn(shape, dtype=torch.float32).to(dtype)
        y = torch.randn(shape, dtype=torch.float32).to(dtype)
        got = _gem("tensor_binary", x, y, kind)
        want = _orig_tensor_binary(x, y, kind)
        assert got.shape == want.shape and got.dtype == want.dtype
        _assert_close(got, want, dtype)


def test_tensor_binary_broadcast():
    # (4, 1, 128) op (1, 64, 128) -> (4, 64, 128); GDN gating layout
    dtype = torch.float32
    x = torch.randn(4, 1, 128, dtype=dtype)
    y = torch.randn(1, 64, 128, dtype=dtype)
    got = _gem("tensor_binary", x, y, 0)
    want = _orig_tensor_binary(x, y, 0)
    assert got.shape == (4, 64, 128)
    _assert_close(got, want, dtype)
    got = _gem("tensor_binary", x, y, 1)
    want = _orig_tensor_binary(x, y, 1)
    _assert_close(got, want, dtype)


# ---- tensor_scalar: add/mul scalar + gt scalar (bool) ------------------------


@pytest.mark.parametrize("kind", [0, 1, 2])
@pytest.mark.parametrize("dtype", DTYPES)
def test_tensor_scalar(kind, dtype):
    for shape in SHAPES:
        x = torch.randn(shape, dtype=torch.float32).to(dtype)
        got = _gem("tensor_scalar", x, 1.5, kind)
        want = _orig_tensor_scalar(x, 1.5, kind)
        assert got.shape == want.shape and got.dtype == want.dtype
        if kind == 2:
            assert got.dtype == torch.bool
            assert torch.equal(got, want)
        else:
            _assert_close(got, want, dtype)


def test_tensor_scalar_negative_value():
    # A_log chain: tensor_scalar(exp(A_log), -1.0, 1) (prefill.py)
    x = torch.randn(16, 32, dtype=torch.float32)
    got = _gem("tensor_scalar", x, -1.0, 1)
    want = _orig_tensor_scalar(x, -1.0, 1)
    _assert_close(got, want, torch.float32)


# ---- tensor_mean_last --------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_tensor_mean_last(dtype):
    for shape in [(64, 128), (4, 8, 33), (4096, 5120)]:
        x = torch.randn(shape, dtype=torch.float32).to(dtype)
        got = _gem("tensor_mean_last", x)
        want = _orig_tensor_mean_last(x)
        assert got.shape == want.shape == (shape[:-1] + (1,))
        _assert_close(got, want, dtype)


# ---- tensor_softplus: beta/threshold variants --------------------------------


def test_tensor_softplus():
    for beta, threshold in [(1.0, 20.0), (2.0, 20.0), (1.0, 5.0)]:
        for dtype in DTYPES:
            x = torch.randn(64, 128, dtype=torch.float32).to(dtype)
            got = _gem("tensor_softplus", x, beta, threshold)
            want = _orig_tensor_softplus(x, beta, threshold)
            assert got.dtype == want.dtype
            _assert_close(got, want, dtype)


# ---- tensor_where ------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_tensor_where(dtype):
    x = torch.randn(64, 128, dtype=torch.float32).to(dtype)
    y = torch.randn(64, 128, dtype=torch.float32).to(dtype)
    cond = torch.randn(64, 128) > 0
    got = _gem("tensor_where", cond, x, y)
    want = _orig_tensor_where(cond, x, y)
    assert got.dtype == want.dtype
    _assert_close(got, want, dtype)


def test_tensor_where_broadcast():
    x = torch.randn(4, 1, 128, dtype=torch.float32)
    y = torch.randn(1, 64, 128, dtype=torch.float32)
    cond = torch.ones(4, 64, 128, dtype=torch.bool)
    got = _gem("tensor_where", cond, x, y)
    want = _orig_tensor_where(cond, x, y)
    assert got.shape == (4, 64, 128)
    _assert_close(got, want, torch.float32)


# ---- tensor_select -----------------------------------------------------------


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_tensor_select(index_dtype):
    x = torch.randn(64, 128, dtype=torch.float32)
    indices = torch.tensor([5, 3, 3, 60], dtype=index_dtype)
    got = _gem("tensor_select", x, indices)
    want = _orig_tensor_select(x, indices)
    assert got.shape == (4, 128)
    torch.testing.assert_close(got, want)


# ---- last_tokens -------------------------------------------------------------


@pytest.mark.parametrize("lens_dtype", [torch.int32, torch.int64])
def test_last_tokens(lens_dtype):
    hidden = torch.randn(64, 5120, dtype=torch.float32)
    lens = torch.tensor([8, 16, 40], dtype=lens_dtype)
    got = _gem("last_tokens", hidden, lens)
    want = _orig_last_tokens(hidden, lens)
    assert got.shape == (3, 5120)
    torch.testing.assert_close(got, want)


def test_last_tokens_single_sequence():
    hidden = torch.randn(1, 33, dtype=torch.bfloat16)
    lens = torch.tensor([1], dtype=torch.int32)
    got = _gem("last_tokens", hidden, lens)
    torch.testing.assert_close(got, hidden[-1:].to(torch.bfloat16))


# ---- cat_kunpeng / contiguous_kunpeng ----------------------------------------


def test_cat_kunpeng():
    for dim in (0, 1):
        a = torch.randn(8, 64, dtype=torch.float32)
        b = torch.randn(4, 64, dtype=torch.float32) if dim == 0 else \
            torch.randn(8, 16, dtype=torch.float32)
        got = _gem("cat_kunpeng", a, b, dim)
        want = _orig_cat(a, b, dim)
        assert got.shape == want.shape
        torch.testing.assert_close(got, want)


def test_cat_kunpeng_bf16():
    a = torch.randn(8, 64, dtype=torch.float32).to(torch.bfloat16)
    b = torch.randn(4, 64, dtype=torch.float32).to(torch.bfloat16)
    got = _gem("cat_kunpeng", a, b, 0)
    want = _orig_cat(a, b, 0)
    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(got, want)


def test_contiguous_kunpeng():
    x = torch.randn(16, 32, dtype=torch.float32)
    got = _gem("contiguous_kunpeng", x)
    assert got is x  # already contiguous: identity, same as torch

    t = torch.randn(32, 16, dtype=torch.float32).t()  # non-contiguous view
    assert not t.is_contiguous()
    got = _gem("contiguous_kunpeng", t)
    assert got.is_contiguous() and got.shape == t.shape
    torch.testing.assert_close(got, t.contiguous())


def test_contiguous_kunpeng_bf16():
    t = torch.randn(64, 5120, dtype=torch.bfloat16).t()
    got = _gem("contiguous_kunpeng", t)
    assert got.is_contiguous()
    torch.testing.assert_close(got, t.contiguous())


# ---- capture-shape parity (shape_infer == eager output geometry) -------------


def test_shape_infer_matches_eager_output():
    # Graph capture relies on shape_infer to pre-allocate outputs; the gems
    # eager_fn must produce exactly what shape_infer predicts per op.
    x = torch.randn(64, 128, dtype=torch.bfloat16)
    (info,) = _registry["tensor_unary"].shape_infer(x, 3)
    assert tuple(info[0]) == x.shape and info[1] == x.dtype
    out = _gem("tensor_unary", x, 3)
    assert tuple(out.shape) == tuple(info[0]) and out.dtype == info[1]

    lens = torch.tensor([8, 16], dtype=torch.int32)
    hidden = torch.randn(24, 5120, dtype=torch.bfloat16)
    (info,) = _registry["last_tokens"].shape_infer(hidden, lens)
    assert tuple(info[0]) == (2, 5120)
    out = _gem("last_tokens", hidden, lens)
    assert tuple(out.shape) == tuple(info[0])

    a = torch.randn(8, 64, dtype=torch.bfloat16)
    b = torch.randn(8, 16, dtype=torch.bfloat16)
    (info,) = _registry["cat_kunpeng"].shape_infer(a, b, 1)
    assert tuple(info[0]) == (8, 80)
    out = _gem("cat_kunpeng", a, b, 1)
    assert tuple(out.shape) == tuple(info[0])

    y = torch.randn(4, 1, 128)
    z = torch.randn(1, 64, 128)
    (info,) = _registry["tensor_binary"].shape_infer(y, z, 0)
    assert tuple(info[0]) == (4, 64, 128)

    (info,) = _registry["tensor_scalar"].shape_infer(y, 0.0, 2)
    assert info[1] == torch.bool

    (info,) = _registry["tensor_mean_last"].shape_infer(y)
    assert tuple(info[0]) == (4, 1, 1)


# ---- runtime fallback to torch impl ------------------------------------------


def test_runtime_fallback_on_gems_failure(monkeypatch):
    import sglang.srt.graph.flaggems_adapters as fa

    def boom(x, kind):
        raise RuntimeError("simulated triton failure")

    monkeypatch.setitem(fa._GEMS_IMPLS, "tensor_unary", boom)
    x = torch.randn(8, 16, dtype=torch.float32)
    got = _gem("tensor_unary", x, 0)
    want = _orig_tensor_unary(x, 0)
    torch.testing.assert_close(got, want)  # served by the original torch path
    st = fa.get_flaggems_graph_stats()["tensor_unary"]
    assert st["fallback"] >= 1  # fallback path recorded in route stats
    monkeypatch.undo()


# ---- route observation (stats counters + first-hit debug log) -----------------


def test_route_stats_counters():
    import sglang.srt.graph.flaggems_adapters as fa

    x = torch.randn(64, 128, dtype=torch.float32)
    before = fa.get_flaggems_graph_stats().get("tensor_softplus", {}).get("gems", 0)
    _gem("tensor_softplus", x, 1.0, 20.0)
    st = fa.get_flaggems_graph_stats()["tensor_softplus"]
    assert st["gems"] == before + 1  # fixture routes POLICY=all, threshold=1


def test_debug_first_call_logging(caplog):
    import sglang.srt.graph.flaggems_adapters as fa

    saved_mode = fa._DEBUG_MODE
    fa._first_logged.clear()
    fa._DEBUG_MODE = 1
    try:
        with caplog.at_level(logging.INFO,
                             logger="sglang.srt.graph.flaggems_adapters"):
            x = torch.randn(8, 16, dtype=torch.float32)
            _gem("tensor_softplus", x, 1.0, 20.0)
        hits = [r for r in caplog.records
                if "gems route hit (first)" in r.message
                and "tensor_softplus" in r.message]
        assert hits, "first gems hit must be logged in debug mode 1"
        assert "shape=(8, 16)" in hits[0].message
    finally:
        fa._DEBUG_MODE = saved_mode


# ---- revert restores originals ------------------------------------------------


def test_revert_restores_originals():
    applied = apply_flaggems_graph_adapters(verbose=False)
    assert applied
    reverted = revert_flaggems_graph_adapters(verbose=False)
    assert set(reverted) == set(FLAGGEMS_GRAPH_OPS)
    x = torch.randn(8, 16, dtype=torch.float32)
    # after revert the eager_fn must behave exactly like torch again
    cases = {
        "tensor_unary": ((x, 0), (x, 0)),
        "tensor_binary": ((x, x, 0), (x, x, 0)),
        "tensor_mean_last": ((x,), (x,)),
    }
    for name, (args, ref_args) in cases.items():
        op = _registry[name]
        got = op.eager_fn(*args)
        want = _ORIG_IMPLS[name](*ref_args)
        torch.testing.assert_close(got, want)
    # re-apply for the module fixture teardown symmetry
    assert apply_flaggems_graph_adapters(verbose=False)


# ---- flag_gems runtime sanity --------------------------------------------------


def test_flaggems_runtime_sanity():
    import flag_gems

    assert flag_gems.__version__
    vendor = flag_gems.runtime.device.vendor_name
    assert vendor == "kunpeng", f"unexpected vendor: {vendor}"


# ---- routing policy (bench mode) ---------------------------------------------


def test_policy_routing():
    import sglang.srt.graph.flaggems_adapters as fa

    saved = (fa._policy_mode, fa._min_numel)
    fa._policy_mode, fa._min_numel = "bench", 65536
    try:
        big = torch.empty(2048, 2048)          # 4.2M elements
        small = torch.empty(4, 128)            # 512 elements
        # adopted: fp32 exp / silu on large tensors
        assert fa._route_to_gems("tensor_unary", 3, big)
        assert fa._route_to_gems("tensor_unary", 5, big)
        # torch-wins kinds never route, regardless of size
        assert not fa._route_to_gems("tensor_unary", 0, big)
        assert not fa._route_to_gems("tensor_unary", 1, big)
        assert not fa._route_to_gems("tensor_unary", 2, big)
        assert not fa._route_to_gems("tensor_unary", 4, big)
        # threshold protection: small (decode-side) tensors stay on torch
        assert not fa._route_to_gems("tensor_unary", 5, small)
        assert not fa._route_to_gems("tensor_softplus", None, small)
        # adopted: softplus on large tensors
        assert fa._route_to_gems("tensor_softplus", None, big)
        # gems_bf16: only bf16 inputs route
        assert fa._route_to_gems("tensor_binary", 1, big.to(torch.bfloat16))
        assert not fa._route_to_gems("tensor_binary", 1, big)          # fp32
        assert not fa._route_to_gems("tensor_binary", 0, big.to(torch.bfloat16))
        assert not fa._route_to_gems("tensor_scalar", 1, big)          # fp32
        assert fa._route_to_gems("tensor_scalar", 1, big.to(torch.bfloat16))
        # torch-only ops
        assert not fa._route_to_gems("cat_kunpeng", None, big)
        assert not fa._route_to_gems("contiguous_kunpeng", None, big)
        assert not fa._route_to_gems("last_tokens", None, big)
        assert not fa._route_to_gems("tensor_mean_last", None, big)
    finally:
        fa._policy_mode, fa._min_numel = saved


def test_adopted_kinds_large_tensor_correctness():
    # The production routing: adopted kinds on prefill-sized fp32 tensors.
    big = torch.randn(2048, 2048, dtype=torch.float32)
    got = _gem("tensor_unary", big, 5)     # silu
    want = _orig_tensor_unary(big, 5)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    got = _gem("tensor_unary", big.abs(), 3)  # exp (positive domain not needed)
    want = _orig_tensor_unary(big.abs(), 3)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    got = _gem("tensor_softplus", big, 1.0, 20.0)
    want = _orig_tensor_softplus(big, 1.0, 20.0)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_bf16_mul_route_correctness():
    # gems_bf16 policy kinds on large bf16 tensors.
    big = torch.randn(2048, 2048, dtype=torch.float32).to(torch.bfloat16)
    got = _gem("tensor_binary", big, big, 1)
    want = _orig_tensor_binary(big, big, 1)
    _assert_close(got, want, torch.bfloat16)
    got = _gem("tensor_scalar", big, -1.0, 1)
    want = _orig_tensor_scalar(big, -1.0, 1)
    _assert_close(got, want, torch.bfloat16)
