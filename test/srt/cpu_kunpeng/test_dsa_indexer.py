"""DSA indexer module tests for Kunpeng 920F (pure torch / pure python).

Run (group A/C/D need only torch; group B needs the compiled sgl_kernel +
KUPL/KUTACC runtime, auto-skipped otherwise):

    python test/srt/cpu_kunpeng/test_dsa_indexer.py     # expect final PASS

Covers (see doc/GLM-5.3_Kunpeng_Indexer实现计划.md §9.4):
  A. numeric semantics of the pure-torch golden (per-head ReLU, causal
     visibility, tie -> smaller id, -1 padding) vs an independent float64
     naive reference;
  B. strict-order comparison against the fused kutacc op
     (paged_mqa_logits_topk_kunpeng);
  C. KunpengNSATokenToKVPool index-K buffers (slot alignment, -1 skip,
     shared-layer skip, size accounting);
  D. dsa_layer_skips_topk scheduling rules + count_indexer_layers +
     the skip_topk propagation chain mirror.
  E. IndexTopKShareState MTP cross-iteration carry semantics (enter/publish/
      exit lifecycle, idempotent publish, disabled no-op, draft-extend seed
      capture).
  F. DSA sparse prefill attention vs an fp32 reference + workspace-size
     contracts. NOTE: the glm5 absorbed-prefill branch dropped the MHA-form
     flash_attention_sparse_prefill_kunpeng operator, so the sparse-prefill
     cases auto-skip when it is absent (the workspace helper still checks
     the paged_mqa_logits_topk contract).
  G. (removed) the indexer view moved to KunpengCpuMetadata.indexer_* --
     full-batch scoring over the global view, built outside the capture
     region; the kernel semantics are covered by groups A/B.
  H. fused MTP primitives (dsa_topk_slots [B, nv, topk] mapping,
     pad_q_left fill semantics; extra-src-rows tolerance and the LC dummy
     pattern for all-(-1) padding sequences).
  I. indexer input normalization: quantized (int8, scale) tuples from the
     920F fused add+rmsnorm+quant path are rejected (fail-loudly -- casting
     the raw int8 codes to bf16 silently produced garbage); bf16/fp32
     tensors pass through.
  J. should_run_indexer mtp reuse matrix (index_share_for_mtp_iteration:
      NextN + carry + prev -> reuse; otherwise rescore) and the
      should_publish_mtp_topk core-return clause (chain steps +
      seed-capturing draft-extend).
  K. indexer attn-TP weight split (see nsa_indexer.Indexer.__init__ /
     forward_cpu): the K-split partial-sum identity behind the RowParallel
     wk / weights_proj + SHM allreduce, the head-aligned N-split column
     stitch behind the ColumnParallel wq_b + batched allgather, the shard
     boundary / head-alignment invariants, and the sharded linear weight
     shapes (auto-skip when the modules are not importable).
   M. index-K swap + fp8 storage: config-derived count of consecutive
      leading full indexers kept in DDR and the swap manager first/next
      scan starting at the first non-direct full indexer; the fp8 (e4m3 +
      ue8m0) pool paths (decode golden, store op, buffers, PD wire format)
      including the fp8 + HBM-swap double-write (code mirror only, scale
      row stays DDR); the per-step block-wise map of a multi-step draft
      chain (each chain step must publish ITS OWN page map / write loc --
      building all steps up front left the swap-manager singleton holding
      the last step's map) and the empty-page-set no-op guard.
"""

import os
import random
import traceback

import torch

from indexer_cpu import (
    OUTPUT_COORD_POSITION,
    OUTPUT_COORD_SLOT,
    decode_index_k_fp8,
    decode_ue8m0_scale,
    indexer_topk_from_slot_lists,
    paged_mqa_logits_topk_cpu,
    paged_mqa_logits_topk_fp8_cpu,
    topk_length_from_seq_lens,
)

try:
    from sglang.srt.configs.model_config import (
        count_indexer_layers,
        dsa_layer_skips_topk,
        leading_full_indexer_layers,
        leading_indexer_layer_ids,
    )
    from sglang.srt.configs.model_config import is_deepseek_nsa as _is_nsa

    _HAVE_MODEL_CONFIG = True
except Exception:
    _HAVE_MODEL_CONFIG = False

try:
    from sglang.srt.hardware_backend.cpu_kunpeng.memory_pool_kunpeng import (
        KunpengNSATokenToKVPool,
    )

    _HAVE_POOL = True
except Exception:
    _HAVE_POOL = False

try:
    from sglang.srt.disaggregation.mooncake.conn import (
        KVArgsRegisterInfo,
    )

    _HAVE_MOONCAKE_CONN = True
except Exception:
    _HAVE_MOONCAKE_CONN = False

try:
    from sglang.srt.layers.attention.nsa.nsa_indexer import (
        _validate_cpu_indexer_input,
    )

    _HAVE_INDEXER_INPUT = True
except Exception:
    _HAVE_INDEXER_INPUT = False

try:
    from sglang.srt.layers.linear import (
        ColumnParallelLinear,
        RowParallelLinear,
    )

    _HAVE_LINEAR = True
except Exception:
    _HAVE_LINEAR = False

try:
    from types import SimpleNamespace

    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_kunpeng import (
        DeepseekMLAKunpengForwardMixin,
    )

    _HAVE_MLA_KUNPENG = True
except Exception:
    _HAVE_MLA_KUNPENG = False

_sgl_kernel = None
try:
    import sgl_kernel  # noqa: F401

    _sgl_kernel = torch.ops.sgl_kernel
    _ = _sgl_kernel.paged_mqa_logits_topk_kunpeng  # attribute check
    _ = _sgl_kernel.get_paged_mqa_logits_topk_workspace_size
except Exception:
    _sgl_kernel = None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_case(rng, n_heads, head_dim, block_size, topk, n_seq, cur_list, delta):
    """Random paged inputs: q/weight bf16, a paged kv cache, block tables."""
    T = sum(cur_list)
    seq_lens = [c + d for c, d in zip(cur_list, delta)]
    num_slots = 64
    q = torch.randn(T, n_heads, head_dim, dtype=torch.bfloat16) * 0.5
    weight = torch.randn(T, n_heads, dtype=torch.bfloat16) * 0.5
    kv = torch.randn(num_slots, block_size, head_dim, dtype=torch.bfloat16) * 0.5

    # Random (but valid) block tables: distinct pages per sequence.
    max_blocks = max((s + block_size - 1) // block_size for s in seq_lens)
    pages = list(range(0, (num_slots // block_size)))
    rng.shuffle(pages)
    block_tables = torch.zeros(n_seq, max_blocks, dtype=torch.int32)
    for b in range(n_seq):
        need = (seq_lens[b] + block_size - 1) // block_size
        block_tables[b, :need] = torch.tensor(pages[b * need : (b + 1) * need])
    return (
        q,
        kv,
        weight,
        block_tables,
        torch.tensor(seq_lens, dtype=torch.int32),
        torch.tensor(cur_list, dtype=torch.int32),
        topk,
        seq_lens,
        cur_list,
    )


def _naive_paged_topk(q, kv, weight, block_tables, seq_lens, cur_lens, topk):
    """Independent float64 triple-loop reference (slot coordinate)."""
    T, H, D = q.shape
    block_size = kv.shape[1]
    out = torch.full((T, topk), -1, dtype=torch.int32)
    offsets = [sum(cur_lens[:b]) for b in range(len(cur_lens))]
    for ti in range(T):
        b = next(i for i in range(len(cur_lens)) if offsets[i] <= ti < offsets[i] + cur_lens[i])
        pos = ti - offsets[b]
        k_end = seq_lens[b] - cur_lens[b] + pos + 1
        cands = []
        for si in range(k_end):
            slot = (
                int(block_tables[b][si // block_size]) * block_size + si % block_size
            )
            k = kv[slot // block_size, slot % block_size].double()
            score = 0.0
            for h in range(H):
                dot = float(q[ti, h].double() @ k)
                score += max(dot, 0.0) * float(weight[ti, h])
            cands.append((score, slot))
        # score descending, ties -> smaller slot
        cands.sort(key=lambda x: (-x[0], x[1]))
        for j in range(min(topk, len(cands))):
            out[ti, j] = cands[j][1]
    return out


def _valid_prefix(row):
    out = []
    for v in row:
        if v < 0:
            break
        out.append(int(v))
    return out


# ---------------------------------------------------------------------------
# A. numeric semantics (pure torch)
# ---------------------------------------------------------------------------

def test_matches_naive():
    rng = random.Random(0)
    configs = []
    for n_head in (1, 2):
        for head_dim in (2, 4):
            for block_size in (1, 2, 4):
                for topk in (1, 3, 8):
                    for n_seq in (1, 2, 3):
                        for cur in (1, 2, 3):
                            for delta in (0, 1, 5, 7):
                                configs.append((n_head, head_dim, block_size, topk, n_seq, cur, delta))
    rng.shuffle(configs)
    for cfg in configs[:20]:
        n_head, head_dim, block_size, topk, n_seq, cur, delta = cfg
        cur_list = [cur] * n_seq
        (q, kv, weight, bt, sl, cl, tk, seq_lens, cur_list2) = _make_case(
            rng, n_head, head_dim, block_size, topk, n_seq, cur_list, [delta] * n_seq
        )
        got = paged_mqa_logits_topk_cpu(q, kv, weight, bt, sl, cl, tk, output_coord=OUTPUT_COORD_SLOT)
        ref = _naive_paged_topk(q, kv, weight, bt, [int(x) for x in sl], [int(x) for x in cl], tk)
        for r in range(got.shape[0]):
            assert _valid_prefix(got[r].tolist()) == _valid_prefix(ref[r].tolist()), (
                f"row {r} mismatch cfg={cfg}: {_valid_prefix(got[r].tolist())} "
                f"vs {_valid_prefix(ref[r].tolist())}"
            )


def test_relu_is_applied():
    # H=2, D=2. Per head, dot with slot0 / slot1:
    #   head0: [0, 1]   head1: [0, -5]
    # With per-head ReLU: slot1 = relu(1) + relu(-5) = 1 > slot0 = 0.
    # Without per-head ReLU (sum-then-relu): slot1 = relu(1 - 5) = 0, i.e. a
    # tie with slot0 -> would pick slot0. So top1 == slot1 proves per-head
    # ReLU (not relu-after-sum).
    q = torch.zeros(1, 2, 2, dtype=torch.bfloat16)
    q[0, 0] = torch.tensor([0.0, 1.0], dtype=torch.bfloat16)   # head0
    q[0, 1] = torch.tensor([0.0, -5.0], dtype=torch.bfloat16)  # head1
    kv = torch.zeros(1, 2, 2, dtype=torch.bfloat16)
    kv[0, 0] = torch.tensor([1.0, 0.0], dtype=torch.bfloat16)  # slot0: dots = 0, 0
    kv[0, 1] = torch.tensor([0.0, 1.0], dtype=torch.bfloat16)  # slot1: dots = 1, -5
    weight = torch.ones(1, 2, dtype=torch.bfloat16)
    bt = torch.tensor([[0]], dtype=torch.int32)
    sl = torch.tensor([2], dtype=torch.int32)
    cl = torch.tensor([1], dtype=torch.int32)
    out = paged_mqa_logits_topk_cpu(q, kv, weight, bt, sl, cl, 1, output_coord=OUTPUT_COORD_SLOT)
    # slot0: relu(0)+relu(0)=0 ; slot1: relu(1)+relu(-5)=1 -> top1 = slot1
    assert out[0, 0].item() == 1, f"per-head ReLU not applied: {out}"


def test_tie_break_smaller_slot():
    # Two slots with equal scores; the block table reverses the logical
    # order (si0 -> slot1, si1 -> slot0). Ties must pick the smaller slot.
    # block_size == 1 so si -> block is identity and bt inverts slots.
    q = torch.ones(1, 1, 2, dtype=torch.bfloat16)
    kv = torch.zeros(2, 1, 2, dtype=torch.bfloat16)  # 2 blocks x block_size 1
    kv[0, 0] = torch.tensor([1.0, 0.0], dtype=torch.bfloat16)  # slot0
    kv[1, 0] = torch.tensor([1.0, 0.0], dtype=torch.bfloat16)  # slot1
    weight = torch.ones(1, 1, dtype=torch.bfloat16)
    bt = torch.tensor([[1, 0]], dtype=torch.int32)  # si0 -> slot1, si1 -> slot0
    sl = torch.tensor([2], dtype=torch.int32)
    cl = torch.tensor([1], dtype=torch.int32)
    out = paged_mqa_logits_topk_cpu(q, kv, weight, bt, sl, cl, 2, output_coord=OUTPUT_COORD_SLOT)
    assert out[0].tolist() == [0, 1], f"tie must break to smaller slot: {out}"


def test_causal_visibility():
    # Single sequence, cur == seq == 4 (chunked-prefill mid-chunk): query
    # row ti only sees si <= ti.
    q = torch.randn(4, 1, 2, dtype=torch.bfloat16)
    kv = torch.randn(1, 4, 2, dtype=torch.bfloat16)
    weight = torch.ones(4, 1, dtype=torch.bfloat16)
    bt = torch.tensor([[0]], dtype=torch.int32)
    sl = torch.tensor([4], dtype=torch.int32)
    cl = torch.tensor([4], dtype=torch.int32)
    out = paged_mqa_logits_topk_cpu(q, kv, weight, bt, sl, cl, 8, output_coord=OUTPUT_COORD_POSITION)
    for ti in range(4):
        row = [int(v) for v in out[ti] if v >= 0]
        assert sorted(row) == list(range(ti + 1)), (
            f"row {ti} must see positions [0..{ti}]: {out[ti].tolist()}"
        )


def test_slot_list_variant_equivalence():
    rng = random.Random(1)
    q, kv, weight, bt, sl, cl, topk, seq_lens, cur_list = _make_case(
        rng, n_heads=2, head_dim=4, block_size=2, topk=3, n_seq=1,
        cur_list=[1], delta=[7],
    )
    paged = paged_mqa_logits_topk_cpu(q, kv, weight, bt, sl, cl, topk, output_coord=OUTPUT_COORD_SLOT)
    # Expand the block table into an absolute-slot list (si ascending).
    block_size = kv.shape[1]
    s0 = int(sl[0])
    si = torch.arange(s0)
    slot_list = (bt[0].to(torch.int64)[si // block_size] * block_size + si % block_size)
    slot_lists = slot_list.unsqueeze(0)
    variant = indexer_topk_from_slot_lists(
        q, kv.reshape(-1, kv.shape[2]), weight, slot_lists,
        sl, cl, topk,
    )
    assert paged.tolist() == variant.tolist(), (
        f"slot-list variant != paged variant: {paged} vs {variant}"
    )


def _naive_slot_list_topk(q, index_k, weight, slot_lists, seq_lens, extend_lens, topk):
    """Independent float64 reference for the ragged (varlen) variant."""
    T, H, D = q.shape
    out = torch.full((T, topk), -1, dtype=torch.int32)
    offsets = [sum(extend_lens[:b]) for b in range(len(extend_lens))]
    for b in range(len(seq_lens)):
        s_b = seq_lens[b]
        r_cnt = extend_lens[b]
        slots = [int(slot_lists[b][j]) for j in range(s_b)]
        for r in range(r_cnt):
            ti = offsets[b] + r
            k_end = s_b - r_cnt + r + 1
            cands = []
            for si in range(k_end):
                k = index_k[slots[si]].double()
                score = 0.0
                for h in range(H):
                    score += max(float(q[ti, h].double() @ k), 0.0) * float(weight[ti, h])
                cands.append((score, slots[si]))
            cands.sort(key=lambda x: (-x[0], x[1]))
            for j in range(min(topk, len(cands))):
                out[ti, j] = cands[j][1]
    return out


def test_slot_list_variant_varlen():
    # MTP draft-extend style ragged rows: extend = [2, 2, 1].
    rng = random.Random(2)
    extend = [2, 2, 1]
    seq_lens = [5, 4, 3]
    T = sum(extend)
    q = torch.randn(T, 2, 4, dtype=torch.bfloat16) * 0.5
    weight = torch.randn(T, 2, dtype=torch.bfloat16) * 0.5
    index_k = torch.randn(32, 4, dtype=torch.bfloat16) * 0.5
    slot_lists = torch.zeros(3, 8, dtype=torch.int32)
    for b, s in enumerate(seq_lens):
        slot_lists[b, :s] = torch.randperm(32, dtype=torch.int32)[:s]
    got = indexer_topk_from_slot_lists(
        q, index_k, weight, slot_lists,
        torch.tensor(seq_lens, dtype=torch.int32),
        torch.tensor(extend, dtype=torch.int32),
        3,
    )
    ref = _naive_slot_list_topk(q, index_k, weight, slot_lists, seq_lens, extend, 3)
    for r in range(T):
        assert _valid_prefix(got[r].tolist()) == _valid_prefix(ref[r].tolist()), (
            f"varlen row {r}: {got[r].tolist()} vs {ref[r].tolist()}"
        )


def test_topk_length():
    got = topk_length_from_seq_lens([1, 2048, 4096, 100], 2048)
    assert got.tolist() == [1, 2048, 2048, 100], got.tolist()


# ---------------------------------------------------------------------------
# B. fused kutacc comparison (needs compiled sgl_kernel)
# ---------------------------------------------------------------------------

def _iter_random_kutacc_cases(seed=0, limit=20):
    """Yield (cfg, q, kv, weight, bt, sl, cl, tk) random paged cases.

    Deterministic seed/order so the kSlot and kPosition comparison tests
    run on identical inputs.
    """
    rng = random.Random(seed)
    configs = []
    for n_head in (1, 2):
        for head_dim in (2, 4):
            for block_size in (1, 2, 4):
                for topk in (1, 3, 8):
                    for n_seq in (1, 2, 3):
                        for cur in (1, 2, 3):
                            for delta in (0, 1, 5, 7):
                                configs.append((n_head, head_dim, block_size, topk, n_seq, cur, delta))
    rng.shuffle(configs)
    for cfg in configs[:limit]:
        n_head, head_dim, block_size, topk, n_seq, cur, delta = cfg
        cur_list = [cur] * n_seq
        q, kv, weight, bt, sl, cl, tk, _, _ = _make_case(
            rng, n_head, head_dim, block_size, topk, n_seq, cur_list, [delta] * n_seq
        )
        yield cfg, q, kv, weight, bt, sl, cl, tk


def _run_kutacc_topk(q, kv, weight, bt, sl, cl, tk, output_coord,
                     mode=0, row_start=0, row_rows=-1):
    out = torch.full((q.shape[0], tk), -1, dtype=torch.int32)
    max_k_end = int(sl.max())
    # Size the workspace for exactly the served row window: the explicit
    # window, else the full effective row stream (sum of cur_lens) --
    # per-thread score pairs plus the split-KV staged selection metadata.
    window = row_rows if row_rows > 0 else int(cl.sum())
    ws_bytes = int(_sgl_kernel.get_paged_mqa_logits_topk_workspace_size(max_k_end, window))
    workspace = torch.empty(ws_bytes, dtype=torch.uint8)
    _sgl_kernel.paged_mqa_logits_topk_kunpeng(
        q, kv, weight, bt, sl, cl, out, workspace, tk, output_coord,
        mode, row_start, row_rows
    )
    return out


def test_kutacc_matches_cpu():
    """kSlot coordinate (historical default): strict elementwise equality."""
    if _sgl_kernel is None:
        print("  [skip] sgl_kernel not available (fused comparison)")
        return
    for cfg, q, kv, weight, bt, sl, cl, tk in _iter_random_kutacc_cases():
        cpu = paged_mqa_logits_topk_cpu(
            q, kv, weight, bt, sl, cl, tk, output_coord=OUTPUT_COORD_SLOT
        )
        out = _run_kutacc_topk(q, kv, weight, bt, sl, cl, tk, OUTPUT_COORD_SLOT)
        assert out.tolist() == cpu.tolist(), (
            f"kutacc(slot) != cpu (strict order) cfg={cfg}: {out} vs {cpu}"
        )


def test_kutacc_matches_cpu_position():
    """kPosition coordinate -- the forward_cpu production path (decode feeds
    dsa_topk_slots_kunpeng, prefill feeds the sparse prefill kernel):
    strict elementwise equality against the CPU golden in-sequence positions.
    """
    if _sgl_kernel is None:
        print("  [skip] sgl_kernel not available (fused comparison)")
        return
    for cfg, q, kv, weight, bt, sl, cl, tk in _iter_random_kutacc_cases():
        cpu = paged_mqa_logits_topk_cpu(
            q, kv, weight, bt, sl, cl, tk, output_coord=OUTPUT_COORD_POSITION
        )
        out = _run_kutacc_topk(q, kv, weight, bt, sl, cl, tk, OUTPUT_COORD_POSITION)
        assert out.tolist() == cpu.tolist(), (
            f"kutacc(position) != cpu (strict order) cfg={cfg}: {out} vs {cpu}"
        )


def test_kutacc_matches_cpu_splitkv():
    """kSplitKV mode (the decode/verify/draft-extend production mode after
    the score TP split) on the same random inputs: strict elementwise
    equality against the CPU golden in BOTH coordinates. The random cases
    are small (T = sum(cur) <= 9 <= n_threads), so the split-kv path is
    actually taken (no token-balance fallback)."""
    if _sgl_kernel is None:
        print("  [skip] sgl_kernel not available (fused comparison)")
        return
    for coord, name in (
        (OUTPUT_COORD_SLOT, "slot"),
        (OUTPUT_COORD_POSITION, "position"),
    ):
        for cfg, q, kv, weight, bt, sl, cl, tk in _iter_random_kutacc_cases():
            cpu = paged_mqa_logits_topk_cpu(
                q, kv, weight, bt, sl, cl, tk, output_coord=coord
            )
            out = _run_kutacc_topk(q, kv, weight, bt, sl, cl, tk, coord, mode=1)
            assert out.tolist() == cpu.tolist(), (
                f"kutacc(splitkv,{name}) != cpu cfg={cfg}: {out} vs {cpu}"
            )


# ---------------------------------------------------------------------------
# C. KunpengNSATokenToKVPool index-K buffers
# ---------------------------------------------------------------------------

def _bare_pool(buffers):
    """Bypass __init__ (no main-pool allocation); hand-write the buffers."""
    pool = object.__new__(KunpengNSATokenToKVPool)
    pool.index_k_buffer = buffers
    pool.layer_transfer_counter = None
    pool.start_layer = 0
    return pool


def test_kunpeng_index_k_pool():
    if not _HAVE_POOL:
        print("  [skip] memory_pool_kunpeng not importable")
        return
    buf = torch.zeros(8, 4, dtype=torch.bfloat16)
    pool = _bare_pool([buf])
    k = torch.randn(3, 4, dtype=torch.bfloat16)
    pool.set_index_k_buffer(0, torch.tensor([7, 0, 3]), k)
    assert torch.equal(buf[7], k[0]) and torch.equal(buf[0], k[1]) and torch.equal(buf[3], k[2])
    assert torch.equal(pool.get_index_k_buffer(0), buf)
    # loc = -1 rows are skipped entirely (no wraparound write to buf[-1]).
    zero = torch.zeros(4, dtype=torch.bfloat16)
    buf2 = torch.zeros(4, 4, dtype=torch.bfloat16)
    pool2 = _bare_pool([buf2])
    k2 = torch.randn(2, 4, dtype=torch.bfloat16)
    pool2.set_index_k_buffer(0, torch.tensor([-1, 2]), k2)
    assert torch.equal(buf2[2], k2[1]), "valid loc row must be written"
    assert torch.equal(buf2[3], zero), "loc=-1 must not wraparound-write buf[-1]"
    assert torch.equal(buf2[0], zero) and torch.equal(buf2[1], zero), (
        "loc=-1 must not pollute other rows"
    )


def test_kunpeng_index_k_pool_skip():
    if not _HAVE_POOL:
        print("  [skip] memory_pool_kunpeng not importable")
        return
    full = torch.zeros(4, 4, dtype=torch.bfloat16)
    pool = _bare_pool([full, None, full.clone()])
    pool.skip_topk_layers = [False, True, False]
    k = torch.randn(1, 4, dtype=torch.bfloat16)
    pool.set_index_k_buffer(0, torch.tensor([1]), k)
    assert torch.equal(pool.get_index_k_buffer(0)[1], k[0])
    for fn in (
        lambda: pool.set_index_k_buffer(1, torch.tensor([0]), k),
        lambda: pool.get_index_k_buffer(1),
    ):
        try:
            fn()
            raise AssertionError("shared layer must raise RuntimeError")
        except RuntimeError:
            pass
    assert pool.get_index_k_size_bytes() == 2 * full.numel() * full.element_size()


def test_kunpeng_index_k_pool_default_allocates_all():
    if not _HAVE_POOL:
        print("  [skip] memory_pool_kunpeng not importable")
        return
    try:
        pool = KunpengNSATokenToKVPool(
            size=4, page_size=1, dtype=torch.bfloat16,
            kv_lora_rank=8, qk_rope_head_dim=4, layer_num=3, device="cpu",
            enable_memory_saver=False, index_head_dim=4,
        )
    except Exception:
        print("  [skip] pool allocation unsupported in this environment")
        return
    assert len(pool.index_k_buffer) == 3
    assert all(b is not None for b in pool.index_k_buffer)


def test_kunpeng_index_k_pool_length_mismatch():
    if not _HAVE_POOL:
        print("  [skip] memory_pool_kunpeng not importable")
        return
    try:
        KunpengNSATokenToKVPool(
            size=4, page_size=1, dtype=torch.bfloat16,
            kv_lora_rank=8, qk_rope_head_dim=4, layer_num=3, device="cpu",
            enable_memory_saver=False, index_head_dim=4,
            skip_topk_layers=[True, False],
        )
    except AssertionError as e:
        assert "skip_topk_layers" in str(e), str(e)
        return
    except Exception:
        print("  [skip] pool allocation unsupported in this environment")
        return
    raise AssertionError("length mismatch must raise AssertionError")


# ---------------------------------------------------------------------------
# D. dsa_layer_skips_topk scheduling (pure python)
# ---------------------------------------------------------------------------

_GL53_LAYERS = 78
# GLM-5.3: full layers {0,1,2,6,10,...,74} (21), the rest shared.
_GL53_FULL = sorted({0, 1, 2} | {l for l in range(6, 75, 4)})


def _glm53_config(**extra):
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        architectures=["GlmMoeDsaForCausalLM"],
        index_topk=2048,
        num_hidden_layers=_GL53_LAYERS,
        indexer_types=["full" if l in _GL53_FULL else "shared" for l in range(_GL53_LAYERS)],
    )
    for k, v in extra.items():
        setattr(cfg, k, v)
    return cfg


def _skips_by_types(cfg):
    return [cfg.indexer_types[l] == "shared" for l in range(cfg.num_hidden_layers)]


def test_dsa_layer_skips_topk():
    assert _HAVE_MODEL_CONFIG
    cfg = _glm53_config()
    assert _is_nsa(cfg)
    skips = [dsa_layer_skips_topk(cfg, l) for l in range(_GL53_LAYERS)]
    # (a) matches the GLM-5.3 schedule; (b) 57 shared / 21 full.
    assert skips == _skips_by_types(cfg)
    assert sum(skips) == 57 and sum(1 for s in skips if not s) == 21
    # (c) pattern form agrees with indexer_types.
    cfg2 = _glm53_config()
    del cfg2.indexer_types
    cfg2.index_topk_pattern = "".join("S" if s else "F" for s in skips)
    assert [dsa_layer_skips_topk(cfg2, l) for l in range(_GL53_LAYERS)] == skips
    # (d) freq=4 + offset=3 derivation agrees layer by layer.
    cfg3 = _glm53_config()
    del cfg3.indexer_types
    cfg3.index_topk_freq = 4
    cfg3.index_skip_topk_offset = 3
    assert [dsa_layer_skips_topk(cfg3, l) for l in range(_GL53_LAYERS)] == skips
    # (e) no offset degrades to max(l-1,0) % freq.
    cfg3.index_skip_topk_offset = None
    assert [dsa_layer_skips_topk(cfg3, l) for l in range(_GL53_LAYERS)] == [
        max(l - 1, 0) % 4 != 0 for l in range(_GL53_LAYERS)
    ]
    # (f) freq=1 -> all full.
    cfg3.index_topk_freq = 1
    assert not any(dsa_layer_skips_topk(cfg3, l) for l in range(_GL53_LAYERS))
    # (g) count_indexer_layers agrees.
    assert count_indexer_layers(cfg) == 21


def test_dsa_layer_skips_topk_priority():
    assert _HAVE_MODEL_CONFIG
    # indexer_types wins over pattern / freq.
    cfg = _glm53_config()
    cfg.index_topk_pattern = "S" * _GL53_LAYERS
    cfg.index_topk_freq = 1
    assert [dsa_layer_skips_topk(cfg, l) for l in range(_GL53_LAYERS)] == _skips_by_types(cfg)


def test_dsa_layer_skips_topk_pattern():
    assert _HAVE_MODEL_CONFIG
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        architectures=["GlmMoeDsaForCausalLM"], index_topk=2048,
        num_hidden_layers=8, index_topk_pattern="SFSF",
    )
    assert [dsa_layer_skips_topk(cfg, l) for l in range(4)] == [True, False, True, False]
    # Out-of-range layer ids are full (no skip).
    assert dsa_layer_skips_topk(cfg, 4) is False
    assert dsa_layer_skips_topk(cfg, 99) is False


def test_dsa_layer_skips_topk_cli_factor():
    assert _HAVE_MODEL_CONFIG
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        architectures=["GlmMoeDsaForCausalLM"], index_topk=2048,
        num_hidden_layers=8, cli_factor=3,
    )
    assert [dsa_layer_skips_topk(cfg, l) for l in range(6)] == [
        l % 3 != 0 for l in range(6)
    ]


def test_dsa_layer_skips_topk_edges():
    assert _HAVE_MODEL_CONFIG
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        architectures=["GlmMoeDsaForCausalLM"], index_topk=2048,
        num_hidden_layers=4, indexer_types=[],
    )
    assert dsa_layer_skips_topk(cfg, 0) is False  # empty types -> full
    assert dsa_layer_skips_topk(cfg, -1) is False  # negative -> full
    cfg_all = SimpleNamespace(
        architectures=["GlmMoeDsaForCausalLM"], index_topk=2048,
        num_hidden_layers=4, indexer_types=["full"] * 4,
    )
    assert not any(dsa_layer_skips_topk(cfg_all, l) for l in range(4))


def test_dsa_layer_skips_topk_asserts():
    assert _HAVE_MODEL_CONFIG
    from types import SimpleNamespace

    for bad in ({"index_topk_freq": 0}, {"cli_factor": 0}):
        cfg = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"], index_topk=2048,
            num_hidden_layers=4, **bad,
        )
        try:
            dsa_layer_skips_topk(cfg, 1)
            raise AssertionError(f"{bad} must raise AssertionError")
        except AssertionError as e:
            if "must be positive" not in str(e):
                raise


def test_count_indexer_layers_ranges():
    assert _HAVE_MODEL_CONFIG
    cfg = _glm53_config()
    assert count_indexer_layers(cfg) == 21
    assert count_indexer_layers(cfg, 0, 6) == 3
    assert count_indexer_layers(cfg, 3, 6) == 0
    assert count_indexer_layers(cfg, 6, 10) == 1
    assert count_indexer_layers(cfg, 0, None) == 21


def test_leading_full_indexer_layers():
    """D/M: leading-full-run detection for the index-K direct-DDR swap skip."""
    assert _HAVE_MODEL_CONFIG
    from types import SimpleNamespace

    # GLM-5.3 indexer_types F,F,F,S,... -> 3 leading full indexers; the
    # first 3 FULL indexers are exactly layers 0/1/2.
    cfg = _glm53_config()
    assert leading_full_indexer_layers(cfg) == 3
    assert leading_indexer_layer_ids(cfg, 3) == {0, 1, 2}
    assert leading_indexer_layer_ids(cfg, 0) == set()
    assert leading_indexer_layer_ids(cfg, -1) == set()
    # A count larger than the leading run extends to the next full indexer
    # (layer 6), using ABSOLUTE ids, not full-ordinal indices.
    assert leading_indexer_layer_ids(cfg, 4) == {0, 1, 2, 6}
    # The set uses ABSOLUTE ids: a PP rank whose layers start at layer 6 sees
    # none of the leading-direct ids (layers 0/1/2 are on an earlier rank).
    assert leading_indexer_layer_ids(cfg, 3) & set(range(6, 78)) == set()

    # Equivalent freq=4 + offset=3 derivation must give the same answer.
    cfg2 = _glm53_config()
    del cfg2.indexer_types
    cfg2.index_topk_freq = 4
    cfg2.index_skip_topk_offset = 3
    assert leading_full_indexer_layers(cfg2) == 3
    assert leading_indexer_layer_ids(cfg2, 3) == {0, 1, 2}

    # Pattern form also agrees.
    cfg3 = _glm53_config()
    del cfg3.indexer_types
    cfg3.index_topk_pattern = "FFFS" + "S" * 74
    assert leading_full_indexer_layers(cfg3) == 3

    # cli_factor=3 -> full at 0 only (single leading full layer) -> 0 (legacy).
    cfg4 = SimpleNamespace(
        architectures=["GlmMoeDsaForCausalLM"], index_topk=2048,
        num_hidden_layers=8, cli_factor=3,
    )
    assert leading_full_indexer_layers(cfg4) == 0

    # All-full model: no shared gap to hide a later DMA behind -> 0 (legacy),
    # so the swap is not silently turned off.
    cfg5 = SimpleNamespace(
        architectures=["GlmMoeDsaForCausalLM"], index_topk=2048,
        num_hidden_layers=8, index_topk_freq=1,
    )
    assert leading_full_indexer_layers(cfg5) == 0


def test_index_k_swap_skips_direct_layers():
    """M: swap manager starts at the first non-direct full indexer.

    GLM-5.3 layers 0/1/2 stay in DDR, so the HBM mirror must begin at layer
    6 (the 4th indexer) and must never be issued for a direct layer.
    """
    try:
        from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
            KunpengSwapManager,
        )
    except Exception:
        print("  [skip] swap_manager not importable")
        return

    from types import SimpleNamespace

    # Build the swap manager without __init__ (avoids SDMA init / HBW pool).
    mgr = object.__new__(KunpengSwapManager)
    mgr.enable_swap_index_k_in = True
    mgr._idle_forward = False
    mgr._kv_end_layer = 12
    mgr._ensure_index_k_state()

    def reset_mirror_state():
        mgr._index_k_buffer_layers = [None, None]
        mgr._index_k_buffer_free = [True, True]
        mgr._index_k_next_buffer = 0
        mgr._index_k_layer = None

    # index_k_buffer layout for GLM-5.3 (12-layer slice): full at 0,1,2,6,10;
    # shared layers (None) in between. first 3 full indexers are direct-DDR.
    full = torch.zeros(2, 4, dtype=torch.bfloat16)
    pool = SimpleNamespace(
        start_layer=0,
        index_k_buffer=[
            full, full, full, None, None, None, full, None, None, None, full, None
        ],
        index_k_direct_layers=frozenset({0, 1, 2}),
    )
    fb = SimpleNamespace(token_to_kv_pool=pool)

    # Record swap_index_k_layer calls without touching the real SDMA op. The
    # third positional argument is the layer's DDR per-token scale row (scaled
    # pools only; None for these bf16 pools), forwarded by the prefetch
    # helpers -- keep it optional so this stub still records the call.
    calls = []
    mgr.swap_index_k_layer = lambda layer_id, buf, scale=None: calls.append(layer_id)

    assert mgr._first_full_index_k_layer(fb) == 6
    mgr.swap_first_index_k_layer(fb)
    assert calls == [6], f"entry swap must target layer 6, got {calls}"

    # From a direct layer (0), the next swapped full layer is 6, not 1/2.
    calls.clear()
    reset_mirror_state()
    mgr.swap_next_index_k_layer(0, fb)
    assert calls == [6], f"next swap from layer 0 must be 6, got {calls}"

    # From a swapped full layer (6), the next swapped full layer is 10.
    calls.clear()
    reset_mirror_state()
    mgr.swap_next_index_k_layer(6, fb)
    assert calls == [10], f"next swap from layer 6 must be 10, got {calls}"

    # Legacy: empty direct set -> entry swap starts at layer 0 as before.
    pool.index_k_direct_layers = frozenset()
    calls.clear()
    reset_mirror_state()
    assert mgr._first_full_index_k_layer(fb) == 0
    mgr.swap_first_index_k_layer(fb)
    assert calls == [0]


def test_index_k_double_buffer_prefetch():
    """Two HBM mirrors prefetch two full layers ahead without overlap.

    Entry fills both mirrors; a mirror is refilled only after its consumer
    layer has drained the copy, so the other mirror's in-flight copy is never
    waited on (or overwritten).
    """
    try:
        from sglang.srt.graph import ops as kunpeng
        from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
            KunpengSwapManager,
        )
    except Exception:
        print("  [skip] swap_manager not importable")
        return

    from types import SimpleNamespace

    mgr = object.__new__(KunpengSwapManager)
    mgr.enable_swap_index_k_in = True
    mgr._idle_forward = False
    mgr._kv_end_layer = 20
    mgr._ensure_index_k_state()
    hbm = [torch.zeros(4, 4, dtype=torch.bfloat16) for _ in range(2)]
    mgr._index_k_hbm_buffers = hbm
    mgr._index_k_swap_in_event_tensors = [
        torch.zeros(8, dtype=torch.int32) for _ in range(2)
    ]
    mgr._index_k_swap_in_event_num_tensors = [
        torch.tensor([0], dtype=torch.int32) for _ in range(2)
    ]

    full_by_layer = {i: torch.zeros(4, 4, dtype=torch.bfloat16) for i in (0, 1, 2, 6, 10, 14, 18)}
    pool = SimpleNamespace(
        start_layer=0,
        index_k_buffer=[
            full_by_layer.get(i) for i in range(20)
        ],
        index_k_direct_layers=frozenset({0, 1, 2}),
    )
    fb = SimpleNamespace(token_to_kv_pool=pool)
    ptr_to_layer = {t.data_ptr(): i for i, t in full_by_layer.items()}

    orig_swapin = kunpeng.kupl_sdma_kv_swapin
    orig_wait = kunpeng.kupl_sdma_wait_all
    issued = []
    waited = []

    def fake_swapin(dst, src, events, event_num, total_bytes, profile_name=""):
        issued.append((ptr_to_layer[src.data_ptr()], dst.data_ptr(), events.data_ptr()))

    def fake_wait(events, event_num, profile_name=""):
        waited.append(events.data_ptr())
        event_num[0] = 0

    kunpeng.kupl_sdma_kv_swapin = fake_swapin
    kunpeng.kupl_sdma_wait_all = fake_wait
    try:
        mgr.swap_first_index_k_layers(fb, count=2)
        assert [i[0] for i in issued] == [6, 10], issued
        assert issued[0][1] == hbm[0].data_ptr() and issued[1][1] == hbm[1].data_ptr()

        # Both mirrors busy: no copy is issued from a shared layer.
        mgr.swap_next_index_k_layer(7, fb)
        assert len(issued) == 2, issued

        # L6 consumes mirror 0; its wait must not touch mirror 1's events.
        mgr.wait_index_k_swap_in(6)
        assert waited == [mgr._index_k_swap_in_event_tensors[0].data_ptr()]
        assert mgr.get_index_k_cache(6) is hbm[0]

        # Refill mirror 0 with the next-but-one full layer (14).
        mgr.swap_next_index_k_layer(6, fb)
        assert issued[-1][0] == 14 and issued[-1][1] == hbm[0].data_ptr(), issued
        mgr.swap_next_index_k_layer(7, fb)
        assert len(issued) == 3, issued

        # L10 consumes mirror 1; now layer 18 can be prefetched into it.
        mgr.wait_index_k_swap_in(10)
        assert waited[-1] == mgr._index_k_swap_in_event_tensors[1].data_ptr()
        assert mgr.get_index_k_cache(10) is hbm[1]
        mgr.swap_next_index_k_layer(10, fb)
        assert issued[-1][0] == 18 and issued[-1][1] == hbm[1].data_ptr(), issued
        assert mgr.get_index_k_cache(14) is hbm[0]
        assert mgr.get_index_k_cache(18) is hbm[1]
    finally:
        kunpeng.kupl_sdma_kv_swapin = orig_swapin
        kunpeng.kupl_sdma_wait_all = orig_wait


def test_index_k_deferred_schedule():
    """M: deferred index-K schedule (extra direct layer / L10 after direct run).

    GLM-5.3 shape: full at 0,1,2,6,10,14,18. The first three are the direct
    leading run, layer 6 is the opt-in extra direct layer. Nothing may be
    issued at forward entry; L10 is issued only after L2, L14 only after L6,
    and the steady-state ping-pong then refills L18 after L10 is consumed.
    """
    try:
        from sglang.srt.graph import ops as kunpeng
        from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
            KunpengSwapManager,
        )
    except Exception:
        print("  [skip] swap_manager not importable")
        return

    from types import SimpleNamespace

    mgr = object.__new__(KunpengSwapManager)
    mgr.enable_swap_index_k_in = True
    mgr._idle_forward = False
    mgr._kv_end_layer = 20
    mgr._ensure_index_k_state()
    hbm = [torch.zeros(4, 4, dtype=torch.bfloat16) for _ in range(2)]
    mgr._index_k_hbm_buffers = hbm
    mgr._index_k_swap_in_event_tensors = [
        torch.zeros(8, dtype=torch.int32) for _ in range(2)
    ]
    mgr._index_k_swap_in_event_num_tensors = [
        torch.tensor([0], dtype=torch.int32) for _ in range(2)
    ]

    full_by_layer = {
        i: torch.zeros(4, 4, dtype=torch.bfloat16) for i in (0, 1, 2, 6, 10, 14, 18)
    }
    pool = SimpleNamespace(
        start_layer=0,
        index_k_buffer=[full_by_layer.get(i) for i in range(20)],
        # L6 is an opt-in extra direct layer.
        index_k_direct_layers=frozenset({0, 1, 2, 6}),
        index_k_leading_direct_layers=frozenset({0, 1, 2}),
    )
    fb = SimpleNamespace(token_to_kv_pool=pool)
    ptr_to_layer = {t.data_ptr(): i for i, t in full_by_layer.items()}

    orig_swapin = kunpeng.kupl_sdma_kv_swapin
    orig_wait = kunpeng.kupl_sdma_wait_all
    issued = []

    def fake_swapin(dst, src, events, event_num, total_bytes, profile_name=""):
        issued.append((ptr_to_layer[src.data_ptr()], dst.data_ptr()))

    def fake_wait(events, event_num, profile_name=""):
        event_num[0] = 0

    kunpeng.kupl_sdma_kv_swapin = fake_swapin
    kunpeng.kupl_sdma_wait_all = fake_wait
    try:
        mgr.on_forward_entry(fb)
        assert mgr._index_k_warmup_after_layer == 2
        assert mgr._index_k_second_after_layer == 6
        assert issued == [], f"entry must defer every copy, got {issued}"

        # Leading direct run: no copy until the run's last layer ends.
        for layer_id in (0, 1):
            mgr.on_layer_attention_end(layer_id, fb)
        assert issued == [], issued
        mgr.on_layer_attention_end(2, fb)
        assert [(l, d) for l, d in issued] == [(10, hbm[0].data_ptr())], issued

        # The second copy is held back across the shared gap L3..L5.
        for layer_id in (3, 4, 5):
            mgr.on_layer_attention_end(layer_id, fb)
        assert len(issued) == 1, issued

        # L6 (extra direct) ends -> L14 to the second mirror, two-ahead restored.
        mgr.on_layer_attention_end(6, fb)
        assert issued[-1] == (14, hbm[1].data_ptr()), issued

        # Steady state: consume L10, refill its mirror with L18.
        mgr.wait_index_k_swap_in(10)
        mgr.on_layer_attention_end(10, fb)
        assert issued[-1] == (18, hbm[0].data_ptr()), issued
    finally:
        kunpeng.kupl_sdma_kv_swapin = orig_swapin
        kunpeng.kupl_sdma_wait_all = orig_wait


def test_index_k_cp_layout():
    """M: CP gather plan splits runs at owner boundaries and compacts dst."""
    try:
        from sglang.srt.hardware_backend.cpu_kunpeng.index_k_cp import (
            build_cp_layout,
            index_k_shard_blocks,
        )
    except Exception:
        print("  [skip] index_k_cp not importable")
        return

    assert index_k_shard_blocks(100, 8) == 13
    # shard_blocks=4: blocks 0-3 owner0, 4-7 owner1.
    layout = build_cp_layout(
        torch.tensor([0, 1, 2, 4, 5, 9], dtype=torch.int32),
        num_blocks=12,
        group_size=3,
        max_runs=8,
        table_extent=16,
    )
    assert layout.ok, layout.rejected_reason
    assert layout.shard_blocks == 4
    assert layout.num_blocks == 6
    assert [(r.owner, r.src_block, r.dst_block, r.num_blocks) for r in layout.runs] == [
        (0, 0, 0, 3),
        (1, 0, 3, 2),
        (2, 1, 5, 1),
    ]
    assert layout.ddr_to_local.tolist()[:3] == [0, 1, 2]
    assert layout.ddr_to_local[3].item() == -1
    assert layout.ddr_to_local[4].item() == 3
    assert layout.ddr_to_local[9].item() == 5

    # A run cap tighter than the owner splits must reject.
    assert not build_cp_layout(
        torch.tensor([0, 1, 4], dtype=torch.int32), 12, 3, 1
    ).ok
    # Empty window is a valid no-op.
    empty = build_cp_layout(torch.empty(0, dtype=torch.int32), 12, 3, 8)
    assert empty.ok and empty.num_blocks == 0


def test_index_k_cp_plan_metadata():
    """M: CP plan publication fills the fixed-shape gather metadata tensors."""
    try:
        from sglang.srt.hardware_backend.cpu_kunpeng.index_k_cp import (
            CpLayout,
            CpRun,
        )
        from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
            KunpengSwapManager,
        )
    except Exception:
        print("  [skip] swap_manager not importable")
        return

    mgr = object.__new__(KunpengSwapManager)
    mgr.enable_swap_index_k_in = True
    mgr.enable_swap_index_k_cp = True
    mgr._idle_forward = False
    mgr._cp_group_size = 2
    mgr._cp_shard = torch.zeros(1, dtype=torch.uint8)
    mgr._ensure_index_k_state()

    pool = object()
    layout = CpLayout(
        runs=(
            CpRun(0, 0, 0, 2),
            CpRun(1, 3, 2, 1),
        ),
        ddr_to_local=torch.tensor([0, 1, 2], dtype=torch.int32),
        num_blocks=3,
        shard_blocks=4,
    )
    mgr.set_index_k_cp_plan(pool, layout, page_size=2)
    assert mgr.index_k_cp_active_for(pool)
    assert mgr._cp_plan_run_num.tolist() == [2]
    assert mgr._cp_plan_owners.tolist()[:3] == [0, 1, 0]
    assert mgr._cp_plan_src.tolist()[:3] == [0, 3, 0]
    assert mgr._cp_plan_dst.tolist()[:3] == [0, 2, 0]
    assert mgr._cp_plan_blocks.tolist()[:3] == [2, 1, 0]
    assert not mgr.index_k_cp_active_for(object())

    mgr.clear_index_k_cp_plan()
    assert not mgr.index_k_cp_active_for(pool)
    assert mgr._cp_plan_run_num.tolist() == [0]


def test_index_k_cp_owner_write_mask():
    """M: owner-only write masks slots whose block belongs to another rank."""
    try:
        from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
            KunpengSwapManager,
        )
    except Exception:
        print("  [skip] swap_manager not importable")
        return

    mgr = object.__new__(KunpengSwapManager)
    mgr._cp_shard_blocks = 4
    mgr._cp_group_rank = 1
    page_size = 64
    # blocks: 0,0,1,1,4,-1 -> owners 0,0,0,0,1,-1 (only owner 1 survives).
    loc = torch.tensor([0, 63, 64, 100, 256, -1], dtype=torch.int32)
    masked = mgr.build_cp_owner_write_loc(loc, page_size)
    assert masked.tolist() == [-1, -1, -1, -1, 256, -1], masked.tolist()

    mgr.set_index_k_cp_write_loc(masked)
    assert mgr.get_index_k_cp_write_loc(loc) is masked
    mgr.set_index_k_cp_write_loc(None)
    assert mgr.get_index_k_cp_write_loc(loc) is loc


def _make_cp_mgr(num_slots, head_dim, page_size, shard_tokens, dtype):
    from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
        KunpengSwapManager,
    )

    mgr = object.__new__(KunpengSwapManager)
    mgr.enable_swap_index_k_in = True
    mgr.enable_swap_index_k_cp = True
    mgr._idle_forward = False
    mgr._ensure_index_k_state()
    mgr._index_k_hbm_buffers = [
        torch.zeros(num_slots, head_dim, dtype=dtype),
        torch.zeros(num_slots, head_dim, dtype=dtype),
    ]
    mgr._cp_shard = torch.zeros(2, shard_tokens, head_dim, dtype=dtype)
    mgr._cp_group_rank = 1
    mgr._cp_group_size = 8
    mgr._cp_page_size = page_size
    mgr._cp_event_tensors = [torch.zeros(8, dtype=torch.int32) for _ in range(2)]
    mgr._cp_event_num_tensors = [
        torch.zeros(1, dtype=torch.int32) for _ in range(2)
    ]
    mgr._ensure_index_k_cp_plan_tensors()
    return mgr


def _cp_pool_stub(full_layers, direct_layers=frozenset()):
    from types import SimpleNamespace

    return SimpleNamespace(
        start_layer=0,
        index_k_buffer=[torch.zeros(1) if i in full_layers else None
                        for i in range(max(full_layers) + 1)],
        index_k_direct_layers=frozenset(direct_layers),
    )


def test_index_k_cp_fp8_issue_and_gather():
    """M: an fp8 CP step shards and gathers codes AND the ue8m0 scale row."""
    try:
        from sglang.srt.graph import ops as kunpeng
    except Exception:
        print("  [skip] graph ops not importable")
        return

    page_size, head_dim, num_slots = 4, 8, 64
    shard_tokens = 2 * page_size
    mgr = _make_cp_mgr(num_slots, head_dim, page_size, shard_tokens, torch.uint8)
    mgr._cp_scale_shard = torch.zeros(2, shard_tokens, 1, dtype=torch.uint8)
    mgr._cp_scale_gather_bufs = [
        torch.zeros(num_slots, dtype=torch.uint8) for _ in range(2)
    ]
    mgr._cp_has_scale = True
    pool = _cp_pool_stub({0, 1})

    ddr = torch.zeros(num_slots, head_dim, dtype=torch.uint8)
    scale_ddr = torch.zeros(num_slots, dtype=torch.uint8)

    calls = []
    names = (
        "shm_fence_kunpeng",
        "kupl_sdma_memcpy_chunked",
        "kupl_sdma_wait_all",
        "shm_index_k_gather_kunpeng",
    )
    saved = {name: getattr(kunpeng, name) for name in names}
    kunpeng.shm_fence_kunpeng = lambda size: calls.append(("fence", size))
    kunpeng.kupl_sdma_memcpy_chunked = lambda *a: calls.append(("copy",) + a)
    kunpeng.kupl_sdma_wait_all = lambda *a, **k: calls.append(("wait",))
    kunpeng.shm_index_k_gather_kunpeng = lambda *a: calls.append(("gather",) + a)
    try:
        # Issue must not wait or fence: it is the prefetched half.
        mgr._issue_index_k_cp_shard(0, pool, ddr, scale_ddr)
        assert [c[0] for c in calls] == ["copy", "copy"], calls
        calls.clear()
        mgr._gather_index_k_cp_layer(0, pool, 1)
    finally:
        for name, fn in saved.items():
            setattr(kunpeng, name, fn)

    assert [c[0] for c in calls] == ["wait", "fence", "gather", "gather"], calls

    start = mgr._cp_group_rank * shard_tokens
    code_copy, scale_copy = calls[0], calls[1]
    assert code_copy[1] is mgr._cp_shard and code_copy[2] is ddr
    assert (code_copy[5], code_copy[6], code_copy[7]) == (
        0,
        start * head_dim,
        shard_tokens * head_dim,
    ), code_copy
    assert scale_copy[1] is mgr._cp_scale_shard and scale_copy[2] is scale_ddr
    assert (scale_copy[5], scale_copy[6], scale_copy[7]) == (
        0,
        start,
        shard_tokens,
    ), scale_copy

    code_gather, scale_gather = calls[2], calls[3]
    assert code_gather[1] is mgr._cp_shard
    assert code_gather[2] is mgr._index_k_hbm_buffers[1]
    assert code_gather[8] == page_size * head_dim, code_gather
    assert scale_gather[1] is mgr._cp_scale_shard
    assert scale_gather[2] is mgr._cp_scale_gather_bufs[1]
    assert scale_gather[8] == page_size, scale_gather
    # Both gathers consume the SAME run plan / phase / group.
    assert scale_gather[3:8] == code_gather[3:8]
    assert scale_gather[9:] == code_gather[9:]

    try:
        mgr._issue_index_k_cp_shard(0, pool, ddr)
    except RuntimeError as exc:
        assert "scale" in str(exc), exc
    else:
        raise AssertionError("a scaled CP pool must reject a missing scale row")


def test_index_k_cp_phase_and_slot_remap():
    """M: phases alternate per swapped layer; write locs land on gathered dst."""
    try:
        from sglang.srt.hardware_backend.cpu_kunpeng.index_k_cp import (
            CpLayout,
            CpRun,
        )
        from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
            KunpengSwapManager,
        )
    except Exception:
        print("  [skip] swap_manager not importable")
        return

    mgr = object.__new__(KunpengSwapManager)
    mgr.enable_swap_index_k_in = True
    mgr.enable_swap_index_k_cp = True
    mgr._idle_forward = False
    mgr._ensure_index_k_state()
    mgr._cp_shard = torch.zeros(1, dtype=torch.uint8)

    # Full layers 0..5, leading direct run 0/1 -> swapped 2,3,4,5.
    pool = _cp_pool_stub({0, 1, 2, 3, 4, 5}, direct_layers={0, 1})
    assert [mgr._index_k_cp_phase_for(pool, lid) for lid in (2, 3, 4, 5)] == [
        0,
        1,
        0,
        1,
    ]

    # ddr_to_local: block 0 -> dst 0, block 1 -> dst 1, block 2 foreign (-1).
    page_size = 4
    layout = CpLayout(
        runs=(CpRun(0, 0, 0, 2),),
        ddr_to_local=torch.tensor([0, 1, -1], dtype=torch.int32),
        num_blocks=2,
        shard_blocks=2,
    )
    mgr.set_index_k_cp_plan(pool, layout, page_size)
    # slot 5 = block 1, offset 1 -> dst block 1 * page_size + 1 = 5.
    loc = torch.tensor([5, 1, 9, -1], dtype=torch.int32)
    assert mgr.remap_index_k_cp_slots(loc).tolist() == [5, 1, -1, -1]

    mgr.set_index_k_cp_cache_loc(torch.tensor([7, 7, -1, -1], dtype=torch.int32))
    assert mgr.get_index_k_cp_hbm_write_loc(loc).tolist() == [7, 7, -1, -1]

    mgr.clear_index_k_cp_plan()
    try:
        mgr.remap_index_k_cp_slots(loc)
    except RuntimeError:
        pass
    else:
        raise AssertionError("no plan must fail loudly on a slot remap")


def test_index_k_cp_fp8_init_allocates_scale_shard():
    """M: fp8 CP stays enabled and allocates a scale shard + gather buffer."""
    try:
        import sglang.srt.layers.dp_attention as dp_attention
        from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
            KunpengSwapManager,
        )
    except Exception:
        print("  [skip] swap_manager not importable")
        return

    class _FakeHbwPool:
        def __init__(self):
            self.allocs = []

        def alloc(self, shape, dtype):
            tensor = torch.zeros(shape, dtype=dtype)
            self.allocs.append((tuple(shape), dtype))
            return tensor

    def make_mgr(num_slots, head_dim):
        mgr = object.__new__(KunpengSwapManager)
        mgr.enable_swap_index_k_in = True
        mgr.enable_swap_index_k_cp = True
        mgr._idle_forward = False
        mgr._hbw_pool = _FakeHbwPool()
        mgr._ensure_index_k_state()
        mgr._index_k_hbm_buffers = [
            torch.zeros(num_slots, head_dim, dtype=torch.uint8),
            None,
        ]
        return mgr

    page_size, head_dim, num_slots = 4, 8, 64
    shard_tokens = 2 * page_size
    created = []

    def fake_create(dtype, shape):
        tensor = torch.zeros(shape, dtype=dtype)
        created.append((dtype, tuple(shape)))
        return tensor

    ns = torch.ops.sgl_kernel
    patched = {
        "create_shm_tensor_kunpeng": getattr(ns, "create_shm_tensor_kunpeng", None),
        "shm_remaining_bytes_kunpeng": getattr(
            ns, "shm_remaining_bytes_kunpeng", None
        ),
    }
    ns.create_shm_tensor_kunpeng = fake_create
    ns.shm_remaining_bytes_kunpeng = lambda: 1 << 30
    saved_rank = dp_attention.get_attention_tp_rank
    saved_size = dp_attention.get_attention_tp_size
    dp_attention.get_attention_tp_rank = lambda: 1
    dp_attention.get_attention_tp_size = lambda: 8
    try:
        fp8_mgr = make_mgr(num_slots, head_dim)
        fp8_mgr._init_index_k_cp(
            num_slots, head_dim, torch.uint8, page_size, has_scale=True
        )
        assert fp8_mgr.enable_swap_index_k_cp, "fp8 must not disable CP"
        assert fp8_mgr._cp_has_scale is True
        assert created == [
            (torch.uint8, (2, shard_tokens, head_dim)),
            (torch.uint8, (2, shard_tokens, 1)),
        ], created
        assert fp8_mgr._cp_scale_shard.shape == (2, shard_tokens, 1)
        assert [tuple(b.shape) for b in fp8_mgr._cp_scale_gather_bufs] == [
            (num_slots,),
            (num_slots,),
        ]
        assert all(
            b.dtype == torch.uint8 for b in fp8_mgr._cp_scale_gather_bufs
        )
        assert fp8_mgr._cp_event_tensors[0].numel() == 9, (
            "bf16 sizing is 8; the scale chunk adds one event"
        )

        created.clear()
        bf16_mgr = make_mgr(num_slots, head_dim)
        bf16_mgr._index_k_hbm_buffers = [
            torch.zeros(num_slots, head_dim, dtype=torch.bfloat16),
            None,
        ]
        bf16_mgr._init_index_k_cp(
            num_slots, head_dim, torch.bfloat16, page_size, has_scale=False
        )
        assert created == [(torch.bfloat16, (2, shard_tokens, head_dim))], created
        assert bf16_mgr._cp_scale_shard is None
        assert bf16_mgr._cp_scale_gather_bufs == [None, None]
        assert bf16_mgr._cp_event_tensors[0].numel() == 8

        created.clear()
        bare_mgr = make_mgr(num_slots, head_dim)
        bare_mgr._init_index_k_cp(
            num_slots, head_dim, torch.uint8, page_size, has_scale=False
        )
        assert not bare_mgr.enable_swap_index_k_cp, (
            "a uint8 pool without a scale row cannot be sharded"
        )
        assert created == []
    finally:
        for name, fn in patched.items():
            if fn is None:
                try:
                    delattr(ns, name)
                except AttributeError:
                    pass
            else:
                setattr(ns, name, fn)
        dp_attention.get_attention_tp_rank = saved_rank
        dp_attention.get_attention_tp_size = saved_size


def test_index_k_cp_scale_mirror_excluded_under_cp():
    """M: CP and block-wise are exclusive -- CP never hands out the HBM mirror."""
    try:
        from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
            KunpengSwapManager,
        )
    except Exception:
        print("  [skip] swap_manager not importable")
        return

    mgr = object.__new__(KunpengSwapManager)
    mgr.enable_swap_index_k_in = True
    mgr.enable_swap_index_k_blockwise = True
    mgr.enable_swap_index_k_cp = True
    mgr._idle_forward = False
    mgr._ensure_index_k_state()
    mgr._index_k_has_scale = True
    mgr._index_k_scale_hbm_buffers = [
        torch.zeros(16, dtype=torch.uint8),
        torch.zeros(16, dtype=torch.uint8),
    ]
    mgr._index_k_hbm_buffers = [
        torch.zeros(16, 4, dtype=torch.uint8),
        torch.zeros(16, 4, dtype=torch.uint8),
    ]
    mgr.set_index_k_blockwise_map(
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0, 1, -1, -1], dtype=torch.int32),
        page_size=4,
    )
    assert mgr.index_k_blockwise_uses_scale_mirror() is True

    mgr._cp_active_step = True
    assert mgr.index_k_blockwise_uses_scale_mirror() is False


def test_index_k_blockwise_swap():
    """M: block-wise index-K swap reuses the two ping-pong mirrors + remapping.

    Covers the per-step DDR->HBM page map, slot / page-table remapping, block
    swap-in issuance into the SAME two full-size HBM mirrors (including the
    two-layer prefetch and per-mirror refill), the per-mirror event wait,
    per-layer get(), capacity derivation and the per-forward reset. No third
    buffer is allocated.
    """
    try:
        from sglang.srt.graph import ops as kunpeng
        from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
            KunpengSwapManager,
        )
    except Exception:
        print("  [skip] swap_manager not importable")
        return

    from types import SimpleNamespace

    page_size = 64
    head_dim = 4
    ddr_slots = 1024
    dtype = torch.bfloat16

    mgr = object.__new__(KunpengSwapManager)
    mgr.enable_swap_index_k_in = True
    mgr.enable_swap_index_k_blockwise = True
    mgr._idle_forward = False
    mgr._kv_end_layer = 24
    mgr._ensure_index_k_state()

    # Exactly TWO full-pool-sized mirrors; block-wise reuses them as-is.
    hbm = [torch.zeros((ddr_slots, head_dim), dtype=dtype) for _ in range(2)]
    mgr._index_k_hbm_buffers = hbm
    mgr._index_k_swap_in_event_tensors = [
        torch.zeros(8, dtype=torch.int32) for _ in range(2)
    ]
    mgr._index_k_swap_in_event_num_tensors = [
        torch.tensor([0], dtype=torch.int32) for _ in range(2)
    ]

    # DDR pages {0, 2, 5} -> compacted HBM pages {0, 1, 2}.
    ddr_block_ids = torch.tensor([0, 2, 5], dtype=torch.int32)
    hbw_block_ids = torch.tensor([0, 1, 2], dtype=torch.int32)
    ddr_to_hbw = torch.full((6,), -1, dtype=torch.int32)
    ddr_to_hbw[ddr_block_ids] = hbw_block_ids
    mgr.set_index_k_blockwise_map(
        ddr_block_ids, hbw_block_ids, ddr_to_hbw, page_size
    )
    assert mgr.index_k_blockwise_active()
    # Capacity comes from one full-size mirror, not a separate switch.
    assert mgr.index_k_hbm_capacity_pages(page_size) == ddr_slots // page_size

    # --- slot remapping (flat DDR slot -> compacted HBM slot) ---
    loc = torch.tensor([0, 128, 321, -1, 192], dtype=torch.int64)  # block 3 absent
    hbm_loc = mgr.remap_index_k_slots(loc)
    # 0->b0/off0=0; 128->b2/off0=64; 321->b5/off1=2*64+1=129; -1 kept;
    # 192 -> block 3 (not in map) -> -1.
    assert hbm_loc.tolist() == [0, 64, 129, -1, -1], hbm_loc.tolist()
    mgr.set_index_k_blockwise_cache_loc(hbm_loc)
    assert mgr.get_index_k_hbm_write_loc(loc).data_ptr() == hbm_loc.data_ptr()

    # --- page table remapping ---
    block_table = torch.tensor([[0, 2, 5], [5, 0, 2]], dtype=torch.int32)
    remapped = mgr.remap_index_k_block_table(block_table)
    assert remapped.tolist() == [[0, 1, 2], [2, 0, 1]], remapped.tolist()

    # --- block swap-in issuance across full layers (two mirrors) ---
    full_by_layer = {
        i: torch.zeros((ddr_slots, head_dim), dtype=dtype)
        for i in (0, 1, 2, 6, 10, 14, 18, 22)
    }
    pool = SimpleNamespace(
        start_layer=0,
        index_k_buffer=[full_by_layer.get(i) for i in range(24)],
        index_k_direct_layers=frozenset({0, 1, 2}),
    )
    fb = SimpleNamespace(token_to_kv_pool=pool)
    ptr_to_layer = {t.data_ptr(): i for i, t in full_by_layer.items()}

    orig_block_swapin = kunpeng.kupl_sdma_kv_block_swapin
    orig_wait = kunpeng.kupl_sdma_wait_all
    issued = []
    waited = []
    expected_block_bytes = page_size * head_dim * dtype.itemsize  # 512
    event_ptrs = [t.data_ptr() for t in mgr._index_k_swap_in_event_tensors]

    def fake_block_swapin(dst, src, ddr_ids, hbw_ids, block_bytes, events, num):
        issued.append(
            (
                ptr_to_layer[src.data_ptr()],
                dst.data_ptr(),
                events.data_ptr(),
                block_bytes,
            )
        )
        num[0] = ddr_ids.shape[0]

    def fake_wait(events, num, profile_name=""):
        waited.append(events.data_ptr())
        num[0] = 0

    kunpeng.kupl_sdma_kv_block_swapin = fake_block_swapin
    kunpeng.kupl_sdma_wait_all = fake_wait
    try:
        # Block-wise entry prefetches TWO layers into the two mirrors: the
        # ping-pong pipeline is identical to whole-layer mode.
        mgr.swap_first_index_k_layers(fb, count=2)
        assert [i[0] for i in issued] == [6, 10], issued
        assert issued[0][1] == hbm[0].data_ptr()
        assert issued[1][1] == hbm[1].data_ptr()
        assert [i[2] for i in issued] == event_ptrs, issued
        assert all(i[3] == expected_block_bytes for i in issued)

        # Re-issuing a resident layer is a no-op; both mirrors busy -> no refill.
        mgr.swap_index_k_layer(6, full_by_layer[6])
        mgr.swap_next_index_k_layer(7, fb)
        assert len(issued) == 2, issued

        # L6 consumes mirror 0: only mirror 0's event table is drained and
        # get() returns THAT mirror, never a dedicated compacted buffer.
        mgr.wait_index_k_swap_in(6)
        assert waited == [event_ptrs[0]], waited
        assert mgr.get_index_k_cache(6) is hbm[0]
        assert mgr.get_index_k_cache(10) is hbm[1]

        # Freed mirror 0 is refilled with the next-but-one full layer (14).
        mgr.swap_next_index_k_layer(6, fb)
        assert len(issued) == 3, issued
        assert issued[2][0] == 14
        assert issued[2][1] == hbm[0].data_ptr()
        assert issued[2][2] == event_ptrs[0]
        assert mgr.get_index_k_cache(14) is hbm[0]
    finally:
        kunpeng.kupl_sdma_kv_block_swapin = orig_block_swapin
        kunpeng.kupl_sdma_wait_all = orig_wait

    # --- per-forward reset drops the map and disables the block-wise path ---
    mgr.reset_index_k_blockwise_map()
    assert not mgr.index_k_blockwise_active()
    assert mgr.get_index_k_hbm_write_loc(loc).data_ptr() == loc.data_ptr()


def test_index_k_blockwise_event_budget_fallback():
    """Over-limit page sets must fall back to whole-layer swap, not block-wise.

    The SDMA driver caps in-flight events at 1024, two ping-pong mirrors
    stay in flight, and index-K shares that pool with the rest of the step,
    so one layer may block-wise swap at most 256 pages (half the pool). Past
    that the manager reports block-wise inactive and swap_index_k_layer must
    issue the whole-layer chunked copy instead of the per-page block op.
    """
    try:
        from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
            KunpengSwapManager,
        )
    except Exception:
        print("  [skip] swap_manager not importable")
        return

    saved_limit = os.environ.get("SGLANG_KUNPENG_INDEX_K_BLOCKWISE_MAX_BLOCKS")
    os.environ.pop("SGLANG_KUNPENG_INDEX_K_BLOCKWISE_MAX_BLOCKS", None)
    try:
        page_size = 64
        head_dim = 4
        ddr_slots = (512 + 8) * page_size  # enough room for an over-limit set
        dtype = torch.bfloat16

        mgr = object.__new__(KunpengSwapManager)
        mgr.enable_swap_index_k_in = True
        mgr.enable_swap_index_k_blockwise = True
        mgr._idle_forward = False
        mgr._kv_end_layer = 24
        mgr._ensure_index_k_state()

        hbm = [torch.zeros((ddr_slots, head_dim), dtype=dtype) for _ in range(2)]
        mgr._index_k_hbm_buffers = hbm
        mgr._index_k_swap_in_event_tensors = [
            torch.zeros(8, dtype=torch.int32) for _ in range(2)
        ]
        mgr._index_k_swap_in_event_num_tensors = [
            torch.tensor([0], dtype=torch.int32) for _ in range(2)
        ]

        # Default budget is 256 blocks (half the 1024-event driver pool).
        assert mgr.index_k_blockwise_max_blocks() == 256
        assert mgr.index_k_blockwise_supported(256)
        assert not mgr.index_k_blockwise_supported(257)

        # An over-limit map is treated as inactive even though it is set,
        # which is the per-step flag the graph cache key uses to keep a
        # whole-layer fallback step from replaying a block-wise graph.
        over = torch.arange(257, dtype=torch.int32)
        mgr.set_index_k_blockwise_map(
            over,
            torch.arange(257, dtype=torch.int32),
            torch.arange(257, dtype=torch.int32),
            page_size,
        )
        assert not mgr.index_k_blockwise_active()

        # swap_index_k_layer therefore takes the whole-layer chunked path.
        ddr = torch.zeros((ddr_slots, head_dim), dtype=dtype)
        block_calls = []
        whole_calls = []

        orig_block = kunpeng.kupl_sdma_kv_block_swapin
        orig_whole = kunpeng.kupl_sdma_kv_swapin
        orig_wait = kunpeng.kupl_sdma_wait_all

        def fake_block_swapin(*args, **kwargs):
            block_calls.append(args)

        def fake_whole_swapin(*args, **kwargs):
            whole_calls.append(args)

        def fake_wait(events, num, profile_name=""):
            num[0] = 0

        kunpeng.kupl_sdma_kv_block_swapin = fake_block_swapin
        kunpeng.kupl_sdma_kv_swapin = fake_whole_swapin
        kunpeng.kupl_sdma_wait_all = fake_wait
        try:
            mgr.swap_index_k_layer(6, ddr)
            assert block_calls == [], "over-limit step must not block-swap"
            assert len(whole_calls) == 1, "over-limit step must whole-layer swap"
        finally:
            kunpeng.kupl_sdma_kv_block_swapin = orig_block
            kunpeng.kupl_sdma_kv_swapin = orig_whole
            kunpeng.kupl_sdma_wait_all = orig_wait

        # Back under the budget (or via env override) block-wise is active again.
        mgr.reset_index_k_blockwise_map()
        under = torch.arange(256, dtype=torch.int32)
        mgr.set_index_k_blockwise_map(
            under,
            torch.arange(256, dtype=torch.int32),
            torch.arange(256, dtype=torch.int32),
            page_size,
        )
        assert mgr.index_k_blockwise_active()

        # Env override raises the budget so the same set becomes supported.
        os.environ["SGLANG_KUNPENG_INDEX_K_BLOCKWISE_MAX_BLOCKS"] = "1024"
        mgr.set_index_k_blockwise_map(
            over,
            torch.arange(513, dtype=torch.int32),
            torch.arange(513, dtype=torch.int32),
            page_size,
        )
        assert mgr.index_k_blockwise_max_blocks() == 1024
        assert mgr.index_k_blockwise_active()
    finally:
        if saved_limit is None:
            os.environ.pop("SGLANG_KUNPENG_INDEX_K_BLOCKWISE_MAX_BLOCKS", None)
        else:
            os.environ["SGLANG_KUNPENG_INDEX_K_BLOCKWISE_MAX_BLOCKS"] = saved_limit


def test_draft_chain_step_metadata_is_per_step():
    """Each draft-chain step must publish ITS OWN index-K page map.

    The kunpeng CPU backend publishes the block-wise index-K page map and the
    remapped write loc to the process-wide `KunpengSwapManager` singleton,
    while the scoring kernel reads the per-step `forward_metadata`. Building
    every step's metadata before the chain started therefore left the
    singleton holding only the LAST step's map: the swap-in DMA and the
    index-K write used `map_last` while the scorer used `map_i` (a page shift
    whenever the per-step page sets differed, and write slots computed from
    step 0's `out_cache_loc` for every step).

    The chain now builds each step lazily, right before its forward, so the
    singleton always matches the step being forwarded. This test drives the
    wrapper's two entry points and checks:
      - `init_forward_metadata` builds no step metadata at all,
      - `prepare_step_metadata(i)` builds exactly step `i`, with that step's
        context (+i+1) and that step's out_cache_loc,
      - the batch is restored afterwards, and
      - only the last prepared step's map is live when the chain returns.
    """
    try:
        from sglang.srt.hardware_backend.cpu_kunpeng.attention.kunpeng_multi_step_draft_backend import (
            KunpengCpuMultiStepDraftBackend,
        )
        from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
            KunpengSwapManager,
        )
    except Exception:
        print("  [skip] draft backend / swap manager not importable")
        return

    from types import SimpleNamespace

    num_steps = 3
    page_size = 64
    bs = 2
    base = torch.tensor([100, 200], dtype=torch.int64)
    # One slot per (step, sequence). Each step sits on a DIFFERENT DDR page AND
    # at a DISTINCT offset inside it, so a wrong step's loc is detectable even
    # after compaction (page ids compact to 0..N-1, so two steps on distinct
    # pages could otherwise still land on the same HBM slot).
    pool = torch.tensor(
        [
            [3, 5],  # step 0 -> DDR page 0, offsets 3/5
            [page_size + 7, page_size + 9],  # step 1 -> page 1, offsets 7/9
            [2 * page_size + 11, 2 * page_size + 13],  # step 2 -> page 2, 11/13
        ],
        dtype=torch.int64,
    )

    mgr = object.__new__(KunpengSwapManager)
    mgr.enable_swap_index_k_in = True
    mgr.enable_swap_index_k_blockwise = True
    mgr._idle_forward = False
    mgr._ensure_index_k_state()

    seen = []

    def make_backend(step):
        backend = SimpleNamespace()

        def init_forward_metadata(fb):
            # Mirror what KunpengCpuBackend._init_index_k_blockwise_map does:
            # derive the step's DDR page set from the loc it is handed and
            # publish it to the singleton.
            loc = fb.out_cache_loc
            blocks = torch.unique(loc // page_size).to(torch.int32)
            ddr_to_hbw = torch.full(
                (int(blocks.max()) + 1,), -1, dtype=torch.int32
            )
            ddr_to_hbw[blocks] = torch.arange(
                blocks.shape[0], dtype=torch.int32
            )
            mgr.set_index_k_blockwise_map(
                blocks,
                torch.arange(blocks.shape[0], dtype=torch.int32),
                ddr_to_hbw,
                page_size,
            )
            mgr.set_index_k_blockwise_cache_loc(
                mgr.remap_index_k_slots(loc.to(torch.int64))
            )
            seen.append(
                (
                    step,
                    fb.seq_lens.clone(),
                    loc.clone(),
                )
            )

        backend.init_forward_metadata = init_forward_metadata
        return backend

    wrapper = object.__new__(KunpengCpuMultiStepDraftBackend)
    wrapper.topk = 1
    wrapper.speculative_num_steps = num_steps
    wrapper.model_runner = SimpleNamespace()
    wrapper.attn_backends = [make_backend(i) for i in range(num_steps - 1)]

    fb = SimpleNamespace(
        input_ids=torch.zeros(bs, dtype=torch.int64),
        out_cache_loc=pool,
        seq_lens=base,
        seq_lens_cpu=base,
        req_pool_indices=torch.arange(bs),
        positions=base.clone(),
        batch_size=bs,
        seq_lens_sum=int(base.sum()),
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        global_num_tokens_cpu=None,  # no mlp sync -> no padding pass
        spec_info=None,
    )

    # --- chain entry: snapshot only, no step metadata yet.
    wrapper.init_forward_metadata(fb)
    assert seen == [], f"init_forward_metadata must not build step metadata: {seen}"
    assert not mgr.index_k_blockwise_active(), (
        "no step has run yet, so no block-wise map may be live"
    )

    # --- per-step: each step publishes its own map right before its forward.
    step_locs = [pool[i] for i in range(num_steps - 1)]
    for step in range(num_steps - 1):
        # draft_forward assigns the step's loc / backend before preparing.
        fb.out_cache_loc = step_locs[step]
        fb.attn_backend = wrapper.attn_backends[step]
        wrapper.prepare_step_metadata(step, fb)

        seen_step, seq_lens_at_init, loc_at_init = seen[-1]
        assert seen_step == step, (seen_step, step)
        # Step i's context is seq_lens + i + 1.
        assert seq_lens_at_init.tolist() == (base + step + 1).tolist(), (
            f"step {step} metadata built for {seq_lens_at_init.tolist()}, "
            f"expected {(base + step + 1).tolist()}"
        )
        assert loc_at_init.tolist() == step_locs[step].tolist(), (
            f"step {step} metadata built from loc {loc_at_init.tolist()}, "
            f"expected {step_locs[step].tolist()}"
        )
        # The singleton must now hold THIS step's map, not an earlier one.
        assert mgr.index_k_blockwise_active()
        expect_blocks = torch.unique(step_locs[step] // page_size).to(torch.int32)
        assert mgr._index_k_blockwise_ddr_block_ids.tolist() == expect_blocks.tolist()
        expect_write = mgr.remap_index_k_slots(step_locs[step].to(torch.int64))
        assert (
            mgr.get_index_k_hbm_write_loc(step_locs[step]).tolist()
            == expect_write.tolist()
        )
        # Invariant: this step's new-token pages must all resolve to a real
        # HBM slot. A -1 here means the store kernel silently skips the row,
        # so the step's index-K never reaches the mirror.
        write_loc = mgr.get_index_k_hbm_write_loc(step_locs[step])
        assert bool((write_loc >= 0).all()), (
            f"step {step}: write loc {write_loc.tolist()} has -1 entries -- "
            f"the live map {mgr._index_k_blockwise_ddr_block_ids.tolist()} "
            f"does not cover this step's pages {expect_blocks.tolist()}"
        )

        # The batch is restored to its real state for the next step.
        assert fb.out_cache_loc.tolist() == step_locs[step].tolist()
        assert fb.seq_lens.tolist() == base.tolist(), (
            f"step {step} left seq_lens at {fb.seq_lens.tolist()}, "
            f"expected the chain base {base.tolist()}"
        )
        assert fb.seq_lens_cpu.tolist() == base.tolist()

    assert len(seen) == num_steps - 1, seen

    # --- the map live when the chain returns is the LAST prepared step's.
    last_loc = step_locs[-1]
    assert mgr.get_index_k_hbm_write_loc(last_loc).tolist() == (
        mgr.remap_index_k_slots(last_loc.to(torch.int64)).tolist()
    )
    # ...and NOT step 0's map (the bug: the last init won while step 0's map
    # was the one every earlier step needed). The page sets here are distinct
    # by construction, so this is a real witness, not a coincidence.
    assert mgr._index_k_blockwise_ddr_block_ids.tolist() != (
        torch.unique(step_locs[0] // page_size).to(torch.int32).tolist()
    ), "the singleton still holds step 0's map after the chain"

    # --- preparing an EARLIER step again re-publishes THAT step (not a no-op),
    # so a chain that revisits a step never inherits a later step's map.
    fb.out_cache_loc = step_locs[0]
    wrapper.prepare_step_metadata(0, fb)
    assert seen[-1][0] == 0
    assert seen[-1][1].tolist() == (base + 1).tolist()
    assert mgr._index_k_blockwise_ddr_block_ids.tolist() == (
        torch.unique(step_locs[0] // page_size).to(torch.int32).tolist()
    )

    # --- reproduce the OLD (buggy) ordering to prove the defect is real:
    # build EVERY step's metadata up front, the way the removed eager
    # `_init_step_backends` did, then let step 0 forward. The singleton keeps
    # the LAST step's map and the LAST step's write loc, so step 0 writes its
    # index-K to the LAST step's HBM slots -- the mirror rows the scorer reads
    # for step 0 stay stale, and step 0's own slots are never written.
    #
    # First pin down step 0's CORRECT write loc under the fixed ordering.
    mgr.reset_index_k_blockwise_map()
    fb.out_cache_loc = step_locs[0]
    wrapper.prepare_step_metadata(0, fb)
    step0_correct = mgr.get_index_k_hbm_write_loc(step_locs[0]).clone()
    assert bool((step0_correct >= 0).all())
    # Now the old up-front ordering: step 0's forward would consume the LAST
    # step's map / write loc instead.
    mgr.reset_index_k_blockwise_map()
    for s in range(num_steps - 1):
        fb.out_cache_loc = step_locs[s]
        wrapper.attn_backends[s].init_forward_metadata(fb)
    fb.out_cache_loc = step_locs[0]
    stale_write = mgr.get_index_k_hbm_write_loc(step_locs[0])
    assert stale_write.tolist() != step0_correct.tolist(), (
        "expected the up-front ordering to hand step 0 a WRONG write loc; got "
        f"{stale_write.tolist()} == step 0's own {step0_correct.tolist()} -- "
        "the reproduction no longer holds, so this test no longer guards the "
        "ordering contract"
    )
    # ...whereas preparing step 0 right before its forward is correct again.
    wrapper.prepare_step_metadata(0, fb)
    fixed_write = mgr.get_index_k_hbm_write_loc(step_locs[0])
    assert bool((fixed_write >= 0).all()), (
        f"step 0's write loc still has -1 rows: {fixed_write.tolist()}"
    )
    assert fixed_write.tolist() == step0_correct.tolist()

    mgr.reset_index_k_blockwise_map()
    assert not mgr.index_k_blockwise_active()


def test_index_k_blockwise_empty_page_set_is_a_no_op():
    """An empty index-K page set must skip the map, not crash on max().

    A DP padding mirror / an all-(-1) out_cache_loc step has nothing to score
    and nothing to write, so block-wise swap must be skipped for that step.
    `unique_blocks.max()` raises on an empty tensor, and a published empty map
    would make `index_k_blockwise_active()` claim block-wise is on while the
    remap table is empty.
    """
    try:
        from sglang.srt.hardware_backend.cpu_kunpeng.attention.kunpeng_cpu_backend import (
            KunpengCpuBackend,
        )
    except Exception:
        print("  [skip] kunpeng backend not importable")
        return

    from types import SimpleNamespace

    page_size = 64
    backend = object.__new__(KunpengCpuBackend)
    mgr = SimpleNamespace()
    mgr.enable_swap_index_k_blockwise = True
    mgr.index_k_blockwise_max_blocks = lambda: 512
    mgr.index_k_blockwise_supported = lambda n: int(n) <= 512
    mgr.index_k_hbm_capacity_pages = lambda ps: 1 << 20
    published = []
    mgr.set_index_k_blockwise_map = lambda *a, **k: published.append(a)
    mgr.set_index_k_blockwise_cache_loc = lambda *a, **k: published.append(a)
    mgr.remap_index_k_slots = lambda loc: loc
    backend.swap_mgr = mgr

    metadata = SimpleNamespace(
        page_size=page_size,
        # All-zero block table of width 0 == "no sequence in this batch".
        indexer_block_table=torch.zeros((2, 0), dtype=torch.int32),
        indexer_block_table_hbm=None,
    )
    # Every new-token slot is -1 (DP padding mirror).
    fb = SimpleNamespace(out_cache_loc=torch.full((4,), -1, dtype=torch.int64))

    backend._init_index_k_blockwise_map(metadata, fb)
    assert published == [], (
        f"an empty page set must not publish a block-wise map: {published}"
    )
    assert metadata.indexer_block_table_hbm is None


def test_skip_topk_chain():
    """Mirror the layer-to-layer skip_topk propagation."""
    assert _HAVE_MODEL_CONFIG
    cfg = _glm53_config()
    carried = None
    last_full = None
    full_count = 0
    for l in range(_GL53_LAYERS):
        skip = dsa_layer_skips_topk(cfg, l)
        if not skip:
            carried = f"topk_L{l}"  # a fresh object
            last_full = carried
            full_count += 1
        else:
            assert carried is last_full, f"layer {l}: shared must reuse carried topk"
        next_skip = dsa_layer_skips_topk(cfg, l + 1)
        if not next_skip:
            carried = None
    assert full_count == 21
    # The MTP layer id (== num_hidden_layers) is out of range -> full.
    assert dsa_layer_skips_topk(cfg, _GL53_LAYERS) is False


# ---------------------------------------------------------------------------
# E. MTP cross-iteration top-k share (IndexTopKShareState)
# ---------------------------------------------------------------------------

try:
    from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState

    _HAVE_TOPK_SHARE = True
except Exception:
    _HAVE_TOPK_SHARE = False


def test_index_topk_share():
    """Carry semantics: enter sets the reuse gate and clears the seed; step 0
    sees None (recompute), update+publish writes the carry back, step>=1
    reads the same object; publish is idempotent; exit clears both; the
    disabled path is a no-op."""
    if not _HAVE_TOPK_SHARE:
        print("  [skip] index_topk_share not importable")
        return
    from types import SimpleNamespace

    spec_info = SimpleNamespace(dsa_topk_indices=None)
    forward_batch = SimpleNamespace(
        spec_info=spec_info, reuse_dsa_topk_indices=False
    )

    with IndexTopKShareState.mtp_iteration(forward_batch, enabled=True) as share:
        assert forward_batch.reuse_dsa_topk_indices is True
        assert share.topk_indices is None  # step 0 has no seed -> recompute
        step0 = torch.tensor([[1, 2, 3]], dtype=torch.int32)
        share.update(step0)
        share.publish()
        assert spec_info.dsa_topk_indices is step0
        # step 1 reads the carried top-k back; republishing is idempotent.
        share1 = IndexTopKShareState.from_mtp_carry(forward_batch)
        assert share1.topk_indices is step0
        share1.update(step0)
        share1.publish()
        assert spec_info.dsa_topk_indices is step0

    assert forward_batch.reuse_dsa_topk_indices is False
    assert spec_info.dsa_topk_indices is None

    # Disabled path is a no-op and does not touch the carry.
    with IndexTopKShareState.mtp_iteration(forward_batch, enabled=False) as share:
        assert share is None
        assert forward_batch.reuse_dsa_topk_indices is False
        assert spec_info.dsa_topk_indices is None


def test_index_topk_share_seed_capture():
    """index_share_for_mtp_iteration seed capture: a draft-extend forward
    (reuse flag OFF) with spec_info.dsa_seed_topk_capture set still
    publishes its top-k (the worker then mines the root-row seed);
    without the flag (regular draft-extend / share disabled) nothing is
    published. from_mtp_carry stays None (the chain has not started)."""
    if not _HAVE_TOPK_SHARE:
        print("  [skip] index_topk_share not importable (seed capture)")
        return
    from types import SimpleNamespace

    block = torch.zeros(2, 3, 4, dtype=torch.int32)  # [bs, nv, topk]

    # Draft-extend round with the seed-capture flag: publish lands in
    # spec_info.dsa_topk_indices even though the reuse gate is off.
    spec_info = SimpleNamespace(
        dsa_topk_indices=None, dsa_seed_topk_capture=torch.empty(0)
    )
    forward_batch = SimpleNamespace(
        spec_info=spec_info, reuse_dsa_topk_indices=False
    )
    share = IndexTopKShareState.from_mtp_carry(forward_batch)
    assert share.topk_indices is None  # chain not started: no carry read
    assert share.enabled is False
    assert share.should_publish is True
    share.update(block)
    share.publish()
    assert spec_info.dsa_topk_indices is block

    # Flag cleared again (worker consumes the seed): publish is a no-op.
    spec_info.dsa_seed_topk_capture = None
    spec_info.dsa_topk_indices = None
    share2 = IndexTopKShareState.from_mtp_carry(forward_batch)
    assert share2.should_publish is False
    share2.update(block)
    share2.publish()
    assert spec_info.dsa_topk_indices is None


# ---------------------------------------------------------------------------
# F. DSA sparse prefill attention + workspace-size contracts
# ---------------------------------------------------------------------------

def _ref_sparse_prefill(q, k, v, indices, query_start_loc, key_start_loc, softmax_scale):
    """fp32 reference: per-query softmax over the listed KV positions.

    indices hold in-sequence positions (-1 padded); the owning sequence's KV
    row is key_start_loc[b] + pos. Attention is per head over the selected
    positions (MHA: v has its own feature dim).
    """
    Tq, H, _ = q.shape
    out = torch.zeros(Tq, H, v.shape[2], dtype=torch.float32)
    for b in range(query_start_loc.numel() - 1):
        q0, q1 = int(query_start_loc[b]), int(query_start_loc[b + 1])
        ks = int(key_start_loc[b])
        for ti in range(q0, q1):
            pos = [int(x) for x in indices[ti] if int(x) >= 0]
            if not pos:
                continue
            rows = torch.tensor(pos, dtype=torch.long)
            krows = k[ks + rows].float()  # [P, H, Dqk]
            logits = torch.einsum("hd,phd->ph", q[ti].float(), krows) * softmax_scale
            probs = torch.softmax(logits, dim=0)  # over positions, per head
            vrows = v[ks + rows].float()  # [P, H, Dv]
            out[ti] = torch.einsum("ph,phd->hd", probs, vrows)
    return out


def test_sparse_prefill_matches_reference():
    """flash_attention_sparse_prefill_kunpeng vs an fp32 reference.

    Two ragged sequences (pure extend + chunked with prefix) and two index
    sets: full selection (== dense causal) and a partial (true sparse)
    subset -- the latter catches "selected the wrong positions" bugs that a
    full selection would hide.

    NOTE: the glm5 absorbed-prefill branch dropped this MHA-form op (prefill
    runs the absorbed MLA sparse path instead), so the case skips when the
    op is absent.
    """
    if _sgl_kernel is None:
        print("  [skip] sgl_kernel not available (sparse prefill)")
        return
    if not hasattr(_sgl_kernel, "flash_attention_sparse_prefill_kunpeng"):
        print("  [skip] flash_attention_sparse_prefill_kunpeng not available")
        return
    rng = random.Random(3)
    H, Dqk, Dv = 2, 8, 4  # Dv != Dqk exercises the MHA v-dim path
    q_lens = [3, 2]
    prefix_lens = [0, 2]
    kv_lens = [p + q for p, q in zip(prefix_lens, q_lens)]
    Tq, Tk = sum(q_lens), sum(kv_lens)
    q = torch.randn(Tq, H, Dqk, dtype=torch.bfloat16) * 0.5
    k = torch.randn(Tk, H, Dqk, dtype=torch.bfloat16) * 0.5
    v = torch.randn(Tk, H, Dv, dtype=torch.bfloat16) * 0.5
    query_start_loc = torch.tensor([0, q_lens[0], Tq], dtype=torch.int32)
    key_start_loc = torch.tensor([0, kv_lens[0], Tk], dtype=torch.int32)
    softmax_scale = 1.0 / (Dqk**0.5)
    topk = max(kv_lens)

    for mode in ("full", "partial"):
        # Compact valid prefix, -1 padding (the indexer output contract).
        indices = torch.full((Tq, topk), -1, dtype=torch.int32)
        for b in range(len(q_lens)):
            for r in range(q_lens[b]):
                ti = int(query_start_loc[b]) + r
                k_end = prefix_lens[b] + r + 1  # visible positions [0, k_end)
                if mode == "full":
                    sel = list(range(k_end))
                else:
                    n = min(k_end, max(1, topk // 2))
                    sel = sorted(rng.sample(range(k_end), n))
                indices[ti, : len(sel)] = torch.tensor(sel, dtype=torch.int32)

        out = torch.empty(Tq, H, Dv, dtype=torch.bfloat16)
        ws_bytes = int(_sgl_kernel.flash_attention_sparse_prefill_workspace_size_kunpeng(Dv))
        workspace = torch.empty(ws_bytes, dtype=torch.uint8)
        _sgl_kernel.flash_attention_sparse_prefill_kunpeng(
            q, k, v, indices, None, out, None, workspace, True, softmax_scale,
            query_start_loc, key_start_loc, None,
        )
        ref = _ref_sparse_prefill(
            q, k, v, indices, query_start_loc, key_start_loc, softmax_scale
        )
        diff = (out.float() - ref).abs().max().item()
        assert torch.allclose(out.float(), ref, atol=2e-2, rtol=2e-2), (
            f"sparse prefill mismatch ({mode}): max|diff|={diff}"
        )


def test_workspace_helpers():
    """Workspace-size helpers must match their documented byte contracts.

    The paged_mqa_logits_topk helper is checked against its kutacc.h
    contract: n_threads * max_k_end * 8 bytes of per-thread (fp32 score,
    int id) pairs plus the staged split-KV top-k selection metadata,
    which is nonzero even for a 1-row window, grows with the served row
    window and clamps at n_threads (kTokenBalance calls ignore it). The
    MHA sparse prefill helper is only checked when its operator exists
    (absent on the glm5 absorbed-prefill branch).
    """
    if _sgl_kernel is None:
        print("  [skip] sgl_kernel not available (workspace helpers)")
        return
    n = int(torch.ops.sgl_kernel.get_flash_attention_thread_num())
    assert n > 0
    for max_k_end in (1, 1234):
        base = n * max_k_end * 8  # per-thread (fp32 score, int id) pairs
        assert int(
            _sgl_kernel.get_paged_mqa_logits_topk_workspace_size(max_k_end, 1)
        ) > base
        assert (
            _sgl_kernel.get_paged_mqa_logits_topk_workspace_size(max_k_end, min(2, n))
            >= _sgl_kernel.get_paged_mqa_logits_topk_workspace_size(max_k_end, 1)
        )
        assert (
            _sgl_kernel.get_paged_mqa_logits_topk_workspace_size(max_k_end, n)
            == _sgl_kernel.get_paged_mqa_logits_topk_workspace_size(max_k_end, 3 * n)
        )
    if not hasattr(_sgl_kernel, "flash_attention_sparse_prefill_workspace_size_kunpeng"):
        print("  [skip] sparse-prefill workspace helper not available")
        return
    for dv in (1, 4, 128):
        # one fp32 accumulator row per worker thread, 64-byte aligned
        row = (dv * 4 + 63) // 64 * 64
        assert int(_sgl_kernel.flash_attention_sparse_prefill_workspace_size_kunpeng(dv)) == row * n


# ---------------------------------------------------------------------------
# H. fused MTP primitives (dsa_topk_slots [B, nv, topk] mapping,
#    pad_q_left fill semantics)
# ---------------------------------------------------------------------------


def test_dsa_topk_slots_mtp():
    """dsa_topk_slots_kunpeng with [B_full, nv, topk] indices (MTP): per-row
    slot mapping with -1 tail compaction and per-sequence MAX valid
    topk_length; row_start selects this rank's sequence blocks. Slots come
    straight from req_to_token (no remap)."""
    if _sgl_kernel is None:
        print("  [skip] sgl_kernel not available (dsa_topk_slots MTP)")
        return
    rng = random.Random(9)
    bs_full, nv, topk, C = 4, 3, 5, 8
    seq_lens = [7, 4, 6, 5]
    # req_to_token [R, C]: random distinct slots per request row.
    rtt = torch.randint(1, 1000, (bs_full, C), dtype=torch.int32)
    rpi = torch.arange(bs_full, dtype=torch.int32)
    # Per-row causal windows: row j sees positions [0, seq - nv + j].
    topk_indices = torch.full((bs_full, nv, topk), -1, dtype=torch.int32)
    for b in range(bs_full):
        for j in range(nv):
            k_end = seq_lens[b] - nv + j + 1
            n = min(topk, k_end)
            sel = sorted(rng.sample(range(k_end), n))
            topk_indices[b, j, :n] = torch.tensor(sel, dtype=torch.int32)

    # rank 1 of a 2-way split: its req_pool_indices/seq_lens cover sequences
    # [2:], row_start = 2 selects those blocks in the full [B_full, nv, topk].
    slots = torch.empty((2, nv, topk), dtype=torch.int32)
    topk_length = torch.empty((2,), dtype=torch.int32)
    _sgl_kernel.dsa_topk_slots_kunpeng(
        rtt,
        rpi[2:],
        None,  # no remapped block table
        topk_indices,
        torch.tensor(seq_lens[2:], dtype=torch.int32),
        1,  # page_size (unused without remap)
        2,  # row_start
        slots,
        topk_length,
    )
    for b in range(2):
        best = 0
        for j in range(nv):
            row = []
            for i in range(topk):
                pos = int(topk_indices[2 + b, j, i])
                if pos < 0 or pos >= seq_lens[2 + b]:
                    continue
                row.append(int(rtt[2 + b, pos]))
            assert torch.equal(
                slots[b, j, : len(row)],
                torch.tensor(row, dtype=torch.int32),
            )
            assert torch.equal(
                slots[b, j, len(row) :],
                torch.full((topk - len(row),), -1, dtype=torch.int32),
            )
            best = max(best, len(row))
        assert int(topk_length[b]) == best


def test_dsa_topk_slots_dummy_rows():
    """All-(-1) padding sequences (MTP draft-extend ext==0 blocks) get the
    LC dummy pattern: topk_length clamped to 1 with one valid slot per row,
    rest -1 -- aligned with the sched-side >= 1 clamp (the sched/kernel
    topk_length mismatch is checked and raised on the Python side)."""
    if _sgl_kernel is None:
        print("  [skip] sgl_kernel not available (dsa_topk_slots dummy)")
        return
    bs, nv, topk, C = 3, 2, 4, 8
    seq_lens = [5, 3, 4]
    rtt = torch.randint(1, 1000, (bs, C), dtype=torch.int32)
    rpi = torch.arange(bs, dtype=torch.int32)
    topk_indices = torch.full((bs, nv, topk), -1, dtype=torch.int32)
    # sequence 1 is live; 0/2 are all-(-1) padding blocks.
    topk_indices[1, 0, :2] = torch.tensor([0, 2], dtype=torch.int32)
    topk_indices[1, 1, :3] = torch.tensor([0, 1, 2], dtype=torch.int32)
    slots = torch.empty((bs, nv, topk), dtype=torch.int32)
    topk_length = torch.empty((bs,), dtype=torch.int32)
    _sgl_kernel.dsa_topk_slots_kunpeng(
        rtt,
        rpi,
        None,
        topk_indices,
        torch.tensor(seq_lens, dtype=torch.int32),
        1,  # page_size
        0,  # row_start
        slots,
        topk_length,
    )
    # live sequence: unchanged mapping.
    assert int(topk_length[1]) == 3
    assert int(slots[1, 0, 0]) == int(rtt[1, 0])
    assert int(slots[1, 0, 1]) == int(rtt[1, 2])
    # padding sequences: LC dummy (1 valid slot, rest -1).
    for b in (0, 2):
        assert int(topk_length[b]) == 1
        for j in range(nv):
            assert int(slots[b, j, 0]) == int(rtt[b, 0])
            assert bool((slots[b, j, 1:] == -1).all())


def test_pad_q_left_fill_indices():
    """pad_q_left_mtp_kunpeng fill semantics: the WHOLE dst is filled, then
    the real rows land right-aligned per sequence (int32 indices pad -1;
    bf16 q pads 0)."""
    if _sgl_kernel is None:
        print("  [skip] sgl_kernel not available (pad_q_left fill)")
        return
    ext = torch.tensor([2, 0, 3], dtype=torch.int32)  # bs=3, T=5
    topk = 2
    src = (torch.arange(5 * topk, dtype=torch.int32) - 100).view(5, topk)
    dst = torch.empty(3, 3, topk, dtype=torch.int32)
    _sgl_kernel.pad_q_left_mtp_kunpeng(src, ext, dst, -1)
    ref = torch.full((3, 3, topk), -1, dtype=torch.int32)
    ref[0, 1:] = src[0:2]
    ref[2] = src[2:5]
    assert torch.equal(dst, ref)

    # bf16 3D path with fill 0 (the q pad default).
    q = torch.randn(5, 2, 3, dtype=torch.bfloat16)
    q_dst = torch.empty(3, 3, 2, 3, dtype=torch.bfloat16)
    _sgl_kernel.pad_q_left_mtp_kunpeng(q, ext, q_dst, 0)
    assert torch.equal(q_dst[0, 1:], q[0:2])
    assert torch.equal(q_dst[2], q[2:5])
    assert torch.equal(q_dst[0, 0], torch.zeros(2, 3, dtype=torch.bfloat16))
    assert torch.equal(q_dst[1], torch.zeros(3, 2, 3, dtype=torch.bfloat16))


def test_pad_q_left_extra_src_rows():
    """pad_q_left_mtp_kunpeng tolerates src rows > sum(ext): only the
    leading sum(ext) rows are copied, the trailing rows are ignored
    (mtp_kernels_kunpeng.cpp contract -- "T >= sum(ext_lens) ... only the
    leading sum(ext_lens) rows are copied"). The indexer's draft-extend
    reshape relies on this: it feeds the FULL padded [T, topk] output
    (whose tail rows the scorer left unwritten) without any slicing."""
    if _sgl_kernel is None:
        print("  [skip] sgl_kernel not available (pad_q_left extra rows)")
        return
    ext = torch.tensor([2, 0, 3], dtype=torch.int32)  # sum = 5 live rows
    topk = 2
    live = (torch.arange(5 * topk, dtype=torch.int32) - 100).view(5, topk)
    # 2 garbage tail rows (sentinel -999 would poison the output if read).
    src = torch.cat(
        [live, torch.full((2, topk), -999, dtype=torch.int32)], dim=0
    )
    dst = torch.empty(3, 3, topk, dtype=torch.int32)
    _sgl_kernel.pad_q_left_mtp_kunpeng(src, ext, dst, -1)
    ref = torch.full((3, 3, topk), -1, dtype=torch.int32)
    ref[0, 1:] = live[0:2]
    ref[2] = live[2:5]
    assert torch.equal(dst, ref)

    # bf16 path with fill 0 (the q left-pad form: full padded rows in).
    q_live = torch.randn(5, 2, 3, dtype=torch.bfloat16)
    q_src = torch.cat([q_live, torch.randn(2, 2, 3, dtype=torch.bfloat16)], dim=0)
    q_dst = torch.empty(3, 3, 2, 3, dtype=torch.bfloat16)
    _sgl_kernel.pad_q_left_mtp_kunpeng(q_src, ext, q_dst, 0)
    assert torch.equal(q_dst[0, 1:], q_live[0:2])
    assert torch.equal(q_dst[2], q_live[2:5])
    assert torch.equal(q_dst[0, 0], torch.zeros(2, 3, dtype=torch.bfloat16))


def test_scorer_partial_rows():
    """The scorer natively handles sum(cur_lens) < T: it scores only the
    first sum(cur_lens) rows -- the draft-extend contract (the live rows
    sit at the front of the flat stream; the trailing mlp-pad rows stay
    unwritten and are never read). The leading live rows must match an
    equivalent compact call (T' == sum(cur_lens)) element-wise; the tail
    rows keep the -1 prefill (nobody reads them)."""
    rng = random.Random(3)
    for _ in range(8):
        n_seq = rng.randint(1, 3)
        cur_list = [rng.randint(1, 3) for _ in range(n_seq)]
        live = sum(cur_list)
        pad_rows = rng.randint(0, 5)
        delta = [rng.randint(0, 3) for _ in range(n_seq)]
        n_heads = rng.choice([1, 2])
        head_dim = rng.choice([2, 4])
        block_size = rng.choice([1, 2, 4])
        topk = rng.choice([1, 3, 8])
        (q, kv, weight, bt, sl, cl, _, _, _) = _make_case(
            rng, n_heads, head_dim, block_size, topk, n_seq, cur_list, delta
        )
        assert q.shape[0] == live
        # Full call: append pad rows to q/weight (garbage the scorer must
        # not score -- the values differ from any live row's result).
        q_full = torch.cat(
            [q, torch.randn(pad_rows, n_heads, head_dim, dtype=torch.bfloat16) * 0.5],
            dim=0,
        )
        w_full = torch.cat(
            [weight, torch.randn(pad_rows, n_heads, dtype=torch.bfloat16) * 0.5],
            dim=0,
        )
        out_full = paged_mqa_logits_topk_cpu(q_full, kv, w_full, bt, sl, cl, topk)
        out_live = paged_mqa_logits_topk_cpu(q, kv, weight, bt, sl, cl, topk)
        assert out_full.shape[0] == live + pad_rows
        assert torch.equal(out_full[:live], out_live)
        assert bool((out_full[live:] == -1).all())


def test_should_run_indexer_mtp_reuse():
    """should_run_indexer mtp reuse matrix (index_share_for_mtp_iteration,
    topk == 1): during a draft round with the carry enabled, the NextN
    layer reuses the carried top-k instead of re-scoring; with sharing off
    (or no carry / no prev) it rescores. Shared layers always reuse."""
    if not _HAVE_MLA_KUNPENG:
        print("  [skip] forward_mla_kunpeng not importable (mtp reuse matrix)")
        return
    prev = torch.zeros(2, 3, dtype=torch.int32)  # any non-None tensor

    def call(is_nextn, skip_topk, prev_topk, reuse):
        self = SimpleNamespace(is_nextn=is_nextn, skip_topk=skip_topk)
        return DeepseekMLAKunpengForwardMixin.should_run_indexer(
            self, prev_topk, reuse_dsa_topk_indices=reuse
        )

    # NextN layer (skip_topk=False, own weights):
    assert call(True, False, prev, True) is False   # reuse the carried top-k
    assert call(True, False, prev, False) is True   # sharing off: rescore
    assert call(True, False, None, True) is True    # no seed yet: rescore
    assert call(True, False, None, False) is True
    # Shared layer (skip_topk=True, no indexer weights): always reuse.
    assert call(False, True, prev, True) is False
    assert call(False, True, prev, False) is False
    assert call(False, True, None, False) is False
    # Normal full layer (skip_topk=False): always runs.
    assert call(False, False, None, False) is True
    assert call(False, False, prev, False) is True


def test_should_publish_mtp_topk():
    """should_publish_mtp_topk (the core return clause): the NextN layer
    must return its top-k for the index_share_for_mtp_iteration carry
    when (a) a draft chain step runs (decode + reuse flag) or (b) a
    draft-extend forward carries the seed-capture flag. Everything else
    (verify / target decode / draft-extend without the flag / non-NextN
    layers) keeps the plain (output, None) return."""
    if not _HAVE_MLA_KUNPENG:
        print("  [skip] forward_mla_kunpeng not importable (publish matrix)")
        return
    from types import SimpleNamespace

    try:
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
    except Exception:
        print("  [skip] ForwardMode not importable (publish matrix)")
        return

    def call(is_nextn, mode, reuse=False, seed_capture=None):
        self = SimpleNamespace(is_nextn=is_nextn)
        spec_info = SimpleNamespace(dsa_seed_topk_capture=seed_capture)
        forward_batch = SimpleNamespace(
            forward_mode=mode,
            reuse_dsa_topk_indices=reuse,
            spec_info=spec_info,
        )
        return DeepseekMLAKunpengForwardMixin.should_publish_mtp_topk(
            self, forward_batch
        )

    # NextN draft chain step (decode + reuse flag): publish.
    assert call(True, ForwardMode.DECODE, reuse=True) is True
    # NextN step without the carry gate (share disabled / verify):
    assert call(True, ForwardMode.DECODE, reuse=False) is False
    assert call(True, ForwardMode.TARGET_VERIFY, reuse=True) is False
    # NextN draft-extend: publish only with the seed-capture flag.
    assert (
        call(True, ForwardMode.DRAFT_EXTEND, seed_capture=torch.empty(0))
        is True
    )
    assert call(True, ForwardMode.DRAFT_EXTEND) is False
    # Non-NextN layers (target model): never.
    assert call(False, ForwardMode.DECODE, reuse=True) is False
    assert (
        call(False, ForwardMode.DRAFT_EXTEND, seed_capture=torch.empty(0))
        is False
    )


def test_indexer_input_validation():
    """Indexer.forward_cpu input contracts (bug fix: the 920F fused
    add+rmsnorm+int8-quant path used to hand (int8, scale) tuples to the
    indexer, whose raw int8 codes were silently cast to bf16 -- garbage,
    since the per-row scale carries the magnitude). Contracts:
    - x must be an unquantized bf16 tensor (bf16 bgemm projections
      weights_proj / wk); quantized tuples raise, non-bf16 raises.
    - q_lora must be the quantized (int8, scale) tuple from
      q_a_layernorm(quantize=True) -- wq_b is an int8 IGEMM; a plain
      tensor (the old re-layernorm bf16 form) raises."""
    if not _HAVE_INDEXER_INPUT:
        print("  [skip] nsa_indexer not importable (input validation)")
        return
    x = torch.randn(4, 8, dtype=torch.bfloat16)
    q_int8 = torch.zeros(4, 16, dtype=torch.int8)
    q_scale = torch.ones(4, dtype=torch.float32)
    q_lora = (q_int8, q_scale)

    # Valid inputs pass through unchanged (no cast, no dequant).
    x2, q2 = _validate_cpu_indexer_input(x, q_lora)
    assert x2 is x and q2[0] is q_int8 and q2[1] is q_scale

    # x: non-bf16 raises (no silent .to(bf16)).
    try:
        _validate_cpu_indexer_input(torch.randn(4, 8), q_lora)
    except AssertionError:
        pass
    else:
        raise AssertionError("non-bf16 x must raise")

    # x: quantized tuples (2-tuple from the 920F fused path; 3-tuple like
    # the aiter (fp8, scale, bf16) form) raise with a clear message.
    xq = torch.zeros(4, 8, dtype=torch.int8)
    xs = torch.ones(4, dtype=torch.float32)
    for bad_x in ((xq, xs), (xq, xs, x)):
        try:
            _validate_cpu_indexer_input(bad_x, q_lora)
        except TypeError as e:
            assert "unquantized" in str(e)
        else:
            raise AssertionError("quantized x tuple must raise TypeError")

    # q_lora: a plain tensor (the old second-layernorm bf16 form) raises.
    try:
        _validate_cpu_indexer_input(
            x, torch.randn(4, 16, dtype=torch.bfloat16)
        )
    except AssertionError as e:
        assert "q_lora" in str(e)
    else:
        raise AssertionError("non-tuple q_lora must raise")

    # q_lora: malformed tuples (missing scale; wrong dtype) raise.
    for bad_q in ((q_int8,), (x, q_scale)):
        try:
            _validate_cpu_indexer_input(x, bad_q)
        except AssertionError as e:
            assert "q_lora" in str(e)
        else:
            raise AssertionError("malformed q_lora tuple must raise")


# ---------------------------------------------------------------------------
# K. indexer attn-TP weight split (wk / weights_proj RowParallel K-split +
#    SHM allreduce; wq_b ColumnParallel N-split + batched allgather)
# ---------------------------------------------------------------------------


def test_tp_split_k_shard_partial_sum():
    """RowParallel (K-split) math for wk / weights_proj: the sum of the
    per-rank partial GEMMs over disjoint K-shards of x equals the full GEMM
    -- the SHM allreduce performs exactly this sum (fp32 accumulation, see
    comm/allreduce.cpp). fp32 checks the identity tightly; bf16 checks the
    realistic rounding budget (one bf16 partial per rank + fp32 reduce)."""
    torch.manual_seed(2026)
    tp, hidden, out, T = 4, 64, 16, 6
    shard = hidden // tp
    x32 = torch.randn(T, hidden, dtype=torch.float32)
    w32 = torch.randn(out, hidden, dtype=torch.float32)

    partials = [
        torch.matmul(x32[:, r * shard : (r + 1) * shard], w32[:, r * shard : (r + 1) * shard].t())
        for r in range(tp)
    ]
    reduced = torch.stack(partials).sum(dim=0)
    assert torch.allclose(reduced, torch.matmul(x32, w32.t()), atol=1e-4), (
        "fp32 K-shard partial sum must equal the full GEMM"
    )

    xb = x32.to(torch.bfloat16)
    wb = w32.to(torch.bfloat16)
    partials_b = [
        torch.matmul(
            xb[:, r * shard : (r + 1) * shard].contiguous(),
            wb[:, r * shard : (r + 1) * shard].t().contiguous(),
        )
        for r in range(tp)
    ]
    reduced_b = torch.stack(partials_b).sum(dim=0, dtype=torch.float32).to(torch.bfloat16)
    full_b = torch.matmul(xb, wb.t())
    torch.testing.assert_close(
        reduced_b.float(), full_b.float(), rtol=2e-2, atol=2e-2
    )


def test_tp_split_n_shard_head_stitch():
    """ColumnParallel (N-split) math for wq_b: head-aligned column shards
    concatenated in rank order (the batched allgather semantics, dim=-1)
    rebuild the full [T, H*D] output with the head order preserved --
    rank r owns heads [r*H/tp, (r+1)*H/tp), so the stitch needs no
    permute and q.view(T, H, D) lands on the right heads."""
    torch.manual_seed(2027)
    tp, n_heads, head_dim, q_lora_rank, T = 4, 8, 16, 32, 6
    out = n_heads * head_dim
    n_shard = out // tp
    heads_per_rank = n_heads // tp
    assert n_shard == heads_per_rank * head_dim, "shard must be head-aligned"

    xq = torch.randn(T, q_lora_rank, dtype=torch.float32)
    wq = torch.randn(out, q_lora_rank, dtype=torch.float32)

    shards = [
        torch.matmul(xq, wq[r * n_shard : (r + 1) * n_shard].t())
        for r in range(tp)
    ]
    q = torch.cat(shards, dim=-1)
    full = torch.matmul(xq, wq.t())
    assert torch.allclose(q, full, atol=1e-4), (
        "N-shard column stitch must equal the full GEMM"
    )

    q3 = q.view(T, n_heads, head_dim)
    full3 = full.view(T, n_heads, head_dim)
    for r in range(tp):
        h0 = r * heads_per_rank
        local = shards[r].view(T, heads_per_rank, head_dim)
        assert torch.allclose(local, full3[:, h0 : h0 + heads_per_rank], atol=1e-4), (
            f"rank {r} shard must own heads [{h0}, {h0 + heads_per_rank})"
        )
    assert torch.allclose(q3, full3, atol=1e-4)


def test_tp_split_shard_bounds():
    """Shard-boundary invariants shared with Indexer.__init__ (GLM-5.3
    dims): the K-shards tile hidden_size exactly (no gap, no overlap) and
    the wq_b N-shard keeps whole heads (shard columns % head_dim == 0),
    for both attn-TP deployment sizes."""
    hidden_size, n_heads, head_dim = 6144, 32, 128
    for tp in (1, 8, 16):
        assert hidden_size % tp == 0
        assert n_heads % tp == 0
        k_shard = hidden_size // tp
        starts = [r * k_shard for r in range(tp)]
        ends = [s + k_shard for s in starts]
        assert starts[0] == 0 and ends[-1] == hidden_size
        assert all(ends[i] == starts[i + 1] for i in range(tp - 1))
        n_shard = (n_heads * head_dim) // tp
        assert n_shard % head_dim == 0
        assert n_shard == (n_heads // tp) * head_dim


def test_tp_split_linear_shapes():
    """The sharded projections hold the expected per-rank weight shapes
    when constructed with explicit attn-TP rank/size (o_proj / q_b_proj
    style -- the default tensor-parallel rank lookup is bypassed, so no
    parallel_state initialization is needed)."""
    if not _HAVE_LINEAR:
        print("  [skip] sglang.srt.layers.linear not importable (tp split shapes)")
        return

    hidden_size, n_heads, head_dim, q_lora_rank = 6144, 32, 128, 512
    tp, rank = 16, 3
    k_shard = hidden_size // tp
    n_shard = (n_heads * head_dim) // tp

    wk = RowParallelLinear(
        hidden_size,
        head_dim,
        bias=False,
        params_dtype=torch.bfloat16,
        prefix="test.indexer.wk",
        tp_rank=rank,
        tp_size=tp,
    )
    assert tuple(wk.weight.shape) == (head_dim, k_shard), (
        f"RowParallel wk shard must be [{head_dim}, {k_shard}], got {tuple(wk.weight.shape)}"
    )

    wproj = RowParallelLinear(
        hidden_size,
        n_heads,
        bias=False,
        params_dtype=torch.bfloat16,
        prefix="test.indexer.weights_proj",
        tp_rank=rank,
        tp_size=tp,
    )
    assert tuple(wproj.weight.shape) == (n_heads, k_shard), (
        f"RowParallel weights_proj shard must be [{n_heads}, {k_shard}], "
        f"got {tuple(wproj.weight.shape)}"
    )

    wqb = ColumnParallelLinear(
        q_lora_rank,
        n_heads * head_dim,
        bias=False,
        params_dtype=torch.bfloat16,
        prefix="test.indexer.wq_b",
        tp_rank=rank,
        tp_size=tp,
    )
    assert tuple(wqb.weight.shape) == (n_shard, q_lora_rank), (
        f"ColumnParallel wq_b shard must be [{n_shard}, {q_lora_rank}], "
        f"got {tuple(wqb.weight.shape)}"
    )


def test_tp_split_bf16_gemm_shard():
    """The _bf16_linear_kunpeng op chain accepts the K-sharded inputs
    (x_shard [T, hidden/tp] x W_shard [out, hidden/tp]) that the tp-split
    forward_cpu branch feeds it, and the partial output matches the fp32
    reference. Runs only where the compiled sgl_kernel is available."""
    if _sgl_kernel is None:
        print("  [skip] sgl_kernel not available (bf16 gemm shard)")
        return
    try:
        from sglang.srt.layers.attention.nsa.nsa_indexer import (
            _bf16_linear_kunpeng,
        )
    except Exception:
        print("  [skip] nsa_indexer not importable (bf16 gemm shard)")
        return

    torch.manual_seed(2028)
    tp, hidden, out, T = 4, 128, 16, 8
    shard = hidden // tp
    x = torch.randn(T, hidden, dtype=torch.bfloat16)
    w = torch.randn(out, hidden, dtype=torch.bfloat16)

    partial = _bf16_linear_kunpeng(
        x[:, :shard].contiguous(), w[:, :shard].contiguous()
    )
    assert partial.shape == (T, out) and partial.dtype == torch.bfloat16

    ref = torch.matmul(x[:, :shard].float(), w[:, :shard].float().t())
    torch.testing.assert_close(partial.float(), ref, rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------
# L. score TP split (kutacc row window) + R3 draft-extend pre-pad
# ---------------------------------------------------------------------------

def test_score_tp_split_window_equivalence():
    """TP-sharded scoring windows: for random inputs, a full-stream call
    and a set of disjoint row windows that tile the stream produce
    element-for-element identical rows (the cross-rank sharding contract:
    rows outside a window are neither read nor written). Covers both
    scheduling modes (kTokenBalance / kSplitKV) x both output coordinates,
    and row_start > 0 x kSplitKV -- the workspace per-row slot must be
    indexed by the LOCAL row (the kutacc regression this deployment shape
    exercises)."""
    if _sgl_kernel is None:
        print("  [skip] sgl_kernel not available (fused comparison)")
        return
    rng = random.Random(11)
    for mode in (0, 1):
        for coord in (OUTPUT_COORD_SLOT, OUTPUT_COORD_POSITION):
            for cfg, q, kv, weight, bt, sl, cl, tk in _iter_random_kutacc_cases(
                seed=23, limit=12
            ):
                full = _run_kutacc_topk(
                    q, kv, weight, bt, sl, cl, tk, coord, mode=mode
                )
                T = q.shape[0]
                # Tile the row stream with random disjoint windows.
                bounds = [0]
                while bounds[-1] < T:
                    step = rng.randint(1, max(1, T // 2))
                    bounds.append(min(bounds[-1] + step, T))
                for r0, r1 in zip(bounds[:-1], bounds[1:]):
                    win = _run_kutacc_topk(
                        q, kv, weight, bt, sl, cl, tk, coord,
                        mode=mode, row_start=r0, row_rows=r1 - r0,
                    )
                    assert win[r0:r1].tolist() == full[r0:r1].tolist(), (
                        f"window [{r0},{r1}) mismatch (mode={mode}, "
                        f"coord={coord}) cfg={cfg}: {win[r0:r1]} vs "
                        f"{full[r0:r1]}"
                    )


def test_fill_mtp_pad_prefix():
    """fill_mtp_pad_prefix_kunpeng: each [n, ...] block's LEADING
    n - ext[b] rows are overwritten with fill_value; the right-aligned
    live rows are untouched. Covers ext=0 (all-pad block), ext=n (no pad)
    and ragged mixes, on 2D-style [bs, n, topk] blocks."""
    if _sgl_kernel is None:
        print("  [skip] sgl_kernel not available (fused comparison)")
        return
    bs, nv, topk = 5, 4, 3
    for ext in ([0, 4, 1, 3, 4], [4, 4, 4, 4, 4], [0, 0, 2, 0, 0]):
        dst = torch.arange(bs * nv * topk, dtype=torch.int32).view(bs, nv, topk)
        before = dst.clone()
        ext_t = torch.tensor(ext, dtype=torch.int32)
        _sgl_kernel.fill_mtp_pad_prefix_kunpeng(dst, ext_t, -1)
        for b in range(bs):
            pad = nv - ext[b]
            for j in range(nv):
                row = dst[b, j]
                if j < pad:
                    assert torch.equal(
                        row, torch.full((topk,), -1, dtype=torch.int32)
                    ), f"pad row ({b},{j}) not filled: {row}"
                else:
                    assert torch.equal(row, before[b, j]), (
                        f"live row ({b},{j}) was modified: {row} vs "
                        f"{before[b, j]}"
                    )


def test_score_r3_draft_extend_equivalence():
    """R3 draft-extend pre-pad scoring: the (bs, nv) block layout with
    uniform cur_lens = nv scores the live (right-aligned) rows
    element-for-element identically to the legacy ragged layout
    (cur_lens = ext), and the pad rows come out all -1 after
    fill_mtp_pad_prefix. This fixes the R3 math: pos = nv - ext[b] + j
    => k_end = seq - nv + pos + 1 == seq - ext[b] + j + 1."""
    if _sgl_kernel is None:
        print("  [skip] sgl_kernel not available (fused comparison)")
        return
    rng = random.Random(31)
    for trial in range(10):
        bs = rng.randint(1, 4)
        nv = rng.choice([2, 3, 4])
        # Ragged accepted-token counts; keep at least one live row (the
        # DP all-zero mirror takes the dense fallback, out of scope here).
        ext = [rng.randint(0, nv) for _ in range(bs)]
        if sum(ext) == 0:
            ext[rng.randrange(bs)] = rng.randint(1, nv)
        prefix = [rng.randint(0, 6) for _ in range(bs)]
        H, D, block, topk = 2, 4, 2, 3

        # Baseline: the ragged layout (cur_lens = ext) -- the historical
        # draft-extend scoring shape.
        q_r, kv, w_r, bt, sl, cl_r, tk, _, _ = _make_case(
            rng, H, D, block, topk, bs, ext, prefix
        )
        base = _run_kutacc_topk(
            q_r, kv, w_r, bt, sl, cl_r, tk, OUTPUT_COORD_POSITION, mode=1
        )
        # Right-align the ragged rows into the (bs, nv) block layout with
        # -1 pad rows (the legacy pad_q_left output contract).
        ref = torch.full((bs, nv, topk), -1, dtype=torch.int32)
        off = 0
        for b in range(bs):
            if ext[b] > 0:
                ref[b, nv - ext[b] :] = base[off : off + ext[b]]
            off += ext[b]

        # R3: pre-pad q/weights (fill=0), uniform cur_lens = nv, score,
        # restore the pad rows to -1 at the producer.
        ext_t = torch.tensor(ext, dtype=torch.int32)
        q_pad = torch.empty(bs, nv, H, D, dtype=torch.bfloat16)
        w_pad = torch.empty(bs, nv, H, dtype=torch.bfloat16)
        _sgl_kernel.pad_q_left_mtp_kunpeng(q_r, ext_t, q_pad, 0)
        _sgl_kernel.pad_q_left_mtp_kunpeng(w_r, ext_t, w_pad, 0)
        cl_u = torch.full((bs,), nv, dtype=torch.int32)
        got = _run_kutacc_topk(
            q_pad.view(-1, H, D), kv, w_pad.view(-1, H), bt, sl, cl_u, tk,
            OUTPUT_COORD_POSITION, mode=1,
        )
        _sgl_kernel.fill_mtp_pad_prefix_kunpeng(
            got.view(bs, nv, topk), ext_t, -1
        )
        assert got.view(bs, nv, topk).tolist() == ref.tolist(), (
            f"trial {trial} (bs={bs}, nv={nv}, ext={ext}, prefix={prefix}): "
            f"{got.view(bs, nv, topk)} vs {ref}"
        )


# ---------------------------------------------------------------------------
# M. fp8 (e4m3) index-K cache: decode LUT, golden vs naive, fused kernel
#    comparison (decoder sweep + production store-op path), quantized-vs-bf16
#    topk overlap, pool fp8 buffers
# ---------------------------------------------------------------------------


def _scalar_e4m3(code):
    """Independent float reference decoder (mirrors the C++/kutacc one on
    purpose: agreement is what these tests pin)."""
    e = (code >> 3) & 0xF
    m = code & 0x7
    v = float((1.0 + m / 8.0) * (2.0 ** (e - 7))) if e != 0 else float(m) * 2.0**-9
    return -v if code & 0x80 else v


def test_m_fp8_decode_lut():
    """The 256-entry decode LUT must match the scalar IEEE reference on ALL
    codes, including the subnormals, +/-0 and the NaN don't-cares (which
    decode via the normal formula to +/-480, matching kutacc)."""
    codes = torch.arange(256, dtype=torch.uint8)
    decoded = decode_index_k_fp8(codes)
    for c in range(256):
        got = float(decoded[c])
        want = _scalar_e4m3(c)
        assert got == want, f"code 0x{c:02x}: {got} != {want}"
    # LUT round-shape: 2D codes keep their shape.
    grid = codes.repeat(2).view(2, 128)
    assert decode_index_k_fp8(grid).shape == (2, 128)


def _naive_paged_topk_fp8(q, codes_paged, k_scale, weight, bt, sl, cl, topk):
    """Independent float64 reference over the fp8 cache (slot coordinate):
    k = decode(code) * 2^(b-127), per-head ReLU, causal visibility,
    ties -> smaller slot."""
    T, H, D = q.shape
    block_size = codes_paged.shape[1]
    num_slots = codes_paged.shape[0] * block_size
    flat_codes = codes_paged.reshape(num_slots, D)
    scales = decode_ue8m0_scale(k_scale).double()
    out = torch.full((T, topk), -1, dtype=torch.int32)
    cur_list = [int(x) for x in cl]
    seq_list = [int(x) for x in sl]
    offsets = [sum(cur_list[:b]) for b in range(len(cur_list))]
    for ti in range(T):
        b = next(i for i in range(len(cur_list)) if offsets[i] <= ti < offsets[i] + cur_list[i])
        pos = ti - offsets[b]
        k_end = seq_list[b] - cur_list[b] + pos + 1
        cands = []
        for si in range(k_end):
            slot = int(bt[b][si // block_size]) * block_size + si % block_size
            k = decode_index_k_fp8(flat_codes[slot]).double() * scales[slot]
            score = 0.0
            for h in range(H):
                dot = float(q[ti, h].double() @ k)
                score += max(dot, 0.0) * float(weight[ti, h])
            cands.append((score, slot))
        cands.sort(key=lambda x: (-x[0], x[1]))
        for j in range(min(topk, len(cands))):
            out[ti, j] = cands[j][1]
    return out


def _make_fp8_case(rng, n_heads, head_dim, block_size, topk, n_seq, cur_list, delta):
    """Random paged fp8 case: uniform 0..255 codes (decoder sweep), random
    ue8m0 scale bytes (exponents 64..127 sweep scales 2^-63 .. 1.0). Returns
    (q, codes, k_scale, weight, bt, sl, cl, seq, cur)."""
    T = sum(cur_list)
    seq_lens = [c + d for c, d in zip(cur_list, delta)]
    num_slots = 64
    q = torch.randn(T, n_heads, head_dim, dtype=torch.bfloat16) * 0.5
    weight = torch.randn(T, n_heads, dtype=torch.bfloat16) * 0.5
    codes = torch.randint(
        0, 256, (num_slots // block_size, block_size, head_dim), dtype=torch.uint8
    )
    k_scale = torch.randint(64, 128, (num_slots,), dtype=torch.uint8)

    max_blocks = max((s + block_size - 1) // block_size for s in seq_lens)
    pages = list(range(num_slots // block_size))
    rng.shuffle(pages)
    bt = torch.zeros(n_seq, max_blocks, dtype=torch.int32)
    for b in range(n_seq):
        need = (seq_lens[b] + block_size - 1) // block_size
        bt[b, :need] = torch.tensor(pages[b * need : (b + 1) * need])
    return (
        q,
        codes,
        k_scale,
        weight,
        bt,
        torch.tensor(seq_lens, dtype=torch.int32),
        torch.tensor(cur_list, dtype=torch.int32),
        seq_lens,
        cur_list,
    )


def test_m_fp8_golden_matches_naive():
    """The pure-torch fp8 golden must track an independent float64 loop on
    quantized-shaped inputs (random codes + scales): exact valid-prefix
    equality per row."""
    rng = random.Random(41)
    for n_head, head_dim, block_size, topk, n_seq, cur, delta in (
        (1, 2, 1, 3, 1, 1, 5),
        (2, 4, 2, 3, 2, 2, 3),
        (2, 4, 4, 8, 3, 3, 5),
    ):
        cur_list = [cur] * n_seq
        (q, codes, k_scale, weight, bt, sl, cl, _, _) = _make_fp8_case(
            rng, n_head, head_dim, block_size, topk, n_seq, cur_list, [delta] * n_seq
        )
        got = paged_mqa_logits_topk_fp8_cpu(q, codes, k_scale, weight, bt, sl, cl, topk)
        ref = _naive_paged_topk_fp8(q, codes, k_scale, weight, bt, sl, cl, topk)
        for r in range(got.shape[0]):
            assert _valid_prefix(got[r].tolist()) == _valid_prefix(ref[r].tolist()), (
                f"row {r} mismatch (H={n_head},D={head_dim}): "
                f"{got[r].tolist()} vs {ref[r].tolist()}"
            )


def _run_kutacc_fp8_topk(q, codes, k_scale, weight, bt, sl, cl, tk, output_coord,
                         mode=0, row_start=0, row_rows=-1):
    out = torch.full((q.shape[0], tk), -1, dtype=torch.int32)
    max_k_end = int(sl.max())
    # Same window-exact sizing contract as the bf16 helper.
    window = row_rows if row_rows > 0 else int(cl.sum())
    ws_bytes = int(_sgl_kernel.get_paged_mqa_logits_topk_workspace_size(max_k_end, window))
    workspace = torch.empty(ws_bytes, dtype=torch.uint8)
    _sgl_kernel.paged_mqa_logits_topk_fp8_kunpeng(
        q, codes, k_scale, weight, bt, sl, cl, out, workspace, tk,
        output_coord, mode, row_start, row_rows,
    )
    return out


def test_m_fp8_kutacc_matches_cpu():
    """Fused fp8 kernel vs the CPU golden: strict elementwise equality on
    uniform-random codes (all 256 codes swept through the decoder) with
    random per-slot scales, in both coordinates and both scheduling modes."""
    if _sgl_kernel is None or not hasattr(_sgl_kernel, "paged_mqa_logits_topk_fp8_kunpeng"):
        print("  [skip] sgl_kernel fp8 op not available (fused fp8 comparison)")
        return
    rng = random.Random(42)
    for mode in (0, 1):
        for coord in (OUTPUT_COORD_SLOT, OUTPUT_COORD_POSITION):
            for n_head, head_dim, block_size, topk, n_seq, cur, delta in (
                (1, 2, 1, 3, 1, 1, 5),
                (2, 4, 2, 3, 2, 2, 3),
                (2, 4, 4, 8, 3, 3, 5),
            ):
                cur_list = [cur] * n_seq
                (q, codes, k_scale, weight, bt, sl, cl, _, _) = _make_fp8_case(
                    rng, n_head, head_dim, block_size, topk, n_seq, cur_list,
                    [delta] * n_seq,
                )
                cpu = paged_mqa_logits_topk_fp8_cpu(
                    q, codes, k_scale, weight, bt, sl, cl, topk, output_coord=coord
                )
                got = _run_kutacc_fp8_topk(
                    q, codes, k_scale, weight, bt, sl, cl, topk, coord, mode=mode
                )
                assert got.tolist() == cpu.tolist(), (
                    f"fp8 kutacc(mode={mode},coord={coord}) != cpu "
                    f"cfg=({n_head},{head_dim},{block_size},{topk}): {got} vs {cpu}"
                )


def test_m_fp8_store_op_quantization():
    """The production store op (set_index_k_fp8_buffer_kunpeng) must produce
    codes+scale that dequantize back to the bf16 source within the e4m3
    relative error budget, and loc<0 rows must be skipped. The scoring
    equivalence of the stored cache is then checked end-to-end: kernel over
    the stored fp8 pool vs the golden over the same stored bytes."""
    if _sgl_kernel is None or not hasattr(_sgl_kernel, "set_index_k_fp8_buffer_kunpeng"):
        print("  [skip] sgl_kernel fp8 op not available (store op)")
        return
    torch.manual_seed(43)
    slots, D = 32, 128
    src = torch.randn(slots, D, dtype=torch.bfloat16) * 2.0
    codes = torch.zeros(slots, D, dtype=torch.uint8)
    scale = torch.zeros(slots, dtype=torch.uint8)
    # Write every slot; loc with -1 entries must be skipped entirely.
    loc = torch.arange(slots, dtype=torch.int64)
    loc[5] = -1
    codes_before = codes.clone()
    _sgl_kernel.set_index_k_fp8_buffer_kunpeng(codes, scale, loc, src)
    assert torch.equal(codes[5], codes_before[5]), "loc=-1 row must be untouched"
    # Row 6 becomes an exact zero row: codes 0 with scale byte 0 (decode 0).
    src6 = src.clone()
    src6[6] = 0.0
    _sgl_kernel.set_index_k_fp8_buffer_kunpeng(
        codes, scale, torch.arange(slots, dtype=torch.int64), src6
    )
    deq = decode_index_k_fp8(codes) * decode_ue8m0_scale(scale).unsqueeze(-1)
    # e4m3 relative error: the ue8m0 ceil scale keeps the row inside [-448,
    # 448] (up to half a binade of headroom), so every element error is
    # bounded by half an e4m3 ulp (~6.25% relative) of its row amax.
    rel = (deq - src6.float()).abs() / src6.float().abs().clamp_min(1e-6)
    nonzero = src6.float().abs() > 1e-6
    assert rel[nonzero].max().item() < 0.07, (
        f"dequant relative error too large: {rel[nonzero].max().item()}"
    )
    # All-zero row: codes are all 0x00 and the scale byte is 0 (decode 0.0).
    assert bool((codes[6] == 0).all()) and scale[6].item() == 0, (
        "all-zero row must store code 0 with scale byte 0"
    )
    # RNE is monotone in |v|, so the row's amax element carries the row's
    # largest magnitude code (with the ue8m0 ceil scale it no longer maps
    # to exactly +/-448 -- only exact power-of-two amax rows would).
    amax_idx = src6[0].float().abs().argmax().item()
    mag = codes[0].to(torch.int32) & 0x7F
    assert mag[amax_idx] == mag.max().item(), (
        f"row amax element must carry the row's largest magnitude code, "
        f"got 0x{codes[0, amax_idx]:02x} vs max 0x{int(mag.max()):02x}"
    )

    # End-to-end: score over the stored pool bytes with the fused kernel and
    # compare against the golden reading the SAME stored codes/scale.
    T, H, block, topk = 3, 2, 4, 5
    q = torch.randn(T, H, D, dtype=torch.bfloat16) * 0.5
    weight = torch.randn(T, H, dtype=torch.bfloat16) * 0.5
    seq, cur = 28, [1, 1, 1]
    bt = torch.zeros(3, 8, dtype=torch.int32)
    for b in range(3):
        need = (seq + block - 1) // block
        bt[b, :need] = torch.arange(b * need, (b + 1) * need, dtype=torch.int32)
    sl = torch.tensor([seq, seq, seq], dtype=torch.int32)
    cl = torch.tensor(cur, dtype=torch.int32)
    got = _run_kutacc_fp8_topk(
        q, codes.view(-1, block, D), scale, weight, bt, sl, cl, topk,
        OUTPUT_COORD_POSITION, mode=1,
    )
    cpu = paged_mqa_logits_topk_fp8_cpu(
        q, codes.view(-1, block, D), scale, weight, bt, sl, cl, topk,
        output_coord=OUTPUT_COORD_POSITION,
    )
    assert got.tolist() == cpu.tolist(), f"stored-pool scoring: {got} vs {cpu}"


def test_m_fp8_quantized_overlap():
    """Accuracy budget: scoring a REALISTICALLY quantized cache (ue8m0
    ceil(amax/448), production encoder via the store op) must overlap the
    bf16 kernel's top-k on the raw cache by >= 99%."""
    if _sgl_kernel is None or not hasattr(_sgl_kernel, "paged_mqa_logits_topk_fp8_kunpeng"):
        print("  [skip] sgl_kernel fp8 op not available (quantized overlap)")
        return
    torch.manual_seed(44)
    H, D, block, seq, topk = 8, 128, 64, 512, 64
    slots = (seq + block - 1) // block * block
    q = torch.randn(1, H, D, dtype=torch.bfloat16) * 0.5
    weight = torch.randn(1, H, dtype=torch.bfloat16) * 0.5
    kv_bf16 = torch.randn(slots, D, dtype=torch.bfloat16) * 0.5
    codes = torch.zeros(slots, D, dtype=torch.uint8)
    scale = torch.zeros(slots, dtype=torch.uint8)
    _sgl_kernel.set_index_k_fp8_buffer_kunpeng(
        codes, scale, torch.arange(slots, dtype=torch.int64), kv_bf16
    )

    bt = torch.zeros(1, slots // block, dtype=torch.int32)
    bt[0] = torch.arange(slots // block, dtype=torch.int32)
    sl = torch.tensor([seq], dtype=torch.int32)
    cl = torch.tensor([1], dtype=torch.int32)

    bf16_out = _run_kutacc_topk(q, kv_bf16.view(-1, block, D), weight, bt, sl, cl, topk, 0)
    fp8_out = _run_kutacc_fp8_topk(
        q, codes.view(-1, block, D), scale, weight, bt, sl, cl, topk, 0
    )
    ref = paged_mqa_logits_topk_fp8_cpu(
        q, codes.view(-1, block, D), scale, weight, bt, sl, cl, topk
    )
    assert fp8_out.tolist() == ref.tolist(), "kernel vs golden must agree exactly"
    a = {int(v) for v in bf16_out[0] if v >= 0}
    b = {int(v) for v in fp8_out[0] if v >= 0}
    overlap = len(a & b) / max(1, len(a))
    assert overlap >= 0.99, f"fp8-vs-bf16 topk overlap too low: {overlap:.4f}"


def test_m_fp8_pool_buffers():
    """KunpengNSATokenToKVPool fp8 branch (bare pool): the fp8 store routes
    to set_index_k_fp8_buffer_kunpeng (uint8 codes + ue8m0 scale bytes), the
    bf16 branch keeps the historical set_kv_buffer path, and size accounting
    covers both arrays."""
    if not _HAVE_POOL:
        print("  [skip] memory_pool_kunpeng not importable")
        return
    if _sgl_kernel is None or not hasattr(_sgl_kernel, "set_index_k_fp8_buffer_kunpeng"):
        print("  [skip] sgl_kernel fp8 op not available (pool fp8 buffers)")
        return

    # head_dim is fixed at 128: the C++ store op requires kdim == 128 (one
    # ue8m0 scale byte covers the whole token row).
    D = 128
    codes = torch.zeros(8, D, dtype=torch.uint8)
    scale = torch.zeros(8, dtype=torch.uint8)
    pool = object.__new__(KunpengNSATokenToKVPool)
    pool.index_k_buffer = [codes]
    pool.index_k_scale_buffer = [scale]
    pool.layer_transfer_counter = None
    pool.start_layer = 0
    pool.index_k_is_fp8 = True
    pool.index_k_dtype = torch.uint8
    pool.index_k_scale_dtype = torch.uint8

    k = torch.randn(3, D, dtype=torch.bfloat16)
    pool.set_index_k_buffer(0, torch.tensor([7, 0, 3]), k)
    deq = decode_index_k_fp8(codes) * decode_ue8m0_scale(scale).unsqueeze(-1)
    for row, slot in enumerate((7, 0, 3)):
        torch.testing.assert_close(
            deq[slot], k[row].float(), rtol=7e-2, atol=7e-2
        ), f"slot {slot} must hold a quantized copy of row {row}"
    assert pool.get_index_k_buffer(0) is codes
    assert pool.get_index_k_scale_buffer(0) is scale
    expected_bytes = codes.numel() * codes.element_size() + scale.numel() * scale.element_size()
    assert pool.get_index_k_size_bytes() == expected_bytes

    # bf16 branch (fp8 off) keeps the historical scatter semantics.
    buf = torch.zeros(8, 4, dtype=torch.bfloat16)
    pool_bf16 = object.__new__(KunpengNSATokenToKVPool)
    pool_bf16.index_k_buffer = [buf]
    pool_bf16.index_k_scale_buffer = [None]
    pool_bf16.layer_transfer_counter = None
    pool_bf16.start_layer = 0
    pool_bf16.index_k_is_fp8 = False
    k2 = torch.randn(2, 4, dtype=torch.bfloat16)
    pool_bf16.set_index_k_buffer(0, torch.tensor([-1, 2]), k2)
    assert torch.equal(buf[2], k2[1]), "bf16 branch must scatter unchanged"
    assert torch.equal(buf[0], torch.zeros(4, dtype=torch.bfloat16)), (
        "bf16 branch: loc=-1 must skip"
    )


def test_m_fp8_swap_double_write():
    """fp8 index-K + HBM swap-in (SGLANG_KUNPENG_SWAP_INDEX_K_IN): the
    double-write dispatches through the SAME fp8 quantize-on-write op as the
    authoritative DDR store, targeting the HBM code mirror + the DDR scale
    row (no scale mirror exists); the pending swap-in is drained before the
    mirror write; direct (leading full) layers skip the double-write; bf16
    pools keep the historical set_kv_buffer mirror write; and
    get_index_k_buffer hands out the mirror (DDR for direct layers).

    The kunpeng store ops are replaced by recorders, so this runs everywhere
    (no compiled sgl_kernel needed); the quantization semantics themselves
    are covered by test_m_fp8_store_op_quantization."""
    if not _HAVE_POOL:
        print("  [skip] memory_pool_kunpeng not importable")
        return
    try:
        from sglang.srt.graph import ops as kunpeng_ops
        from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
            KunpengSwapManager,
        )
    except Exception:
        print("  [skip] graph ops / swap manager not importable")
        return

    D = 128
    slots = 8

    def make_fp8_pool(direct_layers=frozenset()):
        pool = object.__new__(KunpengNSATokenToKVPool)
        pool.index_k_buffer = [torch.zeros(slots, D, dtype=torch.uint8)]
        pool.index_k_scale_buffer = [torch.zeros(slots, dtype=torch.uint8)]
        pool.layer_transfer_counter = None
        pool.start_layer = 0
        pool.index_k_is_fp8 = True
        pool.index_k_dtype = torch.uint8
        pool.index_k_scale_dtype = torch.uint8
        pool.index_k_direct_layers = direct_layers
        return pool

    pool = make_fp8_pool()
    hbm_mirror = torch.zeros(slots, D, dtype=torch.uint8)

    waited = []

    class _StubSwapMgr:
        enable_swap_index_k_in = True

        def wait_index_k_swap_in(self, layer_id=None):
            waited.append(layer_id)

        def get_index_k_cache(self, layer_id=None):
            return hbm_mirror

        def get_index_k_scale_cache(self, layer_id=None):
            # Whole-layer swap: no compacted HBM scale row, so the mirror
            # write keeps targeting the authoritative DDR scale row.
            return None

    stub = _StubSwapMgr()
    orig_get_instance = KunpengSwapManager.__dict__["get_instance"]
    orig_fp8 = kunpeng_ops.set_index_k_fp8_buffer_kunpeng
    orig_bf16 = kunpeng_ops.set_kv_buffer_kunpeng
    fp8_calls = []
    bf16_calls = []

    def fake_fp8(buf, scale_buf, loc, cache_k, profile_name=""):
        fp8_calls.append((buf, scale_buf, profile_name))

    def fake_bf16(buf, loc, cache_k, profile_name=""):
        bf16_calls.append((buf, profile_name))

    KunpengSwapManager.get_instance = classmethod(lambda cls: stub)
    kunpeng_ops.set_index_k_fp8_buffer_kunpeng = fake_fp8
    kunpeng_ops.set_kv_buffer_kunpeng = fake_bf16
    try:
        k = torch.randn(3, D, dtype=torch.bfloat16)
        loc = torch.tensor([7, 0, 3])
        pool.set_index_k_buffer(0, loc, k)
        # Authoritative DDR store + HBM mirror double-write, both via the
        # fp8 quantize-on-write op, DDR first, drain before the mirror write.
        assert len(fp8_calls) == 2, (
            f"fp8+swap must issue the fp8 store twice (DDR + HBM), got {len(fp8_calls)}"
        )
        ddr_buf, ddr_scale, ddr_prof = fp8_calls[0]
        mir_buf, mir_scale, mir_prof = fp8_calls[1]
        assert ddr_buf is pool.index_k_buffer[0], "first store must target DDR codes"
        assert ddr_scale is pool.index_k_scale_buffer[0]
        assert ddr_prof == "set_index_k_fp8_buffer_kunpeng@index_k_ddr", ddr_prof
        assert mir_buf is hbm_mirror, "double-write must target the HBM code mirror"
        assert (
            mir_scale is pool.index_k_scale_buffer[0]
        ), "mirror write must reuse the authoritative DDR scale row (no scale mirror)"
        assert mir_prof == "set_index_k_fp8_buffer_kunpeng@index_k_hbm", mir_prof
        assert waited == [0], "the layer's pending swap-in must be drained first"

        # Read side: swapped layers get the mirror, direct layers get DDR.
        assert pool.get_index_k_buffer(0) is hbm_mirror
        pool_direct = make_fp8_pool(direct_layers=frozenset({0}))
        pool_direct.set_index_k_buffer(0, loc, k)
        assert len(fp8_calls) == 3, "direct layers: DDR store only, no double-write"
        assert pool_direct.get_index_k_buffer(0) is pool_direct.index_k_buffer[0]
        assert waited == [0], "direct layers never wait on swap-in events"

        # bf16 pool + swap: the mirror write keeps the historical bf16 op.
        pool_bf16 = object.__new__(KunpengNSATokenToKVPool)
        pool_bf16.index_k_buffer = [torch.zeros(slots, 4, dtype=torch.bfloat16)]
        pool_bf16.index_k_scale_buffer = [None]
        pool_bf16.layer_transfer_counter = None
        pool_bf16.start_layer = 0
        pool_bf16.index_k_is_fp8 = False
        pool_bf16.index_k_direct_layers = frozenset()
        pool_bf16.set_index_k_buffer(0, torch.tensor([2]), torch.randn(1, 4, dtype=torch.bfloat16))
        assert len(fp8_calls) == 3, "bf16 pool must not use the fp8 op"
        assert len(bf16_calls) == 2, "bf16 pool: DDR store + HBM mirror write"
        assert bf16_calls[0][0] is pool_bf16.index_k_buffer[0]
        assert bf16_calls[1][0] is hbm_mirror
    finally:
        KunpengSwapManager.get_instance = orig_get_instance
        kunpeng_ops.set_index_k_fp8_buffer_kunpeng = orig_fp8
        kunpeng_ops.set_kv_buffer_kunpeng = orig_bf16


def test_index_k_blockwise_fp8_scale_swap():
    """Block-wise index-K swap with a scaled (fp8) pool, manager side.

    The code mirror is slot-compacted to HBM ids 0..N-1, so the scorer must
    read a scale row in that SAME compacted coordinate. Pins:

      * ``init_index_k_buffer(has_scale=True)`` allocates one compacted uint8
        scale mirror per code mirror, and NOTHING for a code-only (bf16) pool
        or a whole-layer-only run;
      * each swapped page DMAs the code block AND its scale block over the same
        page ids / same per-mirror event table (one extra event per page), so
        the page cap halves;
      * ``get_index_k_scale_cache`` returns the scale mirror of the SAME
        ping-pong buffer as the codes, and None once the per-step map is gone.

    The SDMA ops are replaced by recorders, so no sgl_kernel is needed.
    """
    try:
        from sglang.srt.graph import ops as kunpeng
        from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
            KunpengSwapManager,
        )
    except Exception:
        print("  [skip] swap_manager not importable")
        return

    from types import SimpleNamespace

    page_size = 64
    head_dim = 128
    ddr_slots = 512
    saved_limit = os.environ.get("SGLANG_KUNPENG_INDEX_K_BLOCKWISE_MAX_BLOCKS")
    os.environ.pop("SGLANG_KUNPENG_INDEX_K_BLOCKWISE_MAX_BLOCKS", None)
    try:
        # --- allocation behaviour: only a scaled pool in block-wise mode pays.
        class _FakeHbwPool:
            def __init__(self):
                self.allocs = []

            def alloc(self, shape, dtype):
                tensor = torch.zeros(shape, dtype=dtype)
                self.allocs.append((tuple(shape), dtype))
                return tensor

        def make_mgr(blockwise=True, has_scale=True, dtype=torch.uint8):
            mgr = object.__new__(KunpengSwapManager)
            mgr.enable_swap_index_k_in = True
            mgr.enable_swap_index_k_blockwise = blockwise
            mgr._idle_forward = False
            mgr._kv_end_layer = 8
            mgr._hbw_pool = _FakeHbwPool()
            mgr._ensure_index_k_state()
            mgr.init_index_k_buffer(
                ddr_slots, head_dim, dtype=dtype, has_scale=has_scale
            )
            return mgr

        scaled_mgr = make_mgr()
        assert scaled_mgr._index_k_has_scale is True
        assert all(
            b is not None for b in scaled_mgr._index_k_scale_hbm_buffers
        ), "a scaled pool in block-wise mode must allocate the scale mirrors"
        assert [
            tuple(b.shape) for b in scaled_mgr._index_k_scale_hbm_buffers
        ] == [(ddr_slots,), (ddr_slots,)]
        assert all(
            b.dtype == torch.uint8
            for b in scaled_mgr._index_k_scale_hbm_buffers
        )

        code_only_mgr = make_mgr(has_scale=False, dtype=torch.bfloat16)
        assert code_only_mgr._index_k_scale_hbm_buffers == [None, None], (
            "a code-only (bf16) pool must not allocate a scale mirror"
        )

        whole_mgr = make_mgr(blockwise=False)
        assert whole_mgr._index_k_scale_hbm_buffers == [None, None], (
            "whole-layer swap keeps the scale row DDR-resident"
        )

        # --- per-page event cost doubles, so the page cap halves.
        assert code_only_mgr._index_k_events_per_page() == 1
        assert scaled_mgr._index_k_events_per_page() == 2
        base_cap = code_only_mgr.index_k_blockwise_max_blocks()
        assert base_cap == 256, base_cap
        assert scaled_mgr.index_k_blockwise_max_blocks() == 128, (
            scaled_mgr.index_k_blockwise_max_blocks()
        )
        assert scaled_mgr.index_k_blockwise_max_blocks() == max(1, base_cap // 2)

        # --- the block swap-in issues the code DMA and then the scale DMA.
        mgr = scaled_mgr
        ddr_block_ids = torch.tensor([0, 2, 5], dtype=torch.int32)
        hbw_block_ids = torch.tensor([0, 1, 2], dtype=torch.int32)
        ddr_to_hbw = torch.full((6,), -1, dtype=torch.int32)
        ddr_to_hbw[ddr_block_ids] = hbw_block_ids
        mgr.set_index_k_blockwise_map(
            ddr_block_ids, hbw_block_ids, ddr_to_hbw, page_size
        )
        assert mgr.index_k_blockwise_active()
        assert mgr.index_k_blockwise_uses_scale_mirror()

        code_ddr = {
            i: torch.zeros((ddr_slots, head_dim), dtype=torch.uint8)
            for i in (6, 10)
        }
        scale_ddr = {
            i: torch.zeros((ddr_slots,), dtype=torch.uint8) for i in (6, 10)
        }
        pool = SimpleNamespace(
            start_layer=0,
            index_k_is_fp8=True,
            index_k_buffer=[code_ddr.get(i) for i in range(24)],
            index_k_scale_buffer=[scale_ddr.get(i) for i in range(24)],
            index_k_direct_layers=frozenset({0, 1, 2}),
        )
        fb = SimpleNamespace(token_to_kv_pool=pool)
        mgr._index_k_swap_in_event_tensors = [
            torch.zeros(16, dtype=torch.int32) for _ in range(2)
        ]
        mgr._index_k_swap_in_event_num_tensors = [
            torch.tensor([0], dtype=torch.int32) for _ in range(2)
        ]

        orig_block_swapin = kunpeng.kupl_sdma_kv_block_swapin
        orig_wait = kunpeng.kupl_sdma_wait_all
        issued = []
        code_block_bytes = page_size * head_dim  # uint8 codes -> 8192
        scale_block_bytes = page_size  # one scale byte per token -> 64

        def fake_block_swapin(dst, src, ddr_ids, hbw_ids, block_bytes, events, num):
            issued.append(
                (dst is not None, src.data_ptr(), block_bytes, ddr_ids, hbw_ids,
                 events)
            )
            num[0] = int(num[0]) + ddr_ids.shape[0]

        def fake_wait(events, num, profile_name=""):
            num[0] = 0

        kunpeng.kupl_sdma_kv_block_swapin = fake_block_swapin
        kunpeng.kupl_sdma_wait_all = fake_wait
        try:
            mgr.swap_first_index_k_layers(fb, count=2)
            # Two layers x (code page set + scale page set) == 4 DMA groups.
            assert len(issued) == 4, issued
            l0_code, l0_scale, l1_code, l1_scale = issued
            assert l0_code[2] == code_block_bytes
            assert l0_scale[2] == scale_block_bytes
            assert l0_code[3] is ddr_block_ids and l0_code[4] is hbw_block_ids
            assert l0_scale[3] is ddr_block_ids and l0_scale[4] is hbw_block_ids
            assert l1_code[2] == code_block_bytes
            assert l1_scale[2] == scale_block_bytes
            # Code and scale for one mirror share that mirror's event table.
            assert l0_code[5] is l0_scale[5]
            assert l1_code[5] is l1_scale[5]
            assert l0_code[5] is not l1_code[5]

            # The scale row must come from the SAME ping-pong mirror as the
            # codes, else a layer could score codes from one copy and scales
            # from another.
            mgr.wait_index_k_swap_in(6)
            assert mgr.get_index_k_cache(6) is mgr._index_k_hbm_buffers[0]
            assert mgr.get_index_k_scale_cache(6) is (
                mgr._index_k_scale_hbm_buffers[0]
            )
            mgr.wait_index_k_swap_in(10)
            assert mgr.get_index_k_cache(10) is mgr._index_k_hbm_buffers[1]
            assert mgr.get_index_k_scale_cache(10) is (
                mgr._index_k_scale_hbm_buffers[1]
            ), "scale mirror index must follow the code mirror index"
        finally:
            kunpeng.kupl_sdma_kv_block_swapin = orig_block_swapin
            kunpeng.kupl_sdma_wait_all = orig_wait

        # --- a scaled pool that never allocated a scale mirror fails loudly.
        bare_mgr = object.__new__(KunpengSwapManager)
        bare_mgr.enable_swap_index_k_in = True
        bare_mgr.enable_swap_index_k_blockwise = True
        bare_mgr._idle_forward = False
        bare_mgr._kv_end_layer = 8
        bare_mgr._ensure_index_k_state()
        bare_mgr._index_k_has_scale = True
        bare_mgr._index_k_hbm_buffers = [
            torch.zeros((ddr_slots, head_dim), dtype=torch.uint8)
            for _ in range(2)
        ]
        bare_mgr._index_k_swap_in_event_tensors = [
            torch.zeros(16, dtype=torch.int32) for _ in range(2)
        ]
        bare_mgr._index_k_swap_in_event_num_tensors = [
            torch.tensor([0], dtype=torch.int32) for _ in range(2)
        ]
        bare_mgr.set_index_k_blockwise_map(
            ddr_block_ids, hbw_block_ids, ddr_to_hbw, page_size
        )
        # No scale mirror -> the read path degrades to the DDR row instead of
        # handing the scorer a half-mirrored coordinate.
        assert not bare_mgr.index_k_blockwise_uses_scale_mirror()
        assert bare_mgr.get_index_k_scale_cache(6) is None
        try:
            bare_mgr.swap_index_k_layer(6, code_ddr[6], scale_ddr[6])
            raise AssertionError(
                "issuing a scaled block swap without a scale mirror must fail"
            )
        except RuntimeError as exc:
            assert "has_scale=True" in str(exc), str(exc)

        # Per-step reset (prefill / idle / fallback) restores the DDR path.
        mgr.reset_index_k_blockwise_map()
        assert not mgr.index_k_blockwise_active()
        assert not mgr.index_k_blockwise_uses_scale_mirror()
        assert mgr.get_index_k_scale_cache(6) is None
    finally:
        if saved_limit is None:
            os.environ.pop("SGLANG_KUNPENG_INDEX_K_BLOCKWISE_MAX_BLOCKS", None)
        else:
            os.environ["SGLANG_KUNPENG_INDEX_K_BLOCKWISE_MAX_BLOCKS"] = saved_limit


def test_m_fp8_blockwise_swap_double_write():
    """fp8 index-K + BLOCK-WISE HBM swap, pool side.

    The authoritative DDR store keeps the absolute loc, but the HBM
    double-write targets the compacted code mirror AND a compacted ue8m0 scale
    mirror at the remapped hbm_loc; ``get_index_k_scale_buffer`` then hands the
    scorer that compacted HBM row. Whole-layer (no compacted scale row) and
    direct-DDR layers still use their DDR scale row.
    """
    if not _HAVE_POOL:
        print("  [skip] memory_pool_kunpeng not importable")
        return
    try:
        from sglang.srt.graph import ops as kunpeng_ops
        from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
            KunpengSwapManager,
        )
    except Exception:
        print("  [skip] graph ops / swap manager not importable")
        return

    D = 128
    slots = 8

    ddr_code = torch.zeros(slots, D, dtype=torch.uint8)
    ddr_scale = torch.zeros(slots, dtype=torch.uint8)
    pool = object.__new__(KunpengNSATokenToKVPool)
    pool.index_k_buffer = [ddr_code]
    pool.index_k_scale_buffer = [ddr_scale]
    pool.layer_transfer_counter = None
    pool.start_layer = 0
    pool.index_k_is_fp8 = True
    pool.index_k_dtype = torch.uint8
    pool.index_k_scale_dtype = torch.uint8
    pool.index_k_direct_layers = frozenset()

    hbm_mirror = torch.zeros(slots, D, dtype=torch.uint8)
    hbm_scale = torch.zeros(slots, dtype=torch.uint8)
    hbm_loc = torch.tensor([2, 0, 1])

    class _StubSwapMgr:
        enable_swap_index_k_in = True
        blockwise = True

        def wait_index_k_swap_in(self, layer_id=None):
            pass

        def get_index_k_cache(self, layer_id=None):
            return hbm_mirror

        def get_index_k_hbm_write_loc(self, loc):
            return hbm_loc

        def get_index_k_scale_cache(self, layer_id=None):
            return hbm_scale if self.blockwise else None

    stub = _StubSwapMgr()
    orig_get_instance = KunpengSwapManager.__dict__["get_instance"]
    orig_fp8 = kunpeng_ops.set_index_k_fp8_buffer_kunpeng
    fp8_calls = []

    def fake_fp8(buf, scale_buf, loc, cache_k, profile_name=""):
        fp8_calls.append((buf, scale_buf, loc, profile_name))

    KunpengSwapManager.get_instance = classmethod(lambda cls: stub)
    kunpeng_ops.set_index_k_fp8_buffer_kunpeng = fake_fp8
    try:
        k = torch.randn(3, D, dtype=torch.bfloat16)
        loc = torch.tensor([7, 0, 3])
        pool.set_index_k_buffer(0, loc, k)
        assert len(fp8_calls) == 2, fp8_calls
        # DDR authoritative store: absolute loc, DDR code + DDR scale.
        d_buf, d_scale, d_loc, d_prof = fp8_calls[0]
        assert d_buf is ddr_code and d_scale is ddr_scale
        assert d_loc.data_ptr() == loc.data_ptr()
        assert d_prof == "set_index_k_fp8_buffer_kunpeng@index_k_ddr"
        # HBM compacted double-write: remapped loc, HBM code + HBM scale.
        h_buf, h_scale, h_loc, h_prof = fp8_calls[1]
        assert h_buf is hbm_mirror and h_scale is hbm_scale, (
            "block-wise fp8 must mirror the scale bytes at the compacted slots"
        )
        assert h_loc.data_ptr() == hbm_loc.data_ptr()
        assert h_prof == "set_index_k_fp8_buffer_kunpeng@index_k_hbm"

        # Scorer scale source follows the active swap mode.
        assert pool.get_index_k_scale_buffer(0) is hbm_scale
        stub.blockwise = False
        assert pool.get_index_k_scale_buffer(0) is ddr_scale, (
            "whole-layer / fallback must read the authoritative DDR scale row"
        )

        # Direct-DDR layer: dereferences neither the code nor the scale mirror.
        stub.blockwise = True
        pool.index_k_direct_layers = frozenset({0})
        assert pool.get_index_k_scale_buffer(0) is ddr_scale
        fp8_calls.clear()
        pool.set_index_k_buffer(0, loc, k)
        assert len(fp8_calls) == 1, (
            "direct layers store to DDR only, no HBM double-write"
        )
        assert fp8_calls[0][1] is ddr_scale
    finally:
        KunpengSwapManager.get_instance = orig_get_instance
        kunpeng_ops.set_index_k_fp8_buffer_kunpeng = orig_fp8


def test_m_fp8_pool_allocates_uint8():
    """Real pool construction with the flag on (env patched): uint8 code
    buffers + ue8m0 scale-byte buffers + the logged dtype. Auto-skips when
    the environment cannot allocate the main MLA pool."""
    if not _HAVE_POOL:
        print("  [skip] memory_pool_kunpeng not importable")
        return
    saved = os.environ.get("SGLANG_KUNPENG_INDEXER_K_FP8")
    os.environ["SGLANG_KUNPENG_INDEXER_K_FP8"] = "1"
    try:
        pool = KunpengNSATokenToKVPool(
            size=4, page_size=1, dtype=torch.bfloat16,
            kv_lora_rank=8, qk_rope_head_dim=4, layer_num=2, device="cpu",
            enable_memory_saver=False, index_head_dim=4,
        )
    except Exception:
        print("  [skip] pool allocation unsupported in this environment")
        return
    finally:
        if saved is None:
            os.environ.pop("SGLANG_KUNPENG_INDEXER_K_FP8", None)
        else:
            os.environ["SGLANG_KUNPENG_INDEXER_K_FP8"] = saved
    assert pool.index_k_is_fp8 is True
    assert all(b is not None and b.dtype == torch.uint8 for b in pool.index_k_buffer)
    assert all(s is not None and s.dtype == torch.uint8 for s in pool.index_k_scale_buffer)
    # 129 B/token/layer vs 256 B/token/layer for bf16 (128 code + 1 scale).
    assert pool.get_index_k_size_bytes() == 2 * (4 + 1) * (4 * 1 + 1 * 1)


def test_m_fp8_state_buf_infos():
    """PD transfer buffer lists (bare pool): get_state_buf_infos (e4m3 codes)
    and get_state_scale_buf_infos (ue8m0 scale bytes) are both layer-aligned
    -- one entry per layer, skip layers share a full-size placeholder that
    repeats (the engine registration dedupes), code item_len is one page of
    uint8 rows (D * page_size) and scale item_len is page_size (1 B/token).
    A bf16 pool has no scale list at all."""
    if not _HAVE_POOL:
        print("  [skip] memory_pool_kunpeng not importable")
        return
    codes = [torch.zeros(8, 4, dtype=torch.uint8) for _ in range(2)]
    scales = [torch.zeros(8, dtype=torch.uint8) for _ in range(2)]
    pool = object.__new__(KunpengNSATokenToKVPool)
    pool.index_k_buffer = [codes[0], None, codes[1], None]
    pool.index_k_scale_buffer = [scales[0], None, scales[1], None]
    pool.layer_transfer_counter = None
    pool.start_layer = 0
    pool.index_k_is_fp8 = True
    pool.page_size = 2
    pool.skip_topk_layers = [False, True, False, True]
    pool.layer_num = 4
    pool._state_scratch = None
    pool._state_scale_scratch = None

    ptrs, lens, items = pool.get_state_buf_infos()
    assert len(ptrs) == len(lens) == len(items) == 4, "one entry per layer"
    assert ptrs[0] == codes[0].data_ptr() and ptrs[2] == codes[1].data_ptr()
    # Skip layers share ONE placeholder, so its region repeats in the list.
    assert ptrs[1] == ptrs[3] == pool._state_scratch.data_ptr()
    assert pool._state_scratch.dtype == torch.uint8
    assert lens[0] == codes[0].nbytes and lens[1] == pool._state_scratch.nbytes
    # One page of uint8 code rows: index_head_dim (4) * page_size (2).
    assert items == [4 * 2] * 4

    sptrs, slens, sitems = pool.get_state_scale_buf_infos()
    # Layer-aligned with the code list: same length, same skip placeholders.
    assert len(sptrs) == len(slens) == len(sitems) == 4
    assert sptrs[0] == scales[0].data_ptr() and sptrs[2] == scales[1].data_ptr()
    assert sptrs[1] == sptrs[3] == pool._state_scale_scratch.data_ptr()
    assert pool._state_scale_scratch.dtype == torch.uint8
    assert slens[0] == scales[0].nbytes
    # 1 byte per token row -> one page = page_size bytes.
    assert sitems == [1 * 2] * 4

    # bf16 pool: no scale bytes, so no scale list -- callers skip the pass.
    pool_bf16 = object.__new__(KunpengNSATokenToKVPool)
    pool_bf16.index_k_is_fp8 = False
    assert pool_bf16.get_state_scale_buf_infos() == ([], [], [])


def test_m_fp8_pd_register_frames():
    """mooncake KVArgsRegisterInfo wire format: the fp8 scale frames (17/18)
    ride AFTER the staging frames (15/16), so an older peer still parses
    staging at its historical position; a legacy message (no scale frames)
    decodes to empty scale lists. Roundtrips the exact frame layout packed
    by MooncakeKVReceiver._register_kv_args."""
    if not _HAVE_MOONCAKE_CONN:
        print("  [skip] mooncake conn not importable")
        return
    import struct as _struct

    def pack_u64(vals):
        return b"".join(_struct.pack("Q", v) for v in vals)

    def pack_u32(vals):
        return b"".join(_struct.pack("I", v) for v in vals)

    kv_ptrs = [0x1000, 0x2000]
    aux_ptrs = [0x3000]
    state_ptrs = [0x4000, 0x5000, 0x6000]
    scale_ptrs = [0x7000, 0x8000, 0x9000]
    state_item_lens = [256, 256, 256]
    scale_item_lens = [2, 2, 2]

    def build_msg(staging_ptr=b"", staging_size=b"", scale=True):
        msg = [
            b"room-1",  # room
            b"10.0.0.1",  # endpoint
            b"4242",  # dst_port
            b"sess-1",  # session
            pack_u64(kv_ptrs),
            pack_u64(aux_ptrs),
            pack_u64(state_ptrs),
            b"0",  # dst_tp_rank
            b"1",  # dst_attn_tp_size
            b"2048",  # dst_kv_item_len
            pack_u32(state_item_lens),
            b"",  # state_dim_per_tensor
            b"0",  # enable_hisparse
            b"0",  # decode_start_layer
            b"61",  # decode_num_layers
            staging_ptr,
            staging_size,
        ]
        if scale:
            msg += [pack_u64(scale_ptrs), pack_u32(scale_item_lens)]
        return msg

    # Full message: scale frames present, staging empty (disabled).
    info = KVArgsRegisterInfo.from_zmq(build_msg())
    assert info.dst_state_data_ptrs == state_ptrs
    assert info.dst_state_item_lens == state_item_lens
    assert info.decode_num_layers == 61
    assert info.dst_state_scale_data_ptrs == scale_ptrs
    assert info.dst_state_scale_item_lens == scale_item_lens
    assert info.staging is None

    # Staging enabled AND scale frames present: staging still parses at 15/16.
    info = KVArgsRegisterInfo.from_zmq(
        build_msg(
            staging_ptr=_struct.pack("Q", 0xF0000000),
            staging_size=b"1073741824",
        )
    )
    assert info.dst_state_scale_data_ptrs == scale_ptrs
    assert info.staging is not None
    assert info.staging.base_ptr == 0xF0000000
    assert info.staging.total_size == 1073741824

    # Legacy message (bf16 decode, no scale frames): empty scale lists.
    info = KVArgsRegisterInfo.from_zmq(build_msg(scale=False))
    assert info.dst_state_scale_data_ptrs == []
    assert info.dst_state_scale_item_lens == []
    assert info.dst_state_data_ptrs == state_ptrs


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    tests = [
        ("A. test_matches_naive", test_matches_naive),
        ("A. test_relu_is_applied", test_relu_is_applied),
        ("A. test_tie_break_smaller_slot", test_tie_break_smaller_slot),
        ("A. test_causal_visibility", test_causal_visibility),
        ("A. test_slot_list_variant_equivalence", test_slot_list_variant_equivalence),
        ("A. test_slot_list_variant_varlen", test_slot_list_variant_varlen),
        ("A. test_topk_length", test_topk_length),
        ("A. test_scorer_partial_rows", test_scorer_partial_rows),
        ("B. test_kutacc_matches_cpu", test_kutacc_matches_cpu),
        ("B. test_kutacc_matches_cpu_position", test_kutacc_matches_cpu_position),
        ("B. test_kutacc_matches_cpu_splitkv", test_kutacc_matches_cpu_splitkv),
        ("C. test_kunpeng_index_k_pool", test_kunpeng_index_k_pool),
        ("C. test_kunpeng_index_k_pool_skip", test_kunpeng_index_k_pool_skip),
        ("C. test_kunpeng_index_k_pool_default_allocates_all", test_kunpeng_index_k_pool_default_allocates_all),
        ("C. test_kunpeng_index_k_pool_length_mismatch", test_kunpeng_index_k_pool_length_mismatch),
        ("D. test_dsa_layer_skips_topk", test_dsa_layer_skips_topk),
        ("D. test_dsa_layer_skips_topk_priority", test_dsa_layer_skips_topk_priority),
        ("D. test_dsa_layer_skips_topk_pattern", test_dsa_layer_skips_topk_pattern),
        ("D. test_dsa_layer_skips_topk_cli_factor", test_dsa_layer_skips_topk_cli_factor),
        ("D. test_dsa_layer_skips_topk_edges", test_dsa_layer_skips_topk_edges),
        ("D. test_dsa_layer_skips_topk_asserts", test_dsa_layer_skips_topk_asserts),
        ("D. test_count_indexer_layers_ranges", test_count_indexer_layers_ranges),
        ("M. test_leading_full_indexer_layers", test_leading_full_indexer_layers),
        ("M. test_index_k_swap_skips_direct_layers", test_index_k_swap_skips_direct_layers),
        ("M. test_index_k_deferred_schedule", test_index_k_deferred_schedule),
        ("M. test_index_k_cp_layout", test_index_k_cp_layout),
        ("M. test_index_k_cp_plan_metadata", test_index_k_cp_plan_metadata),
        ("M. test_index_k_cp_owner_write_mask", test_index_k_cp_owner_write_mask),
        ("M. test_index_k_blockwise_swap", test_index_k_blockwise_swap),
        ("M. test_index_k_blockwise_event_budget_fallback", test_index_k_blockwise_event_budget_fallback),
        ("M. test_draft_chain_step_metadata_is_per_step", test_draft_chain_step_metadata_is_per_step),
        ("M. test_index_k_blockwise_empty_page_set_is_a_no_op", test_index_k_blockwise_empty_page_set_is_a_no_op),
        ("D. test_skip_topk_chain", test_skip_topk_chain),
        ("E. test_index_topk_share", test_index_topk_share),
        ("E. test_index_topk_share_seed_capture", test_index_topk_share_seed_capture),
        ("F. test_sparse_prefill_matches_reference", test_sparse_prefill_matches_reference),
        ("F. test_workspace_helpers", test_workspace_helpers),
        ("H. test_dsa_topk_slots_mtp", test_dsa_topk_slots_mtp),
        ("H. test_dsa_topk_slots_dummy_rows", test_dsa_topk_slots_dummy_rows),
        ("H. test_pad_q_left_fill_indices", test_pad_q_left_fill_indices),
        ("H. test_pad_q_left_extra_src_rows", test_pad_q_left_extra_src_rows),
        ("I. test_indexer_input_validation", test_indexer_input_validation),
        ("J. test_should_run_indexer_mtp_reuse", test_should_run_indexer_mtp_reuse),
        ("J. test_should_publish_mtp_topk", test_should_publish_mtp_topk),
        ("K. test_tp_split_k_shard_partial_sum", test_tp_split_k_shard_partial_sum),
        ("K. test_tp_split_n_shard_head_stitch", test_tp_split_n_shard_head_stitch),
        ("K. test_tp_split_shard_bounds", test_tp_split_shard_bounds),
        ("K. test_tp_split_linear_shapes", test_tp_split_linear_shapes),
        ("K. test_tp_split_bf16_gemm_shard", test_tp_split_bf16_gemm_shard),
        ("L. test_score_tp_split_window_equivalence", test_score_tp_split_window_equivalence),
        ("L. test_fill_mtp_pad_prefix", test_fill_mtp_pad_prefix),
        ("L. test_score_r3_draft_extend_equivalence", test_score_r3_draft_extend_equivalence),
        ("M. test_m_fp8_decode_lut", test_m_fp8_decode_lut),
        ("M. test_m_fp8_golden_matches_naive", test_m_fp8_golden_matches_naive),
        ("M. test_m_fp8_kutacc_matches_cpu", test_m_fp8_kutacc_matches_cpu),
        ("M. test_m_fp8_store_op_quantization", test_m_fp8_store_op_quantization),
        ("M. test_m_fp8_quantized_overlap", test_m_fp8_quantized_overlap),
        ("M. test_m_fp8_pool_buffers", test_m_fp8_pool_buffers),
        ("M. test_m_fp8_swap_double_write", test_m_fp8_swap_double_write),
        ("M. test_index_k_blockwise_fp8_scale_swap", test_index_k_blockwise_fp8_scale_swap),
        ("M. test_m_fp8_blockwise_swap_double_write", test_m_fp8_blockwise_swap_double_write),
        ("M. test_m_fp8_pool_allocates_uint8", test_m_fp8_pool_allocates_uint8),
        ("M. test_m_fp8_state_buf_infos", test_m_fp8_state_buf_infos),
        ("M. test_m_fp8_pd_register_frames", test_m_fp8_pd_register_frames),
    ]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
        except Exception:
            failed += 1
            print(f"[FAIL] {name}")
            traceback.print_exc()
    print("PASS" if failed == 0 else f"FAILED ({failed})")
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
