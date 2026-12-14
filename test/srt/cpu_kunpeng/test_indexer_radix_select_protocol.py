"""Protocol simulation of the distributed radix top-k selection (index-K).

Executable specification of the protocol: the same
per-op semantics the kutacc / sgl-kernel implementation has, run on 8 simulated
ranks over arbitrary page ownership, checked bit-for-bit against a full unsharded
top-k. Pure numpy, no kunpeng kernels -- run it anywhere:

    python test/srt/cpu_kunpeng/test_indexer_radix_select_protocol.py

The C++ ops mirror these functions one-to-one:

    indexer_radix_init    -> init_state
    indexer_radix_hist    -> radix_hist
    indexer_radix_select  -> radix_select      (after the hist all-gather)
    indexer_radix_emit    -> radix_emit
    shm_scatter_topk      -> scatter           (remote writes at the offsets)
    indexer_radix_finish  -> radix_finish
"""

import numpy as np

STATE_THR, STATE_NEED, STATE_CAND, STATE_DIGITS, STATE_SHIFT, STATE_DONE, STATE_TOTAL = range(7)
STATE_WIDTH = 8
TIE_BUF_STRIDE = 2  # (id, score bits)


def ordered_key(score):
    """fp32 -> monotone uint32 (kutacc indexer_radix.h ordered_key)."""
    score = np.asarray(score, dtype=np.float32)
    bits = score.view(np.uint32).copy()
    bits[bits == np.uint32(0x80000000)] = np.uint32(0)  # -0.0 -> +0.0
    sign = bits >> np.uint32(31)
    with np.errstate(over="ignore"):
        mask = (np.uint32(0) - sign) | np.uint32(0x80000000)
    return bits ^ mask


def is_valid(score):
    """-inf / NaN / +inf entries are never candidates (the scoring kernel writes
    -inf for padding columns and positions past the causal window; the landed
    merge drops NaN as well)."""
    return np.isfinite(score)


def reference_topk(scores, ids, k):
    """Full unsharded selection: score descending, ties by the smaller id,
    emitted in ascending id order, -1 padded."""
    valid = is_valid(scores)
    s = scores[valid]
    i = ids[valid]
    order = np.lexsort((i, -s))  # primary -score, secondary id
    picked = np.sort(i[order[:k]])
    out = np.full(k, -1, dtype=np.int32)
    out[: len(picked)] = picked
    return out


# --------------------------------------------------------------------------
# The ops
# --------------------------------------------------------------------------


def init_state(rows, topk):
    state = np.zeros((rows, STATE_WIDTH), dtype=np.int64)
    state[:, STATE_NEED] = topk
    state[:, STATE_SHIFT] = 32
    state[:, STATE_TOTAL] = -1
    return state


def radix_hist(scores, slot_counts, state, digit, hist):
    """hist[t, b] = number of valid local keys whose top ``digits`` bytes equal
    thr and whose byte ``digit`` is b. Rows already done write zeros. Only
    scores[t, :slot_counts[t]] is read -- the pool-sized padding never is."""
    rows, cap = scores.shape
    for t in range(rows):
        hist[t, :] = 0
        if state[t, STATE_DONE]:
            continue
        digits = int(state[t, STATE_DIGITS])
        assert digits == digit, "hist called out of order"
        shift = 24 - 8 * digit
        prefix_mask = np.uint32((0xFFFFFFFF << (32 - 8 * digits)) & 0xFFFFFFFF) if digits else np.uint32(0)
        s = scores[t, : int(slot_counts[t])]
        valid = is_valid(s)
        keys = ordered_key(s[valid])
        if digits:
            keys = keys[(keys & prefix_mask) == np.uint32(state[t, STATE_THR])]
        bins = (keys >> np.uint32(shift)) & np.uint32(0xFF)
        hist[t] = np.bincount(bins.astype(np.int64), minlength=256)
    return hist


def radix_select(hist_g, num_ranks, topk, tie_cap, digit, gathered_rows, state, counts):
    """Threshold step on the all-gathered histograms (rank-major blocks of
    ``gathered_rows`` rows each; the padded rows were not transferred).
    Returns the collective-skip flag (1 = at least one row still needs a round)."""
    flag = 0
    for t in range(gathered_rows):
        if state[t, STATE_DONE]:
            continue
        blocks = hist_g[np.arange(num_ranks) * gathered_rows + t]  # [N, 256]
        g = blocks.sum(axis=0)
        total = int(g.sum())
        state[t, STATE_TOTAL] = total
        if total == 0:
            state[t, STATE_DONE] = 1
            state[t, STATE_NEED] = 0
            state[t, STATE_CAND] = 0
            continue
        need = min(int(state[t, STATE_NEED]), total)
        cum = 0
        split = 0
        above = 0
        for b in range(255, -1, -1):
            if cum + g[b] >= need:
                split, above = b, cum
                break
            cum += g[b]
        shift = 24 - 8 * digit
        state[t, STATE_THR] |= split << shift
        state[t, STATE_NEED] = need - above
        state[t, STATE_CAND] = int(g[split])
        state[t, STATE_DIGITS] = digit + 1
        state[t, STATE_SHIFT] = 32 - 8 * (digit + 1)
        done = state[t, STATE_CAND] <= tie_cap or state[t, STATE_DIGITS] == 4
        state[t, STATE_DONE] = 1 if done else 0
        # This round's winners (digit above the split bin, inside the current
        # prefix bucket) ACCUMULATE: the earlier rounds' winners were already
        # outside the bucket and are not in this histogram.
        for r in range(num_ranks):
            counts[t, r, 0] += int(blocks[r, split + 1 :].sum())
            if done:
                counts[t, r, 1] = int(blocks[r, split])
        if not done:
            flag = 1
    return flag


def radix_emit(scores, slot_counts, pos_pages, block_size, rows_per_seq, state, ids, ids_n, ties, ties_n):
    """One local pass over scores[t, :slot_counts[t]]: winners (key above the
    threshold under the resolved digits) and at most ``need`` tie candidates
    per rank, ordered (score descending, id ascending)."""
    rows, cap = scores.shape
    for t in range(rows):
        ids_n[t] = 0
        ties_n[t] = 0
        if state[t, STATE_DIGITS] == 0:
            continue
        b = t // rows_per_seq
        pages = pos_pages[b]
        thr = np.uint32(state[t, STATE_THR])
        need = int(state[t, STATE_NEED])
        shift = np.uint32(state[t, STATE_SHIFT])
        s = scores[t, : int(slot_counts[t])]
        valid = is_valid(s)
        ls = np.nonzero(valid)[0]
        keys = ordered_key(s[ls])
        top = keys >> shift
        thr_top = thr >> shift
        pos = pages[ls // block_size].astype(np.int64) * block_size + ls % block_size
        win = top > thr_top
        eq = top == thr_top
        w_ids = pos[win].astype(np.int32)
        ids[t, : len(w_ids)] = w_ids
        ids_n[t] = len(w_ids)
        eq_ids = pos[eq].astype(np.int32)
        eq_scores = s[ls][eq]
        if len(eq_ids) > need:
            order = np.lexsort((eq_ids, -eq_scores))
            order = order[:need]
            eq_ids, eq_scores = eq_ids[order], eq_scores[order]
        ties[t, : len(eq_ids), 0] = eq_ids
        ties[t, : len(eq_ids), 1] = eq_scores.astype(np.float32).view(np.int32)
        ties_n[t] = len(eq_ids)


def scatter(ids, ids_n, ties, ties_n, counts, state, topk, num_ranks, out, tie_buf):
    """Every rank writes its winners / tie candidates into EVERY rank's buffers
    at offsets derived from the per-rank counts (the simulated remote writes).
    ``ids`` / ``ties`` / ``ids_n`` / ``ties_n`` are per-rank lists."""
    rows = state.shape[0]
    for t in range(rows):
        need = int(state[t, STATE_NEED])
        for me in range(num_ranks):
            my_ids = ids[me][t, : ids_n[me][t]]
            my_ties = ties[me][t, : ties_n[me][t]]
            # this rank's block starts after the blocks of all lower ranks
            base_gt = int(counts[t, :me, 0].sum())
            base_eq = int(np.minimum(counts[t, :me, 1], need).sum())
            for r in range(num_ranks):
                out[r][t, base_gt : base_gt + len(my_ids)] = my_ids
                tie_buf[r][t, base_eq : base_eq + len(my_ties)] = my_ties


def radix_finish(counts, state, topk, output, tie_buf):
    """Pick ``need`` of the gathered tie candidates (score descending, id
    ascending), merge with the winners, emit ascending ids."""
    rows, num_ranks, _ = counts.shape
    for t in range(rows):
        if state[t, STATE_DIGITS] == 0:
            output[t, :] = -1
            continue
        need = int(state[t, STATE_NEED])
        n_win = int(counts[t, :, 0].sum())
        n_tie = int(np.minimum(counts[t, :, 1], need).sum())
        tie_ids = tie_buf[t, :n_tie, 0].copy()
        tie_scores = tie_buf[t, :n_tie, 1].copy().view(np.float32)
        if n_tie > need:
            order = np.lexsort((tie_ids, -tie_scores))[:need]
            tie_ids = tie_ids[order]
        picked = np.sort(np.concatenate([output[t, :n_win].copy(), tie_ids]))
        output[t, :] = -1
        output[t, : len(picked)] = picked


# --------------------------------------------------------------------------
# A sharded world
# --------------------------------------------------------------------------


def build_world(rng, seq_lens, num_ranks, page_size, rows_per_seq=1, owner=None, scores=None, table_width=None):
    """Global scores plus every rank's local score vector and page table.

    ``owner(logical_page, batch) -> rank`` defaults to page-interleaved
    ownership over a random physical page permutation (what the private shard
    pool produces); any other partition is accepted as long as it fits the
    table width, because the protocol is exact for arbitrary partitions.
    """
    batch = len(seq_lens)
    pages_total = max((s + page_size - 1) // page_size for s in seq_lens)
    width = table_width or (pages_total + num_ranks - 1) // num_ranks
    cap = width * page_size
    rows = batch * rows_per_seq
    if owner is None:
        perms = [rng.permutation((s + page_size - 1) // page_size) for s in seq_lens]

        def owner(page, b):  # noqa: D401 - logical page -> owning rank
            return int(perms[b][page]) % num_ranks

    pos_pages = np.empty((num_ranks, batch, width), dtype=np.int64)
    pos_pages[:] = (1 << 30) + np.arange(width)[None, None, :]
    for b, seq_len in enumerate(seq_lens):
        n_pages = (seq_len + page_size - 1) // page_size
        for r in range(num_ranks):
            mine = sorted(p for p in range(n_pages) if owner(p, b) == r)
            assert len(mine) <= width, "the partition does not fit the local table width"
            pos_pages[r, b, : len(mine)] = mine

    total_slots = pages_total * page_size
    if scores is None:
        scores = rng.standard_normal((rows, total_slots)).astype(np.float32)
    global_scores = np.full((rows, total_slots), -np.inf, dtype=np.float32)
    visible_rows = [0] * rows
    for b, seq_len in enumerate(seq_lens):
        for j in range(rows_per_seq):
            visible = seq_len - rows_per_seq + j + 1
            t = b * rows_per_seq + j
            visible_rows[t] = visible
            if visible > 0:
                global_scores[t, :visible] = scores[t, :visible]

    local_scores = np.full((num_ranks, rows, cap), -np.inf, dtype=np.float32)
    for r in range(num_ranks):
        for b in range(batch):
            for col in range(width):
                page = int(pos_pages[r, b, col])
                if page >= (1 << 30):
                    break
                lo, hi = page * page_size, (page + 1) * page_size
                for j in range(rows_per_seq):
                    t = b * rows_per_seq + j
                    local_scores[r, t, col * page_size : (col + 1) * page_size] = global_scores[t, lo:hi]
    # valid local slots per (rank, row): the scored entries are a prefix of the
    # local slot space (pos_pages is ascending), everything after the first
    # -inf is pool padding the selection ops never read
    slot_counts = np.zeros((num_ranks, rows), dtype=np.int64)
    for r in range(num_ranks):
        for t in range(rows):
            padding = np.nonzero(local_scores[r, t] == -np.inf)[0]
            slot_counts[r, t] = int(padding[0]) if len(padding) else cap
    return {
        "scores": local_scores,
        "slot_counts": slot_counts,
        "pos_pages": pos_pages,
        "global": global_scores,
        "visible": visible_rows,
        "ids": np.arange(total_slots, dtype=np.int32),
        "rows": rows,
        "cap": cap,
    }


def run_protocol(world, num_ranks, page_size, topk, tie_cap, rows_per_seq=1, rounds=None):
    """Returns (per-rank outputs, the number of collective rounds actually run)."""
    rows, cap = world["rows"], world["cap"]
    state = [init_state(rows, topk) for _ in range(num_ranks)]
    counts = [np.zeros((rows, num_ranks, 2), dtype=np.int64) for _ in range(num_ranks)]
    hist = [np.zeros((rows, 256), dtype=np.int64) for _ in range(num_ranks)]
    hist_g = [np.zeros((num_ranks * rows, 256), dtype=np.int64) for _ in range(num_ranks)]
    ids = [np.zeros((rows, topk), dtype=np.int32) for _ in range(num_ranks)]
    ids_n = [np.zeros(rows, dtype=np.int64) for _ in range(num_ranks)]
    ties = [np.zeros((rows, topk, 2), dtype=np.int32) for _ in range(num_ranks)]
    ties_n = [np.zeros(rows, dtype=np.int64) for _ in range(num_ranks)]
    output = [np.full((rows, topk), -1, dtype=np.int32) for _ in range(num_ranks)]
    tie_buf = [np.zeros((rows, num_ranks * topk, 2), dtype=np.int32) for _ in range(num_ranks)]

    # Leading rows that carry work: the sequences with a non-zero scoring view
    # (the padded ones are zeroed) times the rows per sequence. Same on every
    # rank -- it must not depend on which pages a rank happens to own. Only
    # these rows are transferred by the histogram all-gather.
    batch = rows // rows_per_seq
    real_seqs = sum(1 for b in range(batch) if world["visible"][b * rows_per_seq] > 0)
    real_rows = min(rows, real_seqs * rows_per_seq)

    ran = 0
    flag = 1
    for digit in range(4):
        if flag == 0:
            break
        ran += 1
        for r in range(num_ranks):
            radix_hist(world["scores"][r], world["slot_counts"][r], state[r], digit, hist[r])
        # all-gather: rank p's block of real_rows rows lands at [p * real_rows, ...)
        for me in range(num_ranks):
            for p in range(num_ranks):
                hist_g[me][p * real_rows : (p + 1) * real_rows] = hist[p][:real_rows]
        flags = [
            radix_select(
                hist_g[me], num_ranks, topk, tie_cap, digit, real_rows, state[me], counts[me]
            )
            for me in range(num_ranks)
        ]
        assert len(set(flags)) == 1, "the skip decision must be identical on every rank"
        flag = flags[0]
    for r in range(1, num_ranks):
        assert np.array_equal(state[r], state[0]) and np.array_equal(counts[r], counts[0]), (
            "every rank must derive the same threshold state from the same histograms"
        )
    for r in range(num_ranks):
        radix_emit(
            world["scores"][r],
            world["slot_counts"][r],
            world["pos_pages"][r],
            page_size,
            rows_per_seq,
            state[r],
            ids[r],
            ids_n[r],
            ties[r],
            ties_n[r],
        )
        # emit must agree with the counts the last select round published
        for t in range(rows):
            if state[r][t, STATE_DIGITS]:
                need = int(state[r][t, STATE_NEED])
                assert ids_n[r][t] == counts[r][t, r, 0]
                assert ties_n[r][t] == min(int(counts[r][t, r, 1]), need)
    scatter(ids, ids_n, ties, ties_n, counts[0], state[0], topk, num_ranks, output, tie_buf)
    for r in range(num_ranks):
        radix_finish(counts[r], state[r], topk, output[r], tie_buf[r])
    return output, ran, state


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------


def _check(name, world, num_ranks, page_size, topk, tie_cap, rows_per_seq=1, expect_rounds=None):
    output, ran, state = run_protocol(world, num_ranks, page_size, topk, tie_cap, rows_per_seq)
    for t in range(world["rows"]):
        ref = reference_topk(world["global"][t], world["ids"], topk)
        for r in range(num_ranks):
            if not np.array_equal(output[r][t], ref):
                bad = np.nonzero(output[r][t] != ref)[0]
                raise AssertionError(
                    f"{name}: row {t} rank {r} differs at {bad[:8]}: "
                    f"got {output[r][t][bad[:8]]} want {ref[bad[:8]]}"
                )
    if expect_rounds is not None:
        assert ran == expect_rounds, f"{name}: ran {ran} rounds, expected {expect_rounds}"
    print(f"ok  {name:52s} rounds={ran}")
    return ran


def main():
    rng = np.random.default_rng(20261214)
    n, ps, k = 8, 16, 48

    seq = [700, 1500, 61, 1300]
    _check("random scores, 4 rows", build_world(rng, seq, n, ps), n, ps, k, 64)

    _check(
        "all scores identical (need = k)",
        build_world(rng, seq, n, ps, scores=np.full((4, 2048), 1.5, dtype=np.float32)),
        n,
        ps,
        k,
        64,
        expect_rounds=4,
    )

    sc = rng.standard_normal((4, 2048)).astype(np.float32)
    sc[:, 100:140] = 2.0  # a 40-wide tie cluster that straddles the k-th score
    _check("tie cluster at the threshold", build_world(rng, seq, n, ps, scores=sc), n, ps, k, 64)

    sc = rng.integers(-3, 4, size=(4, 2048)).astype(np.float32)  # int8-like, mass ties
    _check("quantized scores (mass ties)", build_world(rng, seq, n, ps, scores=sc), n, ps, k, 64)

    sc = rng.standard_normal((4, 2048)).astype(np.float32)
    sc[:, ::37] = np.nan
    _check("NaN entries", build_world(rng, seq, n, ps, scores=sc), n, ps, k, 64)

    _check("visible < k (short rows)", build_world(rng, [20, 33, 5, 1], n, ps), n, ps, k, 64)

    _check(
        "verify layout (rows_per_seq = 3)",
        build_world(rng, [900, 1400], n, ps, rows_per_seq=3),
        n,
        ps,
        k,
        64,
        rows_per_seq=3,
    )

    # an arbitrary, deliberately unbalanced partition (the protocol is exact
    # for any partition that fits the local table width)
    _check(
        "one rank owns everything",
        build_world(rng, [250, 200], n, ps, owner=lambda page, b: 3, table_width=16),
        n,
        ps,
        k,
        64,
    )

    _check(
        "empty shards (sequence shorter than one page per rank)",
        build_world(rng, [9, 17, 3, 40], n, ps),
        n,
        ps,
        k,
        64,
    )

    # pool capacity far larger than the sequences: the selection ops read only
    # the valid prefix of every row (slot_counts), never the padding
    _check(
        "wide padding (pool capacity >> sequence)",
        build_world(rng, seq, n, ps, table_width=64),
        n,
        ps,
        k,
        64,
    )

    # tie_cap = 0 never exits early; a generous tie_cap stops after two rounds
    _check("tie_cap=0 forces 4 rounds", build_world(rng, seq, n, ps), n, ps, k, 0, expect_rounds=4)
    _check("tie_cap=4096 exits after 1 round", build_world(rng, seq, n, ps), n, ps, k, 4096, expect_rounds=1)

    # the whole batch is padding: every row has no valid key
    _check("all rows empty", build_world(rng, [0, 0], n, ps), n, ps, k, 64, expect_rounds=1)

    print("all protocol cases passed")


if __name__ == "__main__":
    main()
