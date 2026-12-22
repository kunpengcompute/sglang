# Unit tests: verify_tail Python-layer fast path.
#
# Covers two changes:
#   1. commit_states (cpu_kunpeng/qwen/speculative.py): per-slot contiguous
#      block copy replacing aten advanced indexing — must be bitwise equal to
#      the reference semantics `destination[:, slots[valid]] =
#      checkpoints[:, rows, steps[valid]]` (row i takes its own accepted
#      checkpoint; negative step skips the row), and must not touch
#      non-target slots.
#   2. EagleWorker._mamba_verify_update topk=1 accepted_steps fast path:
#      accepted_steps must equal `torch.tensor(num_accepted_drafts_per_req)`
#      (= accepted_length - 1 of the original chain); the topk>1 tree path
#      and the tracking branch must keep the original derivation.
#
# Single-process, no rendezvous. Run:
#   export LD_LIBRARY_PATH=${KUTACC_PATH}/install/lib:${KUPL_PATH}/install/lib:${LD_LIBRARY_PATH}
#   python -m pytest test/srt/cpu_kunpeng/test_mamba_vtail_fastpath.py -q

import random
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.cpu_kunpeng.qwen.speculative import (
    commit_states,
)


def _reference_commit(destination, checkpoints, slots, steps):
    valid = steps >= 0
    rows = torch.arange(steps.numel())[valid]
    out = destination.clone()
    out[:, slots[valid]] = checkpoints[:, rows, steps[valid]]
    return out


class TestCommitStates:
    # 位型等价性与层数无关（逐 slot 拷贝循环），L=4 足够覆盖且避免 CI OOM
    L, S, DT = 4, 17, 4

    def _make(self, trailing, dtype):
        checkpoints = torch.randn(
            self.L, self.S + 1, self.DT, *trailing
        ).to(dtype)
        destination = torch.randn(self.L, self.S + 1, *trailing).to(dtype)
        return destination, checkpoints

    def test_bitwise_random(self):
        random.seed(2027)
        for trailing, dtype in [
            ((3, 128, 128), torch.float32),   # ssm per-rank (TP16)
            ((320, 3), torch.bfloat16),       # conv per-rank
            ((5,), torch.float32),            # odd trailing
        ]:
            for _trial in range(3):
                dest, ckpt = self._make(trailing, dtype)
                bs = random.randint(1, 4)
                slots = torch.tensor(
                    random.sample(range(1, self.S + 1), bs), dtype=torch.int64
                )
                steps = torch.tensor(
                    [random.randint(0, self.DT - 1) for _ in range(bs)],
                    dtype=torch.int64,
                )
                ref = _reference_commit(dest, ckpt, slots, steps)
                dest2 = dest.clone()
                commit_states(dest2, ckpt, slots, steps)
                assert torch.equal(ref, dest2), (trailing, dtype, slots, steps)

    def test_negative_step_skips_row(self):
        dest, ckpt = self._make((3, 128, 128), torch.float32)
        dest0 = dest.clone()
        slots = torch.tensor([2, 9, 4], dtype=torch.int64)
        steps = torch.tensor([1, -1, 3], dtype=torch.int64)
        commit_states(dest, ckpt, slots, steps)
        # row 1 (slot 9) untouched; rows 0/2 updated
        assert torch.equal(dest[:, 9], dest0[:, 9])
        assert torch.equal(dest[:, 2], ckpt[:, 0, 1])
        assert torch.equal(dest[:, 4], ckpt[:, 2, 3])

    def test_all_negative_noop(self):
        dest, ckpt = self._make((3, 128, 128), torch.float32)
        dest0 = dest.clone()
        commit_states(
            dest, ckpt,
            torch.tensor([2, 9], dtype=torch.int64),
            torch.tensor([-1, -1], dtype=torch.int64),
        )
        assert torch.equal(dest, dest0)

    def test_non_target_slots_untouched(self):
        dest, ckpt = self._make((3, 128, 128), torch.float32)
        dest0 = dest.clone()
        commit_states(
            dest, ckpt,
            torch.tensor([3, 7], dtype=torch.int64),
            torch.tensor([2, 3], dtype=torch.int64),
        )
        mask = torch.ones(self.S + 1, dtype=torch.bool)
        mask[3] = mask[7] = False
        assert torch.equal(dest[:, mask], dest0[:, mask])

    def test_duplicate_slots_last_wins(self):
        # 与参考语义一致：同 slot 多行时按写入顺序，最后一行生效
        dest, ckpt = self._make((3, 128, 128), torch.float32)
        slots = torch.tensor([5, 5], dtype=torch.int64)
        steps = torch.tensor([0, 2], dtype=torch.int64)
        ref = _reference_commit(dest, ckpt, slots, steps)
        dest2 = dest.clone()
        commit_states(dest2, ckpt, slots, steps)
        assert torch.equal(ref, dest2)


    def test_bs1_fast_path(self):
        torch.manual_seed(7)
        L, S, D, HV, K, V = 4, 8, 4, 3, 8, 8
        dst = torch.randn(L, S, HV, K, V)
        ckp = torch.randn(L, S, D, HV, K, V)
        slot = torch.tensor([5])
        step = torch.tensor([2])
        want = _reference_commit(dst, ckp, slot, step)
        out = dst.clone()
        commit_states(out, ckp, slot, step)
        torch.testing.assert_close(out, want)

    def test_mixed_validity(self):
        torch.manual_seed(13)
        L, S, D, HV, K, V = 4, 8, 4, 3, 8, 8
        dst = torch.randn(L, S, HV, K, V)
        ckp = torch.randn(L, S, D, HV, K, V)
        slots = torch.tensor([5, 2, 7])
        steps = torch.tensor([2, -1, 0])
        want = _reference_commit(dst, ckp, slots, steps)
        out = dst.clone()
        commit_states(out, ckp, slots, steps)
        torch.testing.assert_close(out, want)


class _CaptureBackend:
    def __init__(self):
        self.calls = []

    def update_mamba_state_after_mtp_verify(
        self, accepted_steps, mamba_track_indices, mamba_steps_to_track, model
    ):
        self.calls.append(
            (accepted_steps, mamba_track_indices, mamba_steps_to_track)
        )


def _run_update(topk, accepted_indices, num_accepted, track_indices=None):
    from sglang.srt.speculative.eagle_worker import EAGLEWorker

    backend = _CaptureBackend()
    worker = SimpleNamespace(
        target_worker=SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=backend, model=None)
        ),
        server_args=SimpleNamespace(mamba_track_interval=32),
    )
    bs = len(num_accepted)
    seq_lens = torch.tensor([100, 200, 300, 400][:bs], dtype=torch.int64)
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        seq_lens=seq_lens,
        spec_info=SimpleNamespace(draft_token_num=4),
        mamba_track_indices=track_indices,
    )
    res = SimpleNamespace(
        num_accepted_drafts_per_req_cpu=list(num_accepted),
        accepted_indices=accepted_indices,
    )
    logits_output = SimpleNamespace(hidden_states=torch.zeros(1))
    spec_info = SimpleNamespace(topk=topk)
    EAGLEWorker._mamba_verify_update(
        worker, batch, res, logits_output, spec_info, seq_lens.clone()
    )
    assert len(backend.calls) == 1
    return backend.calls[0]


class TestDraftOrganizeTopk1Chain:
    """topk==1 链快路径：与 organize_draft_results 通用路径逐位一致。"""

    def _make_lists(self, bs, steps, seed):
        g = torch.Generator().manual_seed(seed)
        token_list = [
            torch.randint(0, 150000, (bs, 1), dtype=torch.long, generator=g)
            for _ in range(steps)
        ]
        parents_list = [
            torch.full((bs, 2), -1, dtype=torch.long),
        ]
        parents_list[0][:, 1] = 0
        for i in range(1, steps):
            parents_list.append(torch.full((bs, 1), i, dtype=torch.long))
        score_list = [
            torch.rand(bs, 1, generator=g) for _ in range(steps)
        ]
        # 累积概率（与 draft_forward topk1 分支一致）
        scores = None
        scores_list = []
        for i in range(steps):
            scores = score_list[i] * scores if scores is not None else score_list[i]
            scores_list.append(scores.unsqueeze(1))
        return scores_list, token_list, parents_list

    def test_fast_path_equals_general(self):
        from sglang.srt.speculative.eagle_worker import (
            _organize_draft_results_topk1_chain,
        )
        from sglang.srt.speculative.eagle_utils import organize_draft_results

        for bs, steps in [(4, 3), (1, 3), (4, 2), (7, 3)]:
            scores_list, token_list, parents_list = self._make_lists(bs, steps, seed=bs)
            ref = organize_draft_results(
                scores_list, token_list, parents_list, steps + 1
            )
            fast = _organize_draft_results_topk1_chain(parents_list, token_list)
            for r, f, name in zip(ref, fast, ("parent", "index", "tokens")):
                assert torch.equal(r, f), (bs, steps, name)
                assert r.dtype == f.dtype and r.shape == f.shape

    def test_identity_index_cached(self):
        from sglang.srt.speculative.eagle_worker import _identity_draft_index

        a = _identity_draft_index(4, 3, "cpu")
        b = _identity_draft_index(4, 3, "cpu")
        assert a is b  # 同 key 复用缓存
        assert torch.equal(a, torch.arange(3).unsqueeze(0).expand(4, 3))
        assert a.is_contiguous()


class TestKunpengVerifyOffsetCache:
    def test_offset_values_and_reuse(self):
        from sglang.srt.speculative.eagle_info import _kunpeng_verify_step_offset

        a = _kunpeng_verify_step_offset(4, torch.int64, "cpu")
        b = _kunpeng_verify_step_offset(4, torch.int64, "cpu")
        assert a is b
        assert torch.equal(
            a, torch.arange(1, 5, dtype=torch.int64).unsqueeze(0)
        )
        # dtype 维度独立缓存
        c = _kunpeng_verify_step_offset(4, torch.int32, "cpu")
        assert c.dtype == torch.int32


class TestAcceptedStepsFastPath:
    def test_topk1_no_indices(self):
        # Kunpeng 融合 verify：accepted_indices=None
        # 快路径必须 == 原链 accepted_length - 1 == num_accepted
        accepted_steps, track_idx, steps_to_track = _run_update(
            topk=1, accepted_indices=None, num_accepted=[2, 3, 1, 3]
        )
        assert torch.equal(
            accepted_steps, torch.tensor([2, 3, 1, 3], dtype=torch.int64)
        )
        assert track_idx is None and steps_to_track is None

    def test_topk1_zero_accepted(self):
        accepted_steps, track_idx, steps_to_track = _run_update(
            topk=1, accepted_indices=None, num_accepted=[0, 0, 0, 0]
        )
        assert torch.equal(
            accepted_steps, torch.tensor([0, 0, 0, 0], dtype=torch.int64)
        )
        assert track_idx is None and steps_to_track is None

    def test_topk1_with_indices_matches_original_chain(self):
        # accepted_indices 非 None 且非空 + topk==1：快路径判定
        # `topk>1 and indices 非空` 不成立，仍走 num_accepted 直取，
        # 结果 == 原链 accepted_length - 1
        na = [2, 3, 1, 3]
        # 必须真正非空：空张量 shape[0]==0 会被当 None 快路径，覆盖不到该组合
        accepted_indices = torch.tensor([3, 6, 1, 8], dtype=torch.int64)
        accepted_steps, track_idx, steps_to_track = _run_update(
            topk=1, accepted_indices=accepted_indices, num_accepted=na
        )
        accepted_length = torch.tensor(na, dtype=torch.int64) + 1
        assert torch.equal(accepted_steps, accepted_length - 1)
        assert track_idx is None and steps_to_track is None

    def test_topk2_tree_path_unchanged(self):
        # topk>1：走原推导，accepted_indices[cum-1] - offset
        bs = 4
        na = [2, 1, 3, 0]
        acc_len = torch.tensor(na) + 1
        cum = torch.cumsum(acc_len, 0)
        offset = torch.arange(0, bs * 4, step=4, dtype=torch.int64)
        # accepted_indices 长度 = sum(na)+bs（全 accept 树展开）
        n = int(cum[-1])
        accepted_indices = torch.arange(0, n, dtype=torch.int64) + \
            torch.repeat_interleave(offset, acc_len)
        accepted_steps, track_idx, steps_to_track = _run_update(
            topk=2, accepted_indices=accepted_indices, num_accepted=na
        )
        ref = accepted_indices[cum - 1] - offset
        assert torch.equal(accepted_steps, ref)
        assert track_idx is None and steps_to_track is None

    def test_track_indices_propagated(self):
        # tracking 分支：batch.mamba_track_indices 非 None 时，
        # mamba_track_indices 原样透传给 attn backend，并按
        # mamba_track_interval 计算 mamba_steps_to_track 一并传入
        track = torch.zeros(4, dtype=torch.int64)
        accepted_steps, track_idx, steps_to_track = _run_update(
            topk=1, accepted_indices=None, num_accepted=[2, 3, 1, 3],
            track_indices=track,
        )
        assert torch.equal(
            accepted_steps, torch.tensor([2, 3, 1, 3], dtype=torch.int64)
        )
        assert torch.equal(track_idx, torch.zeros(4, dtype=torch.int64))
        assert steps_to_track is not None
        assert steps_to_track.dtype == torch.int64


if __name__ == "__main__":
    import sys

    sys.exit(__import__("pytest").main([__file__, "-q"]))
