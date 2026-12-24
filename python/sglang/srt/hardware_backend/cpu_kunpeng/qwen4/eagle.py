"""Kunpeng Qwen4 single-path EAGLE v1. Imported only for the local model."""
import os

import torch

from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import native_path
from sglang.srt.speculative.eagle_info import _pack_id_sets
from sglang.srt.speculative.eagle_worker import (
    EAGLEWorker,
    _identity_draft_index,
    _is_kunpeng_graph_capture,
    _sched_span,
    maybe_detect_nan,
    maybe_detect_oob,
)
from . import draft_tail, mtp

_JOINT_COMMIT = bool(native_path())
_DRAFT_FINISH = None
if _is_kunpeng_graph_capture and native_path():
    _DRAFT_FINISH = torch.ops.qwen4_draft_finish.finish

_Q4_CACHE_TREE = (
    _is_kunpeng_graph_capture
    and os.getenv("SGLANG_KUNPENG_QWEN4_TREE_CACHE") == "1"
    and os.getenv("SGLANG_KUNPENG_QWEN4_CHAIN_IDS") == "1"
)


_Q4_PACK_CHAIN = _Q4_CACHE_TREE and os.getenv("SGLANG_KUNPENG_QWEN4_PACK_CHAIN") == "1"


def _q4_chain_inputs(tokens):
    # With all candidates selected, scores cannot change the chosen columns.
    # The tree consumer reads, but does not mutate, the parent tensor.
    result = torch.cat(tokens, dim=1)
    batch, steps = result.shape
    index = _identity_draft_index(batch, steps, result.device)
    return index - 1, index, result


_Q4_PACK_MODE = os.getenv("SGLANG_KUNPENG_QWEN4_VERIFY_PACK", "0")
_Q4_EXTEND_META = os.getenv("SGLANG_KUNPENG_QWEN4_EXTEND_META") == "1"
_Q4_PACK_ROWS = (
    tuple(int(x) for x in os.getenv("SGLANG_KUNPENG_QWEN_DRAFT_EXTEND_BUCKETS", "").split(",") if x)
    if _Q4_PACK_MODE == "2" else ()
)


class Qwen4EagleWorker(EAGLEWorker):
    """Use the original lifecycle, including idle and unfinished request handling."""

    def forward_batch_generation(self, batch):
        if not ((batch.forward_mode.is_extend() or batch.is_extend_in_batch)
                and os.getenv("SGLANG_KUNPENG_QWEN4_LOCAL_BRIDGE") == "1"
                and draft_tail.allow_bridge(self, batch)):
            return super().forward_batch_generation(batch)
        guard = draft_tail.local_bridge.set(True)
        try:
            result = super().forward_batch_generation(batch)
            if getattr(batch.spec_info, "_q4_local_bridge", False):
                result.logits_output.hidden_states = None
            return result
        finally:
            draft_tail.local_bridge.reset(guard)
            if getattr(batch.spec_info, "_q4_local_bridge", False):
                del batch.spec_info._q4_local_bridge

    def _prepare_draft_input(self, batch, hidden_states):
        if draft_tail.local_bridge.get() and hidden_states.shape[0] != batch.input_ids.numel():
            if hidden_states.shape[0] * 16 != batch.input_ids.numel():
                raise RuntimeError("Unexpected Qwen4 Target HC layout")
            batch.spec_info._q4_local_bridge = True

    def _append_draft_tail(self, batch, spec_info):
        # Qwen4 chain: no allocator transaction when all appends fit existing pages.
        if (_Q4_PACK_CHAIN and self.topk == 1 and self.page_size > 1
                and getattr(self.draft_model_runner.model, "_q4_page_tail", False)):
            tail = mtp.page_tail(batch, self.speculative_num_steps, self.page_size, True)
            if tail is not None:
                with _sched_span("hit_draft_tail"):
                    batch.out_cache_loc, spec_info.positions = tail
                    batch.seq_lens_sum = sum(batch.seq_lens.tolist())
                batch.return_hidden_states = False
                return True
        return False

    def _tree_builder(self, batch, can_cuda_graph):
        if (
            _Q4_CACHE_TREE and not can_cuda_graph and not batch.forward_mode.is_idle() and self.topk == 1
            and self.speculative_num_draft_tokens == self.speculative_num_steps + 1
            and self.speculative_num_steps > 1
            and getattr(getattr(self.draft_model_runner.model, "config", None),
                        "model_type", None) == "qwen4_exp_text"
            and batch.seq_lens.device.type == "cpu" and batch.seq_lens.dtype == torch.long
            and batch.seq_lens.ndim == 1 and batch.seq_lens.is_contiguous()
            and batch.seq_lens.numel() and isinstance(batch.seq_lens_sum, int)
            and batch.seq_lens_sum >= 0
            and batch.sampling_info.is_all_greedy and not batch.has_grammar
            and not batch.return_logprob
        ):
            if not hasattr(self, "_q4_chain_tree"):
                self._q4_chain_tree = mtp.ChainTree()
            return self._q4_chain_tree
        return super()._tree_builder(batch, can_cuda_graph)

    def _draft_steps(self, forward_batch, batch, build_tree):
        if _Q4_PACK_CHAIN and isinstance(build_tree, mtp.ChainTree):
            return self.draft_forward(forward_batch, root=batch.spec_info.verified_id, lengths=batch.seq_lens)
        return self.draft_forward(forward_batch)

    def draft_forward(self, forward_batch, *, root=None, lengths=None):
        if not (self.topk == 1 and self.speculative_num_steps > 1
                and self.speculative_num_draft_tokens == self.speculative_num_steps + 1
                and os.getenv("SGLANG_KUNPENG_QWEN4_CHAIN_IDS") == "1"
                and getattr(self.draft_model_runner.model.config, "model_type", None) == "qwen4_exp_text"):
            return super().draft_forward(forward_batch)
        return self._run_draft_steps(forward_batch, DraftChain(self, root, lengths))

    def _prepare_verify(self, batch, spec_info, target_runner):
        spec_info._kunpeng_skip_gqa_rows = (
            spec_info._kunpeng_attached_qwen_greedy
            and getattr(target_runner.model, "_kunpeng_skip_gqa_rows", False)
        )
        spec_info._q4_vocab_shard = 0
        if (spec_info._kunpeng_attached_qwen_greedy
                and os.getenv("SGLANG_KUNPENG_QWEN4_VOCAB_LANES") == "1"
                and os.getenv("SGLANG_KUNPENG_QWEN4_VERIFY_IDS") == "1"
                and batch.sampling_info.is_all_greedy
                and not batch.has_grammar and not batch.return_logprob
                and getattr(getattr(batch.model_config, "hf_text_config", None), "model_type", None) == "qwen4_exp_text"
                and not any(r.grammar is not None or r.sampling_params.stop_strs
                            or r.sampling_params.stop_regex_strs for r in batch.reqs)):
            spec_info._q4_vocab_shard = mtp.vocab_shard(target_runner, target=True)
        spec_info.verify_policy = VerifyPolicy

    def _commit_verified(self, batch, spec_info, accepted_steps, mamba_steps_to_track):
        if (_JOINT_COMMIT and spec_info.topk == 1
                and getattr(spec_info, "_kunpeng_attached_qwen_greedy", False)):
            runner = self.target_worker.model_runner
            if mtp.joint_commit(runner, batch, accepted_steps, mamba_steps_to_track):
                return True
        return False

    def _extend_cpu(self, forward_batch):
        prob_shard = 0
        runner = self.draft_model_runner
        model = runner.model
        if (self.topk == 1 and self.hot_token_id is None
                and os.getenv("SGLANG_KUNPENG_QWEN4_DRAFT_TERMS") == "1"
                and getattr(getattr(model, "config", None), "model_type", None) == "qwen4_exp_text"
                and hasattr(torch.ops.sgl_kernel, "qwen4_draft_finish")):
            prob_shard = mtp.vocab_shard(runner, probabilities=True)
            if prob_shard:
                forward_batch._q4_prob_shard = prob_shard
        try:
            logits_output = runner.forward(
                forward_batch, skip_attn_backend_init=False
            ).logits_output
        finally:
            if prob_shard:
                del forward_batch._q4_prob_shard
        return logits_output, (prob_shard,)

    def capture_for_decode(self, logits_output, draft_input, prob_shard=0):
        logits = logits_output.next_token_logits
        if prob_shard and logits.shape[-1] != prob_shard * self.draft_model_runner.tp_size:
            if _DRAFT_FINISH is not None:
                draft_input.topk_p, draft_input.topk_index, draft_input.hidden_states = (
                    _DRAFT_FINISH(logits, prob_shard, self.draft_model_runner.tp_size,
                                 logits_output.hidden_states)
                )
                return
            draft_input.topk_p, draft_input.topk_index = torch.ops.sgl_kernel.qwen4_draft_finish(
                logits, prob_shard, self.draft_model_runner.tp_size
            )
        else:
            return super().capture_for_decode(logits_output, draft_input)
        draft_input.hidden_states = logits_output.hidden_states
        if _is_kunpeng_graph_capture:
            # Graph replay returns from_blob views into the graph pool
            # (shared across graphs when the HBW pool is enabled). The
            # h-condition survives multiple replays (verify + draft chain)
            # before the next round consumes it, so it must be owned memory.
            draft_input.hidden_states = draft_input.hidden_states.clone()


class DraftChain:
    """One forward only. Never retain hidden views from the shared graph pool."""

    def __init__(self, worker, root, lengths):
        self.worker = worker
        self.root = root
        self.lengths = lengths
        self.shard = 0
        if worker.hot_token_id is None and os.getenv("SGLANG_KUNPENG_QWEN4_DRAFT_LANES") == "1":
            self.shard = mtp.vocab_shard(worker.draft_model_runner)
        self.pair_hidden = (self.shard and _is_kunpeng_graph_capture
                            and os.getenv("SGLANG_KUNPENG_QWEN4_DRAFT_PAIR") == "1")

    def step(self, forward_batch, i):
        draft_shard = self.shard
        pair_hidden = self.pair_hidden
        hidden_states = None
        with _sched_span("draft_step_fwd"):
            if draft_shard:
                forward_batch._q4_step_shard = draft_shard
            try:
                logits_output = self.worker.draft_model_runner.forward(
                    forward_batch, skip_attn_backend_init=True
                ).logits_output
            finally:
                if draft_shard:
                    del forward_batch._q4_step_shard
        with _sched_span("draft_step_post"):
            maybe_detect_nan(logits_output.next_token_logits, f"draft_forward step {i}")
            with _sched_span("draft_softmax"):
                if draft_shard:
                    lanes = logits_output.next_token_logits
                    if lanes.shape[-1] != self.worker.draft_model_runner.tp_size * 64:
                        raise RuntimeError("Wrong Qwen4 compact Draft graph")
                    if pair_hidden and i + 2 < self.worker.speculative_num_steps:
                        # The next graph needs this HC state after the shared
                        # graph pool can be reused. Keep it in independent storage.
                        topk_index, hidden_states = torch.ops.sgl_kernel.qwen4_draft_merge_hidden(
                            lanes, draft_shard, logits_output.hidden_states
                        )
                    else:
                        topk_index = torch.ops.sgl_kernel.qwen4_draft_merge(lanes, draft_shard)
                else:
                    logits = logits_output.next_token_logits.contiguous()
                    topk_index = torch.empty((logits.shape[0], 1), dtype=torch.long, device=logits.device)
                    torch.ops.sgl_kernel.draft_ids_kunpeng(logits, topk_index)
            maybe_detect_oob(
                topk_index,
                0,
                draft_shard * self.worker.draft_model_runner.tp_size if draft_shard else logits_output.next_token_logits.shape[-1],
                f"draft_forward step {i}: topk_index OOB",
            )
            if self.worker.hot_token_id is not None:
                topk_index = self.worker.hot_token_id[topk_index]
            # On the last compact forward the next iteration only appends
            # the selected ID and exits. No one consumes its HC state.
            if not pair_hidden:
                hidden_states = logits_output.hidden_states
                if _is_kunpeng_graph_capture:
                    hidden_states = hidden_states.clone()
        return topk_index, hidden_states

    def finish(self, tokens):
        if self.root is not None:
            return None, None, mtp.pack_chain(self.root, tokens, self.lengths)
        return _q4_chain_inputs(tokens)


class VerifyPolicy:
    reuse_counts = _Q4_EXTEND_META

    @staticmethod
    def page_tail(info, batch, page_size):
        tail = None
        if (getattr(info, "_kunpeng_attached_qwen_greedy", False)
                and getattr(info, "_q4_vocab_shard", 0) and info.topk == 1
                and page_size > 1 and info.draft_token_num * batch.batch_size() == len(batch.input_ids)):
            tail = mtp.page_tail(batch, info.draft_token_num, page_size, False)
        return tail

    @staticmethod
    def finish_inputs(batch, device, default):
        if (str(device) == "cpu" and batch.reqs and os.getenv("SGLANG_KUNPENG_QWEN4_META") == "1"
                and getattr(getattr(batch.model_config, "hf_text_config", None), "model_type", None) == "qwen4_exp_text"):
            return mtp.finish_inputs(batch, _pack_id_sets)
        return default(batch, device)

    @staticmethod
    def select(info, batch, logits_output, compact, is_all_greedy, nv):
        # The original compact API remains the default. A local greedy
        # service needs accepted IDs, hidden rows and KV metadata only.
        tokens_only = (
            compact and is_all_greedy and not batch.return_logprob
            and not batch.has_grammar
            and os.environ.get("SGLANG_KUNPENG_QWEN4_VERIFY_IDS") == "1"
        )
        shard = getattr(info, "_q4_vocab_shard", 0)
        if shard and (not tokens_only or logits_output.next_token_logits.shape[-1] * shard
                      != 64 * batch.model_config.hf_text_config.vocab_size):
            raise RuntimeError("Mismatched verification graph for compact Qwen4 output")
        packed = (
            _Q4_PACK_MODE in ("1", "2") and tokens_only and nv == 4 and info.topk == 1
            and getattr(batch, "mamba_track_indices", None) is None
            and logits_output.hidden_states is not None
        )
        extra = (shard, _Q4_PACK_ROWS) if packed else (True, shard) if tokens_only else ()
        kernel = torch.ops.sgl_kernel.qwen4_verify_pack if packed else None
        return kernel, extra, tokens_only, packed

    @staticmethod
    def prepare_extend(info, batch):
        # One-shot metadata for this exact live batch. Do not retain graph-owned
        # IDs, use padded Verify offsets, or reuse a previous batch's values.
        if (mtp.extend_meta is not None and getattr(info, "owns_accepted_counts", False)
                and info is batch.spec_info and isinstance(batch.prefix_lens, list)
                and batch.extend_num_tokens == info.verified_id.numel()):
            from sglang.srt.speculative.kunpeng_sched_spans import span as _sched_span
            with _sched_span("extend28_prepare"):
                payload = mtp.extend_meta(info.verified_id, batch.seq_lens,
                                       info.num_accepted_tokens, batch.prefix_lens)
            if payload:
                batch.input_ids, info.positions, info.verified_id, *fields = payload
                info._q4_extend_fields = fields
                return True
        return False

    @staticmethod
    def discard_extend(info):
        vars(info).pop("_q4_extend_fields", None)

    @staticmethod
    def bind_extend(ret, batch, extend_seq_lens, extend_prefix_lens, device):
        from itertools import accumulate

        if (
            ret.forward_mode.name == "DRAFT_EXTEND"
            and getattr(ret.spec_info, "owns_accepted_counts", False)
            and ret.positions is not None and batch.dllm_config is None
            and str(device) == "cpu" and 0 < len(extend_seq_lens) == ret.batch_size
            and extend_seq_lens is ret.spec_info.num_accepted_tokens_cpu
        ):
            # prepare_extend_after_decode already wrote the live positions.
            # Native verify offsets are padded (i * nv), so compute exclusive
            # starts from the accepted lengths for this batch only.
            ret.extend_num_tokens = batch.extend_num_tokens
            fields = getattr(ret.spec_info, "_q4_extend_fields", None)
            if fields is not None:
                del ret.spec_info._q4_extend_fields
                ret.extend_seq_lens, ret.extend_prefix_lens, ret.extend_start_loc = fields
            else:
                ret.extend_seq_lens = ret.spec_info.num_accepted_tokens.clone()
                ret.extend_prefix_lens = torch.tensor(
                    extend_prefix_lens, dtype=torch.int32, device=device
                )
                ret.extend_start_loc = torch.tensor(
                    [0, *accumulate(extend_seq_lens[:-1])], dtype=torch.int32, device=device
                )
            return True
        return False
