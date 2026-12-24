import logging
from copy import copy
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
from sglang.srt.distributed import get_tp_group
from sglang.srt.environ import envs
from sglang.srt.layers.attention.utils import create_flashinfer_kv_indices_triton
from sglang.srt.layers.dp_attention import (
    get_attention_tp_group,
    is_dp_attention_enabled,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.sampler import apply_custom_logit_processor
from sglang.srt.managers.overlap_utils import FutureIndices
from sglang.srt.managers.schedule_batch import (
    FINISH_LENGTH,
    FINISH_MATCHED_STR,
    FINISH_MATCHED_TOKEN,
    ScheduleBatch,
)
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.common import (
    alloc_paged_token_slots_extend,
    alloc_token_slots,
    alloc_verify_cp_interleaved,
    get_last_loc,
    is_lc_cp_enabled,
)
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
from sglang.srt.server_args import get_global_server_args
from sglang.srt.speculative.eagle_info_v2 import (
    EagleDraftInputV2Mixin,
    EagleVerifyInputV2Mixin,
)
from sglang.srt.speculative.eagle_utils import verify_tree_greedy_func
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.srt.speculative.spec_utils import (
    SIMULATE_ACC_LEN,
    TREE_SPEC_KERNEL_AVAILABLE,
    align_evict_mask_to_page_size,
    align_evict_mask_to_page_size_native,
    assign_req_to_token_pool_func,
    create_extend_after_decode_spec_info,
    create_extend_after_decode_spec_info_native,
    create_num_accepted_drafts_filter,
    filter_finished_cache_loc_kernel,
    generate_simulated_accept_index,
    get_src_tgt_cache_loc,
    get_target_cache_loc,
)
from sglang.srt.utils import is_cuda, is_cpu_920f, is_musa, next_power_of_2

if is_cuda() or is_musa():
    from sgl_kernel import (
        top_k_renorm_prob,
        top_p_renorm_prob,
        tree_speculative_sampling_target_only,
    )

logger = logging.getLogger(__name__)


def _kunpeng_finish_inputs(batch, device):
    """Pack termination constraints for an uncached verify batch."""
    max_new_tokens = torch.tensor(
        [r.sampling_params.max_new_tokens for r in batch.reqs],
        dtype=torch.int32,
        device=device,
    )
    vocab_size = torch.tensor(
        [r.vocab_size for r in batch.reqs], dtype=torch.int32, device=device
    )
    stop_sets = []
    eos_sets = []
    for r in batch.reqs:
        stop_sets.append(list(r.sampling_params.stop_token_ids or []))
        eos_set = list(r.eos_token_ids or [])
        if r.tokenizer is not None:
            if r.tokenizer.eos_token_id is not None:
                eos_set.append(r.tokenizer.eos_token_id)
            eos_set.extend(r.tokenizer.additional_stop_token_ids or [])
        eos_sets.append(eos_set)
    stop_flat, stop_off = _pack_id_sets(stop_sets, device)
    eos_flat, eos_off = _pack_id_sets(eos_sets, device)
    ignore_eos = torch.tensor(
        [bool(r.sampling_params.ignore_eos) for r in batch.reqs],
        dtype=torch.bool,
        device=device,
    )

    return max_new_tokens, vocab_size, stop_flat, stop_off, eos_flat, eos_off, ignore_eos


def _pack_id_sets(seqs, device):
    """Pack a list of per-request id sets into (flat, offsets) int32 tensors."""
    offsets = [0]
    total = 0
    for s in seqs:
        total += len(s)
        offsets.append(total)
    flat = torch.tensor(
        [x for s in seqs for x in s], dtype=torch.int32, device=device
    )
    off = torch.tensor(offsets, dtype=torch.int32, device=device)
    return flat, off


# kunpeng verify 长度元数据的常数步偏移 [1..draft_token_num]：
# 只作为 `seq_lens[:, None] + offset` 的只读操作数，跨迭代缓存复用，
# 免去每次 verify 的 arange kernel。
_KUNPENG_VERIFY_OFFSET_CACHE: dict = {}


def _kunpeng_verify_step_offset(draft_token_num: int, dtype, device) -> torch.Tensor:
    key = (draft_token_num, dtype, str(device))
    t = _KUNPENG_VERIFY_OFFSET_CACHE.get(key)
    if t is None:
        t = torch.arange(
            1, draft_token_num + 1, dtype=dtype, device=device
        ).unsqueeze(0)
        _KUNPENG_VERIFY_OFFSET_CACHE[key] = t
    return t


@dataclass
class EagleVerifyInput(SpecInput, EagleVerifyInputV2Mixin):
    draft_token: torch.Tensor
    custom_mask: torch.Tensor
    positions: torch.Tensor
    retrieve_index: torch.Tensor
    retrieve_next_token: torch.Tensor
    retrieve_next_sibling: torch.Tensor
    retrieve_cum_len: torch.Tensor
    spec_steps: int
    topk: int
    draft_token_num: int
    capture_hidden_mode: CaptureHiddenMode
    seq_lens_sum: int
    seq_lens_cpu: torch.Tensor
    grammar: BaseGrammarObject = None

    # Shape info for padding
    num_tokens_per_req: int = -1  # -1 auto-fills from draft_token_num.

    # Worker-owned eligibility; excluded from the public constructor.
    _kunpeng_attached_qwen_greedy: bool = field(default=False, init=False, repr=False)

    # Layer-independent verify-row metadata for the Kunpeng native attention:
    # built once per verify (in prepare_for_verify) so the per-layer call does
    # not rebuild an arange/repeat_interleave 16+ times inside the graph.
    _kunpeng_verify_requests: torch.Tensor = field(
        default=None, init=False, repr=False
    )
    _kunpeng_verify_lengths: torch.Tensor = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self):
        super().__init__(SpecInputType.EAGLE_VERIFY)
        if self.num_tokens_per_req < 0:
            self.num_tokens_per_req = self.draft_token_num

    def get_spec_adjust_token_coefficient(self) -> Tuple[int, int]:
        return self.draft_token_num, self.draft_token_num

    @classmethod
    def create_idle_input(
        cls, topk: int, spec_steps: int, num_verify_tokens: int, device: str = "cuda"
    ):
        return cls(
            draft_token=torch.empty((0,), dtype=torch.long, device=device),
            custom_mask=torch.full((0,), True, dtype=torch.bool, device=device),
            positions=torch.empty((0,), dtype=torch.int64, device=device),
            retrieve_index=torch.full(
                (0, num_verify_tokens), -1, dtype=torch.long, device=device
            ),
            retrieve_next_token=torch.full(
                (0, num_verify_tokens), -1, dtype=torch.long, device=device
            ),
            retrieve_next_sibling=torch.full(
                (0, num_verify_tokens), -1, dtype=torch.long, device=device
            ),
            retrieve_cum_len=None,
            topk=topk,
            draft_token_num=num_verify_tokens,
            spec_steps=spec_steps,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            seq_lens_sum=0,
            seq_lens_cpu=torch.empty((0,), dtype=torch.int32),
        )

    def prepare_for_verify(self, batch: ScheduleBatch, page_size: int):

        if batch.forward_mode.is_idle():
            return

        batch.input_ids = self.draft_token

        policy = getattr(self, "verify_policy", None)
        tail = policy.page_tail(self, batch, page_size) if policy else None
        if tail is not None:
            from sglang.srt.speculative.kunpeng_sched_spans import span
            with span("hit_verify_tail"):
                batch.out_cache_loc, self.last_loc = tail
        elif page_size == 1:
            batch.out_cache_loc = alloc_token_slots(
                batch.tree_cache,
                len(batch.input_ids),
            )
            end_offset = batch.seq_lens + self.draft_token_num
        elif is_lc_cp_enabled():
            # Long-context decode CP: the verify draft tokens must follow the
            # interleaved KV layout (page p -> rank p % cp_size) so each draft
            # K/V lands on exactly one rank; foreign positions get -1 and the
            # KV write skips them. The new range [prefix_len, seq_len) usually
            # falls INSIDE the prefix's last page, so the slots must CONTINUE
            # that page (alloc_verify_cp_interleaved). Using the receive-style
            # alloc_decode_cp_interleaved (ceil page arithmetic) would skip
            # those positions and leave the draft K/V unallocated
            # (req_to_token = -1), corrupting every later attention.
            prefix_lens_cpu = batch.seq_lens_cpu
            end_offset_cpu = prefix_lens_cpu + self.draft_token_num
            end_offset = batch.seq_lens + self.draft_token_num
            last_loc = get_last_loc(
                batch.req_to_token_pool.req_to_token,
                batch.req_pool_indices,
                batch.seq_lens,
            )
            batch.out_cache_loc = alloc_verify_cp_interleaved(
                tree_cache=batch.tree_cache,
                prefix_lens_cpu=prefix_lens_cpu,
                seq_lens_cpu=end_offset_cpu,
                last_loc=last_loc,
                extend_num_tokens=len(batch.input_ids),
            )
            self.last_loc = last_loc
            if batch.out_cache_loc is None:
                raise RuntimeError(
                    "Long-context decode CP: verify KV allocation failed "
                    "(out of memory)"
                )
        else:
            prefix_lens = batch.seq_lens
            prefix_lens_cpu = batch.seq_lens_cpu
            end_offset = prefix_lens + self.draft_token_num
            end_offset_cpu = prefix_lens_cpu + self.draft_token_num
            last_loc = get_last_loc(
                batch.req_to_token_pool.req_to_token,
                batch.req_pool_indices,
                prefix_lens,
            )
            batch.out_cache_loc = alloc_paged_token_slots_extend(
                batch.tree_cache,
                prefix_lens,
                prefix_lens_cpu,
                end_offset,
                end_offset_cpu,
                last_loc,
                len(batch.input_ids),
            )
            self.last_loc = last_loc

        if tail is None:
            bs = batch.batch_size()
            assign_req_to_token_pool_func(
                batch.req_pool_indices,
                batch.req_to_token_pool.req_to_token,
                batch.seq_lens,
                end_offset,
                batch.out_cache_loc,
                bs,
            )

        # Layer-independent row metadata for the Kunpeng native verify
        # attention: one (request, kv length) pair per verify row. Building it
        # once here keeps an arange + repeat_interleave out of every layer's
        # captured attention call.
        if getattr(self, "_kunpeng_skip_gqa_rows", False):
            # Keep the native verify path and GDN checkpoints. The hybrid
            # graph binder ignores None, including on reused verify inputs.
            self._kunpeng_verify_requests = None
            self._kunpeng_verify_lengths = None
        elif self._kunpeng_attached_qwen_greedy:
            self._kunpeng_verify_requests = batch.req_pool_indices.repeat_interleave(
                self.draft_token_num
            )
            self._kunpeng_verify_lengths = (
                batch.seq_lens[:, None]
                + _kunpeng_verify_step_offset(
                    self.draft_token_num, batch.seq_lens.dtype, batch.seq_lens.device
                )
            ).reshape(-1)

        if getattr(batch.tree_cache, "requires_aligned_chunk_snapshots", False):
            # This tree publishes only prefill checkpoints. Keep normal accepted-step commit,
            # but never submit legacy ping-pong history IDs as active rows.
            batch.mamba_track_indices = None
            batch.mamba_track_mask = None
            batch.mamba_track_seqlens = None
        elif get_global_server_args().enable_mamba_extra_buffer():
            batch.mamba_track_indices = torch.tensor(
                [
                    req.mamba_ping_pong_track_buffer[req.mamba_next_track_idx]
                    for req in batch.reqs
                ],
                dtype=torch.int64,
                device=batch.device,
            )
            batch.mamba_track_mask = None
            batch.mamba_track_seqlens = None

    def generate_attn_arg_prefill(
        self,
        req_pool_indices: torch.Tensor,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        req_to_token: torch.Tensor,
    ):
        device = req_pool_indices.device
        batch_size = len(req_pool_indices)
        qo_indptr = torch.arange(
            0,
            (1 + batch_size) * self.draft_token_num,
            step=self.draft_token_num,
            dtype=torch.int32,
            device=device,
        )
        cum_kv_seq_len = torch.zeros(
            (batch_size + 1,), dtype=torch.int32, device=device
        )

        paged_kernel_lens = paged_kernel_lens + self.draft_token_num
        cum_kv_seq_len[1:] = torch.cumsum(paged_kernel_lens, dim=0)

        kv_indices = torch.empty(
            paged_kernel_lens_sum + self.draft_token_num * batch_size,
            dtype=torch.int32,
            device=device,
        )
        create_flashinfer_kv_indices_triton[(batch_size,)](
            req_to_token,
            req_pool_indices,
            paged_kernel_lens,
            cum_kv_seq_len,
            None,
            kv_indices,
            req_to_token.size(1),
        )
        mask_numel = (
            paged_kernel_lens_sum * self.draft_token_num
            + (self.draft_token_num**2) * batch_size
        )
        if self.custom_mask.numel() < mask_numel:
            # FIXME(attn): temporary fix for custom mask padding with cuda graph
            self.custom_mask = torch.cat(
                [
                    self.custom_mask,
                    torch.full(
                        (mask_numel - self.custom_mask.numel(),),
                        True,
                        dtype=torch.bool,
                        device=device,
                    ),
                ],
                dim=0,
            )

        return kv_indices, cum_kv_seq_len, qo_indptr, self.custom_mask

    def _verify_kunpeng(
        self,
        batch: ScheduleBatch,
        logits_output: LogitsProcessorOutput,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        page_size: int,
    ):
        """Fused 920F pure-token MTP verify (single C++ kernel, no tensor index).

        The whole verify pipeline (argmax/probability accept, finish detection,
        evict page alignment, compact gathers, req_to_token scatter, seq_lens
        update) runs inside one `verify_mtp_kunpeng` call under a single GIL
        release.  All tensor index / intermediate mask tensors are eliminated;
        the kernel returns already-compact results that this thin Python shell
        consumes to write per-request Req state (Python objects) and to
        assemble the EagleVerifyOutput.

        Greedy batches run the original argmax chain; non-greedy batches run
        the target-only rejection sampler (draft probability treated as 1
        since sglang does not store draft probs): draft token j is accepted
        iff coin <= p_target(j) under the per-req temperature / top-k / top-p
        renorm, and on rejection the recovered token is drawn from the anchor
        row distribution excluding the draft token; full acceptance samples a
        bonus token from the last anchor row.  The coins are drawn here with
        torch.rand in the same order as the official probability path
        (rand_like(candidates) then rand(bs)) so the RNG stream matches and
        stays reproducible under a global seed.

        Returns the same EagleVerifyOutput contract as the official `verify`
        (including the `accepted_indices=None` marker consumed by
        `gather_index_cpu` to skip the aten::index path).
        """
        device = batch.device
        bs = self.retrieve_index.shape[0]
        nv = self.draft_token_num

        candidates = self.draft_token.reshape(bs, nv)

        # ── Pack per-request pure-token finish parameters ─────────────────
        # The stop/eos sets always carry the REAL per-req token ids (never
        # emptied as a proxy for a policy); `ignore_eos` is passed as an
        # explicit per-req flag that gates the matching block inside the
        # kernel, mirroring the early-return of
        # `Req._check_token_based_finish`.  Tokenizer-derived eos ids are
        # folded per-req into the eos set (same conditions as the Python
        # `req.tokenizer is not None` checks in `_check_token_based_finish`),
        # replacing the removed batch-wide `use_tokenizer_eos`/`tokenizer_eos`
        # kernel arguments.
        output_ids_len = torch.tensor(
            [len(r.output_ids) for r in batch.reqs],
            dtype=torch.int64,
            device=device,
        )
        policy = getattr(self, "verify_policy", None)
        finish_args = (policy.finish_inputs(batch, device, _kunpeng_finish_inputs)
                       if policy else _kunpeng_finish_inputs(batch, device))
        max_new_tokens, vocab_size, stop_flat, stop_off, eos_flat, eos_off, ignore_eos = finish_args

        # ── Standard-sampling parameters (empty for greedy batches) ──────
        # Per-req values come straight from sampling_params (same packing
        # pattern as the finish parameters), which also sidesteps the official
        # path's sampling_info deepcopy/filter_batch dance.  The coin tensors
        # mirror the official probability path's RNG consumption order:
        # torch.rand_like(candidates) first, then torch.rand((bs,)).
        is_all_greedy = batch.sampling_info.is_all_greedy
        if not is_all_greedy:
            temperatures = torch.tensor(
                [r.sampling_params.temperature for r in batch.reqs],
                dtype=torch.float32,
                device=device,
            )
            top_ks = torch.tensor(
                [r.sampling_params.top_k for r in batch.reqs],
                dtype=torch.int32,
                device=device,
            )
            top_ps = torch.tensor(
                [r.sampling_params.top_p for r in batch.reqs],
                dtype=torch.float32,
                device=device,
            )
            global_server_args = get_global_server_args()
            threshold_single = (
                global_server_args.speculative_accept_threshold_single
            )
            threshold_acc = global_server_args.speculative_accept_threshold_acc
            coins = torch.rand((bs, nv), dtype=torch.float32, device=device)
            coins_final = torch.rand((bs,), dtype=torch.float32, device=device)
        else:
            temperatures = torch.empty((0,), dtype=torch.float32, device=device)
            top_ks = temperatures
            top_ps = temperatures
            coins = temperatures
            coins_final = temperatures
            threshold_single = 1.0
            threshold_acc = 1.0

        # ── Single fused C++ kernel (GIL released, multi-core) ───────────
        compact = getattr(
            getattr(batch.model_config, "hf_text_config", None), "model_type", None
        ) == "qwen4_exp_text"
        kernel, extra, tokens_only, packed = None, (), False, False
        if policy:
            kernel, extra, tokens_only, packed = policy.select(
                self, batch, logits_output, compact, is_all_greedy, nv
            )
        verify = kernel or (
            torch.ops.sgl_kernel.verify_mtp_compact_kunpeng
            if compact else torch.ops.sgl_kernel.verify_mtp_kunpeng
        )
        (
            num_accepted,
            finished,
            finish_reason,
            finish_matched,
            finish_len,
            accepted_tokens,
            accepted_offsets,
            accepted_cache_loc,
            accepted_verified_id,
            accepted_logits,
            accepted_hidden,
            _unfinished_index,
            unfinished_num_accepted,
            _unfinished_cache_loc,
            unfinished_verified_id,
            _unfinished_logits,
            unfinished_hidden,
            free_cache_loc,
        ) = verify(
            logits_output.next_token_logits.contiguous(),
            logits_output.hidden_states.contiguous()
            if logits_output.hidden_states is not None
            else torch.empty((0,), dtype=torch.bfloat16, device=device),
            candidates,
            self.retrieve_index,
            batch.seq_lens,
            batch.out_cache_loc,
            output_ids_len,
            max_new_tokens,
            vocab_size,
            stop_flat,
            stop_off,
            eos_flat,
            eos_off,
            ignore_eos,
            nv,
            page_size,
            batch.req_pool_indices,
            batch.req_to_token_pool.req_to_token,
            batch.seq_lens_cpu,
            temperatures,
            top_ks,
            top_ps,
            threshold_single,
            threshold_acc,
            coins,
            coins_final,
            *extra,
        )
        bucket_owner = None
        if packed and accepted_hidden.size(0) > accepted_cache_loc.numel():
            bucket_owner = accepted_hidden
            accepted_hidden = bucket_owner[:accepted_cache_loc.numel()]

        # ── Thin Python shell (per-req Req state only) ───────────────────
        num_accepted_cpu = num_accepted.tolist()
        accepted_tokens_cpu = accepted_tokens.tolist()
        accepted_offsets_cpu = accepted_offsets.tolist()
        finished_cpu = finished.tolist()
        # On unfinished chains no request consumes finish details.
        if any(finished_cpu):
            finish_reason_cpu = finish_reason.tolist()
            finish_matched_cpu = finish_matched.tolist()
            finish_len_cpu = finish_len.tolist()

        has_finished = False
        unfinished_index = []
        num_accepted_drafts_list = []
        num_accepted_tokens_list = []
        think_end_id = batch.model_config.think_end_id

        for i, req in enumerate(batch.reqs):
            num_acc = num_accepted_cpu[i]
            off0 = accepted_offsets_cpu[i]
            # Compact row segment (fixed-size row, -1 padding after num_acc).
            tok = accepted_tokens_cpu[off0 : off0 + num_acc]
            if tok:
                req.output_ids.extend(tok)
                if req.require_reasoning and think_end_id is not None:
                    req.update_reasoning_tokens(tok, think_end_id)
            if finished_cpu[i]:
                has_finished = True
                reason = finish_reason_cpu[i]
                if reason == 0:
                    req.finished_reason = FINISH_LENGTH(length=finish_matched_cpu[i])
                elif reason == 1:
                    req.finished_reason = FINISH_MATCHED_TOKEN(
                        matched=finish_matched_cpu[i]
                    )
                else:
                    req.finished_reason = FINISH_MATCHED_STR(matched="NaN happened")
                req.finished_len = finish_len_cpu[i]
            elif req.to_finish is not None:
                # The kernel cannot see scheduler-side aborts/timeout
                # (`req.to_finish`).  Consume it here so the last rank is the
                # single finish arbiter for conditions outside the kernel's
                # token sets: the req enters the has_finished branch below
                # (shrunken draft_input -> -1 draft placeholder), which the
                # non-last ranks mirror via the `-1` placeholder reconciliation.
                req.finished_reason = req.to_finish
                req.to_finish = None
                has_finished = True
            # KV tracking (num_accepted includes the root, matching Python)
            req.kv_committed_len += num_acc
            req.kv_allocated_len = req.kv_committed_len
            if not req.finished():
                unfinished_index.append(i)
            req.spec_verify_ct += 1
            accepted_draft_tokens = num_acc - 1
            req.spec_accepted_drafts += accepted_draft_tokens
            req.update_spec_acceptance_histogram(accepted_draft_tokens)
            num_accepted_drafts_list.append(accepted_draft_tokens)
            num_accepted_tokens_list.append(num_acc)
        # Free the KV cache for unaccepted tokens (already page-aligned and
        # compacted inside the kernel -> no boolean index here).
        token_to_kv_pool_allocator.free(free_cache_loc)

        # Accepted compact results (no tensor index; `gather_index_cpu`
        # recognises accepted_indices=None and skips the aten::index path).
        verified_id = accepted_verified_id
        batch.out_cache_loc = accepted_cache_loc
        logits_output.next_token_logits = None if tokens_only else accepted_logits
        if logits_output.hidden_states is not None:
            logits_output.hidden_states = accepted_hidden
        # seq_lens / seq_lens_cpu were already incremented by the kernel.
        num_accepted_drafts = num_accepted - 1

        if not has_finished:
            reuse_counts = packed and policy.reuse_counts
            draft_input = EagleDraftInput(
                hidden_states=accepted_hidden,
                verified_id=verified_id,
                num_accepted_drafts=num_accepted_drafts,
                num_accepted_tokens=num_accepted if reuse_counts else num_accepted_drafts + 1,
                num_accepted_drafts_cpu=num_accepted_drafts_list,
                num_accepted_tokens_cpu=num_accepted_tokens_list,
                seq_lens_for_draft_extend=batch.seq_lens,
                seq_lens_for_draft_extend_cpu=batch.seq_lens_cpu,
                req_pool_indices_for_draft_extend=batch.req_pool_indices,
            )
            if reuse_counts:
                draft_input.owns_accepted_counts = True
                draft_input.extend_policy = policy
            if bucket_owner is not None:
                draft_input.hidden_storage = bucket_owner

            return EagleVerifyOutput(
                draft_input=draft_input,
                logits_output=logits_output,
                verified_id=verified_id,
                num_accepted_drafts_per_req_cpu=draft_input.num_accepted_drafts_cpu,
                accepted_indices=None,
            )
        else:
            if len(unfinished_index) > 0:
                draft_input_num_accepted_drafts_cpu = [
                    num_accepted_drafts_list[i] for i in unfinished_index
                ]
                draft_input_num_accepted_tokens_cpu = [
                    num_accepted_tokens_list[i] for i in unfinished_index
                ]
                # Select per-unfinished-req values via Python list comprehensions
                # (no tensor index on the hot path).
                seq_lens_for_draft_extend = torch.tensor(
                    [batch.seq_lens[i].item() for i in unfinished_index],
                    dtype=torch.int64,
                    device=device,
                )
                seq_lens_for_draft_extend_cpu = torch.tensor(
                    [batch.seq_lens_cpu[i].item() for i in unfinished_index],
                    dtype=torch.int32,
                    device=device,
                )
                req_pool_indices_for_draft_extend = torch.tensor(
                    [batch.req_pool_indices[i].item() for i in unfinished_index],
                    dtype=torch.int64,
                    device=device,
                )
                draft_loc = _unfinished_cache_loc
                if compact and _unfinished_index.tolist() != unfinished_index:
                    # Scheduler-side aborts are invisible to the native verifier.
                    rows = [sum(num_accepted_tokens_list[:r]) + j for r in unfinished_index
                            for j in range(num_accepted_tokens_list[r])]
                    take = torch.tensor(rows, device=device, dtype=torch.int64)
                    draft_loc = accepted_cache_loc.index_select(0, take)
                    unfinished_verified_id = verified_id.index_select(0, take)
                    if accepted_hidden is not None:
                        unfinished_hidden = accepted_hidden.index_select(0, take)
                    unfinished_num_accepted = num_accepted.new_tensor(draft_input_num_accepted_tokens_cpu)
                draft_input = EagleDraftInput(
                    hidden_states=unfinished_hidden,
                    verified_id=unfinished_verified_id,
                    num_accepted_drafts=unfinished_num_accepted - 1,
                    num_accepted_tokens=unfinished_num_accepted,
                    num_accepted_drafts_cpu=draft_input_num_accepted_drafts_cpu,
                    num_accepted_tokens_cpu=draft_input_num_accepted_tokens_cpu,
                    seq_lens_for_draft_extend=seq_lens_for_draft_extend,
                    seq_lens_for_draft_extend_cpu=seq_lens_for_draft_extend_cpu,
                    req_pool_indices_for_draft_extend=req_pool_indices_for_draft_extend,
                )
                if compact:
                    draft_input.unfinished_cache_loc = draft_loc

            else:
                draft_input = EagleDraftInput.create_idle_input(
                    device=batch.device,
                    hidden_size=batch.model_config.spec_hidden_size,
                    dtype=batch.model_config.dtype,
                    topk=self.topk,
                    capture_hidden_mode=CaptureHiddenMode.LAST,
                )

            return EagleVerifyOutput(
                draft_input=draft_input,
                logits_output=logits_output,
                verified_id=verified_id,
                num_accepted_drafts_per_req_cpu=num_accepted_drafts_list,
                accepted_indices=None,
            )

    def verify(
        self,
        batch: ScheduleBatch,
        logits_output: LogitsProcessorOutput,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        page_size: int,
        vocab_mask: Optional[torch.Tensor] = None,  # For grammar
    ) -> torch.Tensor:
        """
        Verify and find accepted tokens based on logits output and batch
        (which contains spec decoding information).

        WARNING: This API in-place modifies the states of logits_output

        This API updates values inside logits_output based on the accepted
        tokens. I.e., logits_output.next_token_logits only contains
        accepted token logits.
        """
        if batch.forward_mode.is_idle():
            return EagleVerifyOutput(
                draft_input=EagleDraftInput.create_idle_input(
                    device=batch.device,
                    hidden_size=batch.model_config.spec_hidden_size,
                    dtype=batch.model_config.dtype,
                    topk=self.topk,
                    capture_hidden_mode=CaptureHiddenMode.LAST,
                ),
                logits_output=logits_output,
                verified_id=torch.empty(0, dtype=torch.long, device=batch.device),
                num_accepted_drafts_per_req_cpu=[],
                accepted_indices=torch.full(
                    (0, self.spec_steps + 1),
                    -1,
                    dtype=torch.int32,
                    device=batch.device,
                ),
            )

        bs = self.retrieve_index.shape[0]
        candidates = self.draft_token.reshape(bs, self.draft_token_num)

        # ── Kunpeng 920F pure-token MTP: fused single-C-kernel verify. ──
        # Active only for the same guard as the removed `_finish_check_cpu`:
        # topk==1 chain, no grammar / stop-strs / regex.  Greedy batches run
        # the argmax chain inside the kernel; non-greedy batches run the
        # target-only rejection sampler
        # (draft probability treated as 1, rejection resamples from the anchor
        # row excluding the draft token).  The whole pipeline (finish
        # detection, evict page alignment, compact gathers, req_to_token
        # scatter, seq_lens update) runs inside one C++ kernel; this branch
        # returns early and keeps the official verify flow intact.
        # Note: non-greedy batches with penalties / logit_bias keep the
        # pre-existing behavior (verified by argmax); penalties are not
        # modeled inside the fused kernel.
        if (
            is_cpu_920f()
            and self.topk == 1
            and not any(r.grammar is not None for r in batch.reqs)
            and not any(
                r.sampling_params.stop_strs or r.sampling_params.stop_regex_strs
                for r in batch.reqs
            )
        ):
            return self._verify_kunpeng(
                batch, logits_output, token_to_kv_pool_allocator, page_size
            )

        sampling_info = batch.sampling_info

        predict_shape = list(logits_output.next_token_logits.shape)[:-1]
        predict_shape[-1] += 1
        predict = torch.empty(predict_shape, dtype=torch.int32, device=batch.device)
        accept_index = torch.full(
            (bs, self.spec_steps + 1), -1, dtype=torch.int32, device=batch.device
        )
        num_accepted_drafts = torch.empty((bs,), dtype=torch.int32, device=batch.device)

        if bs != len(sampling_info):
            sampling_info = copy.deepcopy(sampling_info)
            # NOTE: retrieve_index are the indices of the requests that are kept.
            sampling_info.filter_batch(
                self.retrieve_index.tolist(), self.retrieve_index
            )

        # Apply the custom logit processors if registered in the sampling info.
        if sampling_info.has_custom_logit_processor:
            apply_custom_logit_processor(
                logits_output.next_token_logits,
                sampling_info,
                num_tokens_in_batch=self.draft_token_num,
            )

        # Apply penalty
        if (
            sampling_info.penalizer_orchestrator.is_required
            or sampling_info.logit_bias is not None
        ):
            # This is a relaxed version of penalties for speculative decoding.
            sampling_info.penalizer_orchestrator.apply(
                logits_output.next_token_logits, repeat=self.draft_token_num
            )
            if sampling_info.logit_bias is not None:
                logits_output.next_token_logits.add_(
                    torch.repeat_interleave(
                        sampling_info.logit_bias, self.draft_token_num, dim=0
                    )
                )

        # Apply grammar mask
        if vocab_mask is not None:
            assert self.grammar is not None
            self.grammar.apply_vocab_mask(
                logits=logits_output.next_token_logits, vocab_mask=vocab_mask
            )

        # Sample tokens. Force greedy sampling on AMD
        is_all_greedy = sampling_info.is_all_greedy
        if (not is_all_greedy) and (not TREE_SPEC_KERNEL_AVAILABLE):
            logger.warning(
                "Tree speculative sampling kernel unavailable (likely AMD/HIP build). "
                "Falling back to greedy verification."
            )

        if is_all_greedy or not TREE_SPEC_KERNEL_AVAILABLE:
            logits = logits_output.next_token_logits
            if (
                self._kunpeng_attached_qwen_greedy
                and is_all_greedy
                and is_cpu_920f()
                and logits.device.type == "cpu"
                and logits.dtype == torch.bfloat16
                and logits.ndim == 2
                and logits.is_contiguous()
                and logits.shape[0] == bs * self.draft_token_num
                and logits.shape[1] > 0
            ):
                # Match the existing CPU greedy sampler's tie policy on the
                # same processed BF16 logits; do not run preprocessing twice.
                height, width = logits.shape
                target_predict = torch.empty(
                    height, dtype=torch.int64, device=logits.device
                )
                token_probs = torch.empty(
                    height, dtype=torch.float32, device=logits.device
                )
                torch.ops.sgl_kernel.argmax_kunpeng(
                    logits, target_predict, token_probs, height, width
                )
            else:
                target_predict = torch.argmax(logits, dim=-1)
            target_predict = target_predict.reshape(bs, self.draft_token_num)
            predict, accept_index, num_accepted_drafts = verify_tree_greedy_func(
                predicts=predict,  # mutable
                accept_index=accept_index,  # mutable
                accept_token_num=num_accepted_drafts,  # mutable
                candidates=candidates,
                retrieve_index=self.retrieve_index,
                retrieve_next_token=self.retrieve_next_token,
                retrieve_next_sibling=self.retrieve_next_sibling,
                target_predict=target_predict,
                topk=self.topk,
            )

        else:
            # apply temperature and get target probs
            expanded_temperature = torch.repeat_interleave(
                sampling_info.temperatures, self.draft_token_num, dim=0
            )  # (bs * draft_token_num, 1)

            target_probs = F.softmax(
                logits_output.next_token_logits / expanded_temperature, dim=-1
            )  # (bs * draft_token_num, vocab_size)
            target_probs = top_k_renorm_prob(
                target_probs,
                torch.repeat_interleave(
                    sampling_info.top_ks, self.draft_token_num, dim=0
                ),
            )  # (bs * draft_token_num, vocab_size)
            if sampling_info.need_top_p_sampling:
                target_probs = top_p_renorm_prob(
                    target_probs,
                    torch.repeat_interleave(
                        sampling_info.top_ps, self.draft_token_num, dim=0
                    ),
                )
            target_probs = target_probs.reshape(bs, self.draft_token_num, -1)

            draft_probs = torch.zeros(
                target_probs.shape, dtype=torch.float32, device=batch.device
            )

            # coins for rejection sampling
            coins = torch.rand_like(
                candidates, dtype=torch.float32, device=batch.device
            )
            # coins for final sampling
            coins_for_final_sampling = torch.rand(
                (bs,), dtype=torch.float32, device=batch.device
            )
            tree_speculative_sampling_target_only(
                predicts=predict,  # mutable
                accept_index=accept_index,  # mutable
                accept_token_num=num_accepted_drafts,  # mutable
                candidates=candidates,
                # kwarg LHS retained as `retrive_*` to match sgl_kernel op schema.
                retrive_index=self.retrieve_index,
                retrive_next_token=self.retrieve_next_token,
                retrive_next_sibling=self.retrieve_next_sibling,
                uniform_samples=coins,
                uniform_samples_for_final_sampling=coins_for_final_sampling,
                target_probs=target_probs,
                draft_probs=draft_probs,
                threshold_single=get_global_server_args().speculative_accept_threshold_single,
                threshold_acc=get_global_server_args().speculative_accept_threshold_acc,
                deterministic=True,
            )

            # Sync sampling results across TP ranks: different GPUs may
            # produce slightly different target_probs due to floating-point
            # non-determinism in softmax/top_k/top_p, causing different
            # sampled tokens. Broadcast from rank 0 to ensure consistency.
            tp_group = (
                get_attention_tp_group()
                if is_dp_attention_enabled()
                else get_tp_group()
            )
            if tp_group.world_size > 1:
                tp_group.broadcast(predict, src=0)
                tp_group.broadcast(accept_index, src=0)
                tp_group.broadcast(num_accepted_drafts, src=0)

        if SIMULATE_ACC_LEN > 0.0:
            # Do simulation
            accept_index = generate_simulated_accept_index(
                accept_index=accept_index,
                predict=predict,  # mutable
                num_accepted_drafts=num_accepted_drafts,  # mutable
                bs=bs,
                spec_steps=self.spec_steps,
            )

        unfinished_index = []
        unfinished_accept_index = []
        accept_index_cpu = accept_index.tolist()
        predict_cpu = predict.tolist()
        has_finished = False
        think_end_id = batch.model_config.think_end_id

        # Iterate every accepted token and check if req has finished after append the token
        # should be checked BEFORE free kv cache slots
        for i, (req, accept_index_row) in enumerate(zip(batch.reqs, accept_index_cpu)):
            num_accepted = 0
            for j, idx in enumerate(accept_index_row):
                if idx == -1:
                    break
                num_accepted += 1
                id = predict_cpu[idx]
                req.output_ids.append(id)
                if req.require_reasoning and think_end_id is not None:
                    req.update_reasoning_tokens(id, think_end_id)
                req.check_finished()
                if not req.finished() and req.grammar is not None:
                    try:
                        req.grammar.accept_token(id)
                    except ValueError as e:
                        logger.info(
                            f"{i=}, {req=}\n" f"{accept_index=}\n" f"{predict=}\n"
                        )
                        raise e
                    req.check_finished()
                if req.finished():
                    has_finished = True
                    # set all tokens after finished token to -1 and break
                    accept_index[i, j + 1 :] = -1
                    break
            # Update KV cache tracking for the accepted tokens
            req.kv_committed_len += num_accepted
            req.kv_allocated_len = req.kv_committed_len
            if not req.finished():
                unfinished_index.append(i)
                if idx == -1:
                    unfinished_accept_index.append(accept_index[i, :j])
                else:
                    unfinished_accept_index.append(accept_index[i])
            req.spec_verify_ct += 1
            accepted_draft_tokens = sum(1 for idx in accept_index_row if idx != -1) - 1
            req.spec_accepted_drafts += accepted_draft_tokens
            req.update_spec_acceptance_histogram(accepted_draft_tokens)

        if has_finished:
            num_accepted_drafts = (accept_index != -1).sum(dim=1) - 1

        # ── shared compaction + KV eviction ──
        num_accepted_drafts_cpu = num_accepted_drafts.cpu()
        num_accepted_tokens_cpu = num_accepted_drafts_cpu + 1
        num_accepted_drafts_list = num_accepted_drafts_cpu.tolist()
        num_accepted_tokens_list = num_accepted_tokens_cpu.tolist()

        accept_index = accept_index[accept_index != -1]
        verified_id = predict[accept_index]
        evict_mask = torch.full_like(self.draft_token, True, dtype=torch.bool)
        evict_mask[accept_index] = False

        # Free the KV cache for unaccepted tokens
        if page_size == 1:
            # TODO: boolean array index leads to a device sync. Remove it.
            free_loc = batch.out_cache_loc[evict_mask]
            if is_lc_cp_enabled():
                # Interleaved layout: foreign positions carry -1 and were
                # never written on this rank; only its own slots can be freed.
                free_loc = free_loc[free_loc >= 0]
            token_to_kv_pool_allocator.free(free_loc)
        else:
            if self.topk == 1:
                if is_lc_cp_enabled():
                    # Interleaved layout: rejected draft slots share their
                    # physical page with LIVE prefix/accepted tokens (the
                    # whole logical page belongs to one rank), and free()
                    # releases WHOLE pages -- freeing here would recycle
                    # pages whose other slots are still referenced by
                    # req_to_token and later overwrite live KV when the page
                    # is re-allocated. The rejected slots are re-assigned to
                    # the same values next round anyway (last_loc + 1
                    # continuation in alloc_verify_cp_interleaved), and the
                    # pages are released when the request finishes. Skip the
                    # free entirely.
                    pass
                else:
                    # Only evict full empty page. Do not evict partial empty page
                    if is_cpu_920f():
                        align_evict_mask_to_page_size_native(
                            batch.seq_lens,
                            evict_mask,
                            page_size,
                            self.draft_token_num,
                        )
                    else:
                        align_evict_mask_to_page_size[len(batch.seq_lens),](
                            batch.seq_lens,
                            evict_mask,
                            page_size,
                            self.draft_token_num,
                            next_power_of_2(self.draft_token_num),
                        )
                    free_loc = batch.out_cache_loc[evict_mask]
                    token_to_kv_pool_allocator.free(free_loc)
            else:
                # Shift the accepted tokens to the beginning.
                # Only evict the last part
                src_cache_loc, tgt_cache_loc, to_free_num_slots = get_src_tgt_cache_loc(
                    batch.seq_lens,
                    batch.out_cache_loc,
                    accept_index,
                    num_accepted_drafts,
                    self.draft_token_num,
                    page_size,
                )
                to_free_slots = torch.empty(
                    (to_free_num_slots.sum().item(),),
                    dtype=torch.int64,
                    device=to_free_num_slots.device,
                )

                # out_cache_loc: [0  1  2,  3  4  5,  6  7  8]
                # accept_index:  [0 -1  2,  3  4 -1,  6 -1 -1]
                # tgt_cache_loc: [0  1   ,  3  4   ,  6      ]
                # to_free_slots: [      2,        5,     7  8]
                # to_free_slots also needs to be page-aligned without the first partial page
                #
                # split each row of out_cache_loc into two parts.
                # 1. the first part goes to tgt_cache_loc. length = num_accepted_drafts[i] + 1
                # 2. the second part goes to to_free_slots.
                get_target_cache_loc[(bs,)](
                    tgt_cache_loc,
                    to_free_slots,
                    num_accepted_drafts,
                    to_free_num_slots,
                    batch.out_cache_loc,
                    self.draft_token_num,
                    next_power_of_2(self.draft_token_num),
                    next_power_of_2(bs),
                )

                # Free the kv cache
                token_to_kv_pool_allocator.free(to_free_slots)

                # Copy the kv cache
                batch.token_to_kv_pool_allocator.get_kvcache().move_kv_cache(
                    tgt_cache_loc, src_cache_loc
                )

        # Construct EagleVerifyOutput
        if not has_finished:
            if page_size == 1 or self.topk == 1:
                batch.out_cache_loc = batch.out_cache_loc[accept_index]
                assign_req_to_token_pool_func(
                    batch.req_pool_indices,
                    batch.req_to_token_pool.req_to_token,
                    batch.seq_lens,
                    batch.seq_lens + num_accepted_drafts + 1,
                    batch.out_cache_loc,
                    bs,
                )
            else:
                batch.out_cache_loc = tgt_cache_loc
            batch.seq_lens.add_(num_accepted_drafts + 1)
            batch.seq_lens_cpu.add_(num_accepted_tokens_cpu)

            draft_input = EagleDraftInput(
                hidden_states=batch.spec_info.hidden_states[accept_index],
                verified_id=verified_id,
                num_accepted_drafts=num_accepted_drafts,
                num_accepted_tokens=num_accepted_drafts + 1,
                num_accepted_drafts_cpu=num_accepted_drafts_list,
                num_accepted_tokens_cpu=num_accepted_tokens_list,
                seq_lens_for_draft_extend=batch.seq_lens,
                seq_lens_for_draft_extend_cpu=batch.seq_lens_cpu,
                req_pool_indices_for_draft_extend=batch.req_pool_indices,
            )

            return EagleVerifyOutput(
                draft_input=draft_input,
                logits_output=logits_output,
                verified_id=verified_id,
                num_accepted_drafts_per_req_cpu=draft_input.num_accepted_drafts_cpu,
                accepted_indices=accept_index,
            )
        else:
            if page_size == 1 or self.topk == 1:
                assign_req_to_token_pool_func(
                    batch.req_pool_indices,
                    batch.req_to_token_pool.req_to_token,
                    batch.seq_lens,
                    batch.seq_lens + num_accepted_drafts + 1,
                    batch.out_cache_loc[accept_index],
                    bs,
                )
                batch.seq_lens.add_(num_accepted_drafts + 1)
                batch.seq_lens_cpu.add_(num_accepted_tokens_cpu)

            if len(unfinished_accept_index) > 0:
                unfinished_accept_index = torch.cat(unfinished_accept_index)
                unfinished_index_device = torch.tensor(
                    unfinished_index, dtype=torch.int64, device=predict.device
                )
                draft_input_num_accepted_drafts_cpu = [
                    num_accepted_drafts_list[i] for i in unfinished_index
                ]
                draft_input_num_accepted_tokens_cpu = [
                    num_accepted_tokens_list[i] for i in unfinished_index
                ]
                if page_size == 1 or self.topk == 1:
                    batch.out_cache_loc = batch.out_cache_loc[unfinished_accept_index]
                else:
                    batch.out_cache_loc = torch.empty(
                        len(unfinished_index)
                        + sum(draft_input_num_accepted_drafts_cpu),
                        dtype=torch.int64,
                        device=predict.device,
                    )
                    num_accepted_drafts_filter = create_num_accepted_drafts_filter(
                        num_accepted_drafts,
                        unfinished_index_device,
                        batch.seq_lens,
                    )
                    batch.seq_lens_cpu.add_(num_accepted_tokens_cpu)
                    filter_finished_cache_loc_kernel[(bs,)](
                        batch.out_cache_loc,
                        tgt_cache_loc,
                        num_accepted_drafts,
                        num_accepted_drafts_filter,
                        next_power_of_2(bs),
                        next_power_of_2(self.draft_token_num),
                    )

                unfinished_num_accepted_drafts = num_accepted_drafts[
                    unfinished_index_device
                ]
                draft_input = EagleDraftInput(
                    hidden_states=batch.spec_info.hidden_states[
                        unfinished_accept_index
                    ],
                    verified_id=predict[unfinished_accept_index],
                    num_accepted_drafts_cpu=draft_input_num_accepted_drafts_cpu,
                    num_accepted_tokens_cpu=draft_input_num_accepted_tokens_cpu,
                    num_accepted_drafts=unfinished_num_accepted_drafts,
                    num_accepted_tokens=unfinished_num_accepted_drafts + 1,
                    seq_lens_for_draft_extend=batch.seq_lens[unfinished_index_device],
                    seq_lens_for_draft_extend_cpu=batch.seq_lens_cpu[unfinished_index],
                    req_pool_indices_for_draft_extend=batch.req_pool_indices[
                        unfinished_index_device
                    ],
                )
            else:
                draft_input = EagleDraftInput.create_idle_input(
                    device=batch.device,
                    hidden_size=batch.model_config.spec_hidden_size,
                    dtype=batch.model_config.dtype,
                    topk=self.topk,
                    capture_hidden_mode=CaptureHiddenMode.LAST,
                )

            return EagleVerifyOutput(
                draft_input=draft_input,
                logits_output=logits_output,
                verified_id=verified_id,
                num_accepted_drafts_per_req_cpu=num_accepted_drafts_list,
                accepted_indices=accept_index,
            )


@dataclass
class EagleDraftInput(SpecInput, EagleDraftInputV2Mixin):
    # The inputs for decode
    # shape: (b, topk)
    topk_p: torch.Tensor = None
    topk_index: torch.Tensor = None
    # shape: (b, hidden_size)
    hidden_states: torch.Tensor = None
    capture_hidden_mode: CaptureHiddenMode = CaptureHiddenMode.FULL

    # Inputs for extend
    # shape: (b,)
    # `num_accepted_drafts` and `num_accepted_tokens` are kept in sync:
    # `num_accepted_tokens = num_accepted_drafts + 1` (per-req, one bonus per req).
    # Storing both avoids repeated `+ 1` at every consumer (attn backends, kernels).
    verified_id: torch.Tensor = None
    num_accepted_drafts: torch.Tensor = None
    num_accepted_tokens: torch.Tensor = None
    num_accepted_drafts_cpu: List[int] = None
    num_accepted_tokens_cpu: List[int] = None

    # Inputs for the attention backends
    # shape: (b + 1,)
    kv_indptr: torch.Tensor = None
    kv_indices: torch.Tensor = None

    # Shape info for padding
    num_tokens_per_req: int = -1
    num_tokens_for_logprob_per_req: int = -1

    # Inputs for draft extend
    # shape: (b,)
    seq_lens_for_draft_extend: torch.Tensor = None
    seq_lens_for_draft_extend_cpu: torch.Tensor = None
    req_pool_indices_for_draft_extend: torch.Tensor = None

    # Inputs for V2 overlap worker
    future_indices: Optional[FutureIndices] = None
    new_seq_lens: Optional[torch.Tensor] = None
    verify_done: Optional[torch.cuda.Event] = None

    def __post_init__(self):
        super().__init__(SpecInputType.EAGLE_DRAFT)

    def get_spec_adjust_token_coefficient(self) -> Tuple[int, int]:
        return self.num_tokens_per_req, self.num_tokens_for_logprob_per_req

    @classmethod
    def create_idle_input(
        cls,
        device: torch.device,
        hidden_size: int,
        dtype: torch.dtype,
        topk: int,
        capture_hidden_mode: CaptureHiddenMode,
    ):
        return cls(
            verified_id=torch.empty((0,), device=device, dtype=torch.int32),
            hidden_states=torch.empty((0, hidden_size), device=device, dtype=dtype),
            topk_p=torch.empty((0, topk), device=device, dtype=torch.float32),
            topk_index=torch.empty((0, topk), device=device, dtype=torch.int64),
            capture_hidden_mode=capture_hidden_mode,
            new_seq_lens=torch.empty((0,), device=device, dtype=torch.int32),
            num_accepted_drafts=torch.empty((0,), device=device, dtype=torch.int32),
            num_accepted_tokens=torch.empty((0,), device=device, dtype=torch.int32),
            num_accepted_drafts_cpu=[],
            num_accepted_tokens_cpu=[],
        )

    def prepare_extend_after_decode(
        self,
        batch: ScheduleBatch,
        speculative_num_steps: int,
    ):

        if batch.forward_mode.is_idle():
            return

        batch.extend_lens = batch.spec_info.num_accepted_tokens_cpu
        batch.extend_num_tokens = sum(batch.extend_lens)
        batch.seq_lens = batch.spec_info.seq_lens_for_draft_extend
        batch.seq_lens_cpu = batch.spec_info.seq_lens_for_draft_extend_cpu
        batch.req_pool_indices = batch.spec_info.req_pool_indices_for_draft_extend
        batch.return_logprob = False
        batch.return_hidden_states = False

        self.capture_hidden_mode = CaptureHiddenMode.LAST
        policy = getattr(self, "extend_policy", None)
        if policy and policy.prepare_extend(self, batch):
            return
        batch.input_ids = self.verified_id.long()
        self.positions = torch.empty_like(batch.input_ids, dtype=torch.long)
        self.verified_id = torch.empty_like(self.num_accepted_tokens, dtype=torch.int32)

        if is_cpu_920f():
            create_extend_after_decode_spec_info_native(
                batch.input_ids,
                batch.seq_lens,
                self.num_accepted_tokens,
                self.positions,
                self.verified_id,
            )
        else:
            create_extend_after_decode_spec_info[(len(batch.seq_lens),)](
                batch.input_ids,
                batch.seq_lens,
                self.num_accepted_tokens,
                self.positions,
                self.verified_id,
                next_power_of_2(max(speculative_num_steps + 1, len(batch.seq_lens))),
            )

    def generate_attn_arg_prefill(
        self,
        req_pool_indices: torch.Tensor,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        req_to_token: torch.Tensor,
    ):
        device = req_pool_indices.device
        bs = self.num_accepted_drafts.numel()
        qo_indptr = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
        qo_indptr[1:] = torch.cumsum(self.num_accepted_tokens, dim=0)
        cum_kv_seq_len = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
        cum_kv_seq_len[1:] = torch.cumsum(paged_kernel_lens, dim=0)

        if paged_kernel_lens_sum is None:
            paged_kernel_lens_sum = cum_kv_seq_len[-1]

        kv_indices = torch.empty(
            paged_kernel_lens_sum, dtype=torch.int32, device=device
        )

        create_flashinfer_kv_indices_triton[(bs,)](
            req_to_token,
            req_pool_indices,
            paged_kernel_lens,
            cum_kv_seq_len,
            None,
            kv_indices,
            req_to_token.size(1),
        )
        return kv_indices, cum_kv_seq_len, qo_indptr, None

    def _invalidate_extend(self):
        # Verification buffers describe a specific row order and live set.
        if getattr(self, "extend_policy", None):
            self.extend_policy.discard_extend(self)
        self.extend_policy = self.hidden_storage = None
        self.owns_accepted_counts = False

    def filter_batch(self, new_indices: torch.Tensor, has_been_filtered: bool = True):
        if getattr(self, "extend_policy", None) or getattr(self, "hidden_storage", None) is not None:
            self._invalidate_extend()
        if self.future_indices is not None:
            self.future_indices.indices = self.future_indices.indices[new_indices]
            return

        strict_check = envs.SGLANG_SPEC_ENABLE_STRICT_FILTER_CHECK.get()
        if has_been_filtered:
            # in eagle_utils.py:verify, we have already filtered the batch by `unfinished_index`
            # therefore, we don't need to filter the batch again in scheduler
            error_msg = f"length of new_indices: {len(new_indices)} != length of topk_p: {len(self.topk_p)}, this should not happen"
            if len(new_indices) != len(self.topk_p):
                if strict_check:
                    raise ValueError(error_msg)
                else:
                    logger.warning(error_msg)

            self.topk_p = self.topk_p[: len(new_indices)]
            self.topk_index = self.topk_index[: len(new_indices)]
            self.hidden_states = self.hidden_states[: len(new_indices)]
            self.verified_id = self.verified_id[: len(new_indices)]
        else:
            # in some cases(e.g draft_extend), we have not filtered the batch by `unfinished_index`
            self.topk_p = self.topk_p[new_indices]
            self.topk_index = self.topk_index[new_indices]
            self.hidden_states = self.hidden_states[new_indices]
            self.verified_id = self.verified_id[new_indices]

    def merge_batch(self, spec_info: "EagleDraftInput"):
        if getattr(self, "extend_policy", None) or getattr(self, "hidden_storage", None) is not None:
            self._invalidate_extend()
        if self.future_indices is not None:
            assert spec_info.future_indices is not None
            self.future_indices = FutureIndices(
                indices=torch.cat(
                    [self.future_indices.indices, spec_info.future_indices.indices]
                )
            )
            return

        if self.hidden_states is None:
            self.hidden_states = spec_info.hidden_states
            self.verified_id = spec_info.verified_id
            self.topk_p = spec_info.topk_p
            self.topk_index = spec_info.topk_index
            return
        if spec_info.hidden_states is None:
            return
        self.hidden_states = torch.cat(
            [self.hidden_states, spec_info.hidden_states], axis=0
        )
        self.verified_id = torch.cat([self.verified_id, spec_info.verified_id], axis=0)
        self.topk_p = torch.cat([self.topk_p, spec_info.topk_p])
        self.topk_index = torch.cat([self.topk_index, spec_info.topk_index])


@dataclass
class EagleVerifyOutput:
    # Draft input batch
    draft_input: EagleDraftInput
    # Logit outputs from target worker
    logits_output: LogitsProcessorOutput
    # Accepted token ids including the bonus token
    verified_id: torch.Tensor
    # Accepted token length per sequence in a batch in CPU.
    num_accepted_drafts_per_req_cpu: List[int]
    # Accepted indices from logits_output.next_token_logits
    accepted_indices: torch.Tensor
