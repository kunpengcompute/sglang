from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

import torch

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe.routed_experts_capturer import get_global_experts_capturer
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchEmbeddingOutput,
    BatchTokenIDOutput,
    GetLoadsReqInput,
)
from sglang.srt.managers.schedule_batch import (
    BaseFinishReason,
    FINISH_LENGTH,
    FINISH_MATCHED_STR,
    FINISH_MATCHED_TOKEN,
    Req,
    ScheduleBatch,
)
from sglang.srt.mem_cache.common import maybe_cache_unfinished_req, release_kv_cache
from sglang.srt.server_args import MIS_DELIMITER_TOKEN_ID, get_global_server_args
from sglang.srt.utils import is_cpu_920f
from sglang.srt.utils.common import get_bool_env_var
from sglang.srt.hardware_backend.cpu_kunpeng.pp_perf import Kunpeng_PP_Profiler

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import (
        EmbeddingBatchResult,
        GenerationBatchResult,
        ScheduleBatch,
        Scheduler,
    )

logger = logging.getLogger(__name__)

_DEBUG_PP_MTP = get_bool_env_var("SGLANG_DEBUG_PP_MTP")
_is_cpu_920f = is_cpu_920f()

# Sentinel for an unlimited max_new_tokens / vocab_size in the fused PP+MTP
# finish-check kernel (a request with max_new_tokens=None can never hit the
# FINISH_LENGTH branch, so INT32_MAX reproduces that semantics).
_MTP_MNT_UNLIMITED = 2**31 - 1

# Cross-process batch timeline switch (scheduler -> detokenizer -> router ->
# tokenizer worker); see SGLANG_TOKENIZER_TIMELINE_LOG in environ.py.
_tokenizer_timeline_enabled = envs.SGLANG_TOKENIZER_TIMELINE_LOG.get()

# How often (in decoded tokens) the scheduler force-flushes an intermediate
# output batch for non-streaming requests.
DEFAULT_FORCE_STREAM_INTERVAL = envs.SGLANG_FORCE_STREAM_INTERVAL.get()


class SchedulerOutputProcessorMixin:
    """
    This class implements the output processing logic for Scheduler.
    We put them into a separate file to make the `scheduler.py` shorter.
    """

    def _get_storage_backend_type(self) -> str:
        """Get storage backend type from tree_cache."""
        storage_backend_type = "none"
        cache_controller = getattr(self.tree_cache, "cache_controller", None)
        if cache_controller and hasattr(cache_controller, "storage_backend"):
            storage_backend = cache_controller.storage_backend
            if storage_backend is not None:
                storage_backend_type = type(storage_backend).__name__
        return storage_backend_type

    def _get_cached_tokens_details(self: Scheduler, req: Req) -> Optional[dict]:
        """Get detailed cache breakdown for a request, if available.

        Returns:
            - None if no cached tokens at all
            - {"device": X, "host": Y} without storage breakdown
            - {"device": X, "host": Y, "storage": Z} with storage breakdown
        """
        if (
            req.cached_tokens_device > 0
            or req.cached_tokens_host > 0
            or req.cached_tokens_storage > 0
        ):
            details = {
                "device": req.cached_tokens_device,
                "host": req.cached_tokens_host,
            }
            # Only include storage fields if L3 storage is enabled
            if self.enable_hicache_storage:
                details["storage"] = req.cached_tokens_storage
                details["storage_backend"] = self._get_storage_backend_type()
            return details

        if req.cached_tokens > 0:
            return {
                "device": req.cached_tokens,
                "host": 0,
            }

        return None

    @Kunpeng_PP_Profiler(depth=1)
    def process_batch_result_prebuilt(self: Scheduler, batch: ScheduleBatch):
        assert self.disaggregation_mode == DisaggregationMode.DECODE
        use_free_group = self.server_args.disaggregation_decode_enable_radix_cache
        if use_free_group:
            self.token_to_kv_pool_allocator.free_group_begin()
        pp_mtp = getattr(self, "_pp_mtp_enabled", False)
        # A prebuilt step runs no forward and emits no output frame, so the last
        # rank's verdict cannot reach the other stages for this batch.  Defer
        # `to_finish` on EVERY stage: otherwise the last rank releases the
        # request here while the others keep it, and the microbatch liveness
        # splits (one stage's lane becomes empty while the other still decodes).
        # The next TARGET_VERIFY round consumes the pending abort on all stages.
        defer_abort = pp_mtp and _is_cpu_920f
        for req in batch.reqs:
            req.time_stats.set_decode_prebuilt_finish_time()
            if defer_abort or (pp_mtp and not self.pp_group.is_last_rank):
                # PP+MTP: aborts/timeout (`to_finish`) are arbitrated by the
                # last rank's verify and reconciled via the ring `-1`
                # placeholder (see `_pp_mtp_apply_verify_batch`); keep the
                # pending abort alive here.
                req.check_finished(skip_to_finish=True)
            else:
                req.check_finished()
            if req.finished():
                req.time_stats.set_quick_finish_time()
                if self.enable_hisparse:
                    self.hisparse_coordinator.request_finished(req)
                release_kv_cache(req, self.tree_cache)

        # Note: Logprobs should be handled on the prefill engine.
        self.stream_output(batch.reqs, batch.return_logprob)
        if use_free_group:
            self.token_to_kv_pool_allocator.free_group_end()

    def maybe_collect_routed_experts(self: Scheduler, req: Req):
        """Collect routed experts for a finished request."""
        req.routed_experts = get_global_experts_capturer().get_routed_experts(
            req_pool_idx=req.req_pool_idx,
            seqlen=req.seqlen,
            req_to_token_pool=self.req_to_token_pool,
        )

    def maybe_collect_customized_info(
        self: Scheduler, i: int, req: Req, logits_output: LogitsProcessorOutput
    ):
        if logits_output is not None and logits_output.customized_info is not None:
            if req.customized_info is None:
                req.customized_info = {}
            for k, v in logits_output.customized_info.items():
                if k not in req.customized_info:
                    req.customized_info[k] = []
                # Copy the element so it doesn't retain the entire batch
                # tensor/array via a view reference.
                elem = v[i]
                if isinstance(elem, torch.Tensor):
                    elem = elem.clone()
                elif hasattr(elem, "copy") and callable(elem.copy):
                    elem = elem.copy()
                req.customized_info[k].append(elem)

    def process_batch_result_prefill(
        self: Scheduler,
        batch: ScheduleBatch,
        result: Union[GenerationBatchResult, EmbeddingBatchResult],
    ):
        skip_stream_req = None

        if self.is_generation:
            if result.copy_done is not None:
                result.copy_done.synchronize()
            if result.routed_experts_output is not None:
                result.routed_experts_output.finalize()
                result.routed_experts_output = None

            (
                logits_output,
                next_token_ids,
                extend_input_len_per_req,
                extend_logprob_start_len_per_req,
            ) = (
                result.logits_output,
                result.next_token_ids,
                result.extend_input_len_per_req,
                result.extend_logprob_start_len_per_req,
            )

            # Move next_token_ids and logprobs to cpu
            next_token_ids = next_token_ids.tolist()
            if batch.return_logprob:
                if logits_output.next_token_logprobs is not None:
                    logits_output.next_token_logprobs = (
                        logits_output.next_token_logprobs.tolist()
                    )
                if logits_output.input_token_logprobs is not None:
                    logits_output.input_token_logprobs = tuple(
                        logits_output.input_token_logprobs.tolist()
                    )
                if logits_output.next_token_top_logprobs_val:
                    logits_output.next_token_top_logprobs_val = [
                        v.tolist() for v in logits_output.next_token_top_logprobs_val
                    ]
                    logits_output.next_token_top_logprobs_idx = [
                        x.tolist() for x in logits_output.next_token_top_logprobs_idx
                    ]
                if logits_output.next_token_token_ids_logprobs_val:
                    logits_output.next_token_token_ids_logprobs_val = [
                        v.tolist()
                        for v in logits_output.next_token_token_ids_logprobs_val
                    ]

            hidden_state_offset = 0

            # Check finish conditions
            logprob_pt = 0

            for i, (req, next_token_id) in enumerate(zip(batch.reqs, next_token_ids)):
                if req.finished() or req.is_retracted:
                    # decode req in mixed batch or retracted req
                    continue

                if req.is_chunked <= 0:
                    req.time_stats.set_prefill_finished_time()

                    # req output_ids are set here
                    req.output_ids.append(next_token_id)

                    self._maybe_update_reasoning_tokens(req, next_token_id)

                    req.check_finished()
                    if req.finished():
                        self.maybe_collect_routed_experts(req)
                        release_kv_cache(req, self.tree_cache)
                        req.time_stats.set_completion_time()
                    elif not batch.decoding_reqs or req not in batch.decoding_reqs:
                        maybe_cache_unfinished_req(req, self.tree_cache)
                        if self.enable_hisparse:
                            self.hisparse_coordinator.admit_request_into_staging(req)

                    self.maybe_collect_customized_info(i, req, logits_output)

                    if batch.return_logprob:
                        assert extend_logprob_start_len_per_req is not None
                        assert extend_input_len_per_req is not None
                        extend_logprob_start_len = extend_logprob_start_len_per_req[i]
                        extend_input_len = extend_input_len_per_req[i]

                        num_input_logprobs = self._calculate_num_input_logprobs(
                            req, extend_input_len, extend_logprob_start_len
                        )

                        if req.return_logprob:
                            self.add_logprob_return_values(
                                i,
                                req,
                                logprob_pt,
                                next_token_ids,
                                num_input_logprobs,
                                logits_output,
                            )
                        logprob_pt += num_input_logprobs

                    if (
                        req.return_hidden_states
                        and logits_output.hidden_states is not None
                    ):
                        req.hidden_states.append(
                            logits_output.hidden_states[
                                hidden_state_offset : (
                                    hidden_state_offset := hidden_state_offset
                                    + len(req.origin_input_ids)
                                )
                            ]
                            .cpu()
                            .clone()
                            .tolist()
                        )

                    if req.grammar is not None:
                        # FIXME: this try-except block is for handling unexpected xgrammar issue.
                        try:
                            req.grammar.accept_token(next_token_id)
                        except ValueError as e:
                            # Grammar accept_token can raise ValueError if the token is not in the grammar.
                            # This can happen if the grammar is not set correctly or the token is invalid.
                            logger.error(
                                f"Grammar accept_token failed for req {req.rid} with token {next_token_id}: {e}"
                            )
                            self.abort_request(AbortReq(rid=req.rid))
                        req.grammar.finished = req.finished()

                else:
                    # being chunked reqs' prefill is not finished
                    req.is_chunked -= 1
                    # There is only at most one request being currently chunked.
                    # Because this request does not finish prefill,
                    # we don't want to stream the request currently being chunked.
                    skip_stream_req = req

                    # Incrementally update input logprobs.
                    if batch.return_logprob:
                        extend_logprob_start_len = extend_logprob_start_len_per_req[i]
                        extend_input_len = extend_input_len_per_req[i]
                        if extend_logprob_start_len < extend_input_len:
                            # Update input logprobs.
                            num_input_logprobs = self._calculate_num_input_logprobs(
                                req, extend_input_len, extend_logprob_start_len
                            )
                            if req.return_logprob:
                                self.add_input_logprob_return_values(
                                    i,
                                    req,
                                    logits_output,
                                    logprob_pt,
                                    num_input_logprobs,
                                    last_prefill_chunk=False,
                                )
                            logprob_pt += num_input_logprobs

                    req.time_stats.set_last_chunked_prefill_finish_time()

        else:  # embedding or reward model
            if result.copy_done is not None:
                result.copy_done.synchronize()

            is_sparse = envs.SGLANG_EMBEDDINGS_SPARSE_HEAD.is_set()

            embeddings = result.embeddings
            phs = result.pooled_hidden_states

            if is_sparse:
                batch_ids, token_ids = embeddings.indices()
                values = embeddings.values()

                embeddings = [{} for _ in range(embeddings.size(0))]
                for i in range(batch_ids.shape[0]):
                    embeddings[batch_ids[i].item()][token_ids[i].item()] = values[
                        i
                    ].item()
            else:
                if isinstance(embeddings, torch.Tensor):
                    embeddings = embeddings.tolist()
                else:
                    embeddings = [tensor.tolist() for tensor in embeddings]

            if phs is not None:
                if isinstance(phs, list):
                    phs = [t.cpu().detach() for t in phs]
                else:
                    phs = phs.cpu().detach()

            # Check finish conditions
            for i, req in enumerate(batch.reqs):
                if req.is_retracted:
                    continue

                req.embedding = embeddings[i]
                if req.return_pooled_hidden_states and phs is not None:
                    req.pooled_hidden_state = phs[i]
                if req.is_chunked <= 0:
                    req.time_stats.set_prefill_finished_time()
                    # Dummy output token for embedding models
                    req.output_ids.append(0)
                    req.check_finished()

                    if req.finished():
                        release_kv_cache(req, self.tree_cache)
                        req.time_stats.set_completion_time()
                    else:
                        maybe_cache_unfinished_req(req, self.tree_cache)
                else:
                    # being chunked reqs' prefill is not finished
                    req.is_chunked -= 1
                    req.time_stats.set_last_chunked_prefill_finish_time()

        self.stream_output(batch.reqs, batch.return_logprob, skip_stream_req)

        can_run_cuda_graph = getattr(result, "can_run_cuda_graph", False)
        self.report_prefill_stats(
            prefill_stats=batch.prefill_stats,
            can_run_cuda_graph=can_run_cuda_graph,
            dp_cooperation_info=batch.dp_cooperation_info,
        )

    def _resolve_spec_overlap_token_ids(
        self: Scheduler, result: GenerationBatchResult, batch: ScheduleBatch
    ) -> List[List[int]]:
        """Resolve the padding next token ids for speculative decoding with overlap."""
        assert result.next_token_ids.is_cpu
        assert result.accept_lens.is_cpu

        next_token_ids = result.next_token_ids.tolist()
        accept_lens = result.accept_lens.tolist()
        result.num_accepted_drafts = sum(accept_lens) - len(batch.reqs)
        result.num_accepted_drafts_per_req_cpu = [x - 1 for x in accept_lens]

        predict_tokens = []
        stride = self.draft_worker.speculative_num_draft_tokens

        for i, req in enumerate(batch.reqs):
            # -1 because prepare_for_decode pre-claimed the bonus slot.
            req.kv_committed_len += accept_lens[i] - 1
            predict_tokens.append(
                next_token_ids[i * stride : i * stride + accept_lens[i]]
            )
            req.spec_verify_ct += 1

            accepted_draft_tokens = result.num_accepted_drafts_per_req_cpu[i]
            req.spec_accepted_drafts += accepted_draft_tokens
            req.update_spec_acceptance_histogram(accepted_draft_tokens)

        return predict_tokens

    def process_batch_result_idle(
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ):
        if result.copy_done is not None:
            result.copy_done.synchronize()

        # Idle-batch output only carries the DP load report, which round_robin
        # dispatch never reads. With SGLANG_SCHEDULER_SKIP_ALL_GATHER an idle
        # batch runs every loop iteration, so per-iteration sends would flood
        # the detokenizer/tokenizer managers and bury real outputs — skip them.
        if (
            envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get()
            and self.server_args.load_balance_method.upper() == "ROUND_ROBIN"
        ):
            return

        self.stream_output_generation(
            batch.reqs, batch.return_logprob, is_idle_batch=True
        )

    @Kunpeng_PP_Profiler(depth=1)
    def process_batch_result_decode(
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ):
        if result.copy_done is not None:
            result.copy_done.synchronize()
        if result.routed_experts_output is not None:
            result.routed_experts_output.finalize()
            result.routed_experts_output = None

        logits_output, next_token_ids, can_run_cuda_graph = (
            result.logits_output,
            result.next_token_ids,
            result.can_run_cuda_graph,
        )

        if batch.spec_algorithm.is_none() or batch.is_spec_v2:
            if batch.is_spec_v2:
                next_token_ids = self._resolve_spec_overlap_token_ids(result, batch)
            elif isinstance(next_token_ids, list):
                pass  # MLX path: already a list[int], skip torch round-trip
            else:
                next_token_ids = next_token_ids.tolist()

            if batch.return_logprob:
                next_token_logprobs = logits_output.next_token_logprobs.tolist()
                if logits_output.next_token_top_logprobs_val:
                    logits_output.next_token_top_logprobs_val = [
                        v.tolist() for v in logits_output.next_token_top_logprobs_val
                    ]
                    logits_output.next_token_top_logprobs_idx = [
                        x.tolist() for x in logits_output.next_token_top_logprobs_idx
                    ]

                if logits_output.next_token_token_ids_logprobs_val:
                    logits_output.next_token_token_ids_logprobs_val = [
                        v.tolist()
                        for v in logits_output.next_token_token_ids_logprobs_val
                    ]
        # else: Spec V1 — output_ids, check_finished, grammar, and reasoning tokens
        # are already handled in the verify phase (eagle_info.py / ngram_info.py).

        self.num_generated_tokens += len(batch.reqs)
        if not batch.spec_algorithm.is_none():
            self.update_spec_metrics(batch.batch_size(), result.num_accepted_drafts)
        if self.enable_metrics:
            self.metrics_collector.increment_decode_cuda_graph_pass(
                value=can_run_cuda_graph
            )

        self.token_to_kv_pool_allocator.free_group_begin()

        # Spec V1 handles output_ids, check_finished, grammar, and reasoning tokens
        # in the verify phase. Non-spec and V2 handle them here in post-processing.
        is_spec_v1 = not batch.spec_algorithm.is_none() and not batch.is_spec_v2

        # Replicate the last rank's MTP verify updates for all requests in a
        # single batched pass (removes the per-request O(n^2) prefix sum).
        if (
            is_spec_v1
            and batch.pp_mtp_accepted_tokens is not None
            and not self.pp_group.is_last_rank
        ):
            self._pp_mtp_apply_verify_batch(batch, result)

        # Hoisted out of the per-request loop below (attribute lookup only).
        pending_drafts = getattr(self, "_pp_pending_drafts", None)

        for i, req in enumerate(batch.reqs):
            req: Req

            # PP+MTP: drop the pending draft of a request that finished or was
            # retracted this round, so the stale entry cannot leak or be
            # popped by a later request with a recycled rid. The draft was
            # consumed (popped) by `_pp_mtp_prepare_verify_batch` for the
            # reqs that actually entered a verify round this step; only the
            # residue (e.g. a draft stashed last round for a req that then
            # finished before its verify) reaches this point. Must not be
            # gated on the current microbatch (pp_loop_size microbatch slots
            # share this scheduler-level dict), only on per-req terminal state.
            if pending_drafts is not None and (req.finished() or req.is_retracted):
                pending_drafts.pop(req.rid, None)

            if (self.enable_overlap or self.enable_overlap_mlx) and (
                req.finished() or req.is_retracted
            ):
                # NOTE: This (req.finished() or req.is_retracted) should only happen when overlap scheduling is enabled.
                # And all the over-allocated tokens will be freed in `release_kv_cache`.
                continue

            if is_spec_v1:
                self._mamba_prefix_cache_update(req, batch, result, i)
                req.time_stats.set_last_decode_finish_time()
                self._handle_finished_req(req, i, logits_output)
                if req.return_hidden_states and logits_output.hidden_states is not None:
                    req.hidden_states.append(
                        logits_output.hidden_states[i].cpu().clone().tolist()
                    )
                if req.grammar is not None:
                    req.grammar.finished = req.finished()
                continue

            # Non-spec and V2: full post-processing
            next_token_id = next_token_ids[i]
            new_accepted_len = 1
            if batch.spec_algorithm.is_none():
                req.output_ids.append(next_token_id)
            else:
                req.output_ids.extend(next_token_id)
                new_accepted_len = len(next_token_id)

            self._maybe_update_reasoning_tokens(req, next_token_id)

            # Update Mamba last track seqlen
            self._mamba_prefix_cache_update(req, batch, result, i)
            req.time_stats.set_last_decode_finish_time()
            req.check_finished(new_accepted_len)

            self._handle_finished_req(req, i, logits_output)

            if req.return_logprob:
                # Spec v1 handles logprobs inside its own worker.
                # Normalize: non-spec has 1 token, spec v2 has multiple.
                if batch.is_spec_v2:
                    accepted_logprobs = next_token_logprobs[i]
                    accepted_ids = next_token_id
                    max_accept = len(accepted_logprobs)
                else:
                    accepted_logprobs = [next_token_logprobs[i]]
                    accepted_ids = [next_token_id]
                    max_accept = 1

                for j, tok_id in enumerate(accepted_ids):
                    req.output_token_logprobs_val.append(accepted_logprobs[j])
                    req.output_token_logprobs_idx.append(tok_id)
                    if req.top_logprobs_num > 0:
                        flat_idx = i * max_accept + j
                        req.output_top_logprobs_val.append(
                            logits_output.next_token_top_logprobs_val[flat_idx]
                        )
                        req.output_top_logprobs_idx.append(
                            logits_output.next_token_top_logprobs_idx[flat_idx]
                        )
                    if req.token_ids_logprob is not None:
                        flat_idx = i * max_accept + j
                        req.output_token_ids_logprobs_val.append(
                            logits_output.next_token_token_ids_logprobs_val[flat_idx]
                        )
                        req.output_token_ids_logprobs_idx.append(
                            logits_output.next_token_token_ids_logprobs_idx[flat_idx]
                        )

            if req.return_hidden_states and logits_output.hidden_states is not None:
                req.hidden_states.append(
                    logits_output.hidden_states[i].cpu().clone().tolist()
                )

            if req.grammar is not None:
                # FIXME: this try-except block is for handling unexpected xgrammar issue.
                try:
                    if batch.spec_algorithm.is_none():
                        # Normal decode: single token
                        req.grammar.accept_token(next_token_id)
                    elif batch.is_spec_v2:
                        # Speculative decode: next_token_id is a list of accepted tokens
                        for token_id in next_token_id:
                            req.grammar.accept_token(token_id)
                except ValueError as e:
                    # Grammar accept_token can raise ValueError if the token is not in the grammar.
                    # This can happen if the grammar is not set correctly or the token is invalid.
                    logger.error(
                        f"Grammar accept_token failed for req {req.rid} with token {next_token_id}: {e}"
                    )
                    self.abort_request(AbortReq(rid=req.rid))
                req.grammar.finished = req.finished()

        if (
            is_spec_v1
            and batch.pp_mtp_accepted_tokens is not None
            and not self.pp_group.is_last_rank
        ):
            # PP+MTP: free the rejected draft KV slots in one batch-wide pass
            # (the last rank already did it inside EagleVerifyInput.verify()).
            self._pp_mtp_evict_rejected_drafts(batch)

        self.stream_output(batch.reqs, batch.return_logprob)
        self.token_to_kv_pool_allocator.free_group_end()

        self.forward_ct_decode = (self.forward_ct_decode + 1) % (1 << 30)
        self.report_decode_stats(
            can_run_cuda_graph,
            running_batch=batch,
            num_accepted_drafts=result.num_accepted_drafts,
        )

    def _pp_mtp_evict_rejected_drafts(
        self: Scheduler, batch: ScheduleBatch
    ) -> None:
        """Evict the rejected draft KV slots of a PP+MTP verify batch.

        Mirrors the last rank's eviction inside `EagleVerifyInput.verify()`:
        build one batch-wide evict mask (True = rejected draft slots to free;
        per req the trailing slots [num_accepted, draft_token_num)), align it
        to page boundaries ("only evict full empty pages"), and free the slots
        in a single pass. Runs only on non-last ranks, which never execute the
        verify phase.

        On 920F the whole chain (mask + page alignment + free-slot compact)
        runs inside `evict_rejected_drafts_kunpeng` — a single parallel_for
        kernel using the exact page-alignment formula of the last rank's
        `verify_mtp_kunpeng`, so both ranks free identical slot sets.

        The mask is allocated over the FULL `out_cache_loc` length so that any
        slots beyond the `bs * draft_token_num` real request rows (padding /
        dummy tokens) are masked out (False) and never freed here. Boolean
        indexing requires the mask length to equal `out_cache_loc.numel()`
        exactly; building the mask only over the real rows crashes as soon as
        the verify batch carries any padding. This matches the pre-batch
        per-request eviction, which tolerated such trailing padding.
        """
        from sglang.srt.speculative.spec_utils import align_evict_mask_to_page_size

        num_accepted = batch.pp_mtp_accepted_tokens
        out_cache_loc = batch.out_cache_loc
        if num_accepted is None or out_cache_loc is None:
            return
        num_steps = getattr(self, "_pp_mtp_num_steps", 0) or 0
        draft_token_num = num_steps + 1
        bs = batch.batch_size()
        if (
            num_accepted.numel() != bs
            or out_cache_loc.numel() < bs * draft_token_num
        ):
            # Shape guard failure: do not free a misaligned slice (it would
            # corrupt the pool). Log it so a real desync is visible.
            if _DEBUG_PP_MTP:
                pp_rank = getattr(self.ps, "pp_rank", None)
                logger.warning(
                    f"[PP{pp_rank}] evict_rejected_drafts: shape guard failed "
                    f"(num_accepted={num_accepted.numel()}, bs={bs}, "
                    f"out_cache_loc={out_cache_loc.numel()}, "
                    f"need >= {bs * draft_token_num})"
                )
            return
        if is_cpu_920f():
            # One parallel kernel replaces the arange / broadcast-compare /
            # zeros / invert / page-align / bool-index aten chain. For
            # page_size == 1 the kernel's alignment window never intersects
            # the evicted window (verified in test_mtp_kernels.py), so it
            # also reproduces the page_size == 1 fast path below.
            free_slots = torch.ops.sgl_kernel.evict_rejected_drafts_kunpeng(
                num_accepted,
                out_cache_loc,
                batch.seq_lens,
                draft_token_num,
                self.page_size,
            )
            if free_slots.numel() > 0:
                self.token_to_kv_pool_allocator.free(free_slots)
            return
        device = out_cache_loc.device
        # Per-req rule: keep columns [0, num_accepted), evict the trailing
        # columns [num_accepted, draft_token_num) of each real request row.
        cols_keep = (
            torch.arange(draft_token_num, device=device)[None, :]
            < num_accepted.to(device=device)[:, None]
        )
        evict_mask = torch.zeros(
            out_cache_loc.numel(), dtype=torch.bool, device=device
        )
        evict_mask[: bs * draft_token_num] = ~cols_keep.reshape(-1)
        if self.page_size == 1:
            self.token_to_kv_pool_allocator.free(out_cache_loc[evict_mask])
        else:
            # Only evict full empty pages; do not evict partial empty pages.
            from sglang.srt.utils import next_power_of_2

            align_evict_mask_to_page_size[len(batch.seq_lens),](
                batch.seq_lens,
                evict_mask,
                self.page_size,
                draft_token_num,
                next_power_of_2(draft_token_num),
            )
            self.token_to_kv_pool_allocator.free(out_cache_loc[evict_mask])

    @Kunpeng_PP_Profiler(depth=1)
    def _pp_mtp_apply_verify_batch(
        self: Scheduler, batch: ScheduleBatch, result: GenerationBatchResult
    ) -> None:
        """Replicate the last rank's MTP verify updates over all requests.

        Semantics are identical to the former per-request replication,
        but two expensive per-request patterns are removed:

        * The accepted-token prefix offsets are computed once with a single O(n)
          prefix pass (the per-request version re-sums `accepted_tokens[:i]`,
          which is O(n^2) across the batch).
        * Per-request output_ids / KV bookkeeping / spec-stats updates run off a
          single `.tolist()` slice.

        On 920F the whole finish detection additionally runs inside
        `pp_mtp_check_finish_kunpeng` (a single parallel_for C++ kernel
        sharing the `check_finish_token` predicate with the last rank's
        `verify_mtp_kunpeng`), replacing the per-request
        `Req.check_finished` calls whose per-token tokenizer property
        access and set membership tests dominated this stage. The Python
        loop then only writes Req state (output_ids / finish reason / KV
        bookkeeping).

        Rejected-draft KV eviction is intentionally NOT part of this method; it
        runs once, batch-wide, in `_pp_mtp_evict_rejected_drafts` (same guard),
        mirroring the last rank's single-pass eviction for any
        speculative_num_steps.
        """
        n = len(batch.reqs)
        if n == 0:
            return

        counts_int = batch.pp_mtp_accepted_tokens.tolist()
        # offsets[i] = sum(counts_int[:i]); single O(n) prefix pass.
        offsets = [0] * (n + 1)
        for i in range(n):
            offsets[i + 1] = offsets[i] + counts_int[i]

        think_end_id = batch.model_config.think_end_id
        # One tensor -> python list conversion for the whole accepted region,
        # instead of one `.tolist()` per request; per-request offsets then slice
        # the python list directly.
        total_accepted = offsets[n]
        flat_toks = result.next_token_ids[:total_accepted].tolist()

        # 920F fused finish verdict (None when the guard rejects the batch —
        # the guard mirrors the last rank's verify() fused dispatch — in
        # which case the per-request Python replication below stays
        # authoritative and both ranks keep the same finish semantics).
        verdict = self._pp_mtp_fused_finish_verdict(batch, result, total_accepted)

        # The last rank is the single finish arbiter; `pp_mtp_ring_finished`
        # (the ring `-1` draft placeholder) is its per-req verdict, so a pending
        # `to_finish` may only be consumed on a round the arbiter also finished
        # that request.  Consuming it from local state instead let this rank
        # finish (and release) a request one round before the arbiter did, when
        # the AbortReq reached the stages at different points of the loop; the
        # lane then went empty here while the last rank still had a verify batch
        # (0-row proxy -> [PP-DESYNC]).
        ring_finished = batch.pp_mtp_ring_finished
        if ring_finished is not None and len(ring_finished) != len(batch.reqs):
            ring_finished = None  # misaligned with the batch: keep local state

        for i, req in enumerate(batch.reqs):
            req: Req
            num_accepted = counts_int[i]
            arbiter_finished = bool(ring_finished[i]) if ring_finished else False
            if num_accepted < 1:
                # The arbiter's shell (`_verify_kunpeng` in eagle_info.py)
                # consumes `to_finish` for every request, with no num_accepted
                # guard.  Mirror it here: otherwise this stage keeps the request
                # (and its KV) while the last rank has already released it, and
                # the two stages stop agreeing on this microbatch's liveness.
                if _is_cpu_920f and arbiter_finished and req.to_finish is not None:
                    req.finished_reason = req.to_finish
                    req.to_finish = None
                continue
            offset = offsets[i]
            toks = flat_toks[offset : offset + num_accepted]

            if verdict is not None:
                # Fused replica path: zero Req.check_finished calls. The
                # verdict re-evaluates the shared kernel predicate on the
                # same inputs, so it equals the last rank's in-kernel
                # decision by construction.
                req.output_ids.extend(toks)
                if req.require_reasoning and think_end_id is not None:
                    req.update_reasoning_tokens(toks, think_end_id)
                if verdict[0][i]:
                    reason = verdict[1][i]
                    if reason == 0:
                        req.finished_reason = FINISH_LENGTH(length=verdict[2][i])
                    elif reason == 1:
                        req.finished_reason = FINISH_MATCHED_TOKEN(
                            matched=verdict[2][i]
                        )
                    else:
                        req.finished_reason = FINISH_MATCHED_STR(
                            matched="NaN happened"
                        )
                    req.finished_len = verdict[3][i]
                elif arbiter_finished and req.to_finish is not None:
                    # Mirror the last-rank shell ordering (eagle_info.py
                    # `_verify_kunpeng`): the kernel verdict wins; a pending
                    # to_finish is consumed only on a round the arbiter also
                    # finished the request (ring `-1` verdict).
                    req.finished_reason = req.to_finish
                    req.to_finish = None
            else:
                sp = req.sampling_params
                need_reasoning = req.require_reasoning and think_end_id is not None
                # Fast path: no grammar, no per-token reasoning update, and no way
                # to finish mid-slice. MTP accepted tokens are by construction
                # non-terminal (the verifier only accepts valid continuations), so
                # token/stop finishes cannot trigger mid-slice; the budget and
                # stop-str guards rule out the remaining intermediate finishes.
                # One extend + one check_finished over the whole slice is then
                # exactly equivalent to the per-token loop.
                if (
                    req.grammar is None
                    and not need_reasoning
                    and (
                        sp.max_new_tokens is None
                        or len(req.output_ids) + num_accepted <= sp.max_new_tokens
                    )
                    and not sp.stop_strs
                    and not sp.stop_regex_strs
                ):
                    req.output_ids.extend(toks)
                    req.check_finished(num_accepted, skip_to_finish=True)
                else:
                    for tok in toks:
                        req.output_ids.append(tok)
                        if need_reasoning:
                            req.update_reasoning_tokens(tok, think_end_id)
                        req.check_finished(skip_to_finish=True)
                        if not req.finished() and req.grammar is not None:
                            try:
                                req.grammar.accept_token(tok)
                            except ValueError as e:
                                logger.info(f"{req=}\n{e}")
                                raise e
                            req.check_finished(skip_to_finish=True)
                        if req.finished():
                            break
                if arbiter_finished and req.to_finish is not None:
                    # Same rule as the fused path: the local replica never
                    # finishes a request on its own `to_finish`; only the
                    # arbiter's ring verdict can (see the block above).
                    req.finished_reason = req.to_finish
                    req.to_finish = None

            req.kv_committed_len += num_accepted
            req.kv_allocated_len = req.kv_committed_len
            req.spec_verify_ct += 1
            accepted_draft_tokens = num_accepted - 1
            req.spec_accepted_drafts += accepted_draft_tokens
            req.update_spec_acceptance_histogram(accepted_draft_tokens)

        # NOTE: rejected-draft KV eviction is NOT done here. It runs once,
        # batch-wide, in `_pp_mtp_evict_rejected_drafts` (same guard as this
        # method), which mirrors the last rank's single-pass eviction inside
        # EagleVerifyInput.verify() for any speculative_num_steps.

    def _pp_mtp_fused_finish_verdict(
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
        total_accepted: int,
    ):
        """Batch-level finish verdict for the non-last PP ranks (920F).

        After a verify round, every non-last rank must answer, per request,
        "did it finish this round, and why". The default path answers by
        calling `Req.check_finished` per request — a serial Python walk whose
        per-token `tokenizer.eos_token_id` property access and stop/eos set
        membership tests dominate this stage. This method instead packs the
        per-req pure-token finish parameters once (mirroring the last rank's
        `_verify_kunpeng` packing in eagle_info.py, so both ranks evaluate
        the identical predicate inputs) and runs `pp_mtp_check_finish_kunpeng`
        — a single parallel_for C++ kernel whose `check_finish_token`
        predicate is the same implementation used inside
        `verify_mtp_kunpeng`, so the replicas cannot drift from the last
        rank's in-kernel verdict.

        The guard mirrors the last rank's `EagleVerifyInput.verify()` fused
        dispatch (920F, no grammar / stop-strs / stop-regex) so
        both ranks always land on the same finish-semantics implementation:
        whenever the last rank runs the fused kernel, the replicas run this
        replica kernel; whenever it falls back to the official verify, the
        replicas fall back to the Python replication path. Per-condition:

        - grammar: the replica path never advances `grammar.accept_token`
          (an external state machine fed per token, interleaved with the
          finish break) — must fall back to the per-token Python path.
        - reasoning: token statistics are updated in the replica's Python
          shell (same as the last rank's `_verify_kunpeng`); it is not a
          finish condition.
        - stop_strs / stop_regex_strs: `check_finish_token` has no
          string-level finish (it needs a tokenizer.decode of the output
          tail, which cannot run in the kernel and would interleave with
          the kernel's token-level truncation) — must fall back.

        topk needs no guard: the PP+MTP verify batch is built by
        `_pp_mtp_prepare_verify_batch` with `topk=1` hardcoded, so the last
        rank's `topk == 1` dispatch condition is always true.

        Returns (finished, reason, matched, fin_len) python lists, or None
        when the guard rejects the batch.
        """
        from sglang.srt.speculative.eagle_info import _pack_id_sets

        reqs = batch.reqs
        if (
            not is_cpu_920f()
            or any(r.grammar is not None for r in reqs)
            or any(
                r.sampling_params.stop_strs or r.sampling_params.stop_regex_strs
                for r in reqs
            )
        ):
            return None

        device = batch.device
        out_ids_len = torch.tensor(
            [len(r.output_ids) for r in reqs], dtype=torch.int64, device=device
        )
        max_new_tokens = torch.tensor(
            [
                r.sampling_params.max_new_tokens
                if r.sampling_params.max_new_tokens is not None
                else _MTP_MNT_UNLIMITED
                for r in reqs
            ],
            dtype=torch.int32,
            device=device,
        )
        vocab_size = torch.tensor(
            [
                r.vocab_size if r.vocab_size is not None else _MTP_MNT_UNLIMITED
                for r in reqs
            ],
            dtype=torch.int32,
            device=device,
        )
        stop_sets = []
        eos_sets = []
        for r in reqs:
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
            [bool(r.sampling_params.ignore_eos) for r in reqs],
            dtype=torch.bool,
            device=device,
        )

        finished_t, reason_t, matched_t, fin_len_t = (
            torch.ops.sgl_kernel.pp_mtp_check_finish_kunpeng(
                result.next_token_ids[:total_accepted],
                batch.pp_mtp_accepted_tokens,
                out_ids_len,
                max_new_tokens,
                vocab_size,
                stop_flat,
                stop_off,
                eos_flat,
                eos_off,
                ignore_eos,
            )
        )
        return (
            finished_t.tolist(),
            reason_t.tolist(),
            matched_t.tolist(),
            fin_len_t.tolist(),
        )

    def _handle_finished_req(
        self: Scheduler, req: Req, i: int, logits_output: LogitsProcessorOutput
    ):
        if (
            self.server_args.disaggregation_decode_enable_offload_kvcache
            and not req.finished()
        ):
            self.decode_offload_manager.offload_kv_cache(req)

        if req.finished():
            # delete feature to save memory
            if req.multimodal_inputs is not None and req.session is None:
                req.multimodal_inputs.release_features()
            self.maybe_collect_routed_experts(req)

            if self.server_args.disaggregation_decode_enable_offload_kvcache:
                # Asynchronously offload KV cache; release_kv_cache will be called after Device->Host transfer completes
                if not self.decode_offload_manager.offload_kv_cache(req):
                    self.decode_offload_manager.finalize_release_on_finish(req)
            else:
                if self.enable_hisparse:
                    self.hisparse_coordinator.request_finished(req)
                release_kv_cache(req, self.tree_cache)

            req.time_stats.set_completion_time()

        self.maybe_collect_customized_info(i, req, logits_output)

    def _maybe_update_reasoning_tokens(
        self: Scheduler, req: Req, next_token_id: Union[int, List[int]]
    ):
        think_end_id = self.model_config.think_end_id
        if req.require_reasoning and think_end_id is not None:
            req.update_reasoning_tokens(next_token_id, think_end_id)

    def _mamba_prefix_cache_update(
        self: Scheduler,
        req: Req,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
        i: int,
    ) -> None:
        seq_len = len(req.origin_input_ids) + len(req.output_ids) - 1
        if getattr(self.tree_cache, "requires_aligned_chunk_snapshots", False):
            return
        if req.mamba_ping_pong_track_buffer is not None:
            mamba_track_interval = get_global_server_args().mamba_track_interval
            if batch.spec_algorithm.is_none() and seq_len % mamba_track_interval == 0:
                # for non-spec decode, we update mamba_last_track_seqlen at the end of each track interval
                req.mamba_next_track_idx = (
                    batch.req_to_token_pool.get_mamba_ping_pong_other_idx(
                        req.mamba_next_track_idx
                    )
                )
                req.mamba_last_track_seqlen = seq_len
            elif (
                not batch.spec_algorithm.is_none()
                and result.num_accepted_drafts_per_req_cpu is not None
            ):
                # for spec decode, update mamba_last_track_seqlen if this iteration crosses a track interval
                actual_seq_len = req.seqlen - 1
                if (
                    actual_seq_len // mamba_track_interval
                    != (actual_seq_len - result.num_accepted_drafts_per_req_cpu[i] - 1)
                    // mamba_track_interval
                ):
                    req.mamba_next_track_idx = (
                        batch.req_to_token_pool.get_mamba_ping_pong_other_idx(
                            req.mamba_next_track_idx
                        )
                    )
                    req.mamba_last_track_seqlen = (
                        actual_seq_len // mamba_track_interval * mamba_track_interval
                    )

    def _process_input_token_logprobs(
        self: Scheduler, req: Req, input_token_logprobs: List
    ) -> None:
        """Process input token logprobs values and indices."""
        is_multi_item_scoring = self._is_multi_item_scoring(req)

        # Process logprob values - handle multi-item scoring vs regular requests
        if is_multi_item_scoring:
            # Multi-item scoring: use all logprobs as-is
            req.input_token_logprobs_val = input_token_logprobs
        else:
            # Regular request: add None at start, remove last (sampling token)
            req.input_token_logprobs_val = [None] + input_token_logprobs[:-1]

        # Process logprob indices based on scoring type
        if is_multi_item_scoring:
            # MIS scores come from input_token_ids_logprobs, not input_token_logprobs.
            # But the shared pipeline requires input_token_logprobs_idx to be the same
            # length as input_token_logprobs_val (validated at line 816). We fill with
            # MIS_DELIMITER_TOKEN_ID as a dummy — score_request() ignores this field.
            delimiter_count = len(req.multi_item_delimiter_indices)
            input_token_logprobs_idx = [MIS_DELIMITER_TOKEN_ID] * delimiter_count
        else:
            # Regular request: include all tokens from logprob_start_len onwards
            input_token_logprobs_idx = req.origin_input_ids[req.logprob_start_len :]

        # Clip padded hash values from image tokens to prevent detokenization errors
        req.input_token_logprobs_idx = [
            x if x < self.model_config.vocab_size - 1 else 0
            for x in input_token_logprobs_idx
        ]

    def _process_input_top_logprobs(self: Scheduler, req: Req) -> None:
        """Process input top logprobs."""
        if req.top_logprobs_num <= 0:
            return

        is_multi_item_scoring = self._is_multi_item_scoring(req)

        # Initialize arrays - multi-item scoring starts empty, others start with None
        req.input_top_logprobs_val = [] if is_multi_item_scoring else [None]
        req.input_top_logprobs_idx = [] if is_multi_item_scoring else [None]

        # Extend arrays with temp values
        for val, idx in zip(
            req.temp_input_top_logprobs_val,
            req.temp_input_top_logprobs_idx,
            strict=True,
        ):
            req.input_top_logprobs_val.extend(val)
            req.input_top_logprobs_idx.extend(idx)

        # Remove last token (sampling token) for non multi-item scoring requests
        if not is_multi_item_scoring:
            req.input_top_logprobs_val.pop()
            req.input_top_logprobs_idx.pop()

        # Clean up temp storage
        req.temp_input_top_logprobs_idx = None
        req.temp_input_top_logprobs_val = None

    def _process_input_token_ids_logprobs(self: Scheduler, req: Req) -> None:
        """Process input token IDs logprobs."""
        if req.token_ids_logprob is None:
            return

        is_multi_item_scoring = self._is_multi_item_scoring(req)

        # Initialize arrays - multi-item scoring starts empty, others start with None
        req.input_token_ids_logprobs_val = [] if is_multi_item_scoring else [None]
        req.input_token_ids_logprobs_idx = [] if is_multi_item_scoring else [None]

        # Process temp values - convert tensors to lists and extend arrays
        for val, idx in zip(
            req.temp_input_token_ids_logprobs_val,
            req.temp_input_token_ids_logprobs_idx,
            strict=True,
        ):
            val_list = val.tolist() if isinstance(val, torch.Tensor) else val
            req.input_token_ids_logprobs_val.extend(
                val_list if isinstance(val_list, list) else [val_list]
            )
            req.input_token_ids_logprobs_idx.extend(idx)

        # Remove last token (sampling token) for non multi-item scoring requests
        if not is_multi_item_scoring:
            req.input_token_ids_logprobs_val.pop()
            req.input_token_ids_logprobs_idx.pop()

        # Clean up temp storage
        req.temp_input_token_ids_logprobs_idx = None
        req.temp_input_token_ids_logprobs_val = None

    def _calculate_relevant_tokens_len(self: Scheduler, req: Req) -> int:
        """Calculate the expected length of logprob arrays based on whether multi-item scoring is enabled.

        For multi-item scoring, only delimiter positions have logprobs.
        For regular requests, all positions from logprob_start_len onwards have logprobs.
        """
        is_multi_item_scoring = self._is_multi_item_scoring(req)

        if is_multi_item_scoring:
            return len(req.multi_item_delimiter_indices)
        else:
            return len(req.origin_input_ids[req.logprob_start_len :])

    def _calculate_num_input_logprobs(
        self: Scheduler, req: Req, extend_input_len: int, extend_logprob_start_len: int
    ) -> int:
        """Calculate the number of input logprobs based on whether multi-item scoring is enabled.

        For multi-item scoring, only delimiter positions have logprobs.
        For regular requests, all positions in the range have logprobs.
        """
        is_multi_item_scoring = self._is_multi_item_scoring(req)

        if is_multi_item_scoring:
            # Count pre-computed delimiter indices within the extend range
            return sum(
                1
                for idx in req.multi_item_delimiter_indices
                if extend_logprob_start_len <= idx < extend_input_len
            )
        else:
            # Regular request: all tokens in the range
            return extend_input_len - extend_logprob_start_len

    def _is_multi_item_scoring(self: Scheduler, req: Req) -> bool:
        """Check if request uses multi-item scoring.

        Multi-item scoring applies to prefill-only requests when a delimiter
        token is configured. In this mode, only positions containing the
        delimiter token receive logprobs.
        """
        return (
            self.server_args.enable_mis
            and req.is_prefill_only
            and req.multi_item_delimiter_indices is not None
        )

    def add_input_logprob_return_values(
        self: Scheduler,
        i: int,
        req: Req,
        output: LogitsProcessorOutput,
        logprob_pt: int,
        num_input_logprobs: int,
        last_prefill_chunk: bool,  # If True, it means prefill is finished.
    ):
        """Incrementally add input logprobs to `req`.

        Args:
            i: The request index in a batch.
            req: The request. Input logprobs inside req are modified as a
                consequence of the API
            fill_ids: The prefill ids processed.
            output: Logit processor output that's used to compute input logprobs
            last_prefill_chunk: True if it is the last prefill (when chunked).
                Some of input logprob operation should only happen at the last
                prefill (e.g., computing input token logprobs).
        """
        assert output.input_token_logprobs is not None
        if req.input_token_logprobs is None:
            req.input_token_logprobs = []
        if req.temp_input_top_logprobs_val is None:
            req.temp_input_top_logprobs_val = []
        if req.temp_input_top_logprobs_idx is None:
            req.temp_input_top_logprobs_idx = []
        if req.temp_input_token_ids_logprobs_val is None:
            req.temp_input_token_ids_logprobs_val = []
        if req.temp_input_token_ids_logprobs_idx is None:
            req.temp_input_token_ids_logprobs_idx = []

        if req.input_token_logprobs_val is not None:
            # The input logprob has been already computed. It only happens
            # upon retract.
            if req.top_logprobs_num > 0:
                assert req.input_token_logprobs_val is not None
            return

        # Important for the performance.
        assert isinstance(output.input_token_logprobs, tuple)
        input_token_logprobs: Tuple[int] = output.input_token_logprobs
        input_token_logprobs = input_token_logprobs[
            logprob_pt : logprob_pt + num_input_logprobs
        ]
        req.input_token_logprobs.extend(input_token_logprobs)

        if req.top_logprobs_num > 0:
            req.temp_input_top_logprobs_val.append(output.input_top_logprobs_val[i])
            req.temp_input_top_logprobs_idx.append(output.input_top_logprobs_idx[i])

        if req.token_ids_logprob is not None:
            req.temp_input_token_ids_logprobs_val.append(
                output.input_token_ids_logprobs_val[i]
            )
            req.temp_input_token_ids_logprobs_idx.append(
                output.input_token_ids_logprobs_idx[i]
            )

        if last_prefill_chunk:
            input_token_logprobs = req.input_token_logprobs
            req.input_token_logprobs = None
            assert req.input_token_logprobs_val is None
            assert req.input_token_logprobs_idx is None
            assert req.input_top_logprobs_val is None
            assert req.input_top_logprobs_idx is None

            # Process all input logprob types using helper functions
            self._process_input_token_logprobs(req, input_token_logprobs)
            self._process_input_top_logprobs(req)

            self._process_input_token_ids_logprobs(req)

            if req.return_logprob:
                relevant_tokens_len = self._calculate_relevant_tokens_len(req)
                assert len(req.input_token_logprobs_val) == relevant_tokens_len
                assert len(req.input_token_logprobs_idx) == relevant_tokens_len
                if req.top_logprobs_num > 0:
                    assert len(req.input_top_logprobs_val) == relevant_tokens_len
                    assert len(req.input_top_logprobs_idx) == relevant_tokens_len
                if req.token_ids_logprob is not None:
                    assert len(req.input_token_ids_logprobs_val) == relevant_tokens_len
                    assert len(req.input_token_ids_logprobs_idx) == relevant_tokens_len

    def add_logprob_return_values(
        self: Scheduler,
        i: int,
        req: Req,
        pt: int,
        next_token_ids: List[int],
        num_input_logprobs: int,
        output: LogitsProcessorOutput,
    ):
        """Attach logprobs to the return values."""
        if output.next_token_logprobs is not None:
            req.output_token_logprobs_val.append(output.next_token_logprobs[i])
            req.output_token_logprobs_idx.append(next_token_ids[i])

        # Only add input logprobs if there are input tokens to process
        # Note: For prefill-only requests with default logprob_start_len, this will be 0,
        # meaning we only compute output logprobs (which is the intended behavior)
        if num_input_logprobs > 0:
            self.add_input_logprob_return_values(
                i, req, output, pt, num_input_logprobs, last_prefill_chunk=True
            )
        else:
            self._initialize_empty_logprob_containers(req)

        if req.top_logprobs_num > 0:
            req.output_top_logprobs_val.append(output.next_token_top_logprobs_val[i])
            req.output_top_logprobs_idx.append(output.next_token_top_logprobs_idx[i])

        if (
            req.token_ids_logprob is not None
            and output.next_token_token_ids_logprobs_val is not None
        ):
            # Convert GPU tensor to list if needed
            logprobs_val = output.next_token_token_ids_logprobs_val[i]
            if isinstance(logprobs_val, torch.Tensor):
                logprobs_val = logprobs_val.tolist()
            req.output_token_ids_logprobs_val.append(logprobs_val)
            req.output_token_ids_logprobs_idx.append(
                output.next_token_token_ids_logprobs_idx[i]
            )

        return num_input_logprobs

    def _initialize_empty_logprob_containers(self: Scheduler, req: Req) -> None:
        """
        Initialize logprob fields to empty lists if unset.

        This is needed for prefill-only requests where the normal initialization
        flow might be bypassed, but downstream code expects these fields to be lists.
        """
        if req.input_token_logprobs_val is None:
            req.input_token_logprobs_val = []
        if req.input_token_logprobs_idx is None:
            req.input_token_logprobs_idx = []
        if req.input_top_logprobs_val is None:
            req.input_top_logprobs_val = []
        if req.input_top_logprobs_idx is None:
            req.input_top_logprobs_idx = []
        if req.input_token_ids_logprobs_val is None:
            req.input_token_ids_logprobs_val = []
        if req.input_token_ids_logprobs_idx is None:
            req.input_token_ids_logprobs_idx = []

    @Kunpeng_PP_Profiler(depth=1)
    def stream_output(
        self: Scheduler,
        reqs: List[Req],
        return_logprob: bool,
        skip_req: Optional[Req] = None,
    ):
        """Stream the output to detokenizer."""
        if self.is_generation:
            self.stream_output_generation(reqs, return_logprob, skip_req)
        else:  # embedding or reward model
            self.stream_output_embedding(reqs)

        if envs.SGLANG_TEST_CRASH_AFTER_STREAM_OUTPUTS.get() > 0:
            self._trigger_crash_for_tests(
                envs.SGLANG_TEST_CRASH_AFTER_STREAM_OUTPUTS.get()
            )

    def _trigger_crash_for_tests(self: Scheduler, crash_threshold: int):
        # Crash trigger: crash after stream_output is called N times
        # This is used for testing purposes.
        if not hasattr(self, "_test_stream_output_count"):
            self._test_stream_output_count = 0
        self._test_stream_output_count += 1
        if self._test_stream_output_count >= crash_threshold:
            raise RuntimeError(
                f"Test crash after stream_output called {self._test_stream_output_count} times"
            )

    def stream_output_generation(
        self: Scheduler,
        reqs: List[Req],
        return_logprob: bool,
        skip_req: Optional[Req] = None,
        is_idle_batch: bool = False,
    ):
        rids = []
        http_worker_ipcs = []
        finished_reasons: List[BaseFinishReason] = []

        decoded_texts = []
        decode_ids_list = []
        read_offsets = []
        output_ids = []

        skip_special_tokens = []
        spaces_between_special_tokens = []
        no_stop_trim = []
        prompt_tokens = []
        reasoning_tokens = []
        completion_tokens = []
        cached_tokens = []
        cached_tokens_details = []  # Detailed breakdown by cache source
        spec_verify_ct = []
        spec_accepted_drafts = []
        spec_acceptance_histogram = []
        retraction_counts = []
        output_hidden_states = None
        load = self.get_loads(GetLoadsReqInput(include=["core"]))
        routed_experts = None
        customized_info = {}

        time_stats = []

        if return_logprob:
            input_token_logprobs_val = []
            input_token_logprobs_idx = []
            output_token_logprobs_val = []
            output_token_logprobs_idx = []
            input_top_logprobs_val = []
            input_top_logprobs_idx = []
            output_top_logprobs_val = []
            output_top_logprobs_idx = []
            input_token_ids_logprobs_val = []
            input_token_ids_logprobs_idx = []
            output_token_ids_logprobs_val = []
            output_token_ids_logprobs_idx = []
        else:
            input_token_logprobs_val = input_token_logprobs_idx = (
                output_token_logprobs_val
            ) = output_token_logprobs_idx = input_top_logprobs_val = (
                input_top_logprobs_idx
            ) = output_top_logprobs_val = output_top_logprobs_idx = (
                input_token_ids_logprobs_val
            ) = input_token_ids_logprobs_idx = output_token_ids_logprobs_val = (
                output_token_ids_logprobs_idx
            ) = None

        for req in reqs:
            if req is skip_req:
                continue

            if req.finished():
                if req.finished_output:
                    # With the overlap schedule, a request will try to output twice and hit this line twice
                    # because of the one additional delayed token. This "continue" prevented the dummy output.
                    continue
                req.finished_output = True
                if req.finished_len is None:
                    req.finished_len = len(req.output_ids)
                should_output = True
            else:
                if req.stream:
                    stream_interval = (
                        req.sampling_params.stream_interval or self.stream_interval
                    )

                    # origin stream_interval logic
                    should_output = (
                        len(req.output_ids) % stream_interval == 1
                        if stream_interval > 1
                        else len(req.output_ids) % stream_interval == 0
                    )

                    if should_output:
                        # check_match_stop_str_prefix if  tail_str's suffix match stop_str prefix
                        should_output &= not req.check_match_stop_str_prefix()
                else:
                    should_output = (
                        len(req.output_ids) % DEFAULT_FORCE_STREAM_INTERVAL == 0
                    )

            if should_output:
                send_token_offset = req.send_token_offset
                send_output_token_logprobs_offset = (
                    req.send_output_token_logprobs_offset
                )
                rids.append(req.rid)
                http_worker_ipcs.append(req.http_worker_ipc)
                finished_reasons.append(
                    req.finished_reason.to_json() if req.finished_reason else None
                )
                decoded_texts.append(req.decoded_text)
                decode_ids, read_offset = req.init_incremental_detokenize()

                decode_ids_list.append(decode_ids[req.send_decode_id_offset :])

                # Exclude the tokens after stop condition
                output_ids_ = req.output_ids_through_stop

                req.send_decode_id_offset = len(decode_ids)
                read_offsets.append(read_offset)
                output_ids.append(output_ids_[send_token_offset:])
                req.send_token_offset = len(output_ids_)
                skip_special_tokens.append(req.sampling_params.skip_special_tokens)
                spaces_between_special_tokens.append(
                    req.sampling_params.spaces_between_special_tokens
                )
                no_stop_trim.append(req.sampling_params.no_stop_trim)
                prompt_tokens.append(len(req.origin_input_ids))
                reasoning_tokens.append(req.reasoning_tokens)
                completion_tokens.append(len(output_ids_))
                cached_tokens.append(req.cached_tokens)

                # Collect detailed cache breakdown if available
                cached_tokens_details.append(self._get_cached_tokens_details(req))

                retraction_counts.append(req.retraction_count)

                time_stats.append(req.time_stats)

                if not self.spec_algorithm.is_none():
                    spec_verify_ct.append(req.spec_verify_ct)
                    spec_accepted_drafts.append(req.spec_accepted_drafts)
                    spec_acceptance_histogram.append(req.spec_acceptance_histogram)

                if return_logprob:
                    if (
                        req.return_logprob
                        and not req.input_logprob_sent
                        # Decode server does not send input logprobs
                        and self.disaggregation_mode != DisaggregationMode.DECODE
                        # Only send when input logprobs have been computed (after prefill)
                        and req.input_token_logprobs_val is not None
                    ):
                        input_token_logprobs_val.append(req.input_token_logprobs_val)
                        input_token_logprobs_idx.append(req.input_token_logprobs_idx)
                        input_top_logprobs_val.append(req.input_top_logprobs_val)
                        input_top_logprobs_idx.append(req.input_top_logprobs_idx)
                        input_token_ids_logprobs_val.append(
                            req.input_token_ids_logprobs_val
                        )
                        input_token_ids_logprobs_idx.append(
                            req.input_token_ids_logprobs_idx
                        )
                        req.input_logprob_sent = True
                    else:
                        input_token_logprobs_val.append([])
                        input_token_logprobs_idx.append([])
                        input_top_logprobs_val.append([])
                        input_top_logprobs_idx.append([])
                        input_token_ids_logprobs_val.append([])
                        input_token_ids_logprobs_idx.append([])

                    if req.return_logprob:
                        logprob_end = max(len(output_ids_), 1)
                        output_token_logprobs_val.append(
                            req.output_token_logprobs_val[
                                send_output_token_logprobs_offset:logprob_end
                            ]
                        )
                        output_token_logprobs_idx.append(
                            req.output_token_logprobs_idx[
                                send_output_token_logprobs_offset:logprob_end
                            ]
                        )
                        output_top_logprobs_val.append(
                            req.output_top_logprobs_val[
                                send_output_token_logprobs_offset:logprob_end
                            ]
                        )
                        output_top_logprobs_idx.append(
                            req.output_top_logprobs_idx[
                                send_output_token_logprobs_offset:logprob_end
                            ]
                        )
                        output_token_ids_logprobs_val.append(
                            req.output_token_ids_logprobs_val[
                                send_output_token_logprobs_offset:logprob_end
                            ]
                        )
                        output_token_ids_logprobs_idx.append(
                            req.output_token_ids_logprobs_idx[
                                send_output_token_logprobs_offset:logprob_end
                            ]
                        )
                        req.send_output_token_logprobs_offset = logprob_end
                    else:
                        output_token_logprobs_val.append([])
                        output_token_logprobs_idx.append([])
                        output_top_logprobs_val.append([])
                        output_top_logprobs_idx.append([])
                        output_token_ids_logprobs_val.append([])
                        output_token_ids_logprobs_idx.append([])

                if req.return_hidden_states:
                    if output_hidden_states is None:
                        output_hidden_states = []
                    output_hidden_states.append(req.hidden_states)
                if req.return_routed_experts:
                    if routed_experts is None:
                        routed_experts = []
                    routed_experts.append(req.routed_experts)

                if req.customized_info is not None:
                    for k, v in req.customized_info.items():
                        if k not in customized_info:
                            customized_info[k] = []
                        customized_info[k].append(
                            v[send_token_offset : len(output_ids_)]
                        )

            if (
                req.finished()
                and self.ps.attn_tp_rank == 0
                and self.server_args.enable_request_time_stats_logging
            ):
                req.log_time_stats()

        dp_ranks = [self.ps.dp_rank] * len(rids) if rids else None

        # Send to detokenizer
        if reqs or is_idle_batch:
            self.send_to_detokenizer.send_output(
                BatchTokenIDOutput(
                    rids=rids,
                    http_worker_ipcs=http_worker_ipcs,
                    spec_verify_ct=spec_verify_ct,
                    spec_accepted_drafts=spec_accepted_drafts,
                    spec_acceptance_histogram=spec_acceptance_histogram,
                    time_stats=time_stats,
                    finished_reasons=finished_reasons,
                    decoded_texts=decoded_texts,
                    decode_ids=decode_ids_list,
                    read_offsets=read_offsets,
                    output_ids=output_ids,
                    skip_special_tokens=skip_special_tokens,
                    spaces_between_special_tokens=spaces_between_special_tokens,
                    no_stop_trim=no_stop_trim,
                    prompt_tokens=prompt_tokens,
                    reasoning_tokens=reasoning_tokens,
                    completion_tokens=completion_tokens,
                    cached_tokens=cached_tokens,
                    cached_tokens_details=cached_tokens_details,
                    input_token_logprobs_val=input_token_logprobs_val,
                    input_token_logprobs_idx=input_token_logprobs_idx,
                    output_token_logprobs_val=output_token_logprobs_val,
                    output_token_logprobs_idx=output_token_logprobs_idx,
                    input_top_logprobs_val=input_top_logprobs_val,
                    input_top_logprobs_idx=input_top_logprobs_idx,
                    output_top_logprobs_val=output_top_logprobs_val,
                    output_top_logprobs_idx=output_top_logprobs_idx,
                    input_token_ids_logprobs_val=input_token_ids_logprobs_val,
                    input_token_ids_logprobs_idx=input_token_ids_logprobs_idx,
                    output_token_ids_logprobs_val=output_token_ids_logprobs_val,
                    output_token_ids_logprobs_idx=output_token_ids_logprobs_idx,
                    output_token_entropy_val=None,
                    output_hidden_states=output_hidden_states,
                    routed_experts=routed_experts,
                    customized_info=customized_info,
                    placeholder_tokens_idx=None,
                    placeholder_tokens_val=None,
                    retraction_counts=retraction_counts,
                    load=load,
                    dp_ranks=dp_ranks,
                    # Skip idle batches (rids empty): they are heartbeat noise,
                    # not request data.
                    scheduler_send_time=(
                        time.time() if _tokenizer_timeline_enabled and rids else None
                    ),
                )
            )

    def stream_output_embedding(self: Scheduler, reqs: List[Req]):
        rids = []
        http_worker_ipcs = []
        finished_reasons: List[BaseFinishReason] = []

        embeddings = []
        prompt_tokens = []
        cached_tokens = []
        cached_tokens_details = []  # Detailed breakdown by cache source
        time_stats = []
        retraction_counts = []
        phs_list = []
        has_phs = False
        for req in reqs:
            if req.finished():
                rids.append(req.rid)
                http_worker_ipcs.append(req.http_worker_ipc)
                finished_reasons.append(req.finished_reason.to_json())
                embeddings.append(req.embedding)
                prompt_tokens.append(len(req.origin_input_ids))
                cached_tokens.append(req.cached_tokens)

                # Collect detailed cache breakdown if available
                cached_tokens_details.append(self._get_cached_tokens_details(req))
                time_stats.append(req.time_stats)
                retraction_counts.append(req.retraction_count)

                phs = req.pooled_hidden_state
                phs_list.append(phs)
                if phs is not None:
                    has_phs = True

        # Optimize PHS for pickle: torch.stack reduces N __reduce_ex__
        # calls to 1 across the ZMQ IPC boundary.  We can only stack when
        # *every* entry is non-None (homogeneous batch); mixed batches
        # (some requests want PHS, others don't) keep the raw list so
        # positional indexing on the receiver side stays correct.
        stacked_phs = None
        if has_phs:
            all_have_phs = all(t is not None for t in phs_list)
            if all_have_phs:
                if all(t.shape == phs_list[0].shape for t in phs_list):
                    stacked_phs = torch.stack(phs_list)
                else:
                    stacked_phs = phs_list
            else:
                stacked_phs = phs_list

        self.send_to_detokenizer.send_output(
            BatchEmbeddingOutput(
                rids=rids,
                http_worker_ipcs=http_worker_ipcs,
                time_stats=time_stats,
                finished_reasons=finished_reasons,
                embeddings=embeddings,
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                cached_tokens_details=cached_tokens_details,
                placeholder_tokens_idx=None,
                placeholder_tokens_val=None,
                retraction_counts=retraction_counts,
                pooled_hidden_states=stacked_phs,
            )
        )
