import logging
import time
from contextlib import contextmanager
from typing import List, Optional, Tuple

import torch

from sglang.srt.distributed import get_tp_group
from sglang.srt.speculative.kunpeng_sched_spans import report as _sched_spans_report
from sglang.srt.speculative.kunpeng_sched_spans import span as _sched_span
from sglang.srt.hardware_backend.npu.graph_runner.eagle_draft_npu_graph_runner import (
    EAGLEDraftNpuGraphRunner,
)
from sglang.srt.layers.dp_attention import get_attention_tp_group
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe.utils import (
    speculative_moe_a2a_backend_context,
    speculative_moe_backend_context,
)
from sglang.srt.layers.utils.logprob import add_output_logprobs_for_spec_v1
from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.mem_cache.common import (
    alloc_paged_token_slots_extend,
    alloc_token_slots,
    get_last_loc,
)
from sglang.srt.model_executor.cuda_graph_runner import CudaGraphRunner
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.observability.req_time_stats import set_time_batch
from sglang.srt.observability.trace import get_global_tracing_enabled
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.adaptive_runtime_state import (
    AdaptiveController,
    SpecRuntimeState,
)
from sglang.srt.speculative.draft_utils import DraftBackendFactory
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    EAGLEDraftCudaGraphRunner,
)
from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
    EAGLEDraftExtendCudaGraphRunner,
)
from sglang.srt.speculative.eagle_info import (
    EagleDraftInput,
    EagleVerifyInput,
    EagleVerifyOutput,
)
from sglang.srt.speculative.eagle_utils import (
    apply_eagle_prefill_input_rotation,
    build_tree_kernel_efficient,
    organize_draft_results,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import (
    assign_draft_cache_locs,
    assign_draft_cache_locs_native,
    draft_tp_context,
    fast_topk,
    generate_token_bitmask,
    get_last_loc_large_page_size_large_top_k,
    load_token_map,
    maybe_detect_nan,
    maybe_detect_oob,
    select_top_k_tokens,
)
from sglang.srt.environ import envs
from sglang.srt.utils import (
    MultiprocessingSerializer,
    empty_context,
    get_available_gpu_memory,
    get_bool_env_var,
    get_int_env_var,
    is_cpu_920f,
    is_cuda,
    is_kunpeng_graph_capture,
    is_musa,
    is_npu,
    next_power_of_2,
)
from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

_is_cpu_920f = is_cpu_920f()
_is_kunpeng_graph_capture = is_kunpeng_graph_capture()
_is_npu = is_npu()
_is_musa = is_musa()

# Debug: aggregate per-step MTP draft acceptance and dump d1 / d2 acceptance
# rates every N verify rounds. Shared by both the PP>1 path (PPNextNWorker,
# which records in its own _pp_mtp_verify) and the PP=1 path (recorded in
# EAGLEWorker.verify). No cross-process communication: the counters live only
# on the worker that runs the verify phase.
_ENABLE_MTP_ACCEPTANCE_STATS = get_bool_env_var("SGLANG_MTP_ACCEPTANCE_STATS")
_MTP_ACCEPTANCE_LOG_INTERVAL = get_int_env_var("SGLANG_MTP_ACCEPTANCE_LOG_INTERVAL", 32)

if is_cuda():
    from sgl_kernel import segment_packbits  # noqa: F401

logger = logging.getLogger(__name__)


def gather_index_cpu(logits_output, accepted_indices):
    """Parallel row gather for the two aten::index ops on 920F.

    Replaces
        logits_output.next_token_logits = logits_output.next_token_logits[accepted_indices]
        logits_output.hidden_states = logits_output.hidden_states[accepted_indices]
    with a multi-core `gather_index_kunpeng` kernel (GIL released).  Only used
    on the Kunpeng CPU 920F path; other platforms keep the aten::index form.

    When ``accepted_indices is None`` (the fused ``verify_mtp_kunpeng`` path in
    ``EagleVerifyInput._verify_kunpeng``), the accepted logits/hidden rows are
    already compacted inside the kernel and assigned to
    ``logits_output.next_token_logits`` / ``logits_output.hidden_states``; this
    function then returns True to signal "already done, skip the aten::index".
    """
    if not _is_cpu_920f:
        return False
    if accepted_indices is None:
        return True
    indices = accepted_indices
    if indices.numel() == 0:
        # Empty gather: keep the empty shapes identical to aten::index.
        logits_output.next_token_logits = logits_output.next_token_logits[indices]
        logits_output.hidden_states = logits_output.hidden_states[indices]
        return True
    k = indices.shape[0]
    out_logits = torch.empty(
        (k, logits_output.next_token_logits.shape[-1]),
        dtype=logits_output.next_token_logits.dtype,
        device=logits_output.next_token_logits.device,
    )
    out_hidden = torch.empty(
        (k, logits_output.hidden_states.shape[-1]),
        dtype=logits_output.hidden_states.dtype,
        device=logits_output.hidden_states.device,
    )
    torch.ops.sgl_kernel.gather_index_kunpeng(
        logits_output.next_token_logits,
        logits_output.hidden_states,
        indices,
        out_logits,
        out_hidden,
    )
    logits_output.next_token_logits = out_logits
    logits_output.hidden_states = out_hidden
    return True


# topk==1 链的恒等 draft index（b, steps 每行 0..steps-1）：kunpeng
# build_tree_kernel_kunpeng 不读该张量，仅下游签名占位，跨迭代缓存复用。
_IDENTITY_DRAFT_INDEX_CACHE: dict = {}


def _identity_draft_index(batch_size: int, steps: int, device) -> torch.Tensor:
    key = (batch_size, steps, str(device))
    t = _IDENTITY_DRAFT_INDEX_CACHE.get(key)
    if t is None:
        t = (
            torch.arange(steps, dtype=torch.long, device=device)
            .unsqueeze(0)
            .expand(batch_size, steps)
            .contiguous()
        )
        _IDENTITY_DRAFT_INDEX_CACHE[key] = t
    return t


def _organize_draft_results_topk1_chain(parents_list, token_list):
    """topk==1 链（draft_token_num == steps+1）的恒等装配。

    organize_draft_results 的 cat(score_list)+topk(steps of steps)+sort+
    gather 在链上均为恒等（topk 选满、排序即 0..steps-1、gather 按序取全），
    这里跳过这 ~4-5 个小 kernel，直接 cat 装配。输出与通用路径逐位一致。
    """
    if len(parents_list) > 1:
        parent_list = torch.cat(parents_list[:-1], dim=1)
    else:
        parent_list = torch.empty(
            parents_list[0].shape[0], 0, dtype=torch.long, device=parents_list[0].device
        )
    draft_tokens = torch.cat(token_list, dim=1)
    top_scores_index = _identity_draft_index(
        draft_tokens.shape[0], draft_tokens.shape[1], draft_tokens.device
    )
    return parent_list, top_scores_index, draft_tokens


@contextmanager
def speculative_draft_state_context(model, req_pool_indices, enabled=True):
    """Keep temporary draft-chain state separate from accepted-token replay.

    Models with recurrent/index-compression state can opt in. Their chain
    writes are discarded even on success: draft-extend subsequently rebuilds
    the accepted rows using the Target hidden states. Other models retain
    their existing behavior.
    """
    begin = getattr(model, "begin_speculative_draft_chain", None)
    if not enabled or begin is None:
        yield
        return
    end = model.end_speculative_draft_chain
    begin(req_pool_indices)
    try:
        yield
    finally:
        end(req_pool_indices)


class EAGLEWorker(TpModelWorker):

    def __init__(        self,
        server_args: ServerArgs,
        gpu_id: int,
        tp_rank: int,
        dp_rank: Optional[int],
        moe_ep_rank: int,
        attn_cp_rank: int,
        moe_dp_rank: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        # Parse arguments
        self.server_args = server_args
        self.topk = server_args.speculative_eagle_topk
        self.speculative_num_steps = server_args.speculative_num_steps
        self.speculative_num_draft_tokens = server_args.speculative_num_draft_tokens
        self.gpu_id = gpu_id
        self.device = server_args.device
        self.target_worker = target_worker
        self.page_size = server_args.page_size
        self.speculative_algorithm = SpeculativeAlgorithm.from_string(
            server_args.speculative_algorithm
        )
        # DSA (NSA) MTP cross-iteration top-k share (IndexTopKShareState):
        # only when the model opts in and the draft tree is a chain
        # (speculative_eagle_topk == 1).
        self.index_share_for_mtp_iteration = self.topk == 1 and bool(
            getattr(
                target_worker.model_runner.model_config.hf_config,
                "index_share_for_mtp_iteration",
                False,
            )
        )

        # Adaptive speculative
        self.adaptive_controller: Optional[AdaptiveController] = None
        if server_args.speculative_adaptive:
            self.adaptive_controller = AdaptiveController(
                self, config_path=server_args.speculative_adaptive_config
            )

        # Override the context length of the draft model to be the same as the target model.
        server_args.context_length = target_worker.model_runner.model_config.context_len

        # Do not capture cuda graph in `super().__init__()`
        # It will be captured later.
        backup_disable_cuda_graph = server_args.disable_cuda_graph
        server_args.disable_cuda_graph = True
        # Share the allocator with a target worker.
        # Draft and target worker own their own KV cache pools.
        self.req_to_token_pool, self.token_to_kv_pool_allocator = (
            target_worker.get_memory_pool()
        )

        # Load hot token ids
        if self.speculative_algorithm.is_eagle3():
            if server_args.speculative_token_map is not None:
                logger.warning(
                    "Speculative token map specified, but EAGLE3 models already have this. Ignoring the specified token map."
                )
            self.hot_token_id = None
        elif server_args.speculative_token_map is not None:
            self.hot_token_id = load_token_map(server_args.speculative_token_map)
            server_args.json_model_override_args = (
                f'{{"hot_vocab_size": {len(self.hot_token_id)}}}'
            )
        else:
            self.hot_token_id = None

        from sglang.srt.hardware_backend.cpu_kunpeng.qwen.mtp_bridge import (
            attached_target_for_draft,
        )

        borrowed_qwen_target_runner = attached_target_for_draft(
            target_worker, server_args
        )

        # Init draft worker
        if server_args.enable_dp_attention and self.speculative_algorithm.is_eagle3():
            ctx = draft_tp_context(get_attention_tp_group())
        else:
            ctx = empty_context()
        with (
            ctx
        ), speculative_moe_backend_context(), speculative_moe_a2a_backend_context():
            super().__init__(
                server_args=server_args,
                gpu_id=gpu_id,
                tp_rank=tp_rank,
                pp_rank=0,  # FIXME
                dp_rank=dp_rank,
                moe_ep_rank=moe_ep_rank,
                attn_cp_rank=attn_cp_rank,
                moe_dp_rank=moe_dp_rank,
                nccl_port=nccl_port,
                is_draft_worker=True,
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                memory_pool_config=target_worker.model_runner.memory_pool_config,
                borrowed_qwen_target_runner=borrowed_qwen_target_runner,
            )

        if self.target_worker.pp_size > 1:
            # Under PP, the draft model runs on the last PP rank and loads its
            # own embed/lm_head from the checkpoint (the target's embed lives
            # on the first rank and its lm_head on this rank, so neither can
            # be shared the way the non-PP path does).
            pass
        else:
            embed, head = self.target_worker.model_runner.model.get_embed_and_head()

            if self.speculative_algorithm.is_eagle3():
                # most cases EAGLE3 models don't share lm_head
                # but some models (e.g. nvidia/gpt-oss-120b-Eagle3) shares
                if (
                    hasattr(self.draft_model_runner.model, "load_lm_head_from_target")
                    and self.draft_model_runner.model.load_lm_head_from_target
                ):
                    self.draft_model_runner.model.set_embed_and_head(embed, head)
                else:
                    self.draft_model_runner.model.set_embed(embed)

                # grab hot token ids
                if self.draft_model_runner.model.hot_token_id is not None:
                    self.hot_token_id = self.draft_model_runner.model.hot_token_id.to(
                        embed.device
                    )

            else:
                if self.hot_token_id is not None:
                    head = head.clone()
                    self.hot_token_id = self.hot_token_id.to(head.device)
                    head.data = head.data[self.hot_token_id]

                # Share the embedding and lm_head
                self.draft_model_runner.model.set_embed_and_head(embed, head)

        # Init attention backend and cuda graphs
        self.draft_model_runner.server_args.disable_cuda_graph = (
            backup_disable_cuda_graph
        )
        self.draft_tp_context = (
            draft_tp_context if server_args.enable_dp_attention else empty_context
        )
        self.eagle_use_aux_hidden_state = False
        if self.speculative_algorithm.is_eagle3():
            self.eagle_use_aux_hidden_state = True
            eagle_config = getattr(
                self.draft_model_runner.model_config.hf_config, "eagle_config", {}
            )
            self.eagle_use_aux_hidden_state = eagle_config.get(
                "use_aux_hidden_state", True
            )
        with self.draft_tp_context(
            self.draft_model_runner.tp_group
        ), speculative_moe_backend_context(), speculative_moe_a2a_backend_context():
            self.init_attention_backend()
            self.init_cuda_graphs()
            if self.adaptive_controller is not None:
                self.adaptive_controller.register(
                    SpecRuntimeState(
                        speculative_num_steps=self.speculative_num_steps,
                        speculative_num_draft_tokens=self.speculative_num_draft_tokens,
                        draft_attn_backend=self.draft_attn_backend,
                        cuda_graph_runner=self.cuda_graph_runner,
                        target_attn_backend=self.target_worker.model_runner.attn_backend,
                        target_graph_runner=self.target_worker.model_runner.graph_runner,
                        draft_extend_attn_backend=self.draft_extend_attn_backend,
                        cuda_graph_runner_for_draft_extend=self.cuda_graph_runner_for_draft_extend,
                    )
                )
                self.adaptive_controller.init_states()

        # Some dummy tensors
        self.num_new_pages_per_topk = torch.empty(
            (), dtype=torch.int64, device=self.device
        )
        self.extend_lens = torch.empty((), dtype=torch.int64, device=self.device)

        # Per-verify acceptance counters (SGLANG_MTP_ACCEPTANCE_STATS=1).
        self._mtp_accept_stats = {
            "total_verify": 0,
            "accepted_ge1": 0,  # steps where d1 (the 1st draft) was accepted
            "accepted_ge2": 0,  # steps where d1 and d2 (both drafts) accepted
        }
        self._mtp_accept_histogram = [0, 0, 0]  # [steps accepting exactly k drafts]

    def _mtp_acceptance_record(self, num_accepted_drafts_per_req_cpu: List[int]) -> None:
        """Accumulate per-req accepted draft counts into the aggregate stats."""
        if not _ENABLE_MTP_ACCEPTANCE_STATS:
            return
        for n in num_accepted_drafts_per_req_cpu:
            if n >= len(self._mtp_accept_histogram):
                self._mtp_accept_histogram.extend([0] * (n - len(self._mtp_accept_histogram) + 1))
            self._mtp_accept_histogram[n] += 1
            self._mtp_accept_stats["total_verify"] += 1
            if n >= 1:
                self._mtp_accept_stats["accepted_ge1"] += 1
            if n >= 2:
                self._mtp_accept_stats["accepted_ge2"] += 1
        if self._mtp_accept_stats["total_verify"] >= _MTP_ACCEPTANCE_LOG_INTERVAL:
            self._mtp_acceptance_dump()

    def _mtp_acceptance_dump(self) -> None:
        """Log the aggregated d1 / d2 acceptance rates and reset counters."""
        s = self._mtp_accept_stats
        total = max(s["total_verify"], 1)
        d1 = s["accepted_ge1"]
        d2 = s["accepted_ge2"]
        d2_cond = d2 / max(d1, 1)
        hist_str = ", ".join(
            f"accept_{k}={c}" for k, c in enumerate(self._mtp_accept_histogram)
        )
        logger.info(
            f"[PP_LAST][MTP_ACCEPT] verify_steps={total} "
            f"d1_accept_rate={d1 / total:.4f} "
            f"d2_accept_rate={d2 / total:.4f} "
            f"d2_cond_accept_rate={d2_cond:.4f} "
            f"({hist_str})"
        )
        self._mtp_accept_stats = {
            "total_verify": 0,
            "accepted_ge1": 0,
            "accepted_ge2": 0,
        }
        self._mtp_accept_histogram = [0, 0, 0]

    def init_attention_backend(self):
        # Create multi-step attn backends and cuda graph runners
        draft_backend_factory = DraftBackendFactory(
            self.server_args,
            self.draft_model_runner,
            self.topk,
            self.speculative_num_steps,
        )

        # Initialize decode attention backend
        self.draft_attn_backend = draft_backend_factory.create_decode_backend()

        # index_share_for_mtp_iteration: the multi-step draft backend's
        # sched-plan cap needs the share state at metadata time
        # (draft_forward sets forward_batch.reuse_dsa_topk_indices only
        # later, inside the step loop). Duck-typed to avoid a hard
        # kunpeng import here.
        if self.index_share_for_mtp_iteration and hasattr(
            self.draft_attn_backend, "set_index_topk_share"
        ):
            self.draft_attn_backend.set_index_topk_share(True)

        # Initialize draft extend attention backend (respects speculative_attention_mode setting)
        self.draft_extend_attn_backend = (
            draft_backend_factory.create_draft_extend_backend()
        )

        self.draft_model_runner.draft_attn_backend = self.draft_attn_backend

    def init_cuda_graphs(self):
        """Capture cuda graphs."""
        self.cuda_graph_runner = None
        self.cuda_graph_runner_for_draft_extend = None

        if self.server_args.disable_cuda_graph or self.device == "cpu":
            return

        Device2DraftCudaGraphRunner = {
            "npu": EAGLEDraftNpuGraphRunner,
            "cuda": EAGLEDraftCudaGraphRunner,
            "musa": EAGLEDraftCudaGraphRunner,
        }
        # Capture draft
        if self.speculative_num_steps > 1:
            tic = time.perf_counter()
            before_mem = get_available_gpu_memory(self.device, self.gpu_id)
            logger.info(
                f"Capture draft cuda graph begin. This can take up to several minutes. avail mem={before_mem:.2f} GB"
            )
            self.cuda_graph_runner = Device2DraftCudaGraphRunner[
                self.target_worker.device
            ](self)
            after_mem = get_available_gpu_memory(self.device, self.gpu_id)
            logger.info(
                f"Capture draft cuda graph end. Time elapsed: {time.perf_counter() - tic:.2f} s. mem usage={(before_mem - after_mem):.2f} GB. avail mem={after_mem:.2f} GB."
            )

        # Capture extend
        if self.draft_extend_attn_backend and not _is_npu:
            tic = time.perf_counter()
            before_mem = get_available_gpu_memory(self.device, self.gpu_id)
            logger.info(
                f"Capture draft extend cuda graph begin. This can take up to several minutes. avail mem={before_mem:.2f} GB"
            )
            self.cuda_graph_runner_for_draft_extend = EAGLEDraftExtendCudaGraphRunner(
                self
            )
            after_mem = get_available_gpu_memory(self.device, self.gpu_id)
            logger.info(
                f"Capture draft extend cuda graph end. Time elapsed: {time.perf_counter() - tic:.2f} s. mem usage={(before_mem - after_mem):.2f} GB. avail mem={after_mem:.2f} GB."
            )

    def apply_runtime_state(self, state: SpecRuntimeState):
        """Apply a pre-built runtime state to this worker."""
        if self.speculative_num_steps == state.speculative_num_steps:
            return

        logger.info(
            "Switch adaptive runtime state: "
            f"steps {self.speculative_num_steps} -> {state.speculative_num_steps}, "
            f"draft_tokens {self.speculative_num_draft_tokens} -> "
            f"{state.speculative_num_draft_tokens}"
        )

        self.speculative_num_steps = state.speculative_num_steps
        self.speculative_num_draft_tokens = state.speculative_num_draft_tokens
        # Draft stage
        self.draft_attn_backend = state.draft_attn_backend
        self.draft_model_runner.draft_attn_backend = state.draft_attn_backend
        self.cuda_graph_runner = state.cuda_graph_runner
        # Verify stage
        self.target_worker.model_runner.attn_backend = state.target_attn_backend
        self.target_worker.model_runner.graph_runner = state.target_graph_runner
        # Extend stage
        self.draft_extend_attn_backend = state.draft_extend_attn_backend
        self.cuda_graph_runner_for_draft_extend = (
            state.cuda_graph_runner_for_draft_extend
        )
        # Sync server_args
        self.server_args.speculative_num_steps = state.speculative_num_steps
        self.server_args.speculative_num_draft_tokens = (
            state.speculative_num_draft_tokens
        )

    def build_adaptive_runtime_state(
        self, speculative_num_steps: int, speculative_num_draft_tokens: int
    ) -> SpecRuntimeState:
        """Build a SpecRuntimeState for the given step configuration."""
        tic = time.perf_counter()
        before_mem = get_available_gpu_memory(self.device, self.gpu_id)

        with self._override_worker_state(
            speculative_num_steps, speculative_num_draft_tokens
        ):
            # Reuse existing init methods for draft attention backend and cuda graphs
            self.init_attention_backend()
            self.init_cuda_graphs()

            # Capture target attention backend and CUDA graph
            target_model_runner = self.target_worker.model_runner
            backup_init = target_model_runner.init_new_workspace
            try:
                target_attn_backend = target_model_runner._get_attention_backend(
                    init_new_workspace=True
                )
            finally:
                target_model_runner.init_new_workspace = backup_init

            target_graph_runner = None
            if not self.server_args.disable_cuda_graph:
                target_graph_runner = CudaGraphRunner(
                    target_model_runner,
                    attn_backend=target_attn_backend,
                    speculative_num_steps=speculative_num_steps,
                    speculative_num_draft_tokens=speculative_num_draft_tokens,
                )

            state = SpecRuntimeState(
                speculative_num_steps=speculative_num_steps,
                speculative_num_draft_tokens=speculative_num_draft_tokens,
                # Draft stage
                draft_attn_backend=self.draft_attn_backend,
                cuda_graph_runner=self.cuda_graph_runner,
                # Verify stage
                target_attn_backend=target_attn_backend,
                target_graph_runner=target_graph_runner,
                # Extend stage
                draft_extend_attn_backend=self.draft_extend_attn_backend,
                cuda_graph_runner_for_draft_extend=self.cuda_graph_runner_for_draft_extend,
            )

        after_mem = get_available_gpu_memory(self.device, self.gpu_id)
        logger.info(
            f"Built adaptive runtime state steps={speculative_num_steps}: "
            f"elapsed={time.perf_counter() - tic:.2f}s, "
            f"mem={(before_mem - after_mem):.2f}GB"
        )

        return state

    @contextmanager
    def _override_worker_state(
        self, speculative_num_steps: int, speculative_num_draft_tokens: int
    ):
        """Temporarily override server_args and worker attributes for graph capture."""
        sa = self.server_args
        backup = (
            self.speculative_num_steps,
            self.speculative_num_draft_tokens,
            self.draft_attn_backend,
            self.draft_extend_attn_backend,
            getattr(self.draft_model_runner, "draft_attn_backend", None),
            getattr(self, "cuda_graph_runner", None),
            getattr(self, "cuda_graph_runner_for_draft_extend", None),
            sa.speculative_num_steps,
            sa.speculative_num_draft_tokens,
        )
        self.speculative_num_steps = speculative_num_steps
        self.speculative_num_draft_tokens = speculative_num_draft_tokens
        sa.speculative_num_steps = speculative_num_steps
        sa.speculative_num_draft_tokens = speculative_num_draft_tokens
        try:
            yield
        finally:
            (
                self.speculative_num_steps,
                self.speculative_num_draft_tokens,
                self.draft_attn_backend,
                self.draft_extend_attn_backend,
                self.draft_model_runner.draft_attn_backend,
                self.cuda_graph_runner,
                self.cuda_graph_runner_for_draft_extend,
                sa.speculative_num_steps,
                sa.speculative_num_draft_tokens,
            ) = backup

    @property
    def draft_model_runner(self):
        return self.model_runner

    def forward_batch_generation(self, batch: ScheduleBatch) -> GenerationBatchResult:
        """Run speculative decoding forward.

        NOTE: Many states of batch is modified as you go through. It is not guaranteed that
        the final output batch have the same state as the input.

        Args:
            batch: The batch to run forward. The state of the batch is modified as it runs.
        Returns:
            A tuple of the final logit output of the target model, next tokens accepted,
            the batch id (used for overlap schedule), and number of accepted tokens.
        """
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            (
                logits_output,
                next_token_ids,
                seq_lens_cpu,
                can_run_cuda_graph,
            ) = self.forward_target_extend(batch)
            with self.draft_tp_context(
                self.draft_model_runner.tp_group
            ), speculative_moe_backend_context(), speculative_moe_a2a_backend_context():
                self.forward_draft_extend(
                    batch,
                    logits_output.hidden_states,
                    next_token_ids,
                    seq_lens_cpu,
                    logits_output.mm_input_embeds,
                )
            return GenerationBatchResult(
                logits_output=logits_output,
                next_token_ids=next_token_ids,
                num_accepted_drafts=0,
                can_run_cuda_graph=can_run_cuda_graph,
            )
        else:
            set_time_batch(batch.reqs, "set_spec_draft_start_time", trace_only=True)

            # sched-spans：MTP 迭代 Python 段分解（SGLANG_KUNPENG_SCHED_SPANS=1）
            with _sched_span("draft_total"), self.draft_tp_context(
                self.draft_model_runner.tp_group
            ), speculative_moe_backend_context(), speculative_moe_a2a_backend_context():
                spec_info = self.draft(batch)

            set_time_batch(batch.reqs, "set_spec_draft_end_time", trace_only=True)
            set_time_batch(batch.reqs, "set_spec_verify_start_time", trace_only=True)

            with _sched_span("verify_total"):
                logits_output, verify_output, can_run_cuda_graph = self.verify(
                    batch, spec_info
                )

            if get_global_tracing_enabled():
                for idx, req in enumerate(batch.reqs):
                    accepted = verify_output.num_accepted_drafts_per_req_cpu[idx]
                    req.time_stats.set_spec_verify_end_time(accepted_tokens=accepted)

            set_time_batch(
                batch.reqs, "set_spec_draft_extend_start_time", trace_only=True
            )

            with _sched_span("draft_extend_total"), self.draft_tp_context(
                self.draft_model_runner.tp_group
            ), speculative_moe_backend_context(), speculative_moe_a2a_backend_context():
                # NOTE: We should use `check_forward_draft_extend_after_decode`
                # when DP attention is enabled, but it is slow. Skip it for now.
                if (
                    self.server_args.enable_dp_attention
                    or batch.spec_info.verified_id.shape[0] > 0
                ):
                    # decode is not finished
                    self.forward_draft_extend_after_decode(batch)

            set_time_batch(
                batch.reqs, "set_spec_draft_extend_end_time", trace_only=True
            )
            _sched_spans_report("eagle_worker")

            controller = getattr(self, "adaptive_controller", None)
            if controller is not None:
                controller.on_verify_complete(
                    verify_output.num_accepted_drafts_per_req_cpu
                )

            return GenerationBatchResult(
                logits_output=logits_output,
                next_token_ids=verify_output.verified_id,
                num_accepted_drafts=sum(verify_output.num_accepted_drafts_per_req_cpu),
                num_accepted_drafts_per_req_cpu=verify_output.num_accepted_drafts_per_req_cpu,
                can_run_cuda_graph=can_run_cuda_graph,
            )

    def check_forward_draft_extend_after_decode(self, batch: ScheduleBatch):
        local_need_forward = batch.spec_info.verified_id.shape[0] > 0
        if not self.server_args.enable_dp_attention:
            return local_need_forward

        global_need_forward = torch.tensor(
            [
                (local_need_forward),
            ],
            dtype=torch.int64,
        )
        torch.distributed.all_reduce(
            global_need_forward, group=get_tp_group().cpu_group
        )
        global_need_forward_cnt = global_need_forward[0].item()
        need_forward = global_need_forward_cnt > 0
        return need_forward

    def forward_target_extend(
        self, batch: ScheduleBatch
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, Optional[torch.Tensor], bool]:
        """Run the target extend.

        Args:
            batch: The batch to run. States could be modified.

        Returns:
            logits_output: The output of logits. It will contain the full hidden states.
            next_token_ids: Next token ids generated.
            seq_lens_cpu: CPU copy of sequence lengths for the draft prefill path.
            can_run_cuda_graph: Whether the target prefill ran with cuda graph.
        """
        # Forward with the target model and get hidden states.
        # We need the full hidden states to prefill the KV cache of the draft model.
        capture_mode = (
            CaptureHiddenMode.NULL
            if self.speculative_algorithm.is_standalone()
            else CaptureHiddenMode.FULL
        )
        batch.capture_hidden_mode = capture_mode
        batch_result = self.target_worker.forward_batch_generation(batch)
        logits_output, next_token_ids = (
            batch_result.logits_output,
            batch_result.next_token_ids,
        )
        return (
            logits_output,
            next_token_ids,
            batch.seq_lens_cpu,
            batch_result.can_run_cuda_graph,
        )

    def _draft_preprocess_decode(self, batch: ScheduleBatch):
        batch.maybe_evict_swa()
        for req in batch.reqs:
            req.decode_batch_idx += 1

        # Parse args
        num_seqs = batch.batch_size()
        spec_info = batch.spec_info

        # Accumulate penalty
        if batch.sampling_info.penalizer_orchestrator.is_required:
            # This is a relaxed version of penalties for speculative decoding.
            batch.sampling_info.penalizer_orchestrator.cumulate_output_tokens(
                spec_info.verified_id.to(torch.int64)
            )

        append = getattr(self, "_append_draft_tail", None)
        if append is not None and append(batch, spec_info):
            return

        # Allocate cache locations
        # Layout of the out_cache_loc
        # [       topk 0         ] [       topk 1         ]
        # [iter=0, iter=1, iter=2] [iter=0, iter=1, iter=2]
        if self.page_size == 1:
            alloc_len_per_decode = self.speculative_num_steps * self.topk
            # TODO: We only need self.speculative_num_steps - 1 * topk cache loc
            out_cache_loc, token_to_kv_pool_state_backup = alloc_token_slots(
                batch.tree_cache,
                num_seqs * alloc_len_per_decode,
                backup_state=True,
            )
        else:
            if self.topk == 1:
                prefix_lens, seq_lens, last_loc = get_last_loc_large_page_size_top_k_1(
                    batch.req_to_token_pool.req_to_token,
                    batch.req_pool_indices,
                    batch.seq_lens,
                    self.speculative_num_steps,
                )
                prefix_lens_cpu = batch.seq_lens_cpu
                seq_lens_cpu = batch.seq_lens_cpu + self.speculative_num_steps
                extend_num_tokens = num_seqs * self.speculative_num_steps
            else:
                # In this case, the last partial page needs to be duplicated.
                # KV cache layout in batch.req_to_token_pool.req_to_token:
                #
                # | -------- | -- xxxx .. | -- xxxx .. | -- xxxx .. |
                #    prefix     top-k = 0    tok-k = 1    top-k = 2
                #
                #  "-" means prefix tokens
                #  "x" means speculative draft tokens
                #  "." means padded tokens

                (
                    prefix_lens,
                    seq_lens,
                    last_loc,
                    self.num_new_pages_per_topk,
                    self.extend_lens,
                    last_page_lens,
                ) = get_last_loc_large_page_size_large_top_k(
                    batch.req_to_token_pool.req_to_token,
                    batch.req_pool_indices,
                    batch.seq_lens,
                    self.speculative_num_steps,
                    self.topk,
                    self.page_size,
                )
                prefix_lens_cpu = batch.seq_lens_cpu
                last_page_lens_cpu = prefix_lens_cpu % self.page_size
                num_new_pages_per_topk = (
                    last_page_lens_cpu + self.speculative_num_steps + self.page_size - 1
                ) // self.page_size
                seq_lens_cpu = (
                    prefix_lens_cpu // self.page_size * self.page_size
                    + num_new_pages_per_topk * (self.page_size * self.topk)
                )
                extend_num_tokens = torch.sum((seq_lens_cpu - prefix_lens_cpu)).item()

            out_cache_loc, token_to_kv_pool_state_backup = (
                alloc_paged_token_slots_extend(
                    batch.tree_cache,
                    prefix_lens,
                    prefix_lens_cpu,
                    seq_lens,
                    seq_lens_cpu,
                    last_loc,
                    extend_num_tokens,
                    backup_state=True,
                )
            )

        if self.page_size > 1 and self.topk > 1:
            last_page_lens_cumsum = torch.cumsum(last_page_lens, dim=0)
            duplicate_cache_len = torch.sum(last_page_lens_cpu).item() * (self.topk - 1)
            target_cache_loc = torch.zeros(
                duplicate_cache_len, dtype=torch.int32, device=self.device
            )
            source_cache_loc = torch.zeros(
                duplicate_cache_len, dtype=torch.int32, device=self.device
            )
        else:
            # When source_cache_loc is not needed, simply skip
            duplicate_cache_len = 0
            source_cache_loc, target_cache_loc, last_page_lens_cumsum = None, None, None

        if _is_cpu_920f:
            assign_draft_cache_locs_native(
                batch.req_pool_indices,
                batch.req_to_token_pool.req_to_token,
                batch.seq_lens,
                self.extend_lens,
                self.num_new_pages_per_topk,
                out_cache_loc,
                source_cache_loc,
                target_cache_loc,
                last_page_lens_cumsum,
                speculative_num_steps=self.speculative_num_steps,
                topk=self.topk,
            )
        else:
            assign_draft_cache_locs[(num_seqs,)](
                batch.req_pool_indices,
                batch.req_to_token_pool.req_to_token,
                batch.seq_lens,
                self.extend_lens,
                self.num_new_pages_per_topk,
                out_cache_loc,
                source_cache_loc,
                target_cache_loc,
                last_page_lens_cumsum,
                duplicate_cache_len,
                batch.req_to_token_pool.req_to_token.shape[1],
                self.topk,
                self.speculative_num_steps,
                self.page_size,
                next_power_of_2(num_seqs),
                next_power_of_2(self.speculative_num_steps + self.page_size),
            )

        if self.page_size > 1 and self.topk > 1:
            if duplicate_cache_len > 0:
                self.draft_model_runner.token_to_kv_pool.move_kv_cache(
                    target_cache_loc, source_cache_loc
                )
            # Remove padded slots
            # TODO: We only need self.speculative_num_steps - 1 cache loc
            out_cache_loc = out_cache_loc[
                : num_seqs * self.topk * self.speculative_num_steps
            ]

        batch.out_cache_loc = out_cache_loc
        batch.seq_lens_sum = torch.sum(batch.seq_lens).item()
        batch.return_hidden_states = False
        if _is_cpu_920f and self.topk == 1:
            # topk==1: repeat_interleave(1) is an identity copy of seq_lens
            # (both int64). Use a cheap clone to skip the aten op.
            # MUST be a copy, never an alias: draft_forward mutates
            # forward_batch.positions in place (positions.add_(1) per chain
            # step), and ForwardBatch.init_new assigns spec_info.positions by
            # reference — aliasing seq_lens here lets speculative_num_steps>1
            # shift ScheduleBatch.seq_lens by +1 between the draft-side and
            # verify-side allocations, which silently bypasses page pops at
            # page boundaries and leaks KV pool pages.
            #
            # Seed with seq_lens - 1 (the COLUMN of d1): draft_forward
            # pre-increments positions before each forward, so step i runs
            # at seq_lens - 1 + (i + 1) = column of d_{i+1}. Seeding with
            # seq_lens itself rotated every chain query/K one column too
            # far (RoPE off-by-one vs the committed prefix); the PP chain
            # derives the same seq_lens - 1 via clamp_position when
            # positions is None.
            spec_info.positions = batch.seq_lens.clone() - 1
        else:
            spec_info.positions = batch.seq_lens.repeat_interleave(self.topk, dim=0)
        self.token_to_kv_pool_allocator.restore_state(token_to_kv_pool_state_backup)

    def _draft_preprocess_idle(self, batch: ScheduleBatch):
        batch.spec_info = EagleDraftInput.create_idle_input(
            device=self.device,
            hidden_size=self.model_config.spec_hidden_size,
            dtype=self.model_config.dtype,
            topk=self.topk,
            capture_hidden_mode=CaptureHiddenMode.LAST,
        )

    def draft(self, batch: ScheduleBatch):
        # Parse args
        if batch.forward_mode.is_idle():
            if self.server_args.disaggregation_mode == "prefill":
                # Prefill ranks never decode, so the idle draft chain's
                # outputs are discarded. Skip it to keep per-iteration forward
                # counts equal across the kutacc RDMA domain (idle: verify +
                # draft extend = 2, extend: target extend + draft extend = 2),
                # or the per-forward domain collectives mispair and deadlock.
                # Decode ranks keep the chain (see PPNextNWorker).
                return EagleVerifyInput.create_idle_input(
                    self.topk,
                    self.speculative_num_steps,
                    self.speculative_num_draft_tokens,
                    device=self.device,
                )
            self._draft_preprocess_idle(batch)
        else:
            with _sched_span("draft_preproc"):
                self._draft_preprocess_decode(batch)

        spec_info = batch.spec_info
        assert isinstance(spec_info, EagleDraftInput)

        spec_info.capture_hidden_mode = CaptureHiddenMode.LAST
        spec_info.num_tokens_per_req = self.topk
        spec_info.num_tokens_for_logprob_per_req = self.topk
        batch.return_hidden_states = False

        # Get forward batch
        with _sched_span("draft_prep"):
            forward_batch = ForwardBatch.init_new(batch, self.draft_model_runner)
        assert forward_batch.capture_hidden_mode == CaptureHiddenMode.LAST
        can_cuda_graph = self.cuda_graph_runner and self.cuda_graph_runner.can_run(
            forward_batch
        )
        build_tree = self._tree_builder(batch, can_cuda_graph)
        with speculative_draft_state_context(
            self.draft_model_runner.model, forward_batch.req_pool_indices,
            enabled=not batch.forward_mode.is_idle() and self.speculative_num_steps > 1,
        ):
            if can_cuda_graph:
                parent_list, top_scores_index, draft_tokens = self.cuda_graph_runner.replay(
                    forward_batch
                )
            else:
                forward_batch.can_run_dp_cuda_graph = False
                if (
                    not forward_batch.forward_mode.is_idle()
                    and self.speculative_num_steps > 1
                ):
                    # Skip attention backend init for idle mode or 1-step draft
                    self.draft_attn_backend.init_forward_metadata(forward_batch)
                # Run forward steps
                with _sched_span("draft_fwd"):
                    parent_list, top_scores_index, draft_tokens = self._draft_steps(
                        forward_batch, batch, build_tree
                    )

        if batch.forward_mode.is_idle():
            return EagleVerifyInput.create_idle_input(
                self.topk,
                self.speculative_num_steps,
                self.speculative_num_draft_tokens,
                device=self.device,
            )

        with _sched_span("draft_tree"):
            (
                tree_mask,
                position,
                retrieve_index,
                retrieve_next_token,
                retrieve_next_sibling,
                draft_tokens,
            ) = build_tree(
            spec_info.verified_id,
            parent_list,
            top_scores_index,
            draft_tokens,
            batch.seq_lens,
            batch.seq_lens_sum,
            self.topk,
            self.speculative_num_steps,
            self.speculative_num_draft_tokens,
        )

        return EagleVerifyInput(
            draft_token=draft_tokens,
            custom_mask=tree_mask,
            positions=position,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            retrieve_cum_len=None,
            spec_steps=self.speculative_num_steps,
            topk=self.topk,
            draft_token_num=self.speculative_num_draft_tokens,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            seq_lens_sum=forward_batch.seq_lens_sum,
            seq_lens_cpu=forward_batch.seq_lens_cpu,
        )

    def _tree_builder(self, batch, can_cuda_graph):
        return build_tree_kernel_efficient

    def _draft_steps(self, forward_batch, batch, build_tree):
        return self.draft_forward(forward_batch)

    def draft_forward(self, forward_batch: ForwardBatch):
        return self._run_draft_steps(forward_batch, None)

    def _run_draft_steps(self, forward_batch: ForwardBatch, chain):
        # Parse args
        spec_info = forward_batch.spec_info
        assert isinstance(spec_info, EagleDraftInput)
        out_cache_loc = forward_batch.out_cache_loc
        topk_p, topk_index, hidden_states = (
            spec_info.topk_p,
            spec_info.topk_index,
            spec_info.hidden_states,
        )

        maybe_detect_nan(topk_p, "draft_forward: NaN in initial topk_p from spec_info")

        if self.hot_token_id is not None:
            topk_index = self.hot_token_id[topk_index]
        # TODO: We only need self.speculative_num_steps - 1 cache loc
        out_cache_loc = out_cache_loc.reshape(
            forward_batch.batch_size, self.topk, self.speculative_num_steps
        )
        out_cache_loc = out_cache_loc.permute((2, 0, 1)).reshape(
            self.speculative_num_steps, -1
        )

        # Return values
        score_list: List[torch.Tensor] = []
        token_list: List[torch.Tensor] = []
        parents_list: List[torch.Tensor] = []

        # DSA indexer top-k shared across MTP draft iterations: enable the
        # carry for the whole step loop. With index_share_for_mtp_iteration
        # the draft-extend forward already extracted its root-row top-k
        # into spec_info.dsa_topk_indices -- KEEP it so step 0 reuses the
        # seed instead of re-scoring (upstream keep_carry_seed semantics);
        # without a seed (idle round / scoring fallback) it stays None and
        # step 0 recomputes via the NextN fallback. The carry is cleared
        # after the loop so it never leaks past this draft round.
        _dsa_share_enabled = self.index_share_for_mtp_iteration
        if _dsa_share_enabled:
            forward_batch.reuse_dsa_topk_indices = True
        # Forward multiple steps
        scores = None
        topk1 = _is_cpu_920f and self.topk == 1
        prepare_step = getattr(
            self.draft_model_runner.model, "prepare_speculative_draft_step", None
        )
        for i in range(self.speculative_num_steps):
            with _sched_span("draft_select"):
                if chain is not None:
                    input_ids = topk_index.view(-1)
                    token_list.append(topk_index)
                elif topk1:
                    # Inline topk==1 simplification: repeat_interleave(1),
                    # fast_topk, torch.gather and the hidden-states index are all
                    # identity under a single candidate, so they are elided.
                    input_ids = topk_index.view(-1)
                    if i == 0:
                        scores = topk_p
                        parents = torch.full(
                            (topk_p.shape[0], 2),
                            -1,
                            dtype=torch.long,
                            device=topk_p.device,
                        )
                        parents[:, 1] = 0
                    else:
                        # scores = topk_p * scores (cumulative prob), (b, 1)
                        scores = topk_p * scores if scores is not None else topk_p
                        parents = torch.full(
                            (topk_p.shape[0], 1),
                            i,
                            dtype=torch.long,
                            device=topk_p.device,
                        )
                    # hidden_states stays unchanged (repeat_interleave(1) identity)
                    tree_info = (scores.unsqueeze(1), topk_index, parents)
                else:
                    input_ids, hidden_states, scores, tree_info = select_top_k_tokens(
                        i, topk_p, topk_index, hidden_states, scores, self.topk
                    )
                if chain is None:
                    score_list.append(tree_info[0])
                    token_list.append(tree_info[1])
                    parents_list.append(tree_info[2])

                # We don't need to run the last forward. we get 1 token from draft prefill and (#spec steps - 1) tokens here
                if i == self.speculative_num_steps - 1:
                    break

            # Set inputs (outside draft_select: the span covers the topk
            # selection only; per-step attn-backend prep belongs to no span so
            # hotspot attribution is not inflated).
            forward_batch.input_ids = input_ids
            # This is a temporary fix for the case that the user is using standalone
            # speculative decoding and the draft model architecture is gpt-oss. gpt-oss
            # rope kernel needs cache_loc to be contiguous.
            if (
                self.server_args.speculative_algorithm == "STANDALONE"
                and self.model_config.hf_config.architectures[0] == "GptOssForCausalLM"
            ):
                out_cache_loc = out_cache_loc.contiguous()
            forward_batch.out_cache_loc = out_cache_loc[i]
            if self.borrowed_qwen_target_runner is not None:
                self.draft_attn_backend.prepare_step(i, forward_batch)
            else:
                forward_batch.positions.add_(1)
            forward_batch.attn_backend = self.draft_attn_backend.attn_backends[i]
            spec_info.hidden_states = hidden_states

            # Kunpeng CPU: build THIS step's decode metadata right before its
            # forward. The backend publishes the step's block-wise index-K page
            # map to the process-wide swap-manager singleton, so it must be
            # refreshed per step here rather than once for the whole chain
            # (see KunpengCpuMultiStepDraftBackend.prepare_step_metadata).
            if hasattr(self.draft_attn_backend, "prepare_step_metadata"):
                self.draft_attn_backend.prepare_step_metadata(i, forward_batch)

            # Run forward
            if prepare_step is not None:
                prepare_step(forward_batch, i)
            if chain is not None:
                topk_index, hidden_states = chain.step(forward_batch, i)
                continue
            with _sched_span("draft_step_fwd"):
                logits_output = self.draft_model_runner.forward(
                    forward_batch, skip_attn_backend_init=True
                ).logits_output
            with _sched_span("draft_step_post"):
                maybe_detect_nan(logits_output.next_token_logits, f"draft_forward step {i}")
                with _sched_span("draft_softmax"):
                    topk_p, topk_index = self._softmax_topk(logits_output.next_token_logits)
                maybe_detect_oob(
                    topk_index,
                    0,
                    logits_output.next_token_logits.shape[-1],
                    f"draft_forward step {i}: topk_index OOB vs vocab_size={logits_output.next_token_logits.shape[-1]}",
                )
                if self.hot_token_id is not None:
                    topk_index = self.hot_token_id[topk_index]
                hidden_states = logits_output.hidden_states
                if _is_kunpeng_graph_capture:
                    # Per-step draft graphs replay into a shared graph pool;
                    # clone so the next step's replay cannot overwrite this
                    # step's h-condition in place.
                    hidden_states = hidden_states.clone()

        if _dsa_share_enabled:
            if forward_batch.spec_info is not None:
                forward_batch.spec_info.dsa_topk_indices = None
            forward_batch.reuse_dsa_topk_indices = False

        if chain is not None:
            return chain.finish(token_list)
        if topk1 and self.speculative_num_steps == 1:
            # 1-step + topk==1: score_list/token_list/parents_list are
            # single-element. torch.topk of a length-1 row, sort of a single
            # index and gather of column 0 are all identity, so pass through.
            parent_list = torch.empty(
                parents_list[0].shape[0],
                0,
                dtype=torch.long,
                device=parents_list[0].device,
            )
            top_scores_index = torch.zeros_like(
                token_list[0], dtype=torch.long, device=token_list[0].device
            )
            draft_tokens = token_list[0]
        elif (
            topk1
            and self.speculative_num_draft_tokens == self.speculative_num_steps + 1
        ):
            # topk==1 链（steps>1 且 draft_token_num == steps+1）：
            # 树退化为链，topk(steps of steps)/sort/gather 均为恒等 —— 直接
            # 装配，跳过 organize 的 cat(score_list)+topk+sort+gather
            # （~4-5 个小 kernel/迭代）。top_scores_index 在 kunpeng
            # build_tree_kernel_kunpeng 中完全不读，用缓存常量即可。
            parent_list, top_scores_index, draft_tokens = (
                _organize_draft_results_topk1_chain(parents_list, token_list)
            )
        else:
            parent_list, top_scores_index, draft_tokens = organize_draft_results(
                score_list, token_list, parents_list, self.speculative_num_draft_tokens
            )

        return parent_list, top_scores_index, draft_tokens

    def clear_cache_pool(self):
        # allocator and kv cache pool are shared with target worker
        pass

    def verify(self, batch: ScheduleBatch, spec_info: EagleVerifyInput):
        # Recompute this private gate for every verify, including reused inputs.
        spec_info._kunpeng_attached_qwen_greedy = False
        target_runner = self.target_worker.model_runner
        with _sched_span("verify_head"):
            if (
                not batch.forward_mode.is_idle()
                and getattr(self.draft_model_runner, "borrowed_qwen_target_runner", None)
                is target_runner
                and target_runner.device == "cpu"
                and target_runner.tp_size == 16
                and target_runner.pp_size == 1
                and spec_info.topk == 1
                and spec_info.spec_steps in (2, 3)
                and spec_info.draft_token_num == spec_info.spec_steps + 1
            ):
                capabilities = getattr(target_runner.model, "runtime_capabilities", None)
                if capabilities is not None and capabilities.policy_enabled("mtp"):
                    capabilities.require("mtp")
                    spec_info._kunpeng_attached_qwen_greedy = True
            seq_lens_pre_verify = batch.seq_lens.clone()
        prepare = getattr(self, "_prepare_verify", None)
        if prepare is not None:
            prepare(batch, spec_info, target_runner)
        with _sched_span("verify_prep"):
            spec_info.prepare_for_verify(batch, self.page_size)
        with _sched_span("verify_mid"):
            spec_info.num_tokens_per_req = self.speculative_num_steps + 1
            batch.return_hidden_states = False
            batch.forward_mode = (
                ForwardMode.TARGET_VERIFY
                if not batch.forward_mode.is_idle()
                else ForwardMode.IDLE
            )
            batch.spec_info = spec_info

            if batch.has_grammar:
                retrieve_next_token_cpu = spec_info.retrieve_next_token.cpu()
                retrieve_next_sibling_cpu = spec_info.retrieve_next_sibling.cpu()
                draft_tokens_cpu = spec_info.draft_token.view(
                    spec_info.retrieve_next_token.shape
                ).cpu()

            # Forward
            batch.seq_lens_cpu_cache = spec_info.seq_lens_cpu
        with _sched_span("verify_fwd"):
            batch_result = self.target_worker.forward_batch_generation(
                batch, is_verify=True
            )
        with _sched_span("verify_unpack"):
            logits_output, can_run_cuda_graph = (
                batch_result.logits_output,
                batch_result.can_run_cuda_graph,
            )

            vocab_mask = None
            if batch.has_grammar:
                # Generate the logit mask for structured output.
                # Overlap the CPU operations for bitmask generation with the forward pass.
                vocab_mask = generate_token_bitmask(
                    batch.reqs,
                    spec_info,
                    retrieve_next_token_cpu,
                    retrieve_next_sibling_cpu,
                    draft_tokens_cpu,
                    batch.sampling_info.vocab_size,
                )

                if vocab_mask is not None:
                    assert spec_info.grammar is not None
                    vocab_mask = vocab_mask.to(spec_info.retrieve_next_token.device)
                    # NOTE (sk): otherwise, this vocab mask will be the one from the previous extend stage
                    # and will be applied to produce wrong results
                    batch.sampling_info.vocab_mask = None

            maybe_detect_nan(logits_output.next_token_logits, "verify: target model logits")

            spec_info.hidden_states = logits_output.hidden_states
        with _sched_span("verify_accept"):
            res: EagleVerifyOutput = spec_info.verify(
                batch,
                logits_output,
                self.token_to_kv_pool_allocator,
                self.page_size,
                vocab_mask,
            )

        self._mtp_acceptance_record(res.num_accepted_drafts_per_req_cpu)

        # Post process based on verified outputs.
        # Pick indices that we care (accepted)
        with _sched_span("verify_post"):
            if not gather_index_cpu(logits_output, res.accepted_indices):
                logits_output.next_token_logits = logits_output.next_token_logits[
                    res.accepted_indices
                ]
                logits_output.hidden_states = logits_output.hidden_states[
                    res.accepted_indices
                ]

        with _sched_span("verify_tail"):
            if (
                self.target_worker.model_runner.hybrid_gdn_config is not None
                or self.target_worker.model_runner.mamba2_config is not None
                or self.target_worker.model_runner.hybrid_lightning_config is not None
            ):
                self._mamba_verify_update(
                    batch, res, logits_output, spec_info, seq_lens_pre_verify
                )

            if batch.return_logprob:
                add_output_logprobs_for_spec_v1(batch, res, logits_output)

            # Prepare the batch for the next draft forwards.
            batch.forward_mode = (
                ForwardMode.DECODE if not batch.forward_mode.is_idle() else ForwardMode.IDLE
            )
            batch.spec_info = res.draft_input

        return logits_output, res, can_run_cuda_graph

    def _mamba_verify_update(
        self,
        batch: ScheduleBatch,
        res: EagleVerifyOutput,
        logits_output: LogitsProcessorOutput,
        spec_info: EagleVerifyInput,
        seq_lens_pre_verify: torch.Tensor,
    ):
        # Under DP attention, some ranks can be IDLE during target verify and never
        # initialize mamba forward metadata for this step.
        if batch.forward_mode.is_idle():
            return

        # topk==1（含 Kunpeng 融合 verify，res.accepted_indices 为 None）：
        # accepted_steps = accepted_length - 1 = num_accepted 本身，
        # 前置的 tensor/+1/cumsum/cat/arange 张量链（~5 个小 op 派发）全免，
        # 一次构造即得；topk>1 树路径保持原推导。
        accepted_indices_start = None
        if (
            spec_info.topk > 1
            and res.accepted_indices is not None
            and res.accepted_indices.shape[0] > 0
        ):
            accepted_length = (
                torch.tensor(
                    res.num_accepted_drafts_per_req_cpu,
                    device=logits_output.hidden_states.device,
                    dtype=torch.int64,
                )
                + 1
            )
            cumulative_accepted_lengths = torch.cumsum(accepted_length, dim=0)
            # prepend 0 to the cumulative_accepted_lengths
            accepted_indices_start = torch.cat(
                [
                    torch.zeros(
                        1,
                        dtype=cumulative_accepted_lengths.dtype,
                        device=cumulative_accepted_lengths.device,
                    ),
                    cumulative_accepted_lengths[:-1],
                ]
            )
            accepted_indices_offset = torch.arange(
                0,
                len(batch.seq_lens) * batch.spec_info.draft_token_num,
                step=batch.spec_info.draft_token_num,
                dtype=accepted_indices_start.dtype,
                device=accepted_indices_start.device,
            )
            accepted_steps = (
                res.accepted_indices[cumulative_accepted_lengths - 1]
                - accepted_indices_offset
            )
        elif (getattr(res.draft_input, "owns_accepted_counts", False)
              and spec_info.topk == 1 and res.accepted_indices is None
              and res.draft_input.num_accepted_drafts.numel() == len(res.num_accepted_drafts_per_req_cpu)):
            accepted_steps = res.draft_input.num_accepted_drafts
            if batch.mamba_track_indices is not None:
                accepted_steps = accepted_steps.to(torch.int64)
        else:
            accepted_steps = torch.tensor(
                res.num_accepted_drafts_per_req_cpu,
                device=logits_output.hidden_states.device,
                dtype=torch.int64,
            )

        if batch.mamba_track_indices is not None:
            # If after verify, the request's seq_lens has crossed a mamba track interval,
            # we need to update the mamba state for the request at the crossing point.
            mamba_track_interval = self.server_args.mamba_track_interval
            to_track_mask = (
                seq_lens_pre_verify // mamba_track_interval
                != batch.seq_lens // mamba_track_interval
            )
            tracking_point = (
                batch.seq_lens // mamba_track_interval * mamba_track_interval
            )
            to_track_ith = torch.clamp(tracking_point - seq_lens_pre_verify - 1, min=0)
            if res.accepted_indices is None:
                # The fused Kunpeng topk=1 verify returns compact results without
                # accept_index. Accepted tokens are a prefix of each draft chain,
                # so the relative checkpoint step is directly available here.
                candidate_track_steps = to_track_ith
            else:
                if accepted_indices_start is None:
                    # topk==1 且 verify 返回 accepted_indices 的通用路径：
                    # 前置链未在 accepted_steps 快路径中计算，这里惰性补算。
                    accepted_length = (
                        torch.tensor(
                            res.num_accepted_drafts_per_req_cpu,
                            device=logits_output.hidden_states.device,
                            dtype=torch.int64,
                        )
                        + 1
                    )
                    cumulative_accepted_lengths = torch.cumsum(accepted_length, dim=0)
                    accepted_indices_start = torch.cat(
                        [
                            # GPU 上 torch.zeros/torch.arange 缺省
                            # device 会落在 CPU，与 accepted_length（位于
                            # hidden_states.device）cat/相加时报设备不一致。
                            # 显式指定同一 device，CPU 路径行为不变。
                            torch.zeros(
                                1,
                                dtype=cumulative_accepted_lengths.dtype,
                                device=logits_output.hidden_states.device,
                            ),
                            cumulative_accepted_lengths[:-1],
                        ]
                    )
                    accepted_indices_offset = torch.arange(
                        0,
                        len(batch.seq_lens) * batch.spec_info.draft_token_num,
                        step=batch.spec_info.draft_token_num,
                        dtype=accepted_indices_start.dtype,
                        device=logits_output.hidden_states.device,
                    )
                candidate_track_steps = (
                    res.accepted_indices[to_track_ith + accepted_indices_start]
                    - accepted_indices_offset
                )
            mamba_steps_to_track = torch.where(
                to_track_mask, candidate_track_steps, -1
            )
        else:
            mamba_steps_to_track = None

        commit_state = getattr(self, "_commit_verified", None)
        if commit_state and commit_state(batch, spec_info, accepted_steps, mamba_steps_to_track):
            return
        if getattr(res.draft_input, "owns_accepted_counts", False):
            accepted_steps = accepted_steps.to(torch.int64)
        self.target_worker.model_runner.attn_backend.update_mamba_state_after_mtp_verify(
            accepted_steps=accepted_steps,
            mamba_track_indices=batch.mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            model=self.target_worker.model_runner.model,
        )

        commit = getattr(
            self.target_worker.model_runner.model, "commit_speculative_states", None
        )
        if commit is not None:
            commit(batch.req_pool_indices, accepted_steps)

    def forward_draft_extend(
        self,
        batch: ScheduleBatch,
        hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        mm_input_embeds: Optional[torch.Tensor] = None,
        mrope_positions: Optional[torch.Tensor] = None,
    ):
        """Run draft model extend. This API modifies the states of the batch.

        Args:
            batch: The batch to run.
            hidden_states: Hidden states from the target model forward
            next_token_ids: Next token ids generated from the target forward.
        """
        batch.spec_info = EagleDraftInput(
            hidden_states=hidden_states,
            verified_id=next_token_ids,
            num_tokens_per_req=1,
            num_tokens_for_logprob_per_req=1,
        )
        prepare = getattr(self, "_prepare_draft_input", None)
        if prepare is not None:
            prepare(batch, hidden_states)
        batch.return_hidden_states = False
        apply_eagle_prefill_input_rotation(batch, next_token_ids)
        capture_mode = (
            CaptureHiddenMode.NULL
            if self.speculative_algorithm.is_standalone()
            else CaptureHiddenMode.LAST
        )
        batch.spec_info.capture_hidden_mode = capture_mode
        batch.seq_lens_cpu_cache = seq_lens_cpu
        # The target's sparse mamba checkpoints describe GDN layers the dense
        # MTP draft does not have. Left on the draft batch they make every
        # draft-extend decline graph capture, and the eager fallback then asks
        # for a fresh SHM slice after capture has already consumed the pool.
        # Same for the target's tracking metadata: the draft has no recurrent
        # layers to track, and a live mask makes prefill_graph decline the
        # draft-extend as well. ForwardBatch.init_new now reads these fields
        # straight off the ScheduleBatch, so detach them around the call.
        mamba_fields = (
            "mamba_track_indices",
            "mamba_track_mask",
            "mamba_track_seqlens",
            "mamba_checkpoint_offsets",
            "mamba_checkpoint_tokens",
            "mamba_checkpoint_indices",
        )
        saved_mamba_fields = {name: getattr(batch, name) for name in mamba_fields}
        for name in mamba_fields:
            setattr(batch, name, None)
        try:
            forward_batch = ForwardBatch.init_new(batch, self.draft_model_runner)
        finally:
            for name, value in saved_mamba_fields.items():
                setattr(batch, name, value)
        forward_batch.return_logprob = False
        if mm_input_embeds is not None:
            from sglang.srt.hardware_backend.cpu_kunpeng.qwen import enabled as qwen_enabled
            if qwen_enabled():
                from sglang.srt.hardware_backend.cpu_kunpeng.qwen.mtp_bridge import (
                    prepare_draft_extend_mm_inputs,
                )

                prepare_draft_extend_mm_inputs(
                    forward_batch, mm_input_embeds, mrope_positions
                )
            else:
                forward_batch.mm_input_embeds = mm_input_embeds
        logits_output = self.draft_model_runner.forward(forward_batch).logits_output
        maybe_detect_nan(logits_output.next_token_logits, "draft_extend_for_prefill")
        assert isinstance(forward_batch.spec_info, EagleDraftInput)
        assert forward_batch.spec_info is batch.spec_info
        with _sched_span("draft_extend_capture"):
            self.capture_for_decode(logits_output, forward_batch.spec_info)

    def forward_draft_extend_after_decode(self, batch: ScheduleBatch):
        loc = getattr(batch.spec_info, "unfinished_cache_loc", None)
        if loc is None:
            return self._forward_draft_extend_after_decode(batch)
        if loc.numel() != batch.spec_info.verified_id.numel():
            raise ValueError("Draft token and cache slot counts must agree")
        original = batch.out_cache_loc
        batch.out_cache_loc = loc
        try:
            return self._forward_draft_extend_after_decode(batch)
        finally:
            batch.out_cache_loc = original

    def _forward_draft_extend_after_decode(self, batch: ScheduleBatch):
        assert isinstance(batch.spec_info, EagleDraftInput)
        with _sched_span("draft_extend_backup"):
            # Backup fields that will be modified in-place
            seq_lens_backup = batch.seq_lens.clone()
            seq_lens_cpu_backup = batch.seq_lens_cpu.clone()
            req_pool_indices_backup = batch.req_pool_indices
            num_accepted_drafts_backup = batch.spec_info.num_accepted_drafts
            num_accepted_tokens_backup = batch.spec_info.num_accepted_tokens
            if not getattr(batch.spec_info, "owns_accepted_counts", False):
                num_accepted_drafts_backup = num_accepted_drafts_backup.clone()
                num_accepted_tokens_backup = num_accepted_tokens_backup.clone()
            return_logprob_backup = batch.return_logprob

        input_is_idle = batch.forward_mode.is_idle()

        if not input_is_idle and batch.spec_info.verified_id.numel() == 0:
            batch = batch.copy()
            if _is_cpu_920f:
                batch.device = "cpu"
            batch.prepare_for_idle()
            hidden_size = (
                self.model_config.hidden_size * 3
                if self.speculative_algorithm.is_eagle3()
                and self.eagle_use_aux_hidden_state
                else self.model_config.spec_hidden_size
            )
            batch.spec_info = EagleDraftInput.create_idle_input(
                device=self.device,
                hidden_size=hidden_size,
                dtype=self.model_config.dtype,
                topk=self.topk,
                capture_hidden_mode=CaptureHiddenMode.LAST,
            )

        with _sched_span("draft_extend_prep"):
            batch.spec_info.num_tokens_per_req = self.speculative_num_steps + 1
            batch.spec_info.num_tokens_for_logprob_per_req = 1
            batch.spec_info.prepare_extend_after_decode(
                batch,
                self.speculative_num_steps,
            )
            batch.forward_mode = (
                ForwardMode.DRAFT_EXTEND
                if not batch.forward_mode.is_idle()
                else ForwardMode.IDLE
            )

            batch.return_hidden_states = False
            # The draft-extend spec_info defaults to LAST; pin it explicitly so
            # ForwardBatch.init_new derives the same capture mode from the batch.
            batch.spec_info.capture_hidden_mode = CaptureHiddenMode.LAST
            forward_batch = ForwardBatch.init_new(batch, self.draft_model_runner)
            assert forward_batch.capture_hidden_mode == CaptureHiddenMode.LAST
            if forward_batch.seq_lens_cpu is not None:
                forward_batch.seq_lens_sum = forward_batch.seq_lens_cpu.sum().item()
            else:
                forward_batch.seq_lens_sum = batch.seq_lens.sum().item()

        # index_share_for_mtp_iteration: signal the NextN layer to
        # return / publish its [bs, nv, topk] block so this forward's
        # root row becomes the next draft round's seed (the placeholder
        # tensor is a flag only -- the block travels via spec_info /
        # the graph-output mechanism, never through this buffer).
        _seed_capture = (
            self.index_share_for_mtp_iteration
            and not forward_batch.forward_mode.is_idle()
        )
        if _seed_capture:
            forward_batch.spec_info.dsa_seed_topk_capture = torch.empty(
                0, dtype=torch.int32
            )

        # Run
        with _sched_span("draft_extend_fwd"):
            can_cuda_graph = (
                self.cuda_graph_runner_for_draft_extend
                and self.cuda_graph_runner_for_draft_extend.can_run(forward_batch)
            )
            if can_cuda_graph:
                logits_output = self.cuda_graph_runner_for_draft_extend.replay(
                    forward_batch
                )
                forward_batch.spec_info.topk_p, forward_batch.spec_info.topk_index = (
                    logits_output.topk_p,
                    logits_output.topk_index,
                )
                forward_batch.spec_info.hidden_states = logits_output.hidden_states
            else:
                forward_batch.can_run_dp_cuda_graph = False
                capture_args = ()
                if _is_cpu_920f:
                    logits_output, capture_args = self._extend_cpu(forward_batch)
                else:
                    if not forward_batch.forward_mode.is_idle():
                        attn_backend = (
                            self.draft_extend_attn_backend
                            or self.draft_model_runner.attn_backend
                        )
                        attn_backend.init_forward_metadata(forward_batch)
                        forward_batch.attn_backend = attn_backend
                    logits_output = self.draft_model_runner.forward(
                        forward_batch, skip_attn_backend_init=True
                    ).logits_output
                with _sched_span("draft_extend_capture"):
                    self.capture_for_decode(logits_output, forward_batch.spec_info, *capture_args)

        if _seed_capture:
            # Extract the seed: the LAST live row of each (bs, nv) block
            # is the root token (right-aligned pre-pad layout; its
            # scoring window [0, seq_lens) is exactly the committed
            # prefix). Zero-length sequences (DP padding mirror) keep
            # the all -1 padding row -- consumers treat it as dummy.
            # A missing / malformed block (scoring fallback) stays None
            # and the chain's step 0 recomputes via the NextN fallback.
            _topk_block = forward_batch.spec_info.dsa_topk_indices
            if _topk_block is not None and _topk_block.dim() == 3:
                forward_batch.spec_info.dsa_topk_indices = (
                    _topk_block[:, -1, :].contiguous()
                )
            else:
                forward_batch.spec_info.dsa_topk_indices = None
            forward_batch.spec_info.dsa_seed_topk_capture = None

        maybe_detect_nan(
            logits_output.next_token_logits,
            f"draft_extend_after_decode (cuda_graph={can_cuda_graph})",
        )

        # Restore backup.
        # This is because `seq_lens` can be modified in `prepare_extend_after_decode`
        batch.forward_mode = (
            ForwardMode.DECODE if not input_is_idle else ForwardMode.IDLE
        )
        batch.seq_lens = seq_lens_backup
        batch.seq_lens_cpu = seq_lens_cpu_backup
        batch.req_pool_indices = req_pool_indices_backup
        batch.spec_info.num_accepted_drafts = num_accepted_drafts_backup
        batch.spec_info.num_accepted_tokens = num_accepted_tokens_backup
        batch.return_logprob = return_logprob_backup

    def _softmax_topk(self, logits: torch.Tensor):
        """Softmax + topk, accelerated by the C++ kernel when topk==1 on 920F."""
        if _is_cpu_920f and self.topk == 1:
            logits = logits.contiguous()
            topk_p = torch.empty(
                (logits.shape[0], 1), dtype=torch.float32, device=logits.device
            )
            topk_index = torch.empty(
                (logits.shape[0], 1), dtype=torch.int64, device=logits.device
            )
            torch.ops.sgl_kernel.softmax_topk_kunpeng(
                logits, topk_p, topk_index, envs.SGLANG_KUNPENG_SOFTMAX_TOPK_PRF_VECS.get()
            )
            return topk_p, topk_index
        probs = torch.softmax(logits, dim=-1)
        return fast_topk(probs, self.topk, dim=-1)

    def _extend_cpu(self, forward_batch):
        output = self.draft_model_runner.forward(forward_batch, skip_attn_backend_init=False)
        return output.logits_output, ()

    def capture_for_decode(
        self, logits_output: LogitsProcessorOutput, draft_input: EagleDraftInput
    ):
        draft_input.topk_p, draft_input.topk_index = self._softmax_topk(
            logits_output.next_token_logits
        )
        draft_input.hidden_states = logits_output.hidden_states
        if _is_kunpeng_graph_capture:
            # Graph replay returns from_blob views into the graph pool
            # (shared across graphs when the HBW pool is enabled). The
            # h-condition survives multiple replays (verify + draft chain)
            # before the next round consumes it, so it must be owned memory.
            draft_input.hidden_states = draft_input.hidden_states.clone()

    def update_weights_from_tensor(self, recv_req: UpdateWeightsFromTensorReqInput):
        monkey_patch_torch_reductions()
        named_tensors = MultiprocessingSerializer.deserialize(
            recv_req.serialized_named_tensors[self.tp_rank]
        )
        success, message = self.model_runner.update_weights_from_tensor(
            named_tensors=named_tensors,
            load_format=recv_req.load_format,
        )
        if not success:
            return success, message

        success, message = self.target_worker.model_runner.update_weights_from_tensor(
            named_tensors=named_tensors,
            load_format=recv_req.load_format,
        )
        return success, message


@torch.compile(dynamic=True, disable=(_is_npu or _is_musa))
def get_last_loc_large_page_size_top_k_1(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens,
    speculative_num_steps: int,
):
    prefix_lens = seq_lens
    seq_lens = prefix_lens + speculative_num_steps
    last_loc = get_last_loc(
        req_to_token,
        req_pool_indices,
        prefix_lens,
    )
    return prefix_lens, seq_lens, last_loc
