from __future__ import annotations

import logging
import math
import os
import pickle
import struct
import time
from array import array
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed
from tqdm import tqdm

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.utils import poll_and_all_reduce_attn_cp_tp_group
from sglang.srt.distributed.parallel_state import P2PWork
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    get_attention_dp_rank,
    get_attention_dp_size,
    is_dp_attention_enabled,
    set_is_extend_in_batch,
)
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.hardware_backend.cpu_kunpeng.pp_perf import (
    Kunpeng_PP_Profiler,
    pp_perf_affinity,
    pp_perf_report,
    pp_perf_start,
)
from sglang.srt.managers.utils import (
    GenerationBatchResult,
    get_logprob_dict_from_result,
    get_logprob_from_pp_outputs,
)
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
    PPProxyTensors,
)
from sglang.srt.observability.req_time_stats import set_time_batch
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.distributed import get_socket_tp_group
from sglang.srt.utils import DynamicGradMode, broadcast_pyobj, point_to_point_pyobj
from sglang.srt.utils.common import (
    get_bool_env_var,
    get_device_module,
    is_cpu_920f,
    is_kunpeng_flash_comm,
    is_shm_available,
    is_xpu,
)

logger = logging.getLogger(__name__)

_is_cpu_920f = is_cpu_920f()

# Tensors whose valid content is partitioned by token-row OWNERSHIP: the DSA
# indexer writes only its own scoring window (socket granularity, a2a), so a
# 1/attn_tp slice of the flattened tensor can straddle rows the sender never
# wrote. These must shard/gather on the owner group (socket) instead.
_PP_ROW_OWNER_KEYS = frozenset({"topk_indices"})

# PP control ring depth (must match PP_MSG_SLOTS in pp_comm.cpp /
# kunpeng_communicator.py). Acks are no longer drained to zero every iteration
# (that serialized a whole iteration on the downstream's consume point):
# _PP_MAX_INFLIGHT_MSG is the watermark the commit drains to. Keeping the
# watermark at ring-1 makes every commit a non-blocking drain (the RDMA send
# has no isend work handle to wait on, unlike the gloo path), while the hard
# cap is enforced at the send site (_pp_ensure_send_slot), keeping one slot
# spare for the message being posted. Proxy data frames are <= 1 per iteration,
# so at most 2 of them stay in flight, well under PP_PROXY_SLOTS = 4.
_PP_MSG_SLOTS = 10
_PP_MAX_INFLIGHT_MSG = _PP_MSG_SLOTS - 1

# Per-frame byte cap for forwarding recv_reqs down the PP ring.  A single
# message slot holds 1MB (PP_MSG_SLOT_SIZE in comm/pp_comm.cpp) minus a 12-byte
# frame header, so an oversized request list must be fragmented.  We slice the
# *pickled byte stream*, not the request list: one long-prompt request
# (input_text + input_ids), or a BatchTokenizedGenerateReqInput carrying many
# requests, can by itself exceed a slot and a python object cannot be split.
# 768KB leaves headroom for the extra pickle wrapper send_pyobj adds per frame.
_PP_INPUT_FRAG_MAX_BYTES = 768 * 1024
_PP_INPUT_FRAG_TAG = "__kunpeng_pp_input_frag__"
_PP_INPUT_FRAG_MODE_BYTES = "bytes"

# When "1", delay the prefill loop's send ack commits until after
# _pp_launch_batch so the downstream ack wait overlaps with graph_run compute
# instead of stalling the CPU before the forward pass. Default "0" keeps the
# original schedule (safe rollback / A-B comparison).
_pp_prefill_overlap_comm = (
    os.environ.get("SGLANG_KUNPENG_PP_PREFILL_OVERLAP_COMM", "0") == "1"
)

_DEBUG_PP_MTP = get_bool_env_var("SGLANG_DEBUG_PP_MTP")
_is_scheduler_skip_all_gather = (
    os.environ.get("SGLANG_SCHEDULER_SKIP_ALL_GATHER", "0") == "1"
)


def _is_idle_only_batch(batch: Optional[ScheduleBatch]) -> bool:
    """True when the batch carries no real work for this rank.

    With SGLANG_SCHEDULER_SKIP_ALL_GATHER the scheduler returns an idle batch
    every iteration even when no requests arrive; such batches must not be
    treated as real work (e.g. for pp-perf report printing), otherwise an
    idle server floods the log file.
    """
    return batch is None or (
        _is_scheduler_skip_all_gather and batch.forward_mode.is_idle()
    )


def _pp_proxy_payloads_sp_sliced() -> bool:
    """True when flash-comm SP proxy payloads are per-rank token slices.

    With flash-comm SP (prefill) each attn-TP rank's PPProxyTensors carry a
    UNIQUE token slice (rows [r*n, (r+1)*n)), not the identical full-batch
    copies the PP send-allgather scheme assumes (every rank sends chunk
    ``tensor.reshape(attn_tp_size, -1)[rank]``, receivers all-gather the
    chunks).  Applied to unique slices that interleaves bytes of different
    ranks' payloads into a shape-correct but data-scrambled tensor — silent,
    because the SP row-count invariants still hold.  Proxy messages must
    instead travel 1:1 unsharded, which is byte-neutral per RDMA link (a
    slice is already 1/attn_tp of the batch, the same size as one shard) and
    drops the node-local all_gather on receive.  "output" messages keep the
    shard scheme: the last stage gathers full rows before the final norm /
    lm_head, so those payloads stay identical copies.
    """
    if not (_is_cpu_920f and is_kunpeng_flash_comm()):
        return False
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    return get_moe_a2a_backend().is_kunpeng_cpu()


def _ppmtp_log(self, msg: str, *args) -> None:
    """Log PP+MTP debug info with the pp_rank prefix."""
    if not _DEBUG_PP_MTP:
        return
    pp_rank = getattr(self.ps, "pp_rank", None)
    logger.info(f"[PP{pp_rank}] {msg}", *args)


# Consensus-bundle sub-kinds: the frame header's kind field carries the base
# kind (PP_KIND_BUNDLE) in its low byte and the sub-kind in bits 8..15, so the
# receiver demuxes the ring-back bundle (consumed at step7) from the forward
# bundle (step2) WITHOUT unpickling a tag string.  Values must match
# PP_BUNDLE_SUB_* in kunpeng_communicator.py / pp_comm.cpp; mirrored here to
# keep the communicator import lazy (function-level) as elsewhere in this file.
_PP_BUNDLE_SUB_FORWARD = 0
_PP_BUNDLE_SUB_RINGBACK = 1


def _pp_split_bundle_frame(payload: bytes) -> List[bytes]:
    """Split a PP bundle frame body ``[len][payload]...`` into RAW sub-payload
    byte strings (framing only, NO unpickling; mirrors the sender-side framing
    in pp_send_pyobjs_bundle_kunpeng).  Deferring pickle.loads to the real
    consumer keeps the stash/drain path (_pp_wait_acks) free of per-sub-payload
    deserialization work."""
    subs: List[bytes] = []
    i = 0
    n = len(payload)
    while i < n:
        if i + 4 > n:
            raise RuntimeError("PP bundle: short sub-payload length")
        ln = struct.unpack_from("<I", payload, i)[0]
        i += 4
        if i + ln > n:
            raise RuntimeError("PP bundle: sub-payload exceeds frame")
        subs.append(payload[i : i + ln])
        i += ln
    return subs


if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler


@dataclass
class PPBatchMetadata:
    can_run_cuda_graph: bool


class SchedulerPPMixin:
    @DynamicGradMode()
    def event_loop_pp(self: Scheduler):
        """
        A scheduler loop for pipeline parallelism.
        Notes:
        1. Each stage runs in the same order and is notified by the previous stage.
        2. We use async send but sync recv to avoid desynchronization while minimizing the communication overhead.
        3. We can use async batch depth to buffer the outputs in the last stage for to allow overlapping the GPU computation and CPU processing and avoid last PP rank staggler.

        Unified Schedule:
        ====================================================================
        Stage P
        recv ith req from previous stage
        recv ith proxy from previous stage
        run ith batch
        recv prev (i+1)% mb_size th outputs
        process batch result of prev (i+1)% mb_size th batch (can be run in parallel with the curr batch GPU computation)
        send ith req to next stage
        send ith proxy to next stage
        send current stage's outputs to next stage(can be stashed and delayed to send later)

        the above order can be optimized and reordered to minimize communication-related CPU stall and overhead bubbles.

        ====================================================================
        """
        self.init_pp_loop_state()
        while True:
            server_is_idle = True
            for mb_id in range(self.pp_loop_size):
                self.running_batch = self.running_mbs[mb_id]
                self.last_batch = self.last_mbs[mb_id]
                next_first_rank_mb_id = (mb_id + self.ps.pp_size) % self.pp_loop_size
                next_mb_id = (mb_id + 1) % self.pp_loop_size
                with torch.profiler.record_function("recv_requests"):
                    recv_reqs = self.request_receiver.recv_requests()
                    self.process_input_requests(recv_reqs)
                if not self.pp_group.is_last_rank:
                    self._pp_commit_comm_work(self.send_req_work)
                    with torch.profiler.record_function("send_reqs_to_next_stage"):
                        self.send_req_work = self._pp_send_input_reqs_to_next_stage(
                            recv_reqs
                        )
                with torch.profiler.record_function("get_next_batch_to_run"):
                    self.mbs[mb_id] = self.get_next_batch_to_run()
                    if self._pp_mtp_enabled:
                        self._pp_maybe_prepare_mtp_batch(self.mbs[mb_id])
                self.running_mbs[mb_id] = self.running_batch
                self.cur_batch: Optional[ScheduleBatch] = self.mbs[mb_id]
                if self.cur_batch:
                    server_is_idle = False
                    pp_proxy_tensors = self._pp_recv_proxy_tensors()
                next_pp_outputs = None
                next_batch_result = None
                d2h_event = None
                if self.server_args.pp_async_batch_depth > 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                self._pp_commit_comm_work(self.send_proxy_work)
                if self.cur_batch:
                    result, self.launch_event = self._pp_launch_batch(
                        mb_id,
                        pp_proxy_tensors,
                        self.mb_metadata,
                        self.last_rank_comm_queue,
                    )
                if self.server_args.pp_async_batch_depth == 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                if self.mbs[next_mb_id] is not None:
                    if not _is_cpu_920f:
                        d2h_event.synchronize()
                    with torch.profiler.record_function("process_batch_result"):
                        self._pp_process_batch_result(
                            self.mbs[next_mb_id],
                            next_batch_result,
                        )
                    self.last_mbs[next_mb_id] = self.mbs[next_mb_id]
                if not self.pp_group.is_last_rank:
                    if self.cur_batch:
                        if not _is_cpu_920f:
                            self.device_module.current_stream().wait_event(
                                self.launch_event
                            )
                        with torch.profiler.record_function(
                            "send_proxy_dict_to_next_stage"
                        ):
                            self.send_proxy_work = self._pp_send_dict_to_next_stage(
                                result.pp_hidden_states_proxy_tensors.tensors,
                                async_send=True,
                                msg_type="proxy",
                            )

                self.pp_outputs = next_pp_outputs

            # When the server is idle, self-check and re-init some states
            if server_is_idle:
                self.on_idle()

    @DynamicGradMode()
    def event_loop_pp_disagg_prefill(self: Scheduler):
        """
        This is the prefill server event loop for pipeline parallelism.

        Notes:
        1. Following the same rules as the event_loop_pp.
        2. Adds extra steps for KV transfer process: bootstrap + release.

        Prefill Server Schedule:
        ====================================================================
        Stage P
        recv ith req from previous stage
        recv ith bootstrap + transferred req from previous stage (ONE bundle)
        recv ith proxy from previous stage
        run ith batch
        send ring-back (bootstrapped + release) to next stage (ONE bundle)
        recv prev (i+1) % mb_size th ring-back bundle from previous stage
        local consensus on bootstrapped / release req
        recv prev (i+1) % mb_size th outputs
        process batch result of prev (i+1)% mb_size th batch
        send ith req to next stage
        send ith bootstrap + transferred req to next stage (ONE bundle)
        send ith proxy to next stage
        send current stage's outputs to next stage (can be stashed and delayed)

        the above order can be optimized and reordered to minimize communication-related CPU stall and overhead bubbles.
        ====================================================================

        There are two additional elements compared to the regular schedule:

        Bootstrap Requests + Release Requests:
        - Both can have local failure and need to be consensus on. PP needs to guarantee eventual consistency of local failure and flush malfunc requests out as soft error.

        """
        self.init_pp_loop_state()

        # Communication overlap is only enabled for prefill with PP=16; other
        # pp_size values are not validated, so keep the original schedule.
        pp_prefill_overlap_comm = _pp_prefill_overlap_comm and self.ps.pp_size == 16

        # PD additional state initialization
        bmbs = [None] * self.pp_loop_size
        tmbs = [None] * self.pp_loop_size
        consensus_bootstrapped_rids: Optional[List[str]] = None
        transferred_rids: List[str] = []
        release_rids: Optional[List[str]] = None
        send_prefill_consensus_work = []

        pp_perf_affinity("scheduler main thread")

        while True:
            server_is_idle = True
            for mb_id in range(self.pp_loop_size):
                self.running_batch = self.running_mbs[mb_id]
                self.last_batch = self.last_mbs[mb_id]
                next_first_rank_mb_id = (mb_id + self.ps.pp_size) % self.pp_loop_size
                next_mb_id = (mb_id + 1) % self.pp_loop_size

                next_pp_outputs = None
                next_release_rids = None
                next_consensus_bootstrapped_rids = None
                d2h_event = None
                next_batch_result = None

                pp_perf_start(f"mb{mb_id}", tag=f"pp{self.pp_group.rank_in_group}")
                recv_reqs = self.request_receiver.recv_requests()
                self.process_input_requests(recv_reqs)

                # Align with the (working) decode loop: only recycle the previous
                # request-send here; the new request frame is posted in the loop
                # tail, exactly like event_loop_pp_disagg_decode.
                if not self.pp_group.is_last_rank:
                    self._pp_commit_comm_work(self.send_req_work)

                # 2.PD consensus (bootstrap / transfer): all local polls first,
                # then ONE bundle recv from the previous stage, then both
                # consensus (deadlock-safe order; gloo keeps the per-pyobj recvs).
                bootstrapped_rids, transferred_rids = (
                    self._pp_pd_get_prefill_consensus_rids()
                )
                bmbs[mb_id] = bootstrapped_rids
                tmbs[mb_id] = transferred_rids
                if not pp_prefill_overlap_comm:
                    self._pp_commit_comm_work(send_prefill_consensus_work)

                self.process_prefill_chunk()
                batch = self.get_new_batch_prefill()
                batch = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(batch)
                self.mbs[mb_id] = batch
                self.running_mbs[mb_id] = self.running_batch

                self.cur_batch: Optional[ScheduleBatch] = self.mbs[mb_id]
                if self.cur_batch:
                    server_is_idle = False
                    pp_proxy_tensors = self._pp_recv_proxy_tensors()

                if self.server_args.pp_async_batch_depth > 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                if not pp_prefill_overlap_comm:
                    self._pp_commit_comm_work(self.send_proxy_work)
                if self.cur_batch:
                    result, self.launch_event = self._pp_launch_batch(
                        mb_id,
                        pp_proxy_tensors,
                        self.mb_metadata,
                        self.last_rank_comm_queue,
                    )
                if pp_prefill_overlap_comm:
                    # Ack recycling is deferred until after compute: during
                    # graph_run the downstream rank consumes the previous round's
                    # messages and acks back in parallel, so recycling here needs
                    # almost no wait and hides the communication latency.
                    self._pp_commit_comm_work(send_prefill_consensus_work)
                    self._pp_commit_comm_work(self.send_proxy_work)
                if self.server_args.pp_async_batch_depth == 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                # Ring-back consensus (bootstrapped / release) as ONE coalesced
                # bundle, mirroring the decode loop. The two separate pyobj sends
                # used to be two extra frames per iteration against the 10-slot
                # control ring, which is what made a slow stage overflow it.
                (
                    send_ringback_work,
                    consensus_bootstrapped_rids,
                    release_rids,
                ) = self._pp_pd_send_prefill_ringback_rids(
                    bmbs,
                    tmbs,
                    next_first_rank_mb_id,
                    consensus_bootstrapped_rids,
                    release_rids,
                    bootstrapped_rids,
                    transferred_rids,
                )

                (
                    next_consensus_bootstrapped_rids,
                    next_release_rids,
                ) = self._pp_pd_recv_prefill_ringback_rids(
                    bmbs, tmbs, next_mb_id, send_ringback_work
                )
                # post-process the coming microbatch
                if self.mbs[next_mb_id] is not None:
                    if not _is_cpu_920f:
                        d2h_event.synchronize()
                    self._pp_process_batch_result(
                        self.mbs[next_mb_id],
                        next_batch_result,
                    )
                    self.last_mbs[next_mb_id] = self.mbs[next_mb_id]

                if tmbs[next_mb_id] is not None:
                    self.process_disagg_prefill_inflight_queue(next_release_rids)
                if not self.pp_group.is_last_rank:
                    self.send_req_work = self._pp_send_input_reqs_to_next_stage(
                        recv_reqs
                    )
                    send_prefill_consensus_work = (
                        self._pp_send_consensus_bundle_to_next_stage(
                            [bootstrapped_rids, transferred_rids]
                        )
                    )
                    if self.cur_batch:
                        if not _is_cpu_920f:
                            self.device_module.current_stream().wait_event(
                                self.launch_event
                            )
                        self.send_proxy_work = self._pp_send_dict_to_next_stage(
                            result.pp_hidden_states_proxy_tensors.tensors,
                            async_send=True,
                            msg_type="proxy",
                        )

                self.pp_outputs = next_pp_outputs
                release_rids = next_release_rids
                consensus_bootstrapped_rids = next_consensus_bootstrapped_rids

                self.running_batch.batch_is_full = False

                pp_perf_report(
                    print_report=not (
                        _is_idle_only_batch(self.cur_batch)
                        and _is_idle_only_batch(self.mbs[next_mb_id])
                    )
                )

            # When the server is idle, self-check and re-init some states
            if server_is_idle and len(self.disagg_prefill_inflight_queue) == 0:
                self.on_idle()

    @DynamicGradMode()
    def event_loop_pp_disagg_decode(self: Scheduler):
        self.init_pp_loop_state()

        # PD additional state initialization
        rmbs = [None] * self.pp_loop_size
        pmbs = [None] * self.pp_loop_size
        tmbs = [None] * self.pp_loop_size
        consensus_retract_rids: Optional[List[str]] = None
        consensus_prealloc_rids: Optional[List[str]] = None
        release_rids: Optional[List[str]] = None  # consensus transferred rids
        send_consensus_work = []
        send_consensus_retract_work = []
        send_consensus_prealloc_work = []
        send_release_work = []

        pp_perf_affinity("scheduler main thread")

        while True:
            server_is_idle = True
            for mb_id in range(self.pp_loop_size):
                self.running_batch = self.running_mbs[mb_id]
                self.last_batch = self.last_mbs[mb_id]
                next_first_rank_mb_id = (mb_id + self.ps.pp_size) % self.pp_loop_size
                next_mb_id = (mb_id + 1) % self.pp_loop_size

                next_pp_outputs = None
                next_consensus_retract_rids = None
                next_consensus_prealloc_rids = None
                next_release_rids = None
                d2h_event = None
                next_batch_result = None

                pp_perf_start(f"mb{mb_id}", tag=f"pp{self.pp_group.rank_in_group}")
                # 1.recv_requests / proc_input (decorated methods)
                recv_reqs = self.request_receiver.recv_requests()
                self.process_input_requests(recv_reqs)

                if not self.pp_group.is_last_rank:
                    self._pp_commit_comm_work(self.send_req_work)

                # 2.PD consensus (retract / prealloc / transfer): all local polls first, then
                # ONE bundle recv from the previous stage, then the 3 consensus
                # (deadlock-safe order; gloo keeps the old per-pyobj recvs).
                retract_rids, prealloc_rids, transferred_rids = (
                    self._pp_pd_get_decode_consensus_rids(mb_id)
                )
                rmbs[mb_id] = retract_rids
                pmbs[mb_id] = prealloc_rids
                tmbs[mb_id] = transferred_rids
                self._pp_commit_comm_work(send_consensus_work)

                # 3.get batch to run and proxy tensors if needed
                batch = self.get_next_disagg_decode_batch_to_run()
                if self._pp_mtp_enabled:
                    # PP+MTP (disaggregated decode): the decode batch is
                    # turned into a TARGET_VERIFY batch exactly like the
                    # collocated path (event_loop_pp). The first-verify
                    # drafts come from the KV-transfer metadata via the
                    # pending-draft fallback in _pp_maybe_prepare_mtp_batch.
                    self._pp_maybe_prepare_mtp_batch(batch)
                self.mbs[mb_id] = batch
                self.running_mbs[mb_id] = self.running_batch

                self.cur_batch: Optional[ScheduleBatch] = self.mbs[mb_id]
                if self.cur_batch:
                    server_is_idle = False
                    pp_proxy_tensors = None
                    if not self.cur_batch.forward_mode.is_prebuilt():
                        # ④ recv proxy (PP1)
                        pp_proxy_tensors = self._pp_recv_proxy_tensors()

                # 5.early send output if possible (async depth > 0)
                if self.server_args.pp_async_batch_depth > 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                self._pp_commit_comm_work(self.send_proxy_work)

                # 4.model execution
                if self.cur_batch:
                    result, self.launch_event = self._pp_launch_batch(
                        mb_id,
                        pp_proxy_tensors,
                        self.mb_metadata,
                        self.last_rank_comm_queue,
                    )

                # 5.early send output (async depth == 0)
                if self.server_args.pp_async_batch_depth == 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )

                # 6.reach consensus on last rank and send to PP=0
                (
                    send_consensus_ringback_work,
                    consensus_retract_rids,
                    consensus_prealloc_rids,
                    release_rids,
                ) = self._pp_pd_send_process_consensus_rids(
                    rmbs,
                    pmbs,
                    tmbs,
                    next_first_rank_mb_id,
                    consensus_retract_rids,
                    consensus_prealloc_rids,
                    release_rids,
                    retract_rids,
                    prealloc_rids,
                    transferred_rids,
                )

                if self.server_args.disaggregation_decode_enable_offload_kvcache:
                    self.decode_offload_manager.check_offload_progress()

                # 7.consensus sync: recv from prev stage + local processing
                (
                    next_consensus_retract_rids,
                    next_consensus_prealloc_rids,
                    next_release_rids,
                ) = self._pp_pd_recv_process_consensus_rids(
                    rmbs,
                    pmbs,
                    tmbs,
                    next_mb_id,
                    send_consensus_ringback_work,
                )

                # 8.post-process the coming microbatch
                if self.mbs[next_mb_id] is not None:
                    if not self.mbs[next_mb_id].forward_mode.is_prebuilt():
                        if not _is_cpu_920f:
                            d2h_event.synchronize()
                        self._pp_process_batch_result(
                            self.mbs[next_mb_id],
                            next_batch_result,
                        )
                    self.last_mbs[next_mb_id] = self.mbs[next_mb_id]

                # 9.mb tail: batch completion bookkeeping + transition to the
                # next micro-batch iteration (spans send_pyobj / send_proxy).
                if not self.pp_group.is_last_rank:
                    self.send_req_work = self._pp_send_input_reqs_to_next_stage(
                        recv_reqs
                    )
                    send_consensus_work = (
                        self._pp_send_consensus_bundle_to_next_stage(
                            [retract_rids, prealloc_rids, transferred_rids]
                        )
                    )
                    if self.cur_batch and not self.cur_batch.forward_mode.is_prebuilt():
                        if not _is_cpu_920f:
                            self.device_module.current_stream().wait_event(
                                self.launch_event
                            )
                        self.send_proxy_work = self._pp_send_dict_to_next_stage(
                            result.pp_hidden_states_proxy_tensors.tensors,
                            async_send=True,
                            msg_type="proxy",
                        )

                self.pp_outputs = next_pp_outputs
                release_rids = next_release_rids
                consensus_retract_rids = next_consensus_retract_rids
                consensus_prealloc_rids = next_consensus_prealloc_rids

                self.running_batch.batch_is_full = False

                # Print whenever this iteration does real work: a local batch to
                # run (cur_batch) or post-processing an incoming micro-batch's
                # results (mbs[next_mb_id] is not None, e.g. PP0's mb0 consuming
                # PP1's mb1 output in process_batch_result). Idle-only batches
                # (issued every iteration under SGLANG_SCHEDULER_SKIP_ALL_GATHER)
                # do not count as real work.
                pp_perf_report(
                    print_report=not (
                        _is_idle_only_batch(self.cur_batch)
                        and _is_idle_only_batch(self.mbs[next_mb_id])
                    )
                )

            # When the server is idle, self-check and re-init some states
            queue_size = (
                len(self.waiting_queue)
                + len(self.disagg_decode_transfer_queue.queue)
                + len(self.disagg_decode_prealloc_queue.queue)
            )
            if self.server_args.disaggregation_decode_enable_offload_kvcache:
                queue_size += len(self.decode_offload_manager.ongoing_offload)

            if server_is_idle and queue_size == 0:
                self.on_idle()

    def init_pp_loop_state(self: Scheduler):
        self.pp_loop_size: int = self.ps.pp_size + self.server_args.pp_async_batch_depth
        # In CP mode, attention weights are duplicated, eliminating the need for the attention TP all-gather operation.
        self.require_attn_tp_allgather = (
            not self.server_args.enable_nsa_prefill_context_parallel
        )
        self.mbs = [None] * self.pp_loop_size
        self.last_mbs = [None] * self.pp_loop_size
        self.running_mbs = [
            ScheduleBatch(reqs=[], batch_is_full=False)
            for _ in range(self.pp_loop_size)
        ]
        self.mb_metadata: List[Optional[PPBatchMetadata]] = [None] * self.pp_loop_size
        self.pp_outputs: Optional[PPProxyTensors] = None
        self.last_rank_comm_queue: deque[Tuple[torch.Event, PPProxyTensors, int]] = deque()

        self.send_req_work = []
        self.send_proxy_work = []
        self.send_output_work = []
        self.launch_event = None
        self._pp_tensor_dict_inbox: Dict[str, deque[Dict[str, torch.Tensor]]] = (
            defaultdict(deque)
        )

        # PP + MTP: the per-req drafts (`speculative_num_steps` per req) that
        # are about to be verified in the next decode round, keyed by req.rid.
        # Filled on the last rank right after its worker produces the drafts,
        # and on the other ranks when the output message circulates back.
        # Finished requests carry [-1] * num_steps placeholders that are
        # skipped at the stash sites.
        self._pp_mtp_enabled = (
            self.ps.pp_size > 1
            and self.spec_algorithm is not None
            and not self.spec_algorithm.is_none()
        )
        # Cleanup ownership (single authority -- do not add more pop sites):
        #   - `_pp_mtp_prepare_verify_batch` pops on consume;
        #   - `process_batch_result_decode` pops the residue of reqs that
        #     finished or were retracted this round;
        #   - PD prefill pops on transfer hand-over.
        # Known bounded leak: a req retracted and then aborted leaves one
        # entry behind (rids are never recycled; harmless).
        self._pp_mtp_num_steps = int(self.server_args.speculative_num_steps or 0)
        self._pp_pending_drafts: Dict[str, List[int]] = {}
        _ppmtp_log(
            self,
            f"init: pp_mtp_enabled={self._pp_mtp_enabled} "
            f"num_steps={self._pp_mtp_num_steps} "
            f"pp_size={self.ps.pp_size} spec={self.spec_algorithm}",
        )

    def profile_and_init_predictor(self: Scheduler):
        """
        Profile prefill latency for dynamic chunk sizing.

        Only runs on PP0 (first rank), then broadcasts data to all ranks.
        All ranks fit coefficients using the same data.
        """
        seq_lens: List[int] = []
        latencies: List[float] = []

        if self.pp_group.is_first_rank:
            model_runner = self.tp_worker.model_runner
            model_config = model_runner.model_config
            input_ids_list: List[array[int]] = []
            for i in range(128):
                chunk_size = int(
                    self.chunked_prefill_size * 1.25
                    - i * (self.chunked_prefill_size * 1.25 // 128)
                )
                if chunk_size <= 0:
                    break
                input_ids = array(
                    "q",
                    np.random.randint(
                        0, 10000, size=chunk_size, dtype=np.int64
                    ).tobytes(),
                )
                input_ids_list.append(input_ids)

            sampling_params = SamplingParams(
                temperature=0,
                max_new_tokens=1,
            )
            # Create and profile requests
            for i, input_ids in enumerate(
                tqdm(
                    input_ids_list,
                    desc="Profiling prefill latency for dynamic chunking",
                )
            ):
                req = Req(
                    rid=str(i),
                    origin_input_text="",
                    origin_input_ids=input_ids,
                    sampling_params=sampling_params,
                )
                req.fill_ids = req.origin_input_ids
                req.logprob_start_len = -1
                req.set_extend_input_len(len(req.fill_ids) - len(req.prefix_indices))

                # Prepare batch
                batch = ScheduleBatch.init_new(
                    [req],
                    self.req_to_token_pool,
                    self.token_to_kv_pool_allocator,
                    self.tree_cache,
                    self.model_config,
                    False,
                    self.spec_algorithm,
                )

                current_seq_len = len(req.fill_ids)

                if is_dp_attention_enabled():
                    # For profiling, we only have one request on PP0
                    # Set global_num_tokens to indicate this rank has tokens, others have 0
                    dp_size = get_attention_dp_size()
                    global_num_tokens = [0] * dp_size
                    dp_rank = get_attention_dp_rank()
                    global_num_tokens[dp_rank] = current_seq_len
                    batch.global_num_tokens = global_num_tokens
                    batch.global_num_tokens_for_logprob = global_num_tokens

                proxy_tensors = {
                    "hidden_states": torch.zeros(
                        (current_seq_len, model_config.hidden_size),
                        dtype=model_config.dtype,
                        device=self.device,
                    ),
                    "residual": torch.zeros(
                        (current_seq_len, model_config.hidden_size),
                        dtype=model_config.dtype,
                        device=self.device,
                    ),
                }

                pp_proxy = PPProxyTensors(proxy_tensors)

                # Measure latency with device synchronization for accurate timing
                device_module = get_device_module()
                # Synchronize before starting timing to ensure clean measurement
                device_module.synchronize()

                start = time.perf_counter()
                batch.prepare_for_extend()

                forward_batch = ForwardBatch.init_new(batch, model_runner)
                set_is_extend_in_batch(batch.forward_mode.is_extend())

                _ = model_runner.forward(
                    forward_batch=forward_batch, pp_proxy_tensors=pp_proxy
                )

                # Synchronize after forward to ensure GPU operations complete
                device_module.synchronize()

                latency_seconds = time.perf_counter() - start
                latency_ms = latency_seconds * 1e3  # Convert to milliseconds
                seq_lens.append(len(input_ids))
                latencies.append(latency_ms)

                # Release KV cache
                if req.req_pool_idx is not None:
                    kv_indices = self.req_to_token_pool.req_to_token[
                        req.req_pool_idx, : len(req.fill_ids)
                    ]
                    self.token_to_kv_pool_allocator.free(kv_indices)
                    self.req_to_token_pool.free(req)

            logger.info(
                f"[PP Dynamic Chunk] [PP0] Profiled {len(seq_lens)} samples: "
                f"seq_lens={seq_lens}, latencies_ms={latencies}"
            )

            if self.ps.attn_tp_size > 1:
                data_to_sync_tp = [seq_lens, latencies]
                data_to_sync_tp = broadcast_pyobj(
                    data_to_sync_tp,
                    self.attn_tp_group.rank,
                    self.attn_tp_cpu_group,
                    src=self.attn_tp_group.ranks[0],
                )
                seq_lens, latencies = data_to_sync_tp

            if self.ps.attn_cp_size > 1:
                data_to_sync_tp = [seq_lens, latencies]
                data_to_sync_tp = broadcast_pyobj(
                    data_to_sync_tp,
                    self.attn_cp_group.rank,
                    self.attn_cp_cpu_group,
                    src=self.attn_cp_group.ranks[0],
                )

        # Broadcast data to all ranks
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            data_to_sync = [seq_lens, latencies]
            self.pp_group.broadcast_object_list(data_to_sync, src=0)
            seq_lens, latencies = data_to_sync

        # Quadratic model: f(l) = al^2 + bl + c
        self.length_predictor = ChunkSizePredictor()
        self.length_predictor.fit(seq_lens, latencies)
        self.length_predictor.set_target_latency(self.chunked_prefill_size)
        self.length_predictor.is_ready = True
        logger.info(
            f"[PP Dynamic Chunk] [PP{self.ps.pp_rank}] Predictor ready (quadratic). "
            f"Target latency: {self.length_predictor.target_latency:.2f}ms"
        )

    def predict_next_chunk_size(self: Scheduler, history_len: int) -> Optional[int]:
        """
        Predict next chunk size dynamically based on current history length.

        Args:
            history_len: Current sequence length

        Returns:
            Predicted chunk size, or None to use default chunked_prefill_size
        """
        if (
            not self.enable_dynamic_chunking
            or self.length_predictor is None
            or not self.length_predictor.is_ready
        ):
            return None

        max_chunk_size = self.max_prefill_tokens
        predicted_size = self.length_predictor.predict_next_chunk_size(
            history_len=history_len,
            base_chunk_size=self.chunked_prefill_size,
            page_size=self.page_size,
            context_len=self.model_config.context_len,
            max_chunk_size=max_chunk_size,
        )

        if predicted_size is not None:
            logger.debug(
                f"[PP Dynamic Chunk] [PP{self.ps.pp_rank}] Predicted chunk size: "
                f"{predicted_size} (history_len={history_len})"
            )

        return predicted_size

    def process_bootstrapped_queue(
        self: Scheduler, bootstrapped_rids: Optional[List[str]]
    ):
        # finished consensus bootstrapped reqs and prepare the waiting queue
        if bootstrapped_rids is not None:
            (
                good_consensus_bootstrapped_rids,
                bad_consensus_bootstrapped_rids,
            ) = bootstrapped_rids
            good_reqs, failed_reqs = (
                self.disagg_prefill_bootstrap_queue.pop_bootstrapped(
                    return_failed_reqs=True,
                    rids_to_check=good_consensus_bootstrapped_rids
                    + bad_consensus_bootstrapped_rids,
                )
            )
            self.waiting_queue.extend(good_reqs)
            return [[req.rid for req in good_reqs], [req.rid for req in failed_reqs]]
        return None

    def _pp_pd_get_bootstrapped_ids(self: Scheduler):
        # communicate pre-consensus bootstrapp reqs
        if self.pp_group.is_first_rank:
            # First rank, pop the bootstrap reqs from the bootstrap queue
            good_bootstrapped_rids, bad_bootstrapped_rids = self.get_rids(
                self.disagg_prefill_bootstrap_queue.queue,
                True,
                [KVPoll.WaitingForInput],
                [KVPoll.Failed],
            )
        else:
            # Other ranks, receive the bootstrap reqs info from the previous rank and ensure the consensus
            curr_good_bootstrapped_rids, curr_bad_bootstrapped_rids = self.get_rids(
                self.disagg_prefill_bootstrap_queue.queue,
                True,
                [KVPoll.WaitingForInput],
                [KVPoll.Failed],
            )
            prev_bootstrapped_rids = self._pp_recv_pyobj_from_prev_stage()
            prev_good_bootstrapped_rids, prev_bad_bootstrapped_rids = (
                prev_bootstrapped_rids
            )
            good_bootstrapped_rids = list(
                set(prev_good_bootstrapped_rids) & set(curr_good_bootstrapped_rids)
            )
            bad_bootstrapped_rids = list(
                set(prev_bad_bootstrapped_rids) | set(curr_bad_bootstrapped_rids)
            )
        return [good_bootstrapped_rids, bad_bootstrapped_rids]

    def _pp_pd_get_prefill_transferred_ids(self: Scheduler):
        # get the current stage transfer success
        if self.pp_group.is_first_rank:
            transferred_rids = self.get_rids(
                self.disagg_prefill_inflight_queue,
                True,
                [KVPoll.Success, KVPoll.Failed],
            )
        # if other ranks, do intersection with the previous rank's transferred rids
        else:
            # Run the poll all-reduce BEFORE the blocking pp_recv to avoid
            # the fence/pp_recv circular deadlock.
            curr_transferred_rids = self.get_rids(
                self.disagg_prefill_inflight_queue,
                True,
                [KVPoll.Success, KVPoll.Failed],
            )
            prev_transferred_rids = self._pp_recv_pyobj_from_prev_stage()
            # new consensus rids = intersection(previous consensus rids, transfer finished rids)
            transferred_rids = list(
                set(prev_transferred_rids) & set(curr_transferred_rids)
            )
        return transferred_rids

    @Kunpeng_PP_Profiler(depth=1, name="pd_prefill_consensus")
    def _pp_pd_get_prefill_consensus_rids(self: Scheduler):
        """Compute prefill bootstrap / transfer consensus for the microbatch.

        Runs ALL local polls first, then a SINGLE blocking bundle-recv from the
        previous stage (deadlock-safe order), then builds the two consensus.
        Gloo keeps the original per-pyobj behavior.
        """
        # bootstrap poll BEFORE any blocking recv (fence/pp_recv deadlock).
        curr_good_bootstrapped_rids, curr_bad_bootstrapped_rids = self.get_rids(
            self.disagg_prefill_bootstrap_queue.queue,
            True,
            [KVPoll.WaitingForInput],
            [KVPoll.Failed],
        )
        # transfer poll BEFORE any blocking recv.
        curr_transferred_rids = self.get_rids(
            self.disagg_prefill_inflight_queue,
            True,
            [KVPoll.Success, KVPoll.Failed],
        )

        if self.pp_group.is_first_rank:
            return [curr_good_bootstrapped_rids, curr_bad_bootstrapped_rids], (
                curr_transferred_rids
            )

        # other ranks: one bundle-recv of [bootstrapped, transferred], then
        # build the two consensus exactly like the per-getter originals.
        prev = self._pp_recv_consensus_bundle_from_prev_stage(2)
        prev_bootstrapped_rids, prev_transferred_rids = prev
        prev_good_bootstrapped_rids, prev_bad_bootstrapped_rids = prev_bootstrapped_rids
        good_bootstrapped_rids = list(
            set(prev_good_bootstrapped_rids) & set(curr_good_bootstrapped_rids)
        )
        bad_bootstrapped_rids = list(
            set(prev_bad_bootstrapped_rids) | set(curr_bad_bootstrapped_rids)
        )
        transferred_rids = list(
            set(prev_transferred_rids) & set(curr_transferred_rids)
        )
        return [good_bootstrapped_rids, bad_bootstrapped_rids], transferred_rids

    @Kunpeng_PP_Profiler(depth=1, name="send_consensus")
    def _pp_pd_send_consensus_bootstrapped_ids(
        self: Scheduler,
        bmbs: List[List[str]],
        next_first_rank_mb_id: int,
        consensus_bootstrapped_rids: List[str],
        bootstrapped_rids: List[str],
    ):
        # 3 (Release): send the release rids from last stage to the first stage
        send_consensus_bootstrapped_work = []
        if self.pp_group.is_last_rank:
            if bmbs[next_first_rank_mb_id] is not None:
                consensus_bootstrapped_rids = bootstrapped_rids
                send_consensus_bootstrapped_work = self._pp_send_pyobj_to_next_stage(
                    consensus_bootstrapped_rids, async_send=True
                )
        # 4 (Release): send the release rids from non last rank to the next rank
        else:
            if consensus_bootstrapped_rids is not None:
                send_consensus_bootstrapped_work = self._pp_send_pyobj_to_next_stage(
                    consensus_bootstrapped_rids, async_send=True
                )
        return send_consensus_bootstrapped_work, consensus_bootstrapped_rids

    def _pp_pd_send_consensus_release_ids(
        self: Scheduler,
        tmbs: List[List[str]],
        next_first_rank_mb_id: int,
        release_rids: List[str],
        transferred_rids: List[str],
    ):
        send_release_work = []
        if self.pp_group.is_last_rank:
            if tmbs[next_first_rank_mb_id] is not None:
                release_rids = transferred_rids
                send_release_work = self._pp_send_pyobj_to_next_stage(
                    release_rids, async_send=True
                )
        # 4 (Release): send the release rids from non last rank to the next rank
        else:
            if release_rids is not None:
                send_release_work = self._pp_send_pyobj_to_next_stage(
                    release_rids, async_send=True
                )
        return send_release_work, release_rids

    @Kunpeng_PP_Profiler(depth=2)
    def _pp_pd_send_prefill_ringback_rids(
        self: Scheduler,
        bmbs: List[List[str]],
        tmbs: List[List[str]],
        next_first_rank_mb_id: int,
        consensus_bootstrapped_rids: Optional[List[str]],
        release_rids: Optional[List[str]],
        bootstrapped_rids: List[str],
        transferred_rids: List[str],
    ):
        """Send the prefill ring-back consensus (bootstrapped / release) as ONE
        coalesced 2-slot bundle, mirroring the decode loop.

        Kunpeng RDMA path: a single bundle per iteration (empty slots are None
        and skipped on the receiving side). Otherwise fall back to the original
        per-pyobj sends, returning the two P2PWork lists as one tuple.
        """
        if (
            self.pp_group.kunpeng_pp_communicator is not None
            and os.getenv("SGLANG_KUNPENG_RDMA_PP_COMM") == "1"
        ):
            # Last rank seeds the ring-back from the locally-computed values;
            # other ranks forward what the previous stage sent last round.
            vals: List[Any] = [None, None]
            if self.pp_group.is_last_rank:
                if bmbs[next_first_rank_mb_id] is not None:
                    consensus_bootstrapped_rids = bootstrapped_rids
                    vals[0] = bootstrapped_rids
                if tmbs[next_first_rank_mb_id] is not None:
                    release_rids = transferred_rids
                    vals[1] = transferred_rids
            else:
                vals[0] = consensus_bootstrapped_rids
                vals[1] = release_rids
            if any(v is not None for v in vals):
                send_ringback_work = self._pp_send_consensus_bundle_to_next_stage(
                    vals, sub_kind=_PP_BUNDLE_SUB_RINGBACK
                )
            else:
                send_ringback_work = []
            return send_ringback_work, consensus_bootstrapped_rids, release_rids

        else:
            (
                send_consensus_bootstrapped_work,
                consensus_bootstrapped_rids,
            ) = self._pp_pd_send_consensus_bootstrapped_ids(
                bmbs,
                next_first_rank_mb_id,
                consensus_bootstrapped_rids,
                bootstrapped_rids,
            )
            send_release_work, release_rids = self._pp_pd_send_consensus_release_ids(
                tmbs, next_first_rank_mb_id, release_rids, transferred_rids
            )
            return (
                (send_consensus_bootstrapped_work, send_release_work),
                consensus_bootstrapped_rids,
                release_rids,
            )

    @Kunpeng_PP_Profiler(depth=2)
    def _pp_pd_recv_prefill_ringback_rids(
        self: Scheduler,
        bmbs: List[List[str]],
        tmbs: List[List[str]],
        next_mb_id: int,
        send_ringback_work: Any,
    ):
        """Recv the prefill ring-back consensus bundle from the previous stage,
        run the local bootstrap-queue processing, then commit the pending send.

        Kunpeng RDMA path: one fixed 2-slot bundle, committed once, gated by the
        same condition as the send side so idle iterations do not block.
        """
        next_consensus_bootstrapped_rids = None
        next_release_rids = None
        if (
            self.pp_group.kunpeng_pp_communicator is not None
            and os.getenv("SGLANG_KUNPENG_RDMA_PP_COMM") == "1"
        ):
            if bmbs[next_mb_id] is not None or tmbs[next_mb_id] is not None:
                payloads = self._pp_recv_consensus_bundle_from_prev_stage(
                    2, direction="ringback"
                )
                if bmbs[next_mb_id] is not None:
                    next_consensus_bootstrapped_rids = (
                        self.process_bootstrapped_queue(payloads[0])
                    )
                if tmbs[next_mb_id] is not None:
                    next_release_rids = payloads[1]
            self._pp_commit_comm_work(send_ringback_work)
            return next_consensus_bootstrapped_rids, next_release_rids

        else:
            send_consensus_bootstrapped_work, send_release_work = send_ringback_work
            if bmbs[next_mb_id] is not None:
                next_consensus_bootstrapped_rids = (
                    self._pp_recv_pyobj_from_prev_stage()
                )
                next_consensus_bootstrapped_rids = self.process_bootstrapped_queue(
                    next_consensus_bootstrapped_rids
                )
            self._pp_commit_comm_work(send_consensus_bootstrapped_work)
            if tmbs[next_mb_id] is not None:
                next_release_rids = self._pp_recv_pyobj_from_prev_stage()
            self._pp_commit_comm_work(send_release_work)
            return next_consensus_bootstrapped_rids, next_release_rids

    @Kunpeng_PP_Profiler(depth=2)
    def _pp_pd_send_process_consensus_rids(
        self: Scheduler,
        rmbs: List[Optional[List[str]]],
        pmbs: List[Optional[List[List[str]]]],
        tmbs: List[Optional[List[str]]],
        next_first_rank_mb_id: int,
        consensus_retract_rids: Optional[List[str]],
        consensus_prealloc_rids: Optional[List[List[str]]],
        release_rids: Optional[List[str]],
        retract_rids: List[str],
        prealloc_rids: List[List[str]],
        transferred_rids: List[str],
    ):
        """Send the decode consensus rids (retract / prealloc / release) to the
        next stage (step6 of the PP loop).

        Kunpeng RDMA path: ONE coalesced 3-slot bundle (mirrors step2's
        consensus bundle); the non-empty slots carry the rids, empty slots use
        None and are skipped on the receiving side.  Otherwise it falls back to
        the original per-pyobj sends, returning the three P2PWork lists as a
        single tuple so the caller keeps a uniform 4-tuple shape.
        """
        if (
            self.pp_group.kunpeng_pp_communicator is not None
            and os.getenv("SGLANG_KUNPENG_RDMA_PP_COMM") == "1"
        ):
            # Last rank: seed the ring-back consensus from the locally-computed
            # values; other ranks: forward what the previous stage sent last round.
            vals: List[Any] = [None, None, None]
            if self.pp_group.is_last_rank:
                if rmbs[next_first_rank_mb_id] is not None:
                    consensus_retract_rids = retract_rids
                    vals[0] = retract_rids
                if pmbs[next_first_rank_mb_id] is not None:
                    consensus_prealloc_rids = prealloc_rids
                    vals[1] = prealloc_rids
                if tmbs[next_first_rank_mb_id] is not None:
                    release_rids = transferred_rids
                    vals[2] = transferred_rids
            else:
                vals[0] = consensus_retract_rids
                vals[1] = consensus_prealloc_rids
                vals[2] = release_rids

            # Post the ring-back bundle only when a consensus actually exists; the
            # receiving side uses the matching conditional recv, so both stay
            # symmetric and idle iterations do not stall on an early bundle recv.
            if any(v is not None for v in vals):
                send_ringback_work = self._pp_send_consensus_bundle_to_next_stage(
                    vals, sub_kind=_PP_BUNDLE_SUB_RINGBACK
                )
            else:
                send_ringback_work = []
            return (
                send_ringback_work,
                consensus_retract_rids,
                consensus_prealloc_rids,
                release_rids,
            )

        else:
            # Per-pyobj consensus sends, one message per channel.
            send_consensus_retract_work, consensus_retract_rids = (
                self._pp_pd_send_consensus_bootstrapped_ids(
                    rmbs,
                    next_first_rank_mb_id,
                    consensus_retract_rids,
                    retract_rids,
                )
            )
            send_consensus_prealloc_work, consensus_prealloc_rids = (
                self._pp_pd_send_consensus_bootstrapped_ids(
                    pmbs,
                    next_first_rank_mb_id,
                    consensus_prealloc_rids,
                    prealloc_rids,
                )
            )
            send_release_work, release_rids = (
                self._pp_pd_send_consensus_release_ids(
                    tmbs, next_first_rank_mb_id, release_rids, transferred_rids
                )
            )
            return (
                (send_consensus_retract_work, send_consensus_prealloc_work, send_release_work),
                consensus_retract_rids,
                consensus_prealloc_rids,
                release_rids,
            )

    @Kunpeng_PP_Profiler(depth=2)
    def _pp_pd_recv_process_consensus_rids(
        self: Scheduler,
        rmbs: List[Optional[List[str]]],
        pmbs: List[Optional[List[List[str]]]],
        tmbs: List[Optional[List[str]]],
        next_mb_id: int,
        send_ringback_work: Any,
    ):
        """Recv the decode consensus rids from the previous stage and run the
        local queue processing, then commit the pending sends (step7 of the PP
        loop).

        Kunpeng RDMA path: one fixed 3-slot bundle, committed once.  Otherwise
        it falls back to the original per-pyobj receives (three independent
        recv + commit), unpacking the three P2PWork lists bundled by the send
        side.
        """
        next_consensus_retract_rids = None
        next_consensus_prealloc_rids = None
        next_release_rids = None
        if (
            self.pp_group.kunpeng_pp_communicator is not None
            and os.getenv("SGLANG_KUNPENG_RDMA_PP_COMM") == "1"
        ):
            # Receive the ring-back bundle only when this microbatch actually owns a
            # consensus (matching the sending side's conditional send); idle
            # iterations skip the recv instead of blocking on an early bundle.
            if (
                rmbs[next_mb_id] is not None
                or pmbs[next_mb_id] is not None
                or tmbs[next_mb_id] is not None
            ):
                payloads = self._pp_recv_consensus_bundle_from_prev_stage(
                    3, direction="ringback"
                )
                if rmbs[next_mb_id] is not None:
                    next_consensus_retract_rids = self.process_retract_queue(
                        payloads[0]
                    )
                if pmbs[next_mb_id] is not None:
                    next_consensus_prealloc_rids = self.process_prealloc_queue(
                        payloads[1]
                    )
                if tmbs[next_mb_id] is not None:
                    next_release_rids = self.process_decode_transfer_queue(
                        payloads[2]
                    )
            self._pp_commit_comm_work(send_ringback_work)
            return (
                next_consensus_retract_rids,
                next_consensus_prealloc_rids,
                next_release_rids,
            )

        else:
            # Fallback: original per-pyobj consensus recv + per-channel commit.
            (
                send_consensus_retract_work,
                send_consensus_prealloc_work,
                send_release_work,
            ) = send_ringback_work
            if rmbs[next_mb_id] is not None:
                next_consensus_retract_rids = self._pp_recv_pyobj_from_prev_stage()
                next_consensus_retract_rids = self.process_retract_queue(
                    next_consensus_retract_rids
                )
            self._pp_commit_comm_work(send_consensus_retract_work)

            if pmbs[next_mb_id] is not None:
                next_consensus_prealloc_rids = self._pp_recv_pyobj_from_prev_stage()
                next_consensus_prealloc_rids = self.process_prealloc_queue(
                    next_consensus_prealloc_rids
                )
            self._pp_commit_comm_work(send_consensus_prealloc_work)

            if tmbs[next_mb_id] is not None:
                next_release_rids = self._pp_recv_pyobj_from_prev_stage()
                next_release_rids = self.process_decode_transfer_queue(
                    next_release_rids
                )
            self._pp_commit_comm_work(send_release_work)
            return (
                next_consensus_retract_rids,
                next_consensus_prealloc_rids,
                next_release_rids,
            )

    @Kunpeng_PP_Profiler(depth=1)
    def _pp_commit_comm_work(self: Scheduler, work: List[P2PWork]) -> None:
        if self.pp_group.kunpeng_pp_communicator is not None:
            # Tensor sends (send_tensor_dict / send_tensor_message) always use
            # Kunpeng RDMA regardless of the SGLANG_KUNPENG_RDMA_PP_COMM toggle,
            # so their acks must always be reclaimed here to free ring slots.
            # Reclaim down to the slot budget only: waiting for inflight == 0
            # serialized a whole iteration on the downstream's ack.
            self._pp_wait_acks(max_inflight=_PP_MAX_INFLIGHT_MSG)
        for p2p_work in work:
            if p2p_work.work is not None:
                p2p_work.work.wait()
        work.clear()

    def _pp_wait_acks(self: Scheduler, max_inflight: int = 0) -> None:
        """Reclaim downstream ack frames until at most ``max_inflight``
        messages are still unacked (0 = drain everything).

        A blocking wait on the downstream peer forms a circular ACK wait across
        the PP ring: every rank blocks on its downstream's ACK while never
        consuming its upstream's data that would /release/ it.  To avoid this:
          * first drain any pending upstream frame (non-blocking); consuming it
            auto-acks the sender and frees the sender's ring slot, which unwinds
            a circular wait;
          * then check the downstream ACK non-blockingly (sleep + retry when it
            is not ready yet).

        Drained frames of every kind — pyobj/tensor into
        `_pp_tensor_dict_inbox`, consensus bundles into the same inbox under
        their header-derived demux kind ("bundle" / "ringback") — so the later
        consumers pick them up in order.  Bundle sub-payloads are stashed RAW
        (framing split only); the consensus consumer unpickles on pop.
        """
        comm = self.pp_group.kunpeng_pp_communicator
        if comm is None:
            return
        all_gather_group = (
            self.attn_tp_group if self.require_attn_tp_allgather else None
        )
        upstream = (self.ps.pp_rank - 1) % self.ps.pp_size
        while True:
            # 1) Drain upstream data first (breaks the circular ACK wait).
            #    This must run even when this rank has NO inflight messages:
            #    an idle rank that returns early never frees its upstream
            #    sender's ring slots (the PP15->PP0 ringback channel sends
            #    unconditionally every microbatch), the sender then stalls
            #    here waiting for this rank's ack, and the whole ring
            #    deadlocks with every rank blocked on its ringback recv.
            if comm.try_peek_msg(upstream) >= 0:
                # Any frame (bundle / pyobj / tensor / defensive: ack);
                # _pp_consume_message classifies it by the frame header.
                msg = self._pp_consume_message(
                    upstream, all_gather_group, defer_all_gather=True
                )
                if msg is not None:
                    self._pp_tensor_dict_inbox.setdefault(
                        msg["kind"], deque()
                    ).append(msg)
                continue

            # 2) No upstream frame: check the downstream ack (non-blocking).
            #    Only peers above the slot budget block us; a receiver that is
            #    one iteration behind keeps its frames in flight instead of
            #    stalling the sender's CPU.
            dsts = [
                d for d in range(comm.comm_size) if comm.inflight(d) > max_inflight
            ]
            if not dsts:
                return
            if comm.try_peek_msg(dsts[0]) < 0:
                # Not acked yet; avoid a busy spin while the peer catches up.
                time.sleep(0.0001)
                continue
            msg = self._pp_consume_message(
                dsts[0], all_gather_group, defer_all_gather=True
            )
            if msg is None:
                continue  # ACK: inflight already decremented
            self._pp_tensor_dict_inbox.setdefault(msg["kind"], deque()).append(msg)

    def _pp_commit_send_output_work_and_preprocess_output_tensors(
        self: Scheduler,
        next_first_rank_mb_id: int,
        next_mb_id: int,
    ) -> Tuple[
        Optional[PPProxyTensors],
        Optional[GenerationBatchResult],
        Optional[torch.Event],
    ]:
        self._pp_commit_comm_work(work=self.send_output_work)
        (
            next_pp_outputs,
            next_batch_result,
            d2h_event,
            self.send_output_work,
        ) = self._pp_send_recv_and_preprocess_output_tensors(
            next_first_rank_mb_id,
            next_mb_id,
            self.mbs,
            self.mb_metadata,
            self.last_rank_comm_queue,
            self.pp_outputs,
        )
        return next_pp_outputs, next_batch_result, d2h_event

    def _pp_ensure_send_slot(self: Scheduler) -> None:
        """Block only when the downstream control ring is about to overflow.

        Keep one spare slot for the message being posted; reclaim acks down to
        that budget instead of draining the ring to zero.
        """
        comm = self.pp_group.kunpeng_pp_communicator
        if comm is None:
            return
        dst = (self.ps.pp_rank + 1) % self.ps.pp_size
        while comm.inflight(dst) >= _PP_MSG_SLOTS - 1:
            self._pp_wait_acks(max_inflight=_PP_MSG_SLOTS - 2)

    @Kunpeng_PP_Profiler(depth=1)
    def _pp_send_pyobj_to_next_stage(self: Scheduler, data, async_send: bool = False):
        p2p_work = []
        if self.ps.attn_tp_rank == 0 and self.ps.attn_cp_rank == 0:
            if self.pp_group.kunpeng_pp_communicator is not None and os.getenv("SGLANG_KUNPENG_RDMA_PP_COMM") == "1":
                # Unified RDMA message (async single-sided write); the peer
                # acks on receive and the commit waits for the ack.
                self._pp_ensure_send_slot()
                self.pp_group.kunpeng_pp_communicator.send_pyobj(
                    data, (self.ps.pp_rank + 1) % self.ps.pp_size
                )
            else:
                dp_offset = self.ps.attn_dp_rank * self.ps.attn_tp_size
                p2p_work = point_to_point_pyobj(
                    data,
                    self.ps.pp_rank * self.ps.tp_size + dp_offset,
                    self.world_group.cpu_group,
                    self.ps.pp_rank * self.ps.tp_size + dp_offset,
                    ((self.ps.pp_rank + 1) % self.ps.pp_size) * self.ps.tp_size
                    + dp_offset,
                    async_send=async_send,
                )
        return p2p_work

    def _pp_send_input_reqs_to_next_stage(self: Scheduler, recv_reqs):
        """Forward recv_reqs to the next PP stage.

        The RDMA control channel has a hard 1MB-per-message limit
        (PP_MSG_SLOT_SIZE in comm/pp_comm.cpp).  Oversized request lists are
        fragmented by slicing the *pickled byte stream*, not by splitting the
        python list: a single long-prompt TokenizedGenerateReqInput or a
        BatchTokenizedGenerateReqInput holding many requests can by itself
        exceed one slot, and a python object cannot be split.  The receiver
        reassembles the bytes and unpickles, so the object reaching
        process_input_requests is identical on every PP stage.
        """
        if self.ps.attn_tp_rank != 0 or self.ps.attn_cp_rank != 0:
            return []

        # Gloo has no per-message size cap and its receiver consumes exactly
        # one pyobj, so never fragment on that path (an old list-level
        # fragment header would be mistaken for the request list itself).
        rdma_control = (
            self.pp_group.kunpeng_pp_communicator is not None
            and os.getenv("SGLANG_KUNPENG_RDMA_PP_COMM") == "1"
        )
        if not rdma_control:
            return self._pp_send_pyobj_to_next_stage(recv_reqs, async_send=True)

        payload = pickle.dumps(recv_reqs)
        if len(payload) <= _PP_INPUT_FRAG_MAX_BYTES:
            return self._pp_send_pyobj_to_next_stage(recv_reqs, async_send=True)

        chunks = [
            payload[i : i + _PP_INPUT_FRAG_MAX_BYTES]
            for i in range(0, len(payload), _PP_INPUT_FRAG_MAX_BYTES)
        ]
        logger.warning(
            "PP input reqs: pickled %d bytes (n_reqs=%d) exceeds the %d-byte "
            "fragment cap; sending %d byte fragments",
            len(payload),
            len(recv_reqs),
            _PP_INPUT_FRAG_MAX_BYTES,
            len(chunks),
        )
        # Every send goes through _pp_ensure_send_slot, so an arbitrary number
        # of fragments is safe against the 10-slot ring (acks are reclaimed
        # while the peer drains the frames in FIFO order).
        p2p_work = list(
            self._pp_send_pyobj_to_next_stage(
                {
                    _PP_INPUT_FRAG_TAG: True,
                    "mode": _PP_INPUT_FRAG_MODE_BYTES,
                    "n": len(chunks),
                    "total": len(payload),
                },
                async_send=True,
            )
        )
        for chunk in chunks:
            p2p_work.extend(
                self._pp_send_pyobj_to_next_stage(chunk, async_send=True)
            )
        return p2p_work

    def _pp_recv_input_reqs_from_prev_stage(self: Scheduler):
        """Receive recv_reqs, reassembling byte-level fragments when present.

        The legacy "header + N sub-lists of request objects" format is still
        understood, so a new receiver can read an old sender.  An old
        receiver cannot parse the new byte fragments, so all PP ranks must be
        restarted together (no rolling upgrade across this protocol change).
        """
        first = self._pp_recv_message("pyobj")["data"]
        if not (isinstance(first, dict) and first.get(_PP_INPUT_FRAG_TAG)):
            return first

        n = first["n"]
        if first.get("mode") == _PP_INPUT_FRAG_MODE_BYTES:
            buf = bytearray()
            for _ in range(n):
                buf.extend(self._pp_recv_message("pyobj")["data"])
            total = first.get("total")
            if total is not None and len(buf) != total:
                raise RuntimeError(
                    f"PP input reqs: fragment size mismatch: "
                    f"reassembled {len(buf)} bytes, expected {total}"
                )
            return pickle.loads(bytes(buf))

        # Legacy list-level fragmentation: each frame is a sub-list of reqs.
        reqs = []
        for _ in range(n):
            reqs.extend(self._pp_recv_message("pyobj")["data"])
        return reqs

    @Kunpeng_PP_Profiler(depth=1)
    def _pp_recv_pyobj_from_prev_stage(self: Scheduler):
        if self.ps.attn_tp_rank == 0 and self.ps.attn_cp_rank == 0:
            if self.pp_group.kunpeng_pp_communicator is not None and os.getenv("SGLANG_KUNPENG_RDMA_PP_COMM") == "1":
                data = self._pp_recv_message("pyobj")["data"]
            else:
                dp_offset = self.ps.attn_dp_rank * self.ps.attn_tp_size
                data = point_to_point_pyobj(
                    [],
                    self.ps.pp_rank * self.ps.tp_size + dp_offset,
                    self.world_group.cpu_group,
                    ((self.ps.pp_rank - 1) % self.ps.pp_size) * self.ps.tp_size
                    + dp_offset,
                    self.ps.pp_rank * self.ps.tp_size + dp_offset,
                )
        else:
            data = None

        if self.ps.attn_tp_size > 1:
            data = broadcast_pyobj(
                data,
                self.attn_tp_group.rank,
                self.attn_tp_cpu_group,
                src=self.attn_tp_group.ranks[0],
            )

        if self.ps.attn_cp_size > 1:
            data = broadcast_pyobj(
                data,
                self.attn_cp_group.rank,
                self.attn_cp_cpu_group,
                src=self.attn_cp_group.ranks[0],
            )

        return data

    def _pp_prepare_tensor_dict(
        self: Scheduler, result: GenerationBatchResult, batch: ScheduleBatch
    ) -> Dict[str, torch.Tensor]:
        tensor_dict = {
            "next_token_ids": result.next_token_ids,
        }

        if self._pp_mtp_enabled:
            # PP + MTP: carry the accepted-token counts (per req) and the draft
            # tokens for the next verify round (per req) along with the result.
            if result.num_accepted_tokens is not None:
                tensor_dict["num_accepted_tokens"] = result.num_accepted_tokens
            if result.draft_tokens is not None:
                tensor_dict["draft_tokens"] = result.draft_tokens
            _ppmtp_log(
                self,
                f"prepare_tensor_dict: sending "
                f"num_accepted_tokens={'present' if result.num_accepted_tokens is not None else 'None'} "
                f"draft_tokens={'present' if result.draft_tokens is not None else 'None'} "
                f"tensor_dict_keys={list(tensor_dict.keys())}",
            )

        if batch.return_logprob:
            logprob_dict = get_logprob_dict_from_result(result)
            tensor_dict = {
                **tensor_dict,
                **logprob_dict,
            }
        return tensor_dict

    def _pp_send_dict_to_next_stage(
        self: Scheduler,
        tensor_dict: Dict[str, torch.Tensor],
        async_send: bool = True,
        msg_type: str = "default",
        dst: Optional[int] = None,
    ):
        # Warn once if using default untyped messages
        if msg_type == "default":
            logger.warning_once(
                "PP send: using default untyped message. "
                "Consider adding msg_type='proxy' or 'output' to avoid recv conflicts."
            )
        tensor_dict["__msg_type__"] = msg_type
        if (
            self.pp_group.use_kunpeng_pp_communicator
            and self.pp_group.kunpeng_pp_communicator is not None
        ):
            self._pp_ensure_send_slot()
        # Flash-comm SP: proxy payloads are per-rank token slices, unique per
        # attn-TP rank — ship each slice 1:1 unsharded and skip the shard /
        # all-gather reassembly (see _pp_proxy_payloads_sp_sliced).  The
        # receiver mirrors this in _pp_consume_message.
        sp_sliced = msg_type == "proxy" and _pp_proxy_payloads_sp_sliced()
        p2p_work = []
        p2p_work.extend(
            self.pp_group.send_tensor_dict(
                tensor_dict=tensor_dict,
                dst=dst,
                all_gather_group=(
                    None
                    if sp_sliced
                    else (
                        self.attn_tp_group if self.require_attn_tp_allgather else None
                    )
                ),
                per_key_group=(None if sp_sliced else self._pp_per_key_shard_groups()),
                async_send=async_send,
            )
        )
        return p2p_work

    def _pp_recv_typed_dict(
        self: Scheduler,
        expected_kind: str = "default",
        all_gather_group: Optional = None,
    ) -> Dict[str, torch.Tensor]:
        """Receive a typed tensor dict, demultiplexing by msg_type.

        If a message of the wrong kind is received, it's stashed in the queue
        and we continue receiving until we get the expected kind.
        """
        if self.pp_group.kunpeng_pp_communicator is not None:
            # Unified RDMA channel: recv_message consumes exactly one message
            # (1 imm) per call and materializes it before stashing.
            return self._pp_recv_message(expected_kind, all_gather_group)[
                "tensor_dict"
            ]

        # Gloo fallback
        if expected_kind in self._pp_tensor_dict_inbox:
            inbox_queue = self._pp_tensor_dict_inbox[expected_kind]
            if inbox_queue:
                return inbox_queue.popleft()

        while True:
            tensor_dict = self.pp_group.recv_tensor_dict(
                all_gather_group=all_gather_group
            )
            received_kind = tensor_dict.get("__msg_type__", "default")
            if received_kind == expected_kind:
                if received_kind == "default":
                    logger.warning_once(
                        f"PP recv: got default untyped message. Content keys: {tensor_dict.keys()}"
                        "Consider adding msg_type='proxy' or 'output' to avoid recv conflicts."
                    )
                return tensor_dict
            else:
                logger.debug(
                    f"PP recv: expected {expected_kind}, got {received_kind}, stashing"
                )
                self._pp_tensor_dict_inbox[received_kind].append(tensor_dict)

    @Kunpeng_PP_Profiler(depth=1)
    def _pp_all_gather_shard(self, tensor: torch.Tensor, all_gather_group):
        """Rebuild the full tensor from this rank's shard; the fence wait for
        all ranks of ``all_gather_group`` to arrive lands inside this span."""
        return all_gather_group.all_gather(tensor, dim=0)

    def _pp_shard_group_for(self, key: str, default_group):
        """Shard/gather group for one tensor key.

        Row-partitioned tensors (_PP_ROW_OWNER_KEYS) are only valid in the rows
        their owner rank scored, so they travel on the owner group (socket
        sized, the indexer's scoring granularity). Everything else keeps the
        default attn_tp group, where every rank holds a full valid copy.
        """
        if (
            _is_cpu_920f
            and key in _PP_ROW_OWNER_KEYS
            and default_group is not None
        ):
            owner = get_socket_tp_group()
            if owner is not None and owner.world_size < default_group.world_size:
                return owner
        return default_group

    def _pp_per_key_shard_groups(self):
        """Non-default groups to use per tensor key on the send side."""
        if not _is_cpu_920f:
            return None
        default_group = self.attn_tp_group if self.require_attn_tp_allgather else None
        groups = {}
        for key in _PP_ROW_OWNER_KEYS:
            group = self._pp_shard_group_for(key, default_group)
            if group is not None and group is not default_group:
                groups[key] = group
        return groups or None

    def _pp_resolve_deferred_all_gather(
        self: Scheduler, msg: Dict[str, Any], all_gather_group: Optional
    ) -> None:
        """Rebuild tensor shards that were deferred during the release-slot
        drain, now that a real demux consumer is taking ownership of the msg."""
        deferred = msg.pop("_deferred_all_gather", None)
        if not deferred:
            return
        if all_gather_group is None:
            all_gather_group = (
                self.attn_tp_group if self.require_attn_tp_allgather else None
            )
        if all_gather_group is None:
            return
        tensor_dict = msg["tensor_dict"]
        for key, entry in deferred.items():
            orig_shape, group = entry
            group = group if group is not None else all_gather_group
            shard = tensor_dict[key]
            tensor_dict[key] = self._pp_all_gather_shard(
                shard, group
            ).reshape(orig_shape)

    def _pp_consume_message(
        self: Scheduler,
        src: int,
        all_gather_group: Optional = None,
        defer_all_gather: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Consume one FIFO message from `src` (kunpeng RDMA path).

        Returns None if the message was an ACK (inflight already accounted),
        otherwise a message dict: pyobj -> {"kind": "pyobj", "data": ...};
        tensor -> {"kind": msg_type, "tensor_dict": {...}}.
        """
        from sglang.srt.distributed.device_communicators.kunpeng_communicator import (
            PP_KIND_PYOBJ,
            PP_KIND_TENSOR,
            PP_KIND_ACK,
            PP_KIND_BUNDLE,
            PP_KIND_MASK,
            SHM_ALIGN_SIZE,
            _msg_type_from_metadata,
        )

        comm = self.pp_group.kunpeng_pp_communicator
        kind, payload = comm.recv_message(src)
        if kind == PP_KIND_ACK:
            # inflight accounting is handled inside the C++ kernel; nothing to do.
            return None
        if kind == PP_KIND_PYOBJ:
            return {"kind": "pyobj", "data": pickle.loads(payload)}
        if (kind & PP_KIND_MASK) == PP_KIND_BUNDLE:
            # A bundle can carry either the forward consensus (step2) or the
            # ring-back consensus (step7); the sub-kind rides in the frame
            # header's high bits (no pickled tag), stamping the demux kind so
            # they are stashed/consumed independently and never collide.
            # Sub-payloads stay RAW (framing split only): the stash/drain path
            # pays no pickle.loads; the consensus consumer unpickles on pop.
            sub = (kind >> 8) & PP_KIND_MASK
            demux_kind = (
                "ringback" if sub == _PP_BUNDLE_SUB_RINGBACK else "bundle"
            )
            return {"kind": demux_kind, "raw": _pp_split_bundle_frame(payload)}

        # TENSOR: the metadata pickle already landed in the ring slot; wait for
        # the data imm (sent right after the metadata imm in FIFO order) and
        # rebuild the tensor dict from the batch region.
        from sglang.srt.distributed.parallel_state import TensorMetadata

        recv_metadata_list = pickle.loads(payload)
        # Per-key shard group: row-partitioned tensors (see _PP_ROW_OWNER_KEYS)
        # gather on the owner group, everything else on attn_tp.
        default_group = all_gather_group
        # The recv side must read the offset the sender wrote to. kutacc::pp_put
        # writes local[off] -> remote[off] with one offset, so both sides agree
        # on the slot: output and proxy frames each advance their own slot ring.
        msg_type = _msg_type_from_metadata(recv_metadata_list)
        is_output = msg_type == "output"
        if (
            default_group is not None
            and msg_type == "proxy"
            and _pp_proxy_payloads_sp_sliced()
        ):
            # Flash-comm SP: the sender shipped each rank's token slice 1:1
            # unsharded (see _pp_send_dict_to_next_stage); re-sharding and
            # all-gathering here would interleave bytes of different ranks'
            # slices into a shape-correct but data-scrambled tensor.
            default_group = None
        offset_base = (
            comm.output_recv_offset(src) if is_output else comm.proxy_recv_offset(src)
        )
        comm.recv_batch(src, offset_base)
        tensor_dict: Dict[str, Any] = {}
        pending = []  # (key, shard, use_all_gather, orig_shape, group)
        pp_offset = 0
        for key, value in recv_metadata_list:
            if not isinstance(value, TensorMetadata):
                tensor_dict[key] = value
                continue
            tensor = torch.empty(value.size, dtype=value.dtype, device=value.device)
            if tensor.numel() == 0:
                tensor_dict[key] = tensor
                continue
            group = self._pp_shard_group_for(key, default_group)
            ag_size = 1 if group is None else group.world_size
            ag_rank = 0 if group is None else group.rank_in_group
            use_all_gather = (
                group is not None
                and tensor.numel() % ag_size == 0
                and (
                    tensor.dim() != 1
                    or (tensor.numel() // ag_size) % SHM_ALIGN_SIZE == 0
                )
            )
            orig_shape = None
            if use_all_gather:
                orig_shape = tensor.shape
                tensor = tensor.reshape(ag_size, -1)[ag_rank]
            if not tensor.is_cpu:
                raise RuntimeError("Kunpeng PP RDMA channel requires CPU tensors")
            if not tensor.is_contiguous():
                tensor = tensor.contiguous()
            comm.copy_from_buffer(tensor, offset_base + pp_offset)
            pp_offset += tensor.nbytes
            pending.append((key, tensor, use_all_gather, orig_shape, group))

        deferred = {}
        for key, shard, use_all_gather, orig_shape, group in pending:
            tensor = shard
            if use_all_gather:
                if defer_all_gather:
                    # Release-slot drain path: materialize only the shard now,
                    # defer the node-local TP all_gather (a strong fence) to the
                    # real demux consumer. Perform the all_gather here would
                    # force the 16 independent PP chains into a node-local
                    # barrier while this rank is still spinning on a downstream
                    # ACK, which deadlocks the ring.
                    deferred[key] = (orig_shape, group)
                else:
                    tensor = self._pp_all_gather_shard(tensor, group)
                    tensor = tensor.reshape(orig_shape)
            tensor_dict[key] = tensor
        msg_type = tensor_dict.get("__msg_type__", "default")
        msg = {"kind": msg_type, "tensor_dict": tensor_dict}
        if deferred:
            msg["_deferred_all_gather"] = deferred
        return msg

    def _pp_recv_message(
        self: Scheduler,
        expected_kind: str,
        all_gather_group: Optional = None,
        src: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Receive the next message of the expected kind over the unified RDMA
        channel, stashing any other kind that arrives first (demux by kind).
        """
        if expected_kind in self._pp_tensor_dict_inbox:
            inbox_queue = self._pp_tensor_dict_inbox[expected_kind]
            if inbox_queue:
                msg = inbox_queue.popleft()
                self._pp_resolve_deferred_all_gather(msg, all_gather_group)
                return msg

        if all_gather_group is None:
            all_gather_group = (
                self.attn_tp_group if self.require_attn_tp_allgather else None
            )
        if src is None:
            src = (self.ps.pp_rank - 1) % self.ps.pp_size
        while True:
            msg = self._pp_consume_message(src, all_gather_group)
            if msg is None:
                continue  # ACK consumed
            if msg["kind"] == expected_kind:
                return msg
            logger.debug(
                f"PP recv: expected {expected_kind}, got {msg['kind']}, stashing"
            )
            self._pp_tensor_dict_inbox.setdefault(msg["kind"], deque()).append(msg)

    @Kunpeng_PP_Profiler(depth=1)
    def _pp_recv_proxy_tensors(self: Scheduler) -> Optional[PPProxyTensors]:
        pp_proxy_tensors = None
        if not self.pp_group.is_first_rank:
            pp_proxy_tensors = PPProxyTensors(
                self._pp_recv_typed_dict(
                    expected_kind="proxy",
                    all_gather_group=(
                        self.attn_tp_group if self.require_attn_tp_allgather else None
                    ),
                )
            )
        return pp_proxy_tensors

    def _pp_recv_dict_from_prev_stage(
        self: Scheduler,
    ) -> Dict[str, torch.Tensor]:
        return self._pp_recv_typed_dict(
            expected_kind="output",
            all_gather_group=(
                self.attn_tp_group if self.require_attn_tp_allgather else None
            ),
        )

    def _pp_prep_batch_result(
        self: Scheduler,
        batch: ScheduleBatch,
        mb_metadata: PPBatchMetadata,
        pp_outputs: PPProxyTensors,
    ):
        from sglang.srt.managers.scheduler import GenerationBatchResult

        logits_output = None
        extend_input_len_per_req = None
        extend_logprob_start_len_per_req = None

        if batch.return_logprob:
            (
                logits_output,
                extend_input_len_per_req,
                extend_logprob_start_len_per_req,
            ) = get_logprob_from_pp_outputs(pp_outputs)
        batch.input_ids = pp_outputs["next_token_ids"].to(torch.int64)

        if self._pp_mtp_enabled:
            # PP + MTP: stash the per-req drafts for the next verify round and
            # the accepted-token counts for the result processing. This runs on
            # the non-last ranks, which learn the drafts from the ring message;
            # the last rank stashes them in `_pp_launch_batch` right after its
            # worker produces them (the ring would be one full loop too late).
            draft_tokens = pp_outputs.tensors.get("draft_tokens", None)
            num_accepted_tokens = pp_outputs.tensors.get("num_accepted_tokens", None)
            if draft_tokens is not None:
                # Validate BEFORE stashing: a size mismatch means the last
                # rank's running batch diverged from ours (e.g. a finish-check
                # disagreement); fail loudly without corrupting
                # `_pp_pending_drafts` with misaligned entries.
                expected_bs = batch.batch_size()
                num_steps = self._pp_mtp_num_steps
                if draft_tokens.numel() != expected_bs * num_steps:
                    raise RuntimeError(
                        "PP+MTP: draft_tokens size "
                        f"({draft_tokens.numel()}) != batch size * num_steps "
                        f"({expected_bs} * {num_steps}); PP ranks' "
                        "running batches have desynced"
                    )
                if (
                    num_accepted_tokens is not None
                    and num_accepted_tokens.numel() != expected_bs
                ):
                    raise RuntimeError(
                        "PP+MTP: num_accepted_tokens size "
                        f"({num_accepted_tokens.numel()}) != batch size "
                        f"({expected_bs}); PP ranks' running batches "
                        "have desynced"
                    )
                # `draft_tokens` is a flat list aligned with `batch.reqs`
                # (num_steps entries per req); finished requests carry -1
                # placeholders that are skipped, so the slicing is positionally
                # correct even when some requests finished early and the last
                # rank only produced drafts for the unfinished subset.  The
                # `-1` placeholder is also the finish-verdict channel: it marks
                # exactly the requests the last rank's verify finished this
                # round (single-arbiter semantics reconciled by
                # `_pp_mtp_apply_verify_batch`).
                flat = draft_tokens.tolist()
                batch.pp_mtp_ring_finished = [
                    any(
                        tok < 0
                        for tok in flat[i * num_steps : (i + 1) * num_steps]
                    )
                    for i in range(len(batch.reqs))
                ]
                batch.pp_mtp_accepted_tokens = num_accepted_tokens
                stashed_rids = []
                for idx, req in enumerate(batch.reqs):
                    slice_ = flat[idx * num_steps : (idx + 1) * num_steps]
                    if len(slice_) != num_steps or any(tok < 0 for tok in slice_):
                        continue
                    self._pp_pending_drafts[req.rid] = slice_
                    stashed_rids.append(req.rid)
                _ppmtp_log(
                    self,
                    f"recv_drafts_via_ring: stashed for "
                    f"rids={stashed_rids}",
                )
            else:
                # No verify round this step (no drafts in the ring message):
                # clear any stale verdict from a previous round so the
                # replication path cannot consume outdated finish state.
                batch.pp_mtp_ring_finished = None
                batch.pp_mtp_accepted_tokens = None
                _ppmtp_log(
                    self,
                    f"recv_drafts_via_ring: no draft_tokens in pp_outputs "
                    f"(n_reqs={batch.batch_size()})",
                )

        # After a TARGET_VERIFY round, reset forward_mode to DECODE so the
        # batch does not match is_extend() in subsequent get_next_batch_to_run
        # iterations (which would wrongly trigger merge_batch on stale
        # EagleVerifyInput spec_info).  On the last rank _pp_mtp_verify
        # already sets DECODE; this keeps non-last ranks consistent.
        if batch.forward_mode.is_target_verify():
            batch.forward_mode = ForwardMode.DECODE
            if not self.pp_group.is_last_rank:
                # Non-last ranks never run the draft worker, so their spec_info
                # stays the stale EagleVerifyInput (which has neither
                # filter_batch nor merge_batch). Drop it so the downstream
                # update_running_batch/filter_batch and merge_batch paths never
                # touch verify-only methods; the next verify round rebuilds it
                # via _pp_mtp_prepare_verify_batch anyway. The last rank keeps
                # its EagleDraftInput (the next draft-extend input).
                batch.spec_info = None
        elif self._pp_mtp_enabled and self.pp_group.is_last_rank:
            batch.spec_info = None

        # PP+MTP: populate the accepted-draft counts so report_decode_stats /
        # update_spec_metrics see real acceptance on non-last ranks too. The
        # per-req accepted counts (accepted + bonus) arrive via the ring in
        # pp_outputs; convert to drafts-only (accepted + bonus - 1 per req).
        num_accepted_drafts = 0
        if self._pp_mtp_enabled and batch.pp_mtp_accepted_tokens is not None:
            num_accepted_drafts = (
                int(batch.pp_mtp_accepted_tokens.sum().item()) - batch.batch_size()
            )

        output_result = GenerationBatchResult(
            logits_output=logits_output,
            pp_hidden_states_proxy_tensors=None,
            next_token_ids=pp_outputs["next_token_ids"],
            extend_input_len_per_req=extend_input_len_per_req,
            extend_logprob_start_len_per_req=extend_logprob_start_len_per_req,
            can_run_cuda_graph=mb_metadata.can_run_cuda_graph,
            num_accepted_drafts=num_accepted_drafts,
        )
        return output_result

    def _pp_process_batch_result(
        self: Scheduler, batch: ScheduleBatch, output_result: GenerationBatchResult
    ):
        self.process_batch_result(batch, output_result)

    def _pp_send_output_to_next_stage(
        self: Scheduler,
        next_first_rank_mb_id: int,
        mbs: List[ScheduleBatch],
        last_rank_comm_queue: deque,
        pp_outputs: PPProxyTensors | None,
    ) -> List[P2PWork]:
        send_output_work = []

        # Original ring-forward path (default).
        if self.pp_group.is_last_rank:
            # send ready PP output to rank 0
            if mbs[next_first_rank_mb_id] is not None:
                q_event, pp_outputs_to_send, _ = last_rank_comm_queue.popleft()
                if not mbs[next_first_rank_mb_id].forward_mode.is_prebuilt():
                    if not _is_cpu_920f:
                        self.device_module.current_stream().wait_event(q_event)
                    with torch.profiler.record_function("send_res_dict_to_next_stage"):
                        send_output_work = self._pp_send_dict_to_next_stage(
                            pp_outputs_to_send.tensors,
                            async_send=True,
                            msg_type="output",
                        )
        # send the outputs from the last round to let the next stage worker run post processing
        if not self.pp_group.is_last_rank:
            if pp_outputs:
                with torch.profiler.record_function("send_res_dict_to_next_stage"):
                    send_output_work = self._pp_send_dict_to_next_stage(
                        pp_outputs.tensors,
                        async_send=True,
                        msg_type="output",
                    )
        return send_output_work

    @Kunpeng_PP_Profiler(depth=2)
    def _pp_send_recv_and_preprocess_output_tensors(
        self: Scheduler,
        next_first_rank_mb_id: int,
        next_mb_id: int,
        mbs: List[ScheduleBatch],
        mb_metadata: List[PPBatchMetadata],
        last_rank_comm_queue: deque[Tuple[torch.Event, PPProxyTensors, int]],
        pp_outputs: PPProxyTensors | None,
    ) -> Tuple[
        Optional[PPProxyTensors],
        Optional[GenerationBatchResult],
        Optional[torch.Event],
        List[P2PWork],
    ]:
        next_pp_outputs = None
        d2h_event = None
        batch_result = None
        send_output_work = []

        # On CUDA, isend is async: it enqueues to the stream and returns,
        # so every rank can send first safely. On some backends isend is
        # effectively blocking and does not return until the peer posts a
        # matching recv; if every PP rank sends first, all ranks block
        # waiting for a receiver and the ring deadlocks. Order send/recv
        # by pp_rank parity (even: send->recv, odd: recv->send) so each
        # adjacent pair has one sender and one receiver posted at the
        # same time.

        # CUDA: send first
        # XPU: even ranks send first, odd ranks recv first.
        # CPU (gloo): isend may be blocking, use parity-based ordering to avoid deadlock.
        # CPU (kutacc RDMA): pp_put is one-sided and never waits for a matching
        # recv, so always send first. Odd-rank recv-first lets the last rank hold
        # its ringback behind an output recv, closing a circular wait over the ring.
        if _is_cpu_920f:
            if (
                self.pp_group.kunpeng_pp_communicator is not None
                and os.getenv("SGLANG_KUNPENG_RDMA_PP_COMM") == "1"
            ):
                send_first = True
            else:
                send_first = (self.ps.pp_rank % 2) == 0
        else:
            send_first = (not is_xpu()) or ((self.ps.pp_rank % 2) == 0)

        def _do_send():
            return self._pp_send_output_to_next_stage(
                next_first_rank_mb_id,
                mbs,
                last_rank_comm_queue,
                pp_outputs,
            )

        def _do_recv():
            nonlocal next_pp_outputs, batch_result, d2h_event
            if mbs[next_mb_id] is None or mbs[next_mb_id].forward_mode.is_prebuilt():
                return
            with torch.profiler.record_function("recv_res_dict_from_prev_stage"):
                next_pp_outputs = PPProxyTensors(self._pp_recv_dict_from_prev_stage())
            with self.copy_stream_ctx:
                if not _is_cpu_920f:
                    self.copy_stream.wait_stream(self.schedule_stream)
                batch_result = self._pp_prep_batch_result(
                    mbs[next_mb_id], mb_metadata[next_mb_id], next_pp_outputs
                )
                d2h_event = self.device_module.Event()
                d2h_event.record(self.device_module.current_stream())
                if _is_cpu_920f:
                    d2h_event.synchronize = lambda: None

        if send_first:
            send_output_work = _do_send()
            _do_recv()
        else:
            _do_recv()
            send_output_work = _do_send()

        return next_pp_outputs, batch_result, d2h_event, send_output_work

    # depth=4 so the run_batch -> model_runner.forward -> forward_batch chain
    # stays visible (each decorated level consumes one budget unit; inline
    # pp_span spans are budget-independent and always recorded).
    @Kunpeng_PP_Profiler(depth=4)
    def _pp_launch_batch(
        self: Scheduler,
        mb_id: int,
        pp_proxy_tensors: PPProxyTensors,
        mb_metadata: List[Optional[PPBatchMetadata]],
        last_rank_comm_queue: deque,
    ):
        with torch.profiler.record_function("run_batch"):
            with self.forward_stream_ctx:
                if not _is_cpu_920f:
                    self.forward_stream.wait_stream(self.schedule_stream)
                set_time_batch(
                    self.cur_batch.reqs,
                    "set_run_batch_cpu_start_time",
                    trace_only=True,
                )
                result = self.run_batch(self.cur_batch, pp_proxy_tensors)
                set_time_batch(
                    self.cur_batch.reqs,
                    "set_run_batch_cpu_end_time",
                    trace_only=True,
                    attrs={"pp_mb_id": mb_id},
                )
                mb_metadata[mb_id] = PPBatchMetadata(
                    can_run_cuda_graph=result.can_run_cuda_graph,
                )
                event = self.device_module.Event()
                event.record(self.device_module.current_stream())
                if _is_cpu_920f:
                    event.synchronize = lambda: None
                if self.pp_group.is_last_rank:
                    # (last rank) buffer the outputs for async batch depth
                    pp_outputs_local = PPProxyTensors(
                        self._pp_prepare_tensor_dict(result, self.cur_batch)
                    )
                    last_rank_comm_queue.append((event, pp_outputs_local, mb_id))
                    if (
                        self._pp_mtp_enabled
                        and result.draft_tokens is not None
                        and self.cur_batch is not None
                    ):
                        # PP + MTP: the last rank produces the next round's
                        # drafts locally; stash them before the ring brings the
                        # message back (one full loop too late). `draft_tokens`
                        # is aligned with `cur_batch.reqs` (num_steps entries
                        # per req; finished requests carry a -1 placeholder
                        # slice that is skipped).  The `-1` placeholder doubles
                        # as the finish-verdict channel for the non-last ranks,
                        # so its exactness is load-bearing: check it here at
                        # the single construction point.
                        num_steps = self._pp_mtp_num_steps
                        flat = result.draft_tokens.tolist()
                        if len(flat) != len(self.cur_batch.reqs) * num_steps:
                            raise RuntimeError(
                                "PP+MTP: draft_tokens size "
                                f"({len(flat)}) != batch size * num_steps "
                                f"({len(self.cur_batch.reqs)} * {num_steps}); "
                                "_next_draft_from_spec_info misaligned"
                            )
                        stashed_rids = []
                        for idx, req in enumerate(self.cur_batch.reqs):
                            slice_ = flat[idx * num_steps : (idx + 1) * num_steps]
                            if len(slice_) != num_steps or any(
                                tok < 0 for tok in slice_
                            ):
                                if not req.finished():
                                    raise RuntimeError(
                                        "PP+MTP: draft placeholder -1 for "
                                        f"unfinished req {req.rid}; "
                                        "_next_draft_from_spec_info join broken"
                                    )
                                continue
                            self._pp_pending_drafts[req.rid] = slice_
                            stashed_rids.append(req.rid)
                        _ppmtp_log(
                            self,
                            f"last_rank_stash: stashed drafts for "
                            f"rids={stashed_rids}",
                        )
        return result, event

    def _pp_maybe_prepare_mtp_batch(self: Scheduler, batch: Optional[ScheduleBatch]):
        """Prepare a PP decode batch for 1-step MTP (TARGET_VERIFY round).

        Every decode req must carry a pending draft from the previous round
        (the last rank's worker or the ring message). In disaggregated
        deployment, the drafts of the first verify round arrive via the
        KV-transfer metadata (`req.output_topk_index`, restored on every rank
        in `_commit_transfer_to_req`); they are materialized here through
        `_pp_pd_extract_transferred_draft` before the invariant check. If the
        invariant is ever violated (e.g. a subtle transition or timing edge
        case), fail loudly instead of silently degrading to a non-speculative
        round, so that the scheduling bug is exposed immediately.
        """
        if batch is None:
            _ppmtp_log(self, "maybe_prepare: batch is None, skip")
            return
        if not batch.forward_mode.is_decode():
            _ppmtp_log(
                self,
                f"maybe_prepare: skip (mode={batch.forward_mode}, "
                f"n_reqs={batch.batch_size()})",
            )
            return

        n_reqs = batch.batch_size()
        pending_keys = list(self._pp_pending_drafts.keys())
        _ppmtp_log(
            self,
            f"maybe_prepare: decode batch n_reqs={n_reqs} "
            f"pending_drafts_count={len(pending_keys)} "
            f"pending_rids={pending_keys}",
        )

        missing = [
            req.rid for req in batch.reqs if req.rid not in self._pp_pending_drafts
        ]
        if missing:
            # PD disagg fallback: the first verify round's drafts are carried
            # by the KV-transfer metadata instead of the output ring message.
            for req in batch.reqs:
                if req.rid not in self._pp_pending_drafts:
                    drafts = self._pp_pd_extract_transferred_draft(
                        req, self._pp_mtp_num_steps
                    )
                    if drafts is not None:
                        self._pp_pending_drafts[req.rid] = drafts
                        _ppmtp_log(
                            self,
                            f"maybe_prepare: rid={req.rid} fallback drafts={drafts} "
                            f"from req.output_topk_index",
                        )
            missing = [
                req.rid for req in batch.reqs if req.rid not in self._pp_pending_drafts
            ]
        if missing:
            raise RuntimeError(
                "PP+MTP: decode batch contains requests without a pending draft "
                f"(rids={missing}); the MTP pipeline invariant is violated"
            )
        _ppmtp_log(self, "maybe_prepare: all drafts present, preparing verify batch")
        self._pp_mtp_prepare_verify_batch(batch)

    @staticmethod
    def _pp_pd_extract_transferred_draft(req, num_steps) -> Optional[List[int]]:
        """Extract the transferred draft tokens of a request.

        In disaggregated deployment the first drafts of a request are produced
        on the prefill server and travel inside the KV-transfer metadata
        (`req.output_topk_index`, restored by `_commit_transfer_to_req` on
        every PP rank). Returns None when no metadata is attached.
        """
        idx = getattr(req, "output_topk_index", None)
        if idx is None:
            return None
        try:
            toks = [int(t) for t in idx[:num_steps]]
        except (TypeError, IndexError):
            return None
        if len(toks) != num_steps or any(t < 0 for t in toks):
            return None
        return toks

    @staticmethod
    def _pp_mtp_build_linear_tree(
        bs: int,
        draft_token_num: int,
        seq_lens: List[int],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build a linear chain tree [root, d1, ..., d_{N-1}] per request.

        Mirrors build_tree_kernel_kunpeng for topk=1, spec_steps=N.
        """
        positions = torch.tensor(
            [
                pos
                for seq_len in seq_lens
                for pos in range(seq_len, seq_len + draft_token_num)
            ],
            dtype=torch.int64,
            device=device,
        )
        retrieve_index = torch.arange(
            bs * draft_token_num, dtype=torch.long, device=device
        ).reshape(bs, draft_token_num)
        retrieve_next_token = torch.tensor(
            [list(range(1, draft_token_num)) + [-1]] * bs,
            dtype=torch.long,
            device=device,
        )
        retrieve_next_sibling = torch.full(
            (bs, draft_token_num), -1, dtype=torch.long, device=device
        )
        return positions, retrieve_index, retrieve_next_token, retrieve_next_sibling

    def _pp_mtp_prepare_verify_batch(self: Scheduler, batch: ScheduleBatch):
        """Turn a decode batch into a N-step TARGET_VERIFY batch.

        input_ids = [root, d1, ..., dN] per req, where the root is the last
        confirmed token (req.output_ids[-1]) and the drafts come from the
        scheduler's pending per-req state (N = speculative_num_steps). KV
        locations are allocated extend-style via the same prepare_for_verify
        logic used in non-PP EAGLE, and the batch's spec_info carries the
        linear N-step tree so that the forward path and the last-rank
        acceptance machinery see the same structures.
        """
        from sglang.srt.speculative.eagle_info import EagleVerifyInput

        reqs = batch.reqs
        bs = len(reqs)
        device = self.device
        num_steps = self._pp_mtp_num_steps
        draft_token_num = num_steps + 1  # [root, d1, ..., dN]

        seq_lens = [len(r.origin_input_ids) + len(r.output_ids) - 1 for r in reqs]
        input_ids = []
        for r in reqs:
            drafts = self._pp_pending_drafts.pop(r.rid, None)
            if drafts is None or len(drafts) != num_steps or any(
                d < 0 for d in drafts
            ):
                raise RuntimeError(
                    f"PP+MTP: missing pending draft for req {r.rid} during verify prep"
                )
            input_ids.append(r.output_ids[-1])
            input_ids.extend(drafts)

        _ppmtp_log(
            self,
            f"prepare_verify: bs={bs} num_steps={num_steps} seq_lens={seq_lens} "
            f"roots={[input_ids[i * draft_token_num] for i in range(bs)]} "
            f"drafts={[input_ids[i * draft_token_num + 1 : (i + 1) * draft_token_num] for i in range(bs)]}",
        )

        batch.seq_lens = torch.tensor(seq_lens, dtype=torch.int64, device=device)
        batch.seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64)
        batch.orig_seq_lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
        batch.seq_lens_sum = sum(seq_lens)
        batch.input_ids = torch.tensor(input_ids, dtype=torch.int64, device=device)
        batch.input_embeds = None
        batch.forward_mode = ForwardMode.TARGET_VERIFY

        (
            positions,
            retrieve_index,
            retrieve_next_token,
            retrieve_next_sibling,
        ) = self._pp_mtp_build_linear_tree(bs, draft_token_num, seq_lens, device)

        verify_input = EagleVerifyInput(
            draft_token=batch.input_ids,
            custom_mask=torch.full((0,), True, dtype=torch.bool, device=device),
            positions=positions,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            retrieve_cum_len=None,
            spec_steps=num_steps,
            topk=1,
            draft_token_num=draft_token_num,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            seq_lens_sum=batch.seq_lens_sum,
            seq_lens_cpu=batch.seq_lens_cpu,
            grammar=None,
        )
        verify_input.prepare_for_verify(batch, self.page_size)
        batch.spec_info = verify_input

        _ppmtp_log(
            self,
            f"prepare_verify: done, forward_mode={batch.forward_mode} "
            f"has_spec_info={batch.spec_info is not None}",
        )

    def get_rids(
        self: Scheduler, req_queue: List[Req], is_send: bool, *poll_statuses_group
    ):
        """
        Used by PP, get the required rids with the given poll statuses.
        """
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender if is_send else req.kv_receiver for req in req_queue],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )
        rids: List = []
        for poll_statuses in poll_statuses_group:
            rids.append(
                [
                    req.rid if is_send else req.req.rid
                    for req, poll in zip(req_queue, polls)
                    if poll in poll_statuses
                ]
            )
        return tuple(rids) if len(rids) > 1 else rids[0]

    # === consensus bundle (RDMA) / per-pyobj (Gloo fallback) ===
    # The decode PD consensus (retract / prealloc / transfer) is coalesced into
    # a SINGLE ring message when the RDMA PP comm is enabled: all local polls
    # run first, then one bundle recv from the previous stage, then the three
    # consensus are built.  Gloo keeps the original per-pyobj behavior.

    @Kunpeng_PP_Profiler(depth=2)
    def _pp_send_consensus_bundle_to_next_stage(
        self: Scheduler, data_list: List[Any], sub_kind: int = _PP_BUNDLE_SUB_FORWARD
    ) -> List[P2PWork]:
        work = []
        if self.ps.attn_tp_rank == 0 and self.ps.attn_cp_rank == 0:
            if (
                self.pp_group.kunpeng_pp_communicator is not None
                and os.getenv("SGLANG_KUNPENG_RDMA_PP_COMM") == "1"
            ):
                self._pp_ensure_send_slot()
                self.pp_group.kunpeng_pp_communicator.send_pyobjs_bundle(
                    data_list, (self.ps.pp_rank + 1) % self.ps.pp_size, sub_kind
                )
            else:
                for data in data_list:
                    dp_offset = self.ps.attn_dp_rank * self.ps.attn_tp_size
                    work += point_to_point_pyobj(
                        data,
                        self.ps.pp_rank * self.ps.tp_size + dp_offset,
                        self.world_group.cpu_group,
                        self.ps.pp_rank * self.ps.tp_size + dp_offset,
                        ((self.ps.pp_rank + 1) % self.ps.pp_size) * self.ps.tp_size + dp_offset,
                        async_send=True,
                    )
        return work

    @Kunpeng_PP_Profiler(depth=2)
    def _pp_recv_consensus_bundle_from_prev_stage(
        self: Scheduler, count: int, direction: str = "bundle"
    ) -> Optional[List[Any]]:
        if (
            self.pp_group.kunpeng_pp_communicator is not None
            and os.getenv("SGLANG_KUNPENG_RDMA_PP_COMM") == "1"
        ):
            # RDMA bundle: only (tp0, cp0) demuxes the single bundle through the
            # unified channel (stashing any non-target kind that arrives first),
            # then the list is broadcast to the rest of the tp/cp ranks.
            if self.ps.attn_tp_rank == 0 and self.ps.attn_cp_rank == 0:
                # Demux by the frame-header sub-kind: "bundle" = forward
                # consensus (step2), "ringback" = ring-back consensus (step7).
                # _pp_recv_message consumes any interleaved frames first and
                # stashes them, so the two bundle kinds (which share the FIFO
                # with req pyobjs / proxy / output frames) never collide; the
                # RAW sub-payload bytes are unpickled only here, at the real
                # consumer.
                msg = self._pp_recv_message(direction)
                data = [pickle.loads(p) for p in msg["raw"]]
                assert len(data) == count, (
                    f"consensus bundle: expected {count} sub-payloads, "
                    f"got {len(data)}"
                )
            else:
                data = None
            if self.ps.attn_tp_size > 1:
                data = broadcast_pyobj(
                    data,
                    self.attn_tp_group.rank,
                    self.attn_tp_cpu_group,
                    src=self.attn_tp_group.ranks[0],
                )
            if self.ps.attn_cp_size > 1:
                data = broadcast_pyobj(
                    data,
                    self.attn_cp_group.rank,
                    self.attn_cp_cpu_group,
                    src=self.attn_cp_group.ranks[0],
                )
            return data
        else:
            # Gloo fallback: per-pyobj recv (+ broadcast) on every rank.
            return [self._pp_recv_pyobj_from_prev_stage() for _ in range(count)]

    @Kunpeng_PP_Profiler(depth=1)
    def _pp_pd_get_decode_consensus_rids(self: Scheduler, mb_id: int):
        """Compute retract / prealloc / transfer consensus for the microbatch.

        Runs ALL local polls first, then a SINGLE blocking bundle-recv from the
        previous stage (deadlock-safe order), then builds the three consensus.
        """
        # pre-consensus retracted reqs for the current microbatch
        for req in self.disagg_decode_prealloc_queue.retracted_queue:
            if req.retraction_mb_id is None:
                req.retraction_mb_id = mb_id
        curr_retract_rids = [
            req.rid
            for req in self.disagg_decode_prealloc_queue.retracted_queue
            if req.retraction_mb_id == mb_id
        ]
        # prealloc poll BEFORE any blocking recv (fence/pp_recv deadlock).
        curr_good_prealloc_rids, curr_bad_prealloc_rids = self.get_rids(
            self.disagg_decode_prealloc_queue.queue,
            False,
            [KVPoll.WaitingForInput],
            [KVPoll.Failed],
        )
        # transfer poll BEFORE any blocking recv.
        curr_transferred_rids = self.get_rids(
            self.disagg_decode_transfer_queue.queue,
            False,
            [KVPoll.Success, KVPoll.Failed],
        )

        if self.pp_group.is_first_rank:
            return (
                curr_retract_rids,
                [curr_good_prealloc_rids, curr_bad_prealloc_rids],
                curr_transferred_rids,
            )

        # other ranks: one bundle-recv of [retract, prealloc, transfer], then
        # build the three consensus exactly like the per-getter originals.
        prev = self._pp_recv_consensus_bundle_from_prev_stage(3)
        prev_retract_rids, prev_prealloc_rids, prev_transferred_rids = prev
        prev_good_prealloc_rids, prev_bad_prealloc_rids = prev_prealloc_rids
        retract_rids = list(set(prev_retract_rids) & set(curr_retract_rids))
        good_prealloc_rids = list(
            set(prev_good_prealloc_rids) & set(curr_good_prealloc_rids)
        )
        bad_prealloc_rids = list(
            set(prev_bad_prealloc_rids) | set(curr_bad_prealloc_rids)
        )
        transferred_rids = list(
            set(prev_transferred_rids) & set(curr_transferred_rids)
        )
        return (
            retract_rids,
            [good_prealloc_rids, bad_prealloc_rids],
            transferred_rids,
        )

    @Kunpeng_PP_Profiler(depth=1)
    def _pp_pd_get_retract_ids(self: Scheduler, mb_id: int):
        # communicate pre-consensus retracted reqs
        for req in self.disagg_decode_prealloc_queue.retracted_queue:
            # assign retracted reqs to the current microbatch
            if req.retraction_mb_id is None:
                req.retraction_mb_id = mb_id
        curr_retract_rids = [
            req.rid
            for req in self.disagg_decode_prealloc_queue.retracted_queue
            if req.retraction_mb_id == mb_id
        ]
        if self.pp_group.is_first_rank:
            # First rank, get all retracted req ids for the microbatch
            return curr_retract_rids
        else:
            # Other ranks, receive the retracted reqs info from the previous rank and ensure the consensus
            prev_retract_rids = self._pp_recv_pyobj_from_prev_stage()
            return list(set(prev_retract_rids) & set(curr_retract_rids))

    @Kunpeng_PP_Profiler(depth=1)
    def _pp_pd_get_prealloc_ids(self: Scheduler):
        # communicate pre-consensus prealloc reqs
        if self.pp_group.is_first_rank:
            # First rank, pop the preallocated reqs from the prealloc queue
            good_prealloc_rids, bad_prealloc_rids = self.get_rids(
                self.disagg_decode_prealloc_queue.queue,
                False,
                [KVPoll.WaitingForInput],
                [KVPoll.Failed],
            )
        else:
            # Other ranks, receive the preallocated reqs info from the previous rank and ensure the consensus
            curr_good_prealloc_rids, curr_bad_prealloc_rids = self.get_rids(
                self.disagg_decode_prealloc_queue.queue,
                False,
                [KVPoll.WaitingForInput],
                [KVPoll.Failed],
            )
            prev_prealloc_rids = self._pp_recv_pyobj_from_prev_stage()
            prev_good_prealloc_rids, prev_bad_prealloc_rids = prev_prealloc_rids
            good_prealloc_rids = list(
                set(prev_good_prealloc_rids) & set(curr_good_prealloc_rids)
            )
            bad_prealloc_rids = list(
                set(prev_bad_prealloc_rids) | set(curr_bad_prealloc_rids)
            )
        return [good_prealloc_rids, bad_prealloc_rids]

    @Kunpeng_PP_Profiler(depth=1)
    def _pp_pd_get_decode_transferred_ids(self: Scheduler):
        # get the current stage transfer success
        if self.pp_group.is_first_rank:
            transferred_rids = self.get_rids(
                self.disagg_decode_transfer_queue.queue,
                False,
                [KVPoll.Success, KVPoll.Failed],
            )
        # if other ranks, do intersection with the previous rank's transferred rids
        else:
            # Run the poll all-reduce BEFORE the blocking pp_recv to avoid
            # the fence/pp_recv circular deadlock (see _pp_pd_get_prealloc_ids).
            curr_transferred_rids = self.get_rids(
                self.disagg_decode_transfer_queue.queue,
                False,
                [KVPoll.Success, KVPoll.Failed],
            )
            prev_transferred_rids = self._pp_recv_pyobj_from_prev_stage()
            # 3. new consensus rids = intersection(previous consensus rids, transfer finished rids)
            transferred_rids = list(
                set(prev_transferred_rids) & set(curr_transferred_rids)
            )
        return transferred_rids

    def process_retract_queue(self: Scheduler, retract_rids: Optional[List[str]]):
        if retract_rids is not None:
            # try to resume retracted requests if there are enough space for another `num_reserved_decode_tokens` decode steps
            resumed_reqs = self.disagg_decode_prealloc_queue.resume_retracted_reqs(
                retract_rids
            )
            self.waiting_queue.extend(resumed_reqs)
            return [req.rid for req in resumed_reqs]
        return None

    def process_prealloc_queue(self: Scheduler, prealloc_rids: Optional[List[str]]):
        if len(self.disagg_decode_prealloc_queue.retracted_queue) > 0:
            # if there are still retracted requests, we do not allocate new requests
            return [[], []]

        if prealloc_rids is not None:
            (
                good_consensus_prealloc_rids,
                bad_consensus_prealloc_rids,
            ) = prealloc_rids
            good_reqs, failed_reqs = self.disagg_decode_prealloc_queue.pop_preallocated(
                rids_to_check=good_consensus_prealloc_rids
                + bad_consensus_prealloc_rids,
            )
            self.disagg_decode_transfer_queue.extend(good_reqs)
            return [
                [req.req.rid for req in good_reqs],
                [req.req.rid for req in failed_reqs],
            ]
        return None

    @Kunpeng_PP_Profiler(depth=1)
    def process_decode_transfer_queue(
        self: Scheduler, release_rids: Optional[List[str]]
    ):
        if release_rids is not None:
            released_reqs = self.disagg_decode_transfer_queue.pop_transferred(
                release_rids
            )
            self.waiting_queue.extend(released_reqs)
            return [req.rid for req in released_reqs]
        return None


class ChunkSizePredictor:
    """
    Predictor for dynamic chunk size based on quadratic latency model.

    Models latency as: f(l) = a*l^2 + b*l + c
    Predicts next chunk size x such that: f(L+x) - f(L) = target_latency
    """

    def __init__(self):
        self.quadratic_coeff_a = 0.0
        self.linear_coeff_b = 0.0
        self.constant_coeff_c = 0.0
        self.target_latency: Optional[float] = None
        self.is_ready = False

    def fit(self, seq_lens: List[int], latencies: List[float]):
        """Fit quadratic coefficients f(l) = al^2 + bl + c from data points."""
        # Skip the first data point to reduce fitting bias, as the first run is slower without warmup
        L = np.array(seq_lens[1:], dtype=np.float64)
        T = np.array(latencies[1:], dtype=np.float64)

        if len(L) < 8:
            raise ValueError(
                f"Not enough data points for quadratic fitting ({len(L)} < 8). "
                "Need at least 8 samples with different sequence lengths."
            )

        # Build design matrix for f(l) = al^2 + bl + c
        X = np.column_stack([L * L, L, np.ones_like(L)])  # [l^2, l, 1]

        try:
            coeffs, residuals, rank, s = np.linalg.lstsq(X, T, rcond=None)
            if len(coeffs) >= 3:
                fitted_a = float(coeffs[0])  # quadratic coefficient
                fitted_b = float(coeffs[1])  # linear coefficient
                fitted_c = float(coeffs[2])  # constant coefficient
            else:
                raise ValueError("Failed to fit coefficients: insufficient rank")
        except np.linalg.LinAlgError as e:
            raise ValueError(f"Failed to fit f(l) = al^2 + bl + c: {e}")

        # Validate coefficients
        if fitted_a <= 0:
            raise ValueError(
                f"Fitted quadratic coefficient a={fitted_a:.2e} is not positive. "
                "Attention has O(n^2) complexity, so a must be positive. "
                "Check warmup data quality."
            )

        if fitted_b < 0:
            logger.warning(
                f"Fitted linear coefficient b={fitted_b:.2e} is negative. Setting b=0."
            )
            fitted_b = 0.0

        self.quadratic_coeff_a = fitted_a
        self.linear_coeff_b = fitted_b
        self.constant_coeff_c = fitted_c

        logger.info(
            f"[ChunkSizePredictor] Fitted coefficients: a={fitted_a:.2e}, "
            f"b={fitted_b:.2e}, c={fitted_c:.2e}"
        )

    def set_target_latency(self, base_chunk_size: int):
        """Set target latency based on base chunk size: target = f(base_chunk_size) - f(0)."""

        def f(length: float) -> float:
            """Total latency function: f(length) = a*length^2 + b*length + c."""
            return (
                self.quadratic_coeff_a * length * length
                + self.linear_coeff_b * length
                + self.constant_coeff_c
            )

        self.target_latency = f(float(base_chunk_size)) - f(0.0)

        if self.target_latency <= 0:
            raise ValueError(
                f"Calculated target_latency={self.target_latency:.2f}ms is not positive. "
                "Check warmup data quality."
            )

        logger.info(
            f"[ChunkSizePredictor] Target latency: {self.target_latency:.2f}ms "
            f"(base_chunk_size={base_chunk_size})"
        )

    def predict_next_chunk_size(
        self,
        history_len: int,
        base_chunk_size: int,
        page_size: int,
        context_len: int,
        max_chunk_size: Optional[int] = None,
    ) -> Optional[int]:
        """
        Predict next chunk size x such that f(history_len + x) - f(history_len) = target_latency.

        Args:
            history_len: Current sequence length (L)
            base_chunk_size: Base chunk size
            page_size: Page size for alignment
            context_len: Maximum context length
            max_chunk_size: Maximum allowed chunk size (optional)

        Returns:
            Predicted chunk size, or None if prediction fails
        """
        if not self.is_ready or self.target_latency is None:
            return None

        # Handle quadratic model: f(l) = al^2 + bl + c
        if self.quadratic_coeff_a <= 0:
            return None

        # Solve f(L+x) - f(L) = T
        # where f(L) = a*L^2 + b*L + c
        # This expands to: ax^2 + (2aL+b)x - T = 0
        # A = a, B = 2aL + b, C = -T
        A = self.quadratic_coeff_a
        B = 2 * self.quadratic_coeff_a * history_len + self.linear_coeff_b
        C = -self.target_latency

        discriminant = B * B - 4 * A * C

        if discriminant < 0:
            logger.warning(
                f"Discriminant is negative ({discriminant:.2e}). "
                f"No real solution for chunk size. L={history_len}, T={self.target_latency:.2f}ms."
            )
            return None

        sqrt_discriminant = math.sqrt(discriminant)
        calculated_chunk_size_float = (-B + sqrt_discriminant) / (2 * A)

        if calculated_chunk_size_float <= 0:
            logger.warning(
                f"Calculated chunk size is non-positive ({calculated_chunk_size_float:.2f}). "
                f"L={history_len}, T={self.target_latency:.2f}ms."
            )
            return None

        # Use a smooth coefficient to reduce the abrupt decrease in chunk size
        smooth_coeff = envs.SGLANG_DYNAMIC_CHUNKING_SMOOTH_FACTOR.get()
        smoothed_chunk_size = base_chunk_size + smooth_coeff * (
            calculated_chunk_size_float - base_chunk_size
        )
        # Make sure the dynamic chunk size is at least 1/4 of the base chunk size
        calculated_chunk_size = max(int(smoothed_chunk_size), base_chunk_size // 4)

        # Align to page_size (minimum alignment size is 64)
        alignment_size = max(page_size, 64)
        dynamic_chunk_size = (calculated_chunk_size // alignment_size) * alignment_size

        # Ensure aligned size is at least alignment_size
        if dynamic_chunk_size < alignment_size:
            dynamic_chunk_size = alignment_size

        # Apply constraints
        max_allowed = context_len - history_len - 100  # Leave 100 tokens margin
        if max_chunk_size is not None:
            max_allowed = min(max_allowed, max_chunk_size)
        dynamic_chunk_size = min(dynamic_chunk_size, max_allowed)

        # Align again after min operation
        dynamic_chunk_size = (dynamic_chunk_size // alignment_size) * alignment_size

        if dynamic_chunk_size < alignment_size:
            return None

        return dynamic_chunk_size
