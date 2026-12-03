"""Kunpeng CPU overlap scheduling mixin for the SGLang scheduler.

Provides ``event_loop_overlap_kunpeng``, which overlaps the worker-thread
forward (async graph submit via a kupl queue) with the main-thread request
receive / batch scheduling / metadata preparation.

Activated only when ``SGLANG_KUNPENG_OVERLAP=1`` AND the scheduler has
speculative decoding disabled (see ``Scheduler.enable_overlap_kunpeng``);
the standard event loops are used otherwise, so DeepSeek / GLM / MTP
deployments that do not set the env var are unaffected.

The sample step is delayed to the next iteration (after recv_requests,
get_next_batch and the prepare phase) so only the submit — not the wait —
blocks the main thread. Future resolution happens on the padded
``forward_batch.input_ids`` (``FutureMap.resolve_future_tensor``) just
before the async submit, so data prep can run before the sample result is
available.

Scope: native (non-PD-disagg) mode only. PD-disagg deployments keep the
standard event loops.
"""

from __future__ import annotations

import logging
import os
from collections import deque
from typing import TYPE_CHECKING, Deque, Tuple, Union

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.cpu_kunpeng.overlap_tracer import (
    get_overlap_tracer,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.utils import DynamicGradMode

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler import EmbeddingBatchResult, Scheduler
    from sglang.srt.managers.utils import GenerationBatchResult


class SchedulerKunpengOverlapMixin:
    """Mixin that adds Kunpeng CPU overlap scheduling to :class:`Scheduler`."""

    @DynamicGradMode()
    def event_loop_overlap_kunpeng(self: "Scheduler"):
        """Kunpeng CPU overlap loop.

        Overlaps the worker-thread forward_decode with the main-thread
        request receive / get_next_batch / metadata prep. The sample is
        delayed to the next iteration (after the prepare phase) so only the
        submit — not the wait — blocks the main thread.
        """
        self.result_queue: Deque[
            Tuple[ScheduleBatch, Union[GenerationBatchResult, EmbeddingBatchResult]]
        ] = deque()

        # When set, wait for the forward result right after run_batch instead
        # of delaying the sample to the next iteration (A/B comparison mode:
        # same code path, overlap disabled).
        sync_wait = os.environ.get("SGLANG_KUNPENG_OVERLAP_SYNC", "0") == "1"
        tracer = get_overlap_tracer()

        def pop_and_process():
            # Process the results of the last batch
            tmp_batch, tmp_result = self.result_queue.popleft()
            self.process_batch_result(tmp_batch, tmp_result)

        while True:
            if tracer.enabled:
                tracer.next_iter()

            # Receive requests
            with tracer.stage("main", "recv_requests"):
                recv_reqs = self.request_receiver.recv_requests()
            with tracer.stage("main", "process_inputs"):
                self.process_input_requests(recv_reqs)
            if self._engine_paused:
                if tracer.enabled:
                    tracer.revert_iter()
                continue

            # Get the next batch to run
            with tracer.stage("main", "get_next_batch"):
                batch = self.get_next_batch_to_run()
            self.cur_batch = batch

            # Skip idle iterations (no batch) so the trace isn't flooded with
            # no-op loops. After revert_iter(), tracer._active is False, so
            # subsequent stage() calls are no-ops.
            if tracer.enabled and batch is None:
                tracer.revert_iter()

            disable_overlap_for_batch = self.is_disable_overlap_for_batch(batch)

            # Prepare Kunpeng overlap batch before the delayed sample so
            # prepare_mlp_sync + init_forward_metadata overlap with the
            # previous forward on the worker.
            if (
                batch
                and not disable_overlap_for_batch
                and batch.forward_mode.is_decode_or_idle()
            ):
                with tracer.stage("main", "prepare_forward"):
                    self._prepare_kunpeng_overlap(batch)

            # Delayed sample from the previous iteration.
            # The wait happens after recv + get_next_batch + prepare so they
            # overlap with the previous forward on the worker.
            if self._pending_overlap_sample is not None:
                prev_batch, prev_result = self._pending_overlap_sample
                self.cur_batch = prev_batch
                if self.is_generation:
                    with tracer.stage("main", "launch_sample"):
                        self.launch_batch_sample_if_needed(prev_result)
                self.cur_batch = batch
                self._pending_overlap_sample = None

            # When overlap is disabled (consecutive prefills), process the
            # last batch before the next forward to free resources early.
            if disable_overlap_for_batch and self.last_batch:
                with tracer.stage("main", "proc_last_batch"):
                    pop_and_process()

            # Launch the current batch
            if batch:
                batch_result = self.run_batch(batch)
                self.result_queue.append((batch.copy(), batch_result))
                if sync_wait and batch_result is not None and self.is_generation:
                    # Immediate-wait mode: block on the submitted forward and
                    # sample right away instead of delaying to the next loop.
                    with tracer.stage("main", "launch_sample"):
                        self.launch_batch_sample_if_needed(batch_result)
            else:
                batch_result = None

            # Process the last batch (overlaps with the forward just
            # submitted). Skipped when disable_overlap already did it.
            if not disable_overlap_for_batch and self.last_batch:
                with tracer.stage("main", "proc_last_batch"):
                    pop_and_process()

            if batch is None:
                self.on_idle()

            # Save batch + result for next iteration's delayed sample.
            if sync_wait:
                self._pending_overlap_sample = None
            else:
                self._pending_overlap_sample = (
                    (batch, batch_result) if batch_result is not None else None
                )
            self.last_batch = batch

            if envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.get():
                self.self_check_during_busy()

    def _prepare_kunpeng_overlap(self: "Scheduler", batch: "ScheduleBatch"):
        """Phase 1 of Kunpeng async overlap: prepare before the delayed sample.

        Creates the ForwardBatch (its ``input_ids`` still hold the negative
        future placeholders parked by the previous iteration's run_batch),
        calls ``prepare_decode_forward`` (prepare_mlp_sync_batch +
        init_forward_metadata with the decode-meta buffer switched) and
        parks this step's future placeholders on ``batch.input_ids`` for
        the next iteration.

        Mirrors ``_overlap_forward_isolation``: substitutes a forward-only
        ``sampling_info`` copy and pins (batch, snapshot) in
        batch_record_buf for 2 iterations. The scheduler's original
        ``sampling_info`` is restored by run_batch's Kunpeng overlap submit
        phase (after the async submit).
        """
        tp_worker = self.model_worker
        tp_worker.set_hicache_consumer(batch.hicache_consumer_index)

        # Mirror _overlap_forward_isolation steps 2+3: substitute a
        # forward-only sampling_info copy (so the forward and the delayed
        # sample do not mutate the scheduler's copy) and pin (batch,
        # snapshot) for 2 iterations. The snapshot records the input_ids
        # this forward consumes (previous step's placeholders).
        sched_sampling_info = batch.sampling_info
        if sched_sampling_info is not None:
            batch.sampling_info = sched_sampling_info.copy_for_forward()
        self.record_batch_in_overlap(batch)

        # ForwardBatch.init_new snapshots the (placeholder) input_ids and
        # the forward-only sampling_info copy into the forward batch.
        forward_batch = ForwardBatch.init_new(batch, tp_worker.model_runner)

        # Park this step's future placeholders for the NEXT iteration's
        # ForwardBatch. run_batch's standard overlap path does this at its
        # tail; the async path must do it here (before the next prepare).
        bs = len(batch.seq_lens)
        future_indices = self.future_map.alloc_future_indices(bs)
        batch.input_ids = -future_indices.indices

        tp_worker.model_runner.prepare_decode_forward(forward_batch)
        self._pending_overlap_prep = (
            forward_batch,
            future_indices,
            sched_sampling_info,
        )
