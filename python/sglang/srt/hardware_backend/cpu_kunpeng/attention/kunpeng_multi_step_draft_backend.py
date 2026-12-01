"""Multi-step draft decode backend wrapper for the kunpeng CPU backend.

Upstream `EAGLEWorker.draft()` / `draft_forward`
(`python/sglang/srt/speculative/eagle_worker.py`) run multi-step chain drafts
by keeping ONE decode `ForwardBatch` and, per step ``i``:

- assigning ``forward_batch.attn_backend = self.draft_attn_backend.attn_backends[i]``
- advancing ``forward_batch.positions`` by 1
- rotating ``forward_batch.out_cache_loc`` to the step's slot

The per-step slots were assigned into ``req_to_token`` at columns
``[seq_lens, seq_lens + num_steps)`` by ``_draft_preprocess_decode``, so step
``i``'s query token occupies column ``seq_lens + i`` and attends context
``[0, seq_lens + i + 1)`` (its own KV is already written before attention, per
the kunpeng decode metadata contract in `kunpeng_cpu_backend.py`).

This wrapper mirrors `TritonMultiStepDraftBackend`: it holds ``num_steps - 1``
independent per-step `KunpengCpuBackend` instances and builds each one's decode
metadata for the context length of its step. It is registered in
`draft_utils.DraftBackendFactory.create_decode_backend` under ``kunpeng_cpu``
so that ``draft_attn_backend`` is non-None when ``speculative_num_steps > 1``.

The metadata is built LAZILY, per step, by :meth:`prepare_step_metadata` right
before that step's forward (see `EAGLEWorker.draft_forward`), not once for the
whole chain up front. The kunpeng CPU backend publishes the per-step
block-wise index-K page map and the remapped write loc to the process-wide
`KunpengSwapManager` singleton; building every step's metadata before the
chain started therefore left the singleton holding only the LAST step's map,
while each chain forward (which skips the backend init) consumed it. The
scoring kernel kept `map_i` but the block swap-in DMA and the index-K write
used `map_last` -- a page shift whenever the per-step page sets differed, and
write slots computed from step 0's `out_cache_loc` for every step.
"""

from typing import List

from sglang.srt.hardware_backend.cpu_kunpeng.attention.kunpeng_cpu_backend import (
    KunpengCpuBackend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class KunpengCpuMultiStepDraftBackend:
    """Wrap multiple kunpeng CPU decode backends as one for multiple
    consecutive draft decoding steps."""

    def __init__(
        self,
        model_runner,
        topk: int,
        speculative_num_steps: int,
    ):
        assert topk == 1, "kunpeng CPU multi-step draft requires topk == 1"
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.model_runner = model_runner
        self.device = model_runner.device
        # index_share_for_mtp_iteration state, injected by EAGLEWorker
        # after construction (set_index_topk_share). The per-step
        # backends' sched-plan cap reads it at metadata time, which runs
        # before EAGLEWorker.draft_forward sets the forward-batch reuse
        # flag, so the share state must reach them through this side
        # channel.
        self.index_share_for_mtp_iteration = False
        self.attn_backends: List[KunpengCpuBackend] = [
            KunpengCpuBackend(model_runner)
            for _ in range(speculative_num_steps - 1)
        ]
        # Chain-step index of each per-step backend (step 0 = the first
        # chain forward). The fake-indexer MTP top-k window cap reads it
        # (see NSAIndexer._forward_cpu_fake and the sparse sched plan in
        # KunpengCpuBackend); the debug probes also use it as a log tag.
        for step, backend in enumerate(self.attn_backends):
            backend._mtp_step_id = step

    def set_index_topk_share(self, enabled: bool):
        """Propagate the index_share_for_mtp_iteration state to the
        per-step backends (their sched-plan cap reads it)."""
        self.index_share_for_mtp_iteration = enabled
        for backend in self.attn_backends:
            backend._mtp_topk_share = enabled

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Snapshot the chain's base state; build NO step metadata yet.

        Each step's decode metadata is built by :meth:`prepare_step_metadata`
        immediately before that step's forward. ``init_forward_metadata`` runs
        before the chain (``EAGLEWorker.draft()``) and therefore only records
        what every step derives from: the real (unpadded) ``seq_lens`` and the
        per-step ``out_cache_loc`` pool.

        Why lazily: the kunpeng CPU backend publishes the block-wise index-K
        page map and the remapped write loc to the process-wide
        `KunpengSwapManager` singleton. Building every step up front left the
        singleton holding only the last step's map while each chain forward
        (``skip_attn_backend_init=True``) consumed it, so the scoring kernel
        used ``map_i`` while the block swap-in DMA and the index-K write used
        ``map_last``.

        Step ``i`` sees context length ``seq_lens + i + 1``: the query token of
        step i sits at column ``seq_lens + i`` and its KV is already in the
        pool / req_to_token. Padding (the kunpeng MLA all2all slices the batch
        across the socket tp group, so ``bs % socket_tp == 0``) is applied
        temporarily in ``prepare_step_metadata`` and then undone, mirroring
        what ``post_forward_mlp_sync_batch`` does after a forward; each step's
        in-forward ``prepare_mlp_sync_batch`` re-pads (setting
        ``_original_batch_size`` from the real batch size) while
        ``post_forward_mlp_sync_batch`` trims the logits back via
        ``hidden_states_backup``.
        """
        self._chain_base_seq_lens = forward_batch.seq_lens

        if forward_batch.global_num_tokens_cpu is not None:
            # Only the padding path needs the pool: it hands `prepare` a
            # step-sized slice of it. Without mlp sync the pool is never
            # sliced, so leave it unchecked rather than newly reject a
            # deployment that used to pass.
            full_pool = forward_batch.out_cache_loc
            assert full_pool is not None and full_pool.numel() == (
                forward_batch.batch_size * self.topk * self.speculative_num_steps
            ), (
                f"draft decode out_cache_loc pool has "
                f"{0 if full_pool is None else full_pool.numel()} slots, "
                f"expected bs*topk*steps = {forward_batch.batch_size}*"
                f"{self.topk}*{self.speculative_num_steps}"
            )

    def prepare_step_metadata(self, step: int, forward_batch: ForwardBatch):
        """Build step ``step``'s decode metadata right before its forward.

        ``draft_forward`` has already assigned this step's ``input_ids``,
        rotated ``out_cache_loc`` to the step's slot and selected
        ``attn_backends[step]``. The batch is padded temporarily so the
        metadata matches the shape the step's forward will run at, its context
        length is advanced to ``seq_lens + step + 1``, and the batch is then
        restored to the real state -- exactly the rhythm the eager/graph
        forward re-establishes for itself.

        Publishing this step's block-wise index-K map here (instead of once
        for the whole chain) is what keeps the swap manager's singleton in
        sync with the per-step page table the scoring kernel consumes.
        """
        if forward_batch.forward_mode.is_idle():
            # Idle rounds carry no tokens and the upstream draft() call skips
            # init_forward_metadata for them entirely; nothing to build here.
            return
        if step >= len(self.attn_backends):
            raise ValueError(
                f"draft chain step {step} has no backend "
                f"(chain holds {len(self.attn_backends)})"
            )
        if getattr(self, "_chain_base_seq_lens", None) is None:
            raise RuntimeError(
                "prepare_step_metadata called before init_forward_metadata; "
                "the draft chain base state was never snapshotted"
            )
        backend = self.attn_backends[step]
        spec_info = forward_batch.spec_info

        # --- snapshot the real (unpadded, step-sized) state.
        real = {
            "input_ids": forward_batch.input_ids,
            "out_cache_loc": forward_batch.out_cache_loc,
            "seq_lens": forward_batch.seq_lens,
            "seq_lens_cpu": forward_batch.seq_lens_cpu,
            "req_pool_indices": forward_batch.req_pool_indices,
            "positions": forward_batch.positions,
            "batch_size": forward_batch.batch_size,
            "seq_lens_sum": forward_batch.seq_lens_sum,
            "forward_mode": forward_batch.forward_mode,
            # `prepare_mlp_sync_batch` rewrites this list in place (and may
            # rebind it to the max-length broadcast). Snapshot a copy so the
            # temporary pad cannot leak its padded counts into the caller's
            # state or into the next chain step.
            "global_num_tokens_cpu": (
                None
                if forward_batch.global_num_tokens_cpu is None
                else list(forward_batch.global_num_tokens_cpu)
            ),
            "spec_hidden_states": getattr(spec_info, "hidden_states", None),
            "spec_topk_p": getattr(spec_info, "topk_p", None),
            "spec_topk_index": getattr(spec_info, "topk_index", None),
            "spec_num_accepted_drafts": getattr(spec_info, "num_accepted_drafts", None),
            "spec_num_accepted_tokens": getattr(spec_info, "num_accepted_tokens", None),
        }

        base_seq_lens = self._chain_base_seq_lens
        # --- temporary pad on THIS step's shapes, build the metadata, restore.
        #
        # The pad starts from the REAL (unpadded) state every step -- the
        # previous step's `post_forward_mlp_sync_batch` (and this step's own
        # restore below) put the batch back -- so the padded result is
        # identical for every step, which is what makes "pad, then add the
        # step offset" reproduce exactly the numbers the up-front chain-wide
        # init used to compute.
        if forward_batch.global_num_tokens_cpu is not None:
            forward_batch.prepare_mlp_sync_batch(self.model_runner)
        try:
            if forward_batch.seq_lens.shape[0] < base_seq_lens.shape[0]:
                raise RuntimeError(
                    "draft chain step padding shrank the sequence count "
                    f"({base_seq_lens.shape[0]} -> "
                    f"{forward_batch.seq_lens.shape[0]})"
                )
            forward_batch.seq_lens = forward_batch.seq_lens + (step + 1)
            if forward_batch.seq_lens_cpu is not None:
                forward_batch.seq_lens_cpu = forward_batch.seq_lens_cpu + (step + 1)
            backend.init_forward_metadata(forward_batch)
        finally:
            forward_batch.input_ids = real["input_ids"]
            forward_batch.out_cache_loc = real["out_cache_loc"]
            forward_batch.seq_lens = real["seq_lens"]
            forward_batch.seq_lens_cpu = real["seq_lens_cpu"]
            forward_batch.req_pool_indices = real["req_pool_indices"]
            forward_batch.positions = real["positions"]
            forward_batch.batch_size = real["batch_size"]
            forward_batch.seq_lens_sum = real["seq_lens_sum"]
            forward_batch.forward_mode = real["forward_mode"]
            forward_batch.global_num_tokens_cpu = real["global_num_tokens_cpu"]
            if spec_info is not None:
                if real["spec_hidden_states"] is not None:
                    spec_info.hidden_states = real["spec_hidden_states"]
                if real["spec_topk_p"] is not None:
                    spec_info.topk_p = real["spec_topk_p"]
                if real["spec_topk_index"] is not None:
                    spec_info.topk_index = real["spec_topk_index"]
                if real["spec_num_accepted_drafts"] is not None:
                    spec_info.num_accepted_drafts = real["spec_num_accepted_drafts"]
                if real["spec_num_accepted_tokens"] is not None:
                    spec_info.num_accepted_tokens = real["spec_num_accepted_tokens"]
