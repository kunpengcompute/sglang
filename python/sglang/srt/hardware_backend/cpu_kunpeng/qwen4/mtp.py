"""CPU top-1 MTP metadata. Keep mutable rows and positions out of the caches."""

from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import native_path
import os
from functools import lru_cache

import torch

from sglang.srt.mem_cache.common import is_lc_cp_enabled
from sglang.srt.speculative.kunpeng_sched_spans import span as _sched_span

_Q4_BATCH_EOS = os.getenv("SGLANG_KUNPENG_QWEN4_BATCH_EOS") == "1"


_Q4_APPEND = extend_meta = None
if native_path():
    _Q4_APPEND = torch.ops.qwen4_mtp_pages.append
    extend_meta = getattr(torch.ops.qwen4_mtp_pages, "extend_meta", None)


def page_tail(batch, width, page_size, draft):
    """Append only inside live, partially filled pages. Never retain slot IDs."""
    from sglang.srt.hardware_backend.cpu_kunpeng.allocator.kunpeng_allocator import (
        KunpengPagedTokenToKVPoolAllocator,
    )

    tree = batch.tree_cache
    alloc = tree.token_to_kv_pool_allocator
    seq = batch.seq_lens
    if (
        type(alloc) is not KunpengPagedTokenToKVPoolAllocator
        or alloc.debug_mode
        or alloc.page_size != page_size
        or not 0 < width < page_size
        or seq.device.type != "cpu"
        or seq.ndim != 1
        or seq.dtype != torch.int64
        or not seq.numel()
        or is_lc_cp_enabled()
    ):
        return None
    # Preserve the eviction path under pressure.
    if not tree.is_chunk_cache() and alloc.available_size() < seq.numel() * (
        page_size + width
    ):
        return None
    if _Q4_APPEND is None:
        return None
    return (
        _Q4_APPEND(
            batch.req_to_token_pool.req_to_token,
            batch.req_pool_indices,
            seq,
            width,
            page_size,
            draft,
        )
        or None
    )


def finish_inputs(batch, pack_ids):
    signature = []
    # Req retains its tokenizer. Deduplicate only its own common suffix,
    # never a request's effective stop policy or the next round's value.
    suffixes = {} if _Q4_BATCH_EOS else None
    for r in batch.reqs:
        params = r.sampling_params
        eos = tuple(r.eos_token_ids or ())
        if suffixes is not None and r.tokenizer is not None:
            tok = r.tokenizer
            key = id(tok)
            suffix = suffixes.get(key)
            if suffix is None:
                token_id = tok.eos_token_id
                extra = tok.additional_stop_token_ids
                suffix = (() if token_id is None else (token_id,)) + tuple(extra or ())
                if extra is None or isinstance(extra, (set, frozenset, tuple, list)):
                    suffixes[key] = suffix
            eos += suffix
        elif r.tokenizer is not None:
            if r.tokenizer.eos_token_id is not None:
                eos += (r.tokenizer.eos_token_id,)
            eos += tuple(r.tokenizer.additional_stop_token_ids or ())
        signature.append(
            (
                params.max_new_tokens,
                r.vocab_size,
                tuple(params.stop_token_ids or ()),
                eos,
                bool(params.ignore_eos),
            )
        )
    return _cached_finish(tuple(signature), pack_ids)


@lru_cache(maxsize=1)
def _cached_finish(signature, pack_ids):
    limits, sizes, stops, eos, ignore = zip(*signature)
    return (
        torch.tensor(limits, dtype=torch.int32, device="cpu"),
        torch.tensor(sizes, dtype=torch.int32, device="cpu"),
        *pack_ids(stops, "cpu"),
        *pack_ids(eos, "cpu"),
        torch.tensor(ignore, dtype=torch.bool, device="cpu"),
    )


_CHAIN28 = (
    getattr(torch.ops.qwen4_mtp_pages, "chain_meta", None) if _Q4_APPEND is not None else None
)


def pack_chain(root, tokens, lengths=None):
    if _CHAIN28 is not None and lengths is not None:
        with _sched_span("chain28_prepare"):
            packed = _CHAIN28(root, tokens, lengths)
        if packed:
            return tuple(packed)
    # Materialize all rows once before the temporary draft context exits.
    return torch.cat((root.unsqueeze(1), *tokens), dim=1).flatten()


class ChainTree:
    """Per-worker, read-only tables for the CPU top-1 chain with FULL_MASK."""

    def __init__(self):
        self.tables = {}
        self.mask = None

    def __call__(
        self,
        verified_id,
        parent_list,
        top_scores_index,
        draft_tokens,
        seq_lens,
        seq_lens_sum,
        topk,
        spec_steps,
        num_verify_tokens,
    ):
        # Match build_tree_kernel_kunpeng. Chain positions and tokens must
        # be fresh, including when a batch slot is recycled on the next step.
        b, n = seq_lens.numel(), num_verify_tokens
        entry = self.tables.get((b, n))
        if entry is None:
            steps = torch.arange(n, device="cpu", dtype=torch.long)
            index = torch.arange(b * n, device="cpu", dtype=torch.long).view(b, n)
            nxt = torch.full_like(index, -1)
            nxt[:, :-1] = steps[1:]
            entry = (steps, index, nxt, torch.full_like(index, -1))
            self.tables[b, n] = entry
        steps, index, nxt, sibling = entry
        # FULL_MASK on this CPU backend is all true even for a long history.
        # Grow geometrically, retaining at most one backing store per worker.
        size = n * (seq_lens_sum + b * n)
        if self.mask is None or self.mask.numel() < size:
            self.mask = torch.ones(
                1 << (size - 1).bit_length(), device="cpu", dtype=torch.bool
            )
        tokens = (
            draft_tokens
            if parent_list is None and top_scores_index is None
            else torch.cat((verified_id.unsqueeze(1), draft_tokens), dim=1).flatten()
        )
        if isinstance(tokens, tuple):
            tokens, positions = tokens
        else:
            positions = (seq_lens.view(-1, 1) + steps).flatten()
        return self.mask[:size], positions, index, nxt, sibling, tokens


def vocab_shard(runner, *, target=False, probabilities=False):
    """Use compact lanes only for unmodified, evenly sharded logits."""
    model = runner.model
    proc = model.logits_processor
    config = model.text_config if target else model.config
    shard, rem = divmod(config.vocab_size, runner.tp_size)
    if (
        rem
        or not 0 < shard <= 32640
        or shard % 32
        or not proc.do_tensor_parallel_all_gather
        or proc.do_tensor_parallel_all_gather_dp_attn
        or proc.final_logit_softcapping
        or proc.logit_scale is not None
        or proc.use_fp32_lm_head
    ):
        return 0
    if probabilities and ((shard // 32 + 1) * 2 + 31) // 32 * 32 >= shard:
        return 0
    return shard


def joint_commit(runner, batch, steps, tracked):
    model = runner.model
    if not hasattr(model, "_joint17_commit"):
        return False
    return model._joint17_commit(
        runner.attn_backend,
        batch.req_pool_indices,
        steps,
        batch.mamba_track_indices,
        tracked,
    )
