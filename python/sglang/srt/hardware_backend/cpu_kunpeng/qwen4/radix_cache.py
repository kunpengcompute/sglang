"""Qwen4 prefix snapshots for request-local compressed pages and recurrent state."""

from __future__ import annotations

import torch

from sglang.srt.mem_cache.mamba_radix_cache import MambaRadixCache
from sglang.srt.mem_cache.radix_cache import RadixKey


class Qwen4ChunkRadix(MambaRadixCache):
    """Publish GDN snapshots and matching side states at aligned page boundaries.

    Contiguous compressed pages belong to a *request* slot, unlike paged
    attention K/V. Keep only the new slice at each radix boundary. Immutable
    ancestry survives a node split or eviction of an earlier SSM state.
    """

    requires_aligned_chunk_snapshots = True

    def __init__(self, params, args, group, rank, target, draft_worker):
        super().__init__(params)
        assert self.enable_mamba_extra_buffer and not self.disable
        assert args.disable_overlap_schedule
        self.group = group
        self.rank = rank
        self.target = target
        self.draft_worker = draft_worker
        self.tensors = None
        self.quantum = (
            self.page_size * args.mamba_checkpoint_stride_pages
        )
        assert args.chunked_prefill_size == 2 * self.quantum
        assert self.quantum % self.page_size == self.quantum % 128 == 0

    def _bindings(self):
        if self.tensors is None:
            target = self.target
            draft = self.draft_worker.model_runner.model
            state, indices = [], []
            self.attentions, self.ples = [], []
            for model in (target, draft):
                shared = getattr(model, "_qwen4_shared_index_storage", None) is not None
                for layer in model.model.layers:
                    a = getattr(layer, "self_attn", None)
                    if a is not None:
                        self.attentions.append(a)
                        state.extend((a.qsa_raw, a.qsa_rope, a.qsa_lengths))
                        # One writer per shared index group, every private owner.
                        if not shared or self.rank % 4 == 0:
                            indices.append(
                                (a.compressed_cache, a.compressed_page_tables)
                            )
                    p = getattr(layer, "ple", None)
                    if p is not None:
                        self.ples.append(p)
            # Match _inside_chunk: all QSA triples (including Draft), then PLE pairs.
            for p in self.ples:
                state.extend((p.ple_embedding.history, p.conv_state))
            assert state and (indices or self.rank % 4)
            self.tensors = state, indices
        return self.tensors

    @staticmethod
    def _view(pair, slot, start, end):
        cache, table = pair
        first = int(table[slot, start // 128])
        count = (end - start) // 128
        assert int(table[slot, end // 128 - 1]) == first + count - 1
        return cache.narrow(0, first, count)

    def _inside_chunk(self, req, end):
        result = []
        for a in self.attentions:
            # At a compression-group boundary no pending key is live.
            assert end % a.qsa_raw.shape[1] == 0
            result.extend(
                (
                    torch.zeros_like(a.qsa_raw[0]),
                    torch.zeros_like(a.qsa_rope[0]),
                    torch.full_like(a.qsa_lengths[0], end),
                )
            )
        for ple in self.ples:
            eos = int(ple.ple_embedding.config.eos_token_id)
            prev, last = req.origin_input_ids[end - 2 : end]
            hist = ple.ple_embedding.history.new_tensor(
                [eos if last == eos else prev, last]
            )
            result.extend((hist, ple.midpoint_input.t().contiguous()))
        return tuple(result)

    def cache_unfinished_req(self, req, chunked=False):
        req.mamba_last_track_seqlen = None
        pending = list(req.mamba_prefill_checkpoints or ())
        if not pending:
            return super().cache_unfinished_req(req, chunked)
        state, indices = self._bindings()
        slot = int(req.req_pool_idx)
        start = req.cache_protected_len
        stop = len(req.fill_ids)
        parent = req.last_node.q4_chain if start else None
        if parent is not None:
            assert parent[1] == start
        # Synchronous transfer before inserting a reference into the tree.
        self.req_to_token_pool.mamba_pool.publish(pending)
        super().cache_unfinished_req(req, chunked)
        req.mamba_prefill_checkpoints = None
        assert req.cache_protected_len == pending[-1][0]
        nodes = {}
        node = req.last_node
        cursor = req.cache_protected_len
        while cursor > start:
            nodes[cursor] = node
            assert len(node.value) > 0
            cursor -= len(node.value)
            node = node.parent
        for end, dst in pending:
            node = nodes[end]
            assert end == start + self.quantum and end <= stop
            if not hasattr(node, "q4_chain"):
                assert int(node.mamba_value.item()) == int(dst)
                node.q4_state = (
                    tuple(x[slot].clone() for x in state)
                    if end == stop
                    else self._inside_chunk(req, end)
                )
                assert len(node.q4_state) == len(state)
                if start == 0:
                    assert all(
                        x.shape[1:] == y.shape and x.dtype == y.dtype
                        for x, y in zip(state, node.q4_state)
                    )
                pages = tuple(
                    self._view(pair, slot, start, end).clone() for pair in indices
                )
                node.q4_chain = (start, end, pages, parent)
            parent = node.q4_chain
            start = end

    def chunk_budget(self, prefix_len, available):
        span = 2 * self.quantum
        return min(available, span - prefix_len % span)

    def decode_credit(self, batch, size, interval):
        # A long prompt reduced to one cached tail still owes running decodes time.
        if size and len(batch.reqs) == 1:
            req = batch.reqs[0]
            if req.cached_tokens and req.extend_input_len <= size:
                logical = (len(req.fill_ids) + size - 1) // size
                if logical >= interval and req.cached_tokens >= len(req.fill_ids) - size:
                    return min(2, logical // interval)
        return 0

    def restore_prefix(self, req, prefix):
        # Called after slot allocation. The base tree already forked GDN into
        # the request's active slot. A continuing chunk owns its state already.
        if not prefix or req.already_computed >= prefix:
            return
        node = req.last_node
        slot = int(req.req_pool_idx)
        state, indices = self._bindings()
        tail = node.q4_chain
        cursor = prefix
        assert len(state) == len(node.q4_state)
        for x, saved in zip(state, node.q4_state):
            x[slot].copy_(saved)
        chain = []
        while tail is not None:
            start, end, pages, tail = tail
            assert end == cursor and len(pages) == len(indices)
            chain.append(pages)
            cursor = start
        assert cursor == 0
        # Each saved prefix contains disjoint complete pages. The destination
        # is one contiguous slot per layer, including the draft attention.
        chain.reverse()
        for pair, pieces in zip(indices, zip(*chain)):
            dest = self._view(pair, slot, 0, prefix)
            assert dest.shape[0] == sum(piece.shape[0] for piece in pieces)
            torch.cat(pieces, dim=0, out=dest)
        torch.distributed.barrier(group=self.group)

    def cache_finished_req(self, req, is_insert=True):
        # The decode suffix does not have matching QSA/PLE snapshots.
        return super().cache_finished_req(req, is_insert=False)

    def _geometry_tokens(self, req, ids, offset=0):
        # A checkpoint inside a prefill segment includes the shifted Draft
        # label from the next row. A segment end uses the model prediction.
        # Keep this dependency in the tree only, alongside tail geometry.
        prompt = req.origin_input_ids
        span = self.quantum * 2
        limit = min(len(ids), len(prompt) - 1 - offset)
        if limit < self.quantum:
            return ids

        key = ids[:]
        base = 1 << 19
        for mid in range(self.quantum, limit + 1, span):
            start = mid - self.quantum
            label = prompt[offset + mid]
            # Tag the first page so two incompatible histories branch at
            # the previous full chunk. Keep each key element within uint32
            # for RadixKey.hash_page. Never alter the client's token IDs.
            if not (
                0 <= label < base and all(0 <= t < base for t in key[start : start + 3])
            ):
                raise ValueError("Qwen4 prefix key requires 19-bit text tokens")
            key[start + 1] += ((label & 1023) + 1) * base
            key[start + 2] += (label >> 10) * base
            tail = len(prompt) - offset - start
            if tail < span:
                key[start] += (tail - self.quantum) * base
        return key

    def _cache_prefill_checkpoints(self, req, token_ids, kv_indices, chunked):
        pending = req.mamba_prefill_checkpoints
        start = req.cache_protected_len
        node = req.last_node

        # Preflight before transferring any ownership. Existing branches need
        # the regular split, duplicate KV release and tombstone handling.
        fresh = (not start and node is self.root_node) or (
            start > 0
            and node is not None
            and node is not self.root_node
            and node.full_lock_ref > 0
            and node.mamba_lock_ref > 0
            and node.mamba_value is not None
            and node.key.extra_key == req.extra_key
            and getattr(node, "q4_chain", None) is not None
            and node.q4_chain[1] == start
            and not node.children
        )
        # Only a complete-chunk boundary can start an independent key
        # fragment. Midpoint continuation still belongs to the old chunk.
        offset = start if fresh and start % (2 * self.quantum) == 0 else 0
        ids = self._geometry_tokens(
            req, token_ids[offset:] if offset else token_ids, offset
        )
        if (
            not fresh
            or not pending
            or pending[-1][0] > len(token_ids)
            or any(
                end != start + i * self.quantum for i, (end, _) in enumerate(pending, 1)
            )
            or RadixKey(
                ids[start - offset : start - offset + self.page_size], req.extra_key
            ).child_key(self.page_size)
            in node.children
        ):
            if offset:
                ids = self._geometry_tokens(req, token_ids)
            return super()._cache_prefill_checkpoints(req, ids, kv_indices, chunked)

        # The request already holds the correct physical indices. Independent
        # storage is required when the scheduler releases its request row.
        indices = kv_indices.to(dtype=torch.int64, copy=True)
        cursor = start
        while pending:
            end, slot = pending[0]
            key = RadixKey(ids[cursor - offset : end - offset], req.extra_key)
            state = torch.tensor(
                [slot],
                dtype=torch.int64,
                device=self.req_to_token_pool.mamba_pool.free_slots.device,
            )
            reused, exists = self._insert_helper(
                node, key, indices[cursor:end], state, chunked, 0
            )
            assert not reused and not exists
            pending.pop(0)
            node = node.children[key.child_key(self.page_size)]
            cursor = end

        # Preserve ancestor recency, lock accounting and the independently
        # evictable SSM slots, without looking up the newly inserted keys.
        self._touch_match_path(node)
        self.dec_lock_ref(req.last_node)
        self.inc_lock_ref(node)
        req.prefix_indices = indices
        req.cache_protected_len = cursor
        req.last_node = node
        return cursor

    def _match_prefix_helper(self, key):
        # Only the lookup needle may be a view. Persisted edge keys own
        # their arrays. Keep the original matcher for unusual containers.
        from array import array

        if not key.is_bigram and isinstance(key.token_ids, array):
            key = RadixKey(memoryview(key.token_ids), key.extra_key)
        return super()._match_prefix_helper(key)

    def _match_pre_processor(self, params):
        key = super()._match_pre_processor(params)
        if key is None or params.req is None:
            return key
        assert not key.is_bigram
        return RadixKey(self._geometry_tokens(params.req, key.token_ids), key.extra_key)
