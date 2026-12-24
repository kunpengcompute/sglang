"""Separate HBW active rows from immutable DDR prefix snapshots."""

import torch

from sglang.srt.mem_cache.memory_pool import MambaPool


class Qwen4MambaPool(MambaPool):
    """Keep speculative SSM snapshots in DDR, independent of prefix caching."""

    ssm_checkpoint_allocator = staticmethod(torch.zeros)


def pool_type(device, extra_buffer):
    import os
    if str(device) != "cpu" or os.getenv("SGLANG_KUNPENG_QWEN4") != "1":
        return MambaPool
    return SplitMambaPool if extra_buffer and os.getenv("QWEN_PREFIX_CACHE") == "1" else Qwen4MambaPool


class SplitMambaPool(Qwen4MambaPool):
    """Row zero pads graph inputs. Only two in-flight checkpoints may be staged."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mem_usage += sum(t.nbytes for t in self.history) / (1024 ** 3)

    def _state_rows(self, size, spec_size, params, layers, device, draft_tokens):
        if not (str(device) == "cpu" and 0 < spec_size < size and draft_tokens):
            raise ValueError("Prefix snapshots require CPU draft state and separate history slots")
        self.active_count = spec_size
        self.stage_start = self.active_count + 1
        shapes = [(params.shape.temporal, params.dtype.temporal)]
        shapes.extend((shape, params.dtype.conv) for shape in params.shape.conv)
        self.history = tuple(
            torch.zeros((layers, size - spec_size) + shape, dtype=dtype, device=device)
            for shape, dtype in shapes
        )
        return self.stage_start + 2

    def clear(self):
        self.active_free = torch.arange(1, self.stage_start, dtype=torch.int64, device=self.device)
        self.free_slots = torch.arange(self.stage_start, self.size + 1, dtype=torch.int64, device=self.device)

    def available_size(self):
        return len(self.free_slots) + len(self.active_free)

    def alloc(self, need_size):
        # History rows are overwritten completely before publication.
        if need_size > len(self.free_slots):
            return None
        slots = self.free_slots[:need_size]
        self.free_slots = self.free_slots[need_size:]
        return slots

    def free(self, free_index):
        if free_index.numel():
            mask = free_index < self.stage_start
            self.active_free = torch.cat((self.active_free, free_index[mask]))
            super().free(free_index[~mask])

    def alloc_active(self, *, restore=False):
        if not len(self.active_free):
            return None
        idx = self.active_free[:1]
        self.active_free = self.active_free[1:]
        if not restore:
            for t in (self.mamba_cache.temporal, *self.mamba_cache.conv):
                t[:, int(idx.item())].zero_()
        return idx

    def stage_indices(self, slots):
        # One outstanding prefill, up to two checkpoints. Never use logical
        # history IDs in a graph which indexes the small HBW tensors.
        assert 1 <= slots.numel() <= 2
        return torch.arange(self.stage_start, self.stage_start + slots.numel(),
                            dtype=slots.dtype, device=slots.device)

    def publish(self, pending):
        assert 1 <= len(pending) <= 2
        for i, (_, logical) in enumerate(pending):
            assert self.stage_start <= logical <= self.size
            for history, live in zip(self.history, (self.mamba_cache.temporal, *self.mamba_cache.conv)):
                history[:, logical - self.stage_start].copy_(live[:, self.stage_start + i])

    def copy_from(self, src_index, dst_index):
        src, dst = int(src_index.item()), int(dst_index.item())
        assert self.stage_start <= src <= self.size and 1 <= dst <= self.active_count
        for archive, live in zip(self.history, (self.mamba_cache.temporal, *self.mamba_cache.conv)):
            live[:, dst].copy_(archive[:, src - self.stage_start])
