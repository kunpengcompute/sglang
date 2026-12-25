"""Text EXTEND only. Never extend the scheduler's real request or GDN intervals."""
import copy
import os
from functools import lru_cache

import torch
from .draft_bucket import padded


@lru_cache(maxsize=1)
def capacities():
    spec = os.getenv("SGLANG_KUNPENG_QWEN4_PREFILL_BUCKETS", "")
    if not spec:
        return ()
    sizes = tuple(map(int, spec.split(",")))
    if sizes != tuple(sorted(set(sizes))) or any(not 0 < n <= 4096 or n % 16 for n in sizes):
        raise ValueError("Qwen4 prefill buckets must increase in multiples of 16 up to 4096")
    if 2048 not in sizes or sizes[-1] != 4096:
        raise ValueError("Qwen4 midpoint checkpoints require the 2048 and 4096 buckets")
    return sizes


def prepare(src, draft):
    live = src.input_ids.numel()
    rows = next((n for n in capacities() if n >= live), None)
    # Full 2K/4K chunks keep the original local HC bridge and paired QSA.
    if (not rows or not live or (rows == live and rows >= 2048)
            or src.forward_mode.name != "EXTEND" or src.return_logprob
            or src.input_embeds is not None or src.mm_input_embeds is not None
            or src.padded_static_len != -1 or src.extend_seq_lens is None
            or src.extend_seq_lens.numel() != src.batch_size
            or int(src.extend_seq_lens.sum()) != live or src.out_cache_loc.numel() != live
            or getattr(src.spec_info, "select_index", None) is not None):
        return src
    if draft and (src.spec_info is None or src.spec_info.hidden_states.shape[0] != live):
        return src
    x = copy.copy(src)
    x._q4_prefill_live = live
    x._warm_bucket = True
    x.extend_num_tokens = rows
    x.input_ids = padded(src.input_ids, rows)
    x.positions = padded(src.positions, rows)
    x.out_cache_loc = padded(src.out_cache_loc, rows, -1)
    if src.mrope_positions is not None:
        x.mrope_positions = padded(src.mrope_positions.T, rows).T.contiguous()
    if draft:
        x.spec_info = copy.copy(src.spec_info)
        x.spec_info.hidden_states = padded(src.spec_info.hidden_states, rows)
    return x


def add_inactive_tail(fb):
    live = fb._q4_prefill_live
    layout = fb._qwen4_layout
    # Storage-only segment, even when empty. No request, KV page or GDN slot.
    layout["qsl"] = torch.cat((layout["qsl"][:-1],
                               layout["qsl"].new_tensor([live, fb.input_ids.numel()])))
    layout["req"] = padded(layout["req"], fb.batch_size + 1)
    layout["prefix"] = padded(layout["prefix"], fb.batch_size + 1, -1)
