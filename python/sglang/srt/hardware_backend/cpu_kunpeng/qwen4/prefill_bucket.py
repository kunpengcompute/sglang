"""Bind Qwen4's real request segments to the common EXTEND storage."""
import copy

import torch

from .draft_bucket import padded


def prepare(fb, draft):
    # The common attention backend supplies the bucket and leaves request
    # lengths alone. Draft can also enter with metadata initialization skipped.
    from ..attention.kunpeng_hybrid_backend import extend_pad_cap, pad_extend_tokens

    if fb.extend_seq_lens is None or not fb.input_ids.numel():
        return fb
    pad_extend_tokens(fb, cap=extend_pad_cap())
    rows = fb.input_ids.numel()
    live = fb.num_token_non_padded_cpu
    if live is None or live == rows:
        return fb
    if (not 0 < live < rows or int(fb.extend_seq_lens.sum()) != live
            or fb.out_cache_loc.numel() != rows):
        raise ValueError("Invalid Qwen4 EXTEND storage or live length")
    x = copy.copy(fb)
    x._q4_prefill_live = live
    x._warm_bucket = True
    if draft:
        hidden = fb.spec_info.hidden_states
        if hidden.shape[0] not in (live, rows):
            raise ValueError("Qwen4 Draft hidden states do not cover the live tokens")
        x.spec_info = copy.copy(fb.spec_info)
        x.spec_info.hidden_states = padded(hidden, rows)
    return x


def add_inactive_tail(fb):
    # Only QSA and PLE need a terminal storage segment. The GDN metadata
    # retains the scheduler's real end, as do the recurrent checkpoints.
    layout = fb._qwen4_layout
    layout["qsl"] = torch.cat((layout["qsl"][:-1], layout["qsl"].new_tensor(
        [fb._q4_prefill_live, fb.input_ids.numel()]
    )))
    layout["req"] = padded(layout["req"], fb.batch_size + 1)
    layout["prefix"] = padded(layout["prefix"], fb.batch_size + 1, -1)
