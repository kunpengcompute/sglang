"""One-layer MTP: publish the full history, then evaluate one query per request."""

from typing import NamedTuple
from contextvars import ContextVar

import torch
from sglang.srt.graph import ops


# Only the internal Target -> Draft prefill pair may use a local HC view.
local_bridge = ContextVar("q4_local_bridge", default=False)


def allow_bridge(worker, batch):
    draft = worker.draft_model_runner.model
    opts = getattr(draft, "_draft_opts", "")
    return (
        "1" in opts and "2" in opts
        and getattr(draft, "_q4_local_bridge", False)
        and not worker.speculative_algorithm.is_standalone()
        and not worker.server_args.enable_dp_attention
        and worker.server_args.tp_size == 16 and worker.server_args.pp_size == 1
        and batch.forward_mode.name == "EXTEND"
        and len(batch.reqs) == 1
        and not batch.return_logprob and not batch.return_hidden_states
        and not getattr(batch.reqs[0], "return_hidden_states", False)
        and getattr(batch.reqs[0], "multimodal_inputs", None) is None
        and getattr(batch, "input_embeds", None) is None
    )


def local_input(fb):
    return fb.forward_mode.name == "EXTEND" and getattr(fb.spec_info, "_q4_local_bridge", False)


class Tail(NamedTuple):
    take: torch.Tensor
    qsl: torch.Tensor
    prefix: torch.Tensor
    ones: torch.Tensor
    active: torch.Tensor
    shard: bool

    def select(self, value):
        return ops.tensor_select(value, self.take)

    def gather_last(self, value, mixer):
        # D1 owns cyclic rows. Use a fresh send buffer so the SHM planner
        # never promotes the complete local residual for the last stripe.
        stripe = mixer.full_rows(ops.contiguous_kunpeng(value[-1:]))
        return stripe[-1:]


def plan(model, fb, flags):
    """Called outside capture on the final (possibly bucketed) batch."""
    mode = fb.forward_mode.name
    if mode != "EXTEND" or "2" not in flags:
        return None
    layout = fb._qwen4_layout
    if (
        layout["verify"]
        or len(model.layers) != 1
        or model.layers[0].ple is not None
        or not hasattr(model.layers[0], "self_attn")
        or fb.mm_input_embeds is not None
        or getattr(fb, "input_embeds", None) is not None
        or fb.return_logprob
        or getattr(fb.spec_info, "select_index", None) is not None
        or fb.padded_static_len != -1
        or fb.extend_seq_lens is None
    ):
        return None
    rows = fb.input_ids.numel()
    count = fb.extend_seq_lens.numel()
    padded = bool(getattr(fb, "_warm_bucket", False))
    if (
        not 0 < count < rows
        or count != fb.batch_size
        or count > model.resources.draft_bridge.shape[0]
        or fb.spec_info.hidden_states.shape[0] * (16 if local_input(fb) else 1) != rows
        or layout["req"].numel() != count + int(padded)
        or layout["prefix"].numel() != count + int(padded)
    ):
        return None
    offsets = layout["qsl"].tolist()
    lens = fb.extend_seq_lens.tolist()
    if (
        len(offsets) != count + 1 + int(padded)
        or offsets[0] != 0
        or offsets[-1] != rows
        or offsets[count] > rows
        or lens[0] <= 0
        or any(n < 0 or n != offsets[i + 1] - offsets[i] for i, n in enumerate(lens))
    ):
        return None
    # The bucket's last segment is storage only. A zero-width request
    # borrows a valid index for shape purposes but must not read any KV.
    ends = offsets[1 : count + 1]
    prefix = [
        p + n - 1 if p >= 0 and n > 0 else -1
        for p, n in zip(layout["prefix"].tolist(), lens)
    ]
    tp = model.layers[0].attn_hyper_connection.hc_tp_size
    shard = (
        "1" in flags
        and not padded
        and count == 1
        and tp in (8, 16)  # native shm_batched_allgather_kunpeng contract
        and rows % tp == 0
    )
    return Tail(
        torch.tensor([end - 1 for end in ends], dtype=torch.int64),
        torch.arange(count + 1, dtype=torch.int32),
        torch.tensor(prefix, dtype=torch.int32),
        torch.ones_like(fb.extend_seq_lens),
        torch.tensor([int(p >= 0) for p in prefix], dtype=torch.int32),
        shard,
    )


def finish(model, fused, fb, tail):
    model.resources.refresh()
    layer = model.layers[0]
    hc = layer.attn_hyper_connection
    branch, saved = hc.mix(fused, local=tail.shard)
    branch = layer.self_attn(branch, fb.positions, fb, tail=tail)
    choose = (lambda x: tail.gather_last(x, hc)) if tail.shard else tail.select
    # The fourth entry is a local router hint and cannot be indexed with
    # global row numbers. combine only needs the residual and norm/gates.
    gate = saved[1]
    if len(saved) == 4 and saved[2] == "local" and gate.shape[1] != hc.hc:
        # HC may defer the gate and save the normalized residual instead.
        # Only the final local stripe survives the Draft handoff.
        gate = ops.qwen4_hc_prepare_gate(gate[-1:], hc.block_inject_weight.weight, hc.hc)
    reduced = (choose(saved[0]), choose(gate))
    if len(saved) == 4:
        reduced += ("prepared_gate", None)
    residual = hc.combine(branch, reduced)
    hc = layer.mlp_hyper_connection
    branch, saved = hc.mix(residual)
    hidden = hc.combine(layer.mlp(branch, fb), saved)
    bridge = model.resources.draft_bridge[: hidden.shape[0]]
    ops.copy_kunpeng(bridge, hidden)
    model.last_hc_hidden_states = bridge
    return model.hyper_connection_mixer.mix(hidden)[0]
