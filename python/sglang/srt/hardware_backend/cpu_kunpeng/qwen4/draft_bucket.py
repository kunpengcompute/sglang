"""Bound the graph shape set for single-node Qwen4 MTP draft extend."""

from sglang.srt.hardware_backend.cpu_kunpeng.q4_native import native_path
import copy
import os

import torch


def parse_buckets(spec, requests, steps, topk):
    if not spec.strip():
        return ()
    if steps != 3 or topk != 1 or not 1 <= requests <= 8:
        raise ValueError("Qwen4 draft buckets require MTP=3, topk=1 and 1..8 requests")
    rows = tuple(int(v) for v in spec.split(","))
    if (
        rows != tuple(sorted(set(rows)))
        or rows[0] < 1
        or rows[-1] > 32
        or rows[-1] < (steps + 1) * requests
    ):
        raise ValueError("Draft capacities must increase within 1..32 and cover every verified row")
    return rows


def padded(t, n, v=0):
    assert t.shape[0] <= n
    if t.shape[0] == n:
        return t.contiguous()
    z = t.new_full((n, *t.shape[1:]), v)
    z[: t.shape[0]].copy_(t)
    return z


def assemble(src, lens, synthetic, capacities):
    x = copy.copy(src)
    x.spec_info = copy.copy(src.spec_info)
    b = len(lens)
    m = sum(lens)
    assert 0 < b <= 8 and all(1 <= i <= 4 for i in lens)
    rows = next(v for v in capacities if v >= m)
    count = 8
    x.batch_size = count
    x._warm_bucket = True
    x._warm_capture_only = synthetic
    x.extend_num_tokens = rows
    # Scope is text-only; no vision or token-aligned embedding override.
    assert x.mm_input_embeds is None and x.input_embeds is None
    assert getattr(x.spec_info, "select_index", None) is None
    if synthetic:
        x.input_ids = src.input_ids.new_zeros((rows,), dtype=torch.int64)
        x.positions = src.positions.new_zeros((rows,))
        x.out_cache_loc = src.out_cache_loc.new_full((rows,), -1)
        x.spec_info.hidden_states = src.spec_info.hidden_states.new_zeros(
            (rows, src.spec_info.hidden_states.shape[-1])
        )
        req = torch.zeros(b, dtype=torch.int32)
        prefix = torch.full((b,), -1, dtype=torch.int32)
        rope = torch.zeros(rows, 3, dtype=torch.int64)
    else:
        assert (
            src.input_ids.shape == (m,)
            and src.positions.shape == (m,)
            and src.out_cache_loc.shape == (m,)
        )
        assert src.spec_info.hidden_states.shape[0] == m
        if (
            os.getenv("SGLANG_KUNPENG_QWEN4_BUCKET") == "1"
            and src.input_ids.device.type == "cpu"
            and src.spec_info.hidden_states.ndim == 2
            and src.spec_info.hidden_states.dtype == torch.bfloat16
            and src.positions.dtype in (torch.int32, torch.int64)
            and src.out_cache_loc.dtype in (torch.int32, torch.int64)
            and src.extend_seq_lens.dtype in (torch.int32, torch.int64)
            and hasattr(torch.ops.sgl_kernel, "qwen4_bucket_inputs")
        ):
            layout = src._qwen4_layout
            h = src.spec_info.hidden_states
            owner = getattr(src.spec_info, "hidden_storage", None)
            # Only the original valid prefix may use this zero-filled owner.
            prepared = (
                owner is not None and owner.shape == (rows, h.shape[1])
                and h.is_contiguous() and owner.data_ptr() == h.data_ptr()
            )
            pack = (torch.ops.sgl_kernel.qwen4_bucket_prepared if prepared
                    else torch.ops.sgl_kernel.qwen4_bucket_inputs)
            (
                x.input_ids,
                x.positions,
                x.out_cache_loc,
                x.spec_info.hidden_states,
                rope,
                req,
                prefix,
                qsl,
                x.extend_seq_lens,
            ) = pack(
                [
                    src.input_ids.to(torch.int64), src.positions, src.out_cache_loc,
                    owner if prepared else h, layout["rope"], layout["req"],
                    layout["prefix"], layout["qsl"], src.extend_seq_lens,
                ],
                rows, count, lens,
            )
            x.extend_seq_lens_cpu = lens + [0] * (count - b)
            x._qwen4_layout = dict(
                qsl=qsl, req=req, prefix=prefix, rope=rope, verify=False, checkpoint_offset=0,
            )
            return x
        x.input_ids = padded(src.input_ids.to(torch.int64), rows)
        x.positions = padded(src.positions, rows)
        x.out_cache_loc = padded(src.out_cache_loc, rows, -1)
        x.spec_info.hidden_states = padded(src.spec_info.hidden_states, rows)
        src_layout = src._qwen4_layout
        req = src_layout["req"]
        prefix = src_layout["prefix"]
        rope = padded(src_layout["rope"], rows)
        assert req.numel() == b and prefix.numel() == b
    lengths = lens + [0] * (count - b)
    x.extend_seq_lens = src.extend_seq_lens.new_tensor(lengths)
    x.extend_seq_lens_cpu = lengths
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    if not synthetic:
        assert offsets[: b + 1] == src._qwen4_layout["qsl"].tolist()
    # Include one inactive sequence for any trailing rows, even for full buckets.
    # qsl[-2] is the exact number of KV writes. Prefix -1 suppresses pending state.
    offsets.append(rows)
    qsl = torch.tensor(offsets, dtype=torch.int32)
    x._qwen4_layout = dict(
        qsl=qsl,
        req=padded(req, len(offsets) - 1),
        prefix=padded(prefix, len(offsets) - 1, -1),
        rope=rope,
        verify=False,
        checkpoint_offset=0,
    )
    return x


_BUCKET28 = None
if (native_path() and os.getenv("SGLANG_KUNPENG_QWEN4_BUCKET") == "1"
        and os.getenv("SGLANG_KUNPENG_QWEN4_CPU_FUSED") == "1"):
    _BUCKET28 = torch.ops.qwen4_draft_bucket.pack


def _pack28(src, b, capacities):
    spec = src.spec_info
    lens = src.extend_seq_lens_cpu
    if (not getattr(spec, "owns_accepted_counts", False) or not isinstance(lens, list)
            or not 1 <= b <= 8 or len(lens) != b or not all(1 <= n <= 4 for n in lens)
            or src.mm_input_embeds is not None or src.input_embeds is not None
            or getattr(spec, "select_index", None) is not None
            or getattr(src, "_qwen4_draft_step", -1) != -1
            or src.seq_lens is None or src.extend_start_loc is None):
        return None
    rows = next((v for v in capacities if v >= sum(lens)), None)
    if rows is None:
        return None
    h = spec.hidden_states
    owner = getattr(spec, "hidden_storage", None)
    axes = getattr(src, "mrope_positions", None)
    packed = _BUCKET28(
        [src.input_ids, src.positions, src.out_cache_loc, h, src.seq_lens, src.extend_start_loc,
         src.req_pool_indices, src.extend_seq_lens, h if owner is None else owner,
         src.positions if axes is None else axes],
        rows, 8, lens,
    )
    if not packed:
        return None
    x = copy.copy(src)
    x.spec_info = copy.copy(spec)
    x.batch_size, x._warm_bucket, x._warm_capture_only, x.extend_num_tokens = 8, True, False, rows
    (x.input_ids, x.positions, x.out_cache_loc, x.spec_info.hidden_states,
     rope, req, prefix, qsl, x.extend_seq_lens) = packed
    x.extend_seq_lens_cpu = lens + [0] * (8 - b)
    x._qwen4_layout = dict(qsl=qsl, req=req, prefix=prefix, rope=rope,
                           verify=False, checkpoint_offset=0)
    return x


class DraftBuckets:
    """Keep only the menu on the runner. Graph storage belongs to its normal LRU."""

    @classmethod
    def from_args(cls, args):
        rows = parse_buckets(
            os.getenv("SGLANG_KUNPENG_QWEN_DRAFT_EXTEND_BUCKETS", ""),
            args.max_running_requests,
            args.speculative_num_steps,
            args.speculative_eagle_topk,
        )
        if not rows:
            return None
        if args.speculative_num_draft_tokens != 4 or not args.disable_overlap_schedule:
            raise ValueError("Draft buckets require four verification rows and no overlap")
        return cls(rows)

    def __init__(self, capacities):
        self.capacities = capacities
        self.warmed = False

    def forward(self, runner, fb, hbw, kwargs):
        model = runner.model_runner.model
        if (_BUCKET28 is not None and self.warmed and getattr(model, "layout_on_bind", False)
                and type(model).__name__ == "Qwen4ExpForCausalLMMTP"
                and fb.forward_mode.name == "DRAFT_EXTEND"):
            x = _pack28(fb, fb.batch_size, self.capacities)
            if x is not None:
                runner._graph_bindings = None
                ins = model.get_kunpeng_graph_inputs(x)
                logits, hidden = runner._graph_forward(x, ins, "DRAFT_EXTEND", use_hbw=hbw, **kwargs)
                assert hidden.shape[0] == logits.shape[0] == 8
                return logits[:fb.batch_size], hidden[:fb.batch_size]
        model.prepare_forward_batch(fb)
        runner._graph_bindings = None
        b = fb.batch_size
        real = fb.extend_seq_lens.tolist()
        if len(real) != b or not 1 <= b <= 8 or not all(1 <= n <= 4 for n in real):
            raise ValueError("Unexpected Qwen4 draft-extend batch or acceptance length")

        def call(lens, dry):
            x = assemble(fb, lens, dry, self.capacities)
            ins = model.get_kunpeng_graph_inputs(x)
            return runner._graph_forward(x, ins, "DRAFT_EXTEND", use_hbw=hbw, **kwargs)

        if not self.warmed:
            for rows in self.capacities:
                groups, tail = divmod(rows, 4)
                call([4] * groups + ([tail] if tail else []), True)
            self.warmed = True
        logits, hidden = call(real, False)
        assert hidden.shape[0] == logits.shape[0] == 8
        return logits[:b], hidden[:b]
