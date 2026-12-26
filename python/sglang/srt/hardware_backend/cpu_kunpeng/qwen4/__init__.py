"""Kunpeng Qwen4 text inference primitives and shared KV views."""


def reduce_chunk(x, fb):
    from sglang.srt.graph import ops
    from sglang.srt.hardware_backend.cpu_kunpeng.qwen.backend import allreduce
    left, span = getattr(fb, "_q4_reduction_origin", (0, 0))
    if not left or x.size(0) != fb.input_ids.numel():
        allreduce(x)
        return x
    # Only the communication tensor is extended. Cached rows never enter a layer.
    n, width = x.shape
    count = min(span - left, n)
    # A midpoint cache hit must reproduce the cold collective's row
    # offset AND size. E.g. 2048 + a 1024-row tail was reduced as 3072,
    # whereas the cold graph used 4096. Only the transport is padded.
    from ..attention.kunpeng_hybrid_backend import padded_tokens

    rows = padded_tokens(left + count, cap=span)
    tmp = ops.alloc_buffer(rows * width, dtype=x.dtype).view(rows, width)
    ops.zero_(tmp[:left])
    if rows > left + count:
        ops.zero_(tmp[left + count:])
    active = tmp[left:left + count]
    ops.copy_kunpeng(active, x[:count])
    allreduce(tmp)
    if count == n:
        return active
    ops.copy_kunpeng(x[:count], active)
    allreduce(x[count:])
    return x


def reduction_key(fb, chunk_size):
    import os
    if (os.getenv("QWEN_PREFIX_CACHE") == "1" and fb.forward_mode.name == "EXTEND"
            and fb.batch_size == 1):
        starts = fb.extend_prefix_lens_cpu
        offset = int(starts[0]) % chunk_size if starts is not None and len(starts) else 0
        fb._q4_reduction_origin = (offset, chunk_size)
        return (offset,)
    return ()


def prepare_text_positions(self, model_runner, batch):
    import torch
    batch_size = self.seq_lens.shape[0]
    device = model_runner.device
    mm_inputs = batch.multimodal_inputs
    # Text-only speculation has zero offset on all three axes.
    # Retain the independent int64 contiguous snapshot used before replay.
    if (str(device) == "cpu" and mm_inputs is not None
            and len(mm_inputs) == batch_size and all(x is None for x in mm_inputs)
            and getattr(getattr(model_runner.model_config, "hf_text_config", None),
                        "model_type", None) == "qwen4_exp_text"):
        import os
        pos = batch.spec_info.positions
        if (os.getenv("SGLANG_KUNPENG_QWEN4_META") == "1"
                and pos.device.type == "cpu" and pos.dtype in (torch.int64, torch.int32)
                and pos.ndim == 1 and pos.numel() and batch_size
                and ((batch.forward_mode.is_draft_extend() and len(batch.extend_lens)==batch_size
                      and sum(batch.extend_lens) == pos.numel())
                     or (not batch.forward_mode.is_draft_extend() and pos.numel() % batch_size == 0))):
            if (os.environ.get("SGLANG_KUNPENG_QWEN4_CPU_FUSED") == "1"
                    and pos.layout == torch.strided and not pos.is_neg()):
                self.mrope_positions = torch.ops.sgl_kernel.qwen4_text_axes(pos)
            elif os.environ.get("SGLANG_KUNPENG_QWEN4_CPU_META") == "1":
                # Take an independent snapshot. Draft increments positions in place.
                self.mrope_positions = pos.new_empty((3, pos.numel()), dtype=torch.int64)
                self.mrope_positions.copy_(pos)
            else:
                self.mrope_positions = pos.to(torch.int64).unsqueeze(0).repeat(3, 1)
            return True
    return False


def bind_graph_args(graph):
    """Bind only dispatchers that write through their inputs without replacing them."""
    import os

    if os.getenv("SGLANG_KUNPENG_QWEN4") == "1" and os.getenv("SGLANG_KUNPENG_QWEN4_BIND") == "2":
        graph.bind_stable_args([
            "alloc_buffer",
            "bf16_gemm_pack_kunpeng",
            "bf16_packed_gemm_kunpeng",
            "s8_s8_gemm_bf16_dq_kunpeng",
            "igemm_fusedmoe_gateup_kunpeng",
            "igemm_fusedmoe_down_kunpeng",
            "moe_silu_mul_quant_kunpeng",
            "quant_kunpeng",
            "silu_mul_quant_kunpeng",
            "qwen4_small_output_gemm",
            "qwen4_moe_route",
            "qwen4_moe_reduce",
            "qwen4_moe_shared_add",
            "qwen4_hc_norm",
            "qwen4_hc_combine",
            "qwen4_hc_prepare_gate",
            "qwen4_hc_combine_prepared",
            "qwen4_verify_norm",
            "qwen4_ssq_sum",
            "qwen_gdn_projection_split_flat",
            "qwen_conv_verify",
            "qwen_gdn_verify",
            "q4_hc3_mix",
            "q4_ba",
            "q4_gdn_post",
            "q4_gout",
            "q4_router",
            "q4_moe_sigmoid",
            "q4_ssq",
            "q4_norm_inputs",
            "qwen_conv_verify_roll",
            "qwen_gdn_verify_slab",
        ])
