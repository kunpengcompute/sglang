# Copyright 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import torch

from sglang.srt.graph import register_op
from sglang.srt.environ import envs

MEMORY_ALIGNMENT = envs.SGLANG_KUNPENG_MEMORY_ALIGNMENT.get()


def _setup_fused_add_rmsnorm_kunpeng():
    def shape_infer(act, residual, weight, eps):
        return [list(residual.shape)]

    def eager_fn(act, residual, weight, eps):
        out = torch.empty(residual.shape, dtype=residual.dtype)
        torch.ops.sgl_kernel.fused_add_rmsnorm_kunpeng(
            act, residual, weight, eps, out)
        return out

    register_op('fused_add_rmsnorm_kunpeng', shape_infer, eager_fn)


def _setup_fused_add_rmsnorm_quant_kunpeng():
    # fused add + rmsnorm + per-token int8 quantize in a single kernel.
    # act is the all-reduced hidden states, residual is the layer residual.
    # Returns (out_int8, scale, residual_out); out_int8/scale feed the
    # subsequent int8 GEMM directly, skipping a separate quant_kunpeng pass.
    def shape_infer(act, residual, weight, eps):
        return [(list(residual.shape), torch.int8),
                ((residual.shape[0],), torch.float32)]

    def eager_fn(act, residual, weight, eps):
        outs = torch.empty(residual.shape, dtype=torch.int8)
        scales = torch.empty(residual.shape[0], dtype=torch.float32)
        torch.ops.sgl_kernel.fused_add_rmsnorm_quant_kunpeng(
            act, residual, weight, eps, outs, scales)
        return outs, scales

    register_op('fused_add_rmsnorm_quant_kunpeng', shape_infer, eager_fn)


def _setup_rmsnorm_kunpeng():
    def shape_infer(acts, weights, eps):
        return [(acts.shape, acts.dtype)]

    def eager_fn(acts, weights, eps):
        out = torch.empty(acts.shape, dtype=acts.dtype)
        torch.ops.sgl_kernel.rmsnorm_kunpeng(acts, weights, eps, out)
        return out

    register_op('rmsnorm_kunpeng', shape_infer, eager_fn)


def _setup_rmsnorm_quant_kunpeng():
    def shape_infer(acts, weights, eps):
        return [(list(acts.shape), torch.int8),
                ((acts.shape[0],), torch.float32)]

    def eager_fn(acts, weights, eps):
        outs = torch.empty(acts.shape, dtype=torch.int8)
        scales = torch.empty(acts.shape[0], dtype=torch.float32)
        torch.ops.sgl_kernel.rmsnorm_quant_kunpeng(
            acts, weights, eps, outs, scales)
        return outs, scales

    register_op('rmsnorm_quant_kunpeng', shape_infer, eager_fn)


def _setup_quant_kunpeng():
    def shape_infer(input):
        return [(list(input.shape), torch.int8),
                ((input.shape[0],), torch.float32)]

    def eager_fn(input):
        out = torch.empty(input.shape, dtype=torch.int8)
        scale = torch.empty(input.shape[0], dtype=torch.float32)
        torch.ops.sgl_kernel.quant_kunpeng(input, out, scale)
        return out, scale

    register_op('quant_kunpeng', shape_infer, eager_fn)


def _setup_quant_inplace_kunpeng():
    def shape_infer(input, out, scale):
        return []

    def eager_fn(input, out, scale):
        torch.ops.sgl_kernel.quant_kunpeng(input, out, scale)
        return None

    register_op('quant_inplace_kunpeng', shape_infer, eager_fn)


def _setup_batched_gemm_pack_allthreads_kunpeng():
    def shape_infer(input):
        return [(input.shape, input.dtype)]

    def eager_fn(input):
        out = torch.empty(input.shape, dtype=input.dtype)
        torch.ops.sgl_kernel.batched_gemm_pack_allthreads_kunpeng(input, out)
        return out

    register_op('batched_gemm_pack_allthreads_kunpeng', shape_infer, eager_fn)


def _setup_batched_gemm_woqs8_allthreads_kunpeng():
    def shape_infer(act, weight, rscale, cscale):
        bs = act.shape[0]
        m = act.shape[1]
        n = weight.shape[1]
        return [((bs, m, n), act.dtype)]

    def eager_fn(act, weight, rscale, cscale):
        bs = act.shape[0]
        m = act.shape[1]
        n = weight.shape[1]
        out = torch.empty((bs, m, n), dtype=act.dtype)
        torch.ops.sgl_kernel.batched_gemm_woqs8_allthreads_kunpeng(
            act, weight, rscale, cscale, out)
        return out

    register_op('batched_gemm_woqs8_allthreads_kunpeng', shape_infer, eager_fn)


def _setup_batched_gemm_woqs8_allthreads_inplace_kunpeng():
    def shape_infer(act, weight, rscale, cscale, out):
        return []

    def eager_fn(act, weight, rscale, cscale, out):
        torch.ops.sgl_kernel.batched_gemm_woqs8_allthreads_kunpeng(
            act, weight, rscale, cscale, out)
        return None

    register_op('batched_gemm_woqs8_allthreads_inplace_kunpeng', shape_infer, eager_fn)


def _setup_rope_kunpeng():
    def shape_infer(positions, q, k, cos_sin_cache):
        return [(q.shape, q.dtype), (k.shape, k.dtype)]

    def eager_fn(positions, q, k, cos_sin_cache):
        q_out = torch.empty(q.shape, dtype=q.dtype)
        k_out = torch.empty(k.shape, dtype=k.dtype)
        torch.ops.sgl_kernel.rope_kunpeng(
            positions, q, k, q_out, k_out, cos_sin_cache)
        return q_out, k_out

    register_op('rope_kunpeng', shape_infer, eager_fn)


def _setup_rope_inplace_kunpeng():
    def shape_infer(position_ids, q, k, q_out, k_out, cos_sin_cache):
        return []

    def eager_fn(position_ids, q, k, q_out, k_out, cos_sin_cache):
        torch.ops.sgl_kernel.rope_kunpeng(
            position_ids, q, k, q_out, k_out, cos_sin_cache)
        return None

    register_op('rope_inplace_kunpeng', shape_infer, eager_fn)


def _setup_s8_gemm_pack_kunpeng():
    def shape_infer(input, split_r, split_c):
        return [(input.shape, input.dtype)]

    def eager_fn(input, split_r, split_c):
        out = torch.empty(input.shape, dtype=input.dtype)
        torch.ops.sgl_kernel.s8_gemm_pack_kunpeng(
            input, out, split_r, split_c)
        return out

    register_op('s8_gemm_pack_kunpeng', shape_infer, eager_fn)


def _setup_alloc_buffer():
    def shape_infer(numel, dtype=torch.uint8, alignment=0):
        return [((numel,), dtype, alignment)]

    def eager_fn(numel, dtype=torch.uint8, alignment=0):
        if alignment > 0:
            from sglang.srt.graph.ops import _alloc_aligned
            return _alloc_aligned((numel,), dtype, alignment)
        return torch.empty(numel, dtype=dtype)

    register_op('alloc_buffer', shape_infer, eager_fn)


def _setup_zero_():
    def shape_infer(t):
        return []

    def eager_fn(t):
        t.zero_()
        return None

    register_op('zero_', shape_infer, eager_fn)


def _setup_last_tokens():
    def shape_infer(hidden_states, extend_seq_lens):
        return [((extend_seq_lens.shape[0], hidden_states.shape[1]),
                 hidden_states.dtype)]

    def eager_fn(hidden_states, extend_seq_lens):
        last_index = torch.cumsum(extend_seq_lens, dim=0) - 1
        return hidden_states[last_index]

    register_op('last_tokens', shape_infer, eager_fn)


def _setup_s8_s8_packed_gemm_bf16_dq_kunpeng():
    def shape_infer(input, weight, weight_scale, scale, workspace,
                    tile_m, tile_n, tile_k):
        M = input.shape[0]
        N = weight.shape[0]
        return [((M, N), torch.bfloat16)]

    def eager_fn(input, weight, weight_scale, scale, workspace,
                 tile_m, tile_n, tile_k):
        M = input.shape[0]
        N = weight.shape[0]
        output = torch.empty((M, N), dtype=torch.bfloat16)
        torch.ops.sgl_kernel.s8_s8_packed_gemm_bf16_dq_kunpeng(
            input, weight, weight_scale, scale,
            output, workspace, tile_m, tile_n, tile_k)
        return output

    register_op('s8_s8_packed_gemm_bf16_dq_kunpeng', shape_infer, eager_fn)


def _setup_s8_s8_gemm_bf16_dq_kunpeng():
    # s8 GEMM with on-the-fly packing of the left (activation) matrix.
    # act is row-major int8; input_ptr is a [m, k] int8 scratch the kernel
    # packs into internally; weight is still pre-packed. Returns [m, n] bf16.
    def shape_infer(act, input_ptr, weight, act_scale, weight_scale, workspace,
                    tile_m, tile_n, tile_k):
        M = act.shape[0]
        N = weight.shape[0]
        return [((M, N), torch.bfloat16)]

    def eager_fn(act, input_ptr, weight, act_scale, weight_scale, workspace,
                 tile_m, tile_n, tile_k):
        M = act.shape[0]
        N = weight.shape[0]
        output = torch.empty((M, N), dtype=torch.bfloat16)
        torch.ops.sgl_kernel.s8_s8_gemm_bf16_dq_kunpeng(
            act, input_ptr, weight, act_scale, weight_scale,
            output, workspace, int(tile_m), int(tile_n), int(tile_k))
        return output

    register_op('s8_s8_gemm_bf16_dq_kunpeng', shape_infer, eager_fn)


def _setup_bf16_gemm_pack_kunpeng():
    def shape_infer(input, split_r, split_c):
        return [(input.shape, input.dtype)]

    def eager_fn(input, split_r, split_c):
        out = torch.empty(input.shape, dtype=input.dtype)
        torch.ops.sgl_kernel.bf16_gemm_pack_kunpeng(input, out, split_r, split_c)
        return out

    register_op('bf16_gemm_pack_kunpeng', shape_infer, eager_fn)


def _setup_bf16_packed_gemm_kunpeng():
    def shape_infer(input, weight, workspace, num_threads):
        M = input.shape[0]
        N = weight.shape[0]
        return [((M, N), input.dtype, MEMORY_ALIGNMENT)]

    def eager_fn(input, weight, workspace, num_threads):
        M = input.shape[0]
        N = weight.shape[0]
        output = torch.empty((M, N), dtype=input.dtype)
        torch.ops.sgl_kernel.bf16_packed_gemm_kunpeng(
            input, weight, output, workspace, num_threads)
        return output

    register_op('bf16_packed_gemm_kunpeng', shape_infer, eager_fn)


def _setup_bf16_small_output_gemm_kunpeng():
    def shape_infer(input, weight):
        assert input.dtype == weight.dtype == torch.bfloat16
        assert input.device.type == weight.device.type == "cpu"
        assert input.ndim == weight.ndim == 2
        assert input.is_contiguous() and weight.is_contiguous()
        assert 1 <= input.shape[0] <= 32 and input.shape[1] == 5120
        assert tuple(weight.shape) == (6, 5120)
        return [((input.shape[0], weight.shape[0]), input.dtype)]

    def eager_fn(input, weight):
        output = torch.empty((input.shape[0], weight.shape[0]), dtype=input.dtype)
        torch.ops.sgl_kernel.bf16_small_output_gemm_kunpeng(input, weight, output)
        return output

    register_op("bf16_small_output_gemm_kunpeng", shape_infer, eager_fn)


def _setup_bf16_small_output_gemm_workspace_kunpeng():
    def shape_infer(input, weight, workspace):
        assert input.dtype == weight.dtype == workspace.dtype == torch.bfloat16
        assert input.device.type == weight.device.type == workspace.device.type == "cpu"
        assert input.ndim == weight.ndim == 2 and workspace.ndim == 1
        assert (
            input.is_contiguous()
            and weight.is_contiguous()
            and workspace.is_contiguous()
        )
        assert 1 <= input.shape[0] <= 4096 and input.shape[1] == 5120
        assert tuple(weight.shape) == (6, 5120)
        assert workspace.numel() >= input.shape[0] * 32
        return [((input.shape[0], 6), input.dtype)]

    def eager_fn(input, weight, workspace):
        output = torch.empty((input.shape[0], 6), dtype=input.dtype)
        torch.ops.sgl_kernel.bf16_small_output_gemm_kunpeng.workspace(
            input, weight, workspace, output
        )
        return output

    register_op("bf16_small_output_gemm_workspace_kunpeng", shape_infer, eager_fn)


def _setup_bf16_packed_gemm_f32_kunpeng():
    # fp32-output split-K GEMM: bf16 inputs, fp32 partials + fp32 store.
    # Used by the MoE gate so router logits skip the two bf16 rounding
    # points of the K-split path (per-block partial and final output).
    def shape_infer(input, weight, workspace, num_threads):
        M = input.shape[0]
        N = weight.shape[0]
        return [((M, N), torch.float32, MEMORY_ALIGNMENT)]

    def eager_fn(input, weight, workspace, num_threads):
        M = input.shape[0]
        N = weight.shape[0]
        output = torch.empty((M, N), dtype=torch.float32)
        torch.ops.sgl_kernel.bf16_packed_gemm_f32_kunpeng(
            input, weight, output, workspace, num_threads)
        return output

    register_op('bf16_packed_gemm_f32_kunpeng', shape_infer, eager_fn)


def _setup_grouped_topk_kunpeng():
    def shape_infer(router_logits, bias, topk, num_expert_group, topk_group,
                    renormalize, scoring_func_sigmoid, moe_balance, v2,
                    num_fused_shared_experts, routed_scaling_factor):
        bs = router_logits.shape[0]
        return [((bs, topk), torch.float32), ((bs, topk), torch.int16)]

    def eager_fn(router_logits, bias, topk, num_expert_group, topk_group,
                 renormalize, scoring_func_sigmoid, moe_balance, v2,
                 num_fused_shared_experts, routed_scaling_factor):
        bs = router_logits.shape[0]
        tw = torch.empty((bs, topk), dtype=torch.float32)
        ti = torch.empty((bs, topk), dtype=torch.int16)
        torch.ops.sgl_kernel.grouped_topk_kunpeng(
            router_logits, tw, ti,
            topk, num_expert_group, topk_group,
            bias=bias, experts_offset=None,
            renormalize=bool(renormalize),
            scoring_func_sigmoid=bool(scoring_func_sigmoid),
            moe_balance=bool(moe_balance), v2=v2,
            num_fused_shared_experts=int(num_fused_shared_experts),
            routed_scaling_factor=float(routed_scaling_factor))
        return tw, ti

    register_op('grouped_topk_kunpeng', shape_infer, eager_fn)


def _setup_grouped_topk_inplace_kunpeng():
    def shape_infer(router_logits, token_weights_out, token_ids_out, bias,
                    topk, num_expert_group, topk_group,
                    renormalize, scoring_func_sigmoid, moe_balance, v2,
                    num_fused_shared_experts, routed_scaling_factor):
        return []

    def eager_fn(router_logits, token_weights_out, token_ids_out, bias,
                 topk, num_expert_group, topk_group,
                 renormalize, scoring_func_sigmoid, moe_balance, v2,
                 num_fused_shared_experts, routed_scaling_factor):
        torch.ops.sgl_kernel.grouped_topk_kunpeng(
            router_logits, token_weights_out, token_ids_out,
            topk, num_expert_group, topk_group,
            bias=bias, experts_offset=None,
            renormalize=bool(renormalize),
            scoring_func_sigmoid=bool(scoring_func_sigmoid),
            moe_balance=bool(moe_balance), v2=v2,
            num_fused_shared_experts=int(num_fused_shared_experts),
            routed_scaling_factor=float(routed_scaling_factor))
        return None

    register_op('grouped_topk_inplace_kunpeng', shape_infer, eager_fn)


def _setup_load_balance_padded_tokens_kunpeng():
    def shape_infer(topk_ids, topk_weights, num_token_non_padded, num_experts, topk, force_balance, expert_offset,
                    slice_offset):
        return []

    def eager_fn(topk_ids, topk_weights, num_token_non_padded, num_experts, topk, force_balance, expert_offset,
                 slice_offset):
        torch.ops.sgl_kernel.load_balance_padded_tokens_kunpeng(
            topk_ids, topk_weights, num_token_non_padded, num_experts, topk,
            bool(force_balance), int(expert_offset), int(slice_offset))
        return None

    register_op('load_balance_padded_tokens_kunpeng', shape_infer, eager_fn)


def _setup_remap_topk_ids_to_rank_slot_kunpeng():

    def shape_infer(
        topk_ids, full_buf, dispatch_map, num_physical_experts, ep_size, moe_tp_size
    ):
        return []

    def eager_fn(
        topk_ids, full_buf, dispatch_map, num_physical_experts, ep_size, moe_tp_size
    ):
        torch.ops.sgl_kernel.remap_topk_ids_to_rank_slot_kunpeng(
            topk_ids,
            full_buf,
            dispatch_map,
            int(num_physical_experts),
            int(ep_size),
            int(moe_tp_size),
        )
        return None

    register_op('remap_topk_ids_to_rank_slot_kunpeng', shape_infer, eager_fn)


def _setup_remap_topk_ids_to_rank_slot_dynamic_kunpeng():
    def shape_infer(topk_ids, full_buf, all_physical_map, num_valid, counter_buf, mode,
                    num_physical_experts, ep_size):
        return []

    def eager_fn(topk_ids, full_buf, all_physical_map, num_valid, counter_buf, mode,
                 num_physical_experts, ep_size):
        torch.ops.sgl_kernel.remap_topk_ids_to_rank_slot_dynamic_kunpeng(
            topk_ids, full_buf, all_physical_map, num_valid, counter_buf,
            int(mode), int(num_physical_experts), int(ep_size))
        return None

    register_op('remap_topk_ids_to_rank_slot_dynamic_kunpeng', shape_infer, eager_fn)


def _setup_multinomial_kunpeng():
    def shape_infer(probs, num_samples, replacement):
        batch = probs.shape[0]
        return [((batch, num_samples), torch.int64)]

    def eager_fn(probs, num_samples, replacement):
        batch = probs.shape[0]
        out = torch.empty((batch, num_samples), dtype=torch.int64)
        torch.ops.sgl_kernel.multinomial_kunpeng(
            probs, out, int(num_samples), bool(replacement))
        return out

    register_op('multinomial_kunpeng', shape_infer, eager_fn)


def _setup_shm_batched_allgather_kunpeng():
    def shape_infer(input, comm_size):
        out_shape = list(input.shape)
        out_shape[-1] *= comm_size
        return [(out_shape, input.dtype)]

    def eager_fn(input, comm_size):
        out_shape = list(input.shape)
        out_shape[-1] *= comm_size
        output = torch.empty(out_shape, dtype=input.dtype)
        torch.ops.sgl_kernel.shm_batched_allgather_kunpeng(
            input, output, comm_size)
        return output

    register_op('shm_batched_allgather_kunpeng', shape_infer, eager_fn,
                shm_fn=lambda input, output, comm_size: [input, output])


def _setup_shm_dual_allgather_kunpeng():
    def shape_infer(src0, dst0, src1, dst1):
        return []  # in-place on dst0, dst1

    def eager_fn(src0, dst0, src1, dst1):
        torch.ops.sgl_kernel.shm_dual_allgather_kunpeng(
            src0, dst0, src1, dst1)
        return None

    register_op('shm_dual_allgather_kunpeng', shape_infer, eager_fn)


def _setup_shm_allgather_kunpeng():
    def shape_infer(input, output):
        return []  # in-place on output

    def eager_fn(input, output):
        torch.ops.sgl_kernel.shm_allgather_kunpeng(input, output)
        return None

    # shm_fn marks BOTH input and output: capture upgrades both storages to
    # SHM, so replay gathers directly between peer buffers.
    register_op('shm_allgather_kunpeng', shape_infer, eager_fn,
                shm_fn=lambda input, output: [input, output])


def _setup_shm_mla_q_alltoall_kunpeng():
    def shape_infer(q, tp_size):
        B, Nl, D = q.shape
        Btp, Nh = B // tp_size, Nl * tp_size
        return [((Btp, Nh, D), q.dtype)]

    def eager_fn(q, tp_size):
        B, Nl, D = q.shape
        output = torch.empty((B // tp_size, Nl * tp_size, D),
                             dtype=q.dtype, device=q.device)
        torch.ops.sgl_kernel.shm_mla_q_alltoall_kunpeng(q, output)
        return output

    # Only the input is marked SHM: alltoall has no copy-out (the kernel writes
    # the output directly), so the no-copy path only needs the input in SHM.
    register_op('shm_mla_q_alltoall_kunpeng', shape_infer, eager_fn,
                shm_fn=lambda q, output, tp_size: [q])


def _setup_shm_mla_o_alltoall_kunpeng():
    def shape_infer(o, tp_size):
        Btp, Nh, D = o.shape
        B, Nl = Btp * tp_size, Nh // tp_size
        return [((B, Nl, D), o.dtype)]

    def eager_fn(o, tp_size):
        Btp, Nh, D = o.shape
        output = torch.empty((Btp * tp_size, Nh // tp_size, D),
                             dtype=o.dtype, device=o.device)
        torch.ops.sgl_kernel.shm_mla_o_alltoall_kunpeng(o, output)
        return output

    # Only the input is marked SHM: alltoall has no copy-out (the kernel writes
    # the output directly), so the no-copy path only needs the input in SHM.
    register_op('shm_mla_o_alltoall_kunpeng', shape_infer, eager_fn,
                shm_fn=lambda o, output, tp_size: [o])


def _setup_shm_allreduce_kunpeng():
    def shape_infer(input):
        return []

    def eager_fn(input):
        torch.ops.sgl_kernel.shm_allreduce_kunpeng(input)
        return None

    register_op('shm_allreduce_kunpeng', shape_infer, eager_fn,
                shm_fn=lambda input: [input])


def _setup_shm_rdma_allreduce_kunpeng():
    def shape_infer(input):
        return []

    def eager_fn(input):
        torch.ops.sgl_kernel.shm_rdma_allreduce_kunpeng(input)
        return None

    register_op('shm_rdma_allreduce_kunpeng', shape_infer, eager_fn,
                shm_fn=lambda input: [input])


def _setup_shm_fence_kunpeng():
    def shape_infer(attn_tp_size):
        return []

    def eager_fn(attn_tp_size):
        torch.ops.sgl_kernel.shm_fence_kunpeng(attn_tp_size)
        return None

    register_op('shm_fence_kunpeng', shape_infer, eager_fn)


def _setup_shm_index_k_gather_kunpeng():
    def shape_infer(shard, dst, run_num, owners, src_offsets, dst_offsets,
                    run_blocks, block_bytes, phase, group_rank, group_size):
        return []

    def eager_fn(shard, dst, run_num, owners, src_offsets, dst_offsets,
                 run_blocks, block_bytes, phase, group_rank, group_size):
        torch.ops.sgl_kernel.shm_index_k_gather_kunpeng(
            shard, dst, run_num, owners, src_offsets, dst_offsets,
            run_blocks, block_bytes, phase, group_rank, group_size)
        return None

    register_op('shm_index_k_gather_kunpeng', shape_infer, eager_fn)


def _setup_shm_reduce_scatter_kunpeng():
    def shape_infer(input):
        return []

    def eager_fn(input):
        torch.ops.sgl_kernel.shm_reduce_scatter_kunpeng(input)
        return None

    # In-place op: capture must upgrade the input to SHM so the kernel takes
    # the in-place zero-alloc path. With a non-SHM input the C++ eager branch
    # lazily carves a send buffer from the pool, which OOMs during capture:
    # graph storages already claimed the pool by then.
    register_op('shm_reduce_scatter_kunpeng', shape_infer, eager_fn,
                shm_fn=lambda input: [input])


def _setup_bmm_kunpeng():
    def shape_infer(input, weight):
        B, M, K = input.shape
        N = weight.shape[1]
        return [((B, M, N), input.dtype)]

    def eager_fn(input, weight):
        B, M, K = input.shape
        N = weight.shape[1]
        out = torch.empty((B, M, N), dtype=input.dtype, device=input.device)
        torch.ops.sgl_kernel.bmm_kunpeng(input, weight, out)
        return out

    register_op('bmm_kunpeng', shape_infer, eager_fn)


def _setup_embedding_kunpeng():
    def shape_infer(indices, weight, org_vocab_start, org_vocab_end,
                    num_org_vocab_padding, added_vocab_start, added_vocab_end):
        num_tokens = indices.numel()
        hidden_dim = weight.shape[1]
        return [((num_tokens, hidden_dim), weight.dtype)]

    def eager_fn(indices, weight, org_vocab_start, org_vocab_end,
                 num_org_vocab_padding, added_vocab_start, added_vocab_end):
        num_tokens = indices.numel()
        hidden_dim = weight.shape[1]
        output = torch.empty((num_tokens, hidden_dim), dtype=weight.dtype)
        torch.ops.sgl_kernel.embedding_kunpeng(
            indices, weight, output,
            org_vocab_start, org_vocab_end,
            num_org_vocab_padding, added_vocab_start, added_vocab_end)
        return output

    register_op('embedding_kunpeng', shape_infer, eager_fn)


def _setup_silu_mul_quant_kunpeng():
    def shape_infer(gateup):
        M = gateup.shape[0]
        inter_dim = gateup.shape[-1] // 2
        return [((M, inter_dim), torch.int8),
                ((M, 1), torch.float32)]

    def eager_fn(gateup):
        M = gateup.shape[0]
        inter_dim = gateup.shape[-1] // 2
        outs = torch.empty((M, inter_dim), dtype=torch.int8)
        scales = torch.empty((M, 1), dtype=torch.float32)
        torch.ops.sgl_kernel.silu_mul_quant_kunpeng(gateup, outs, scales)
        return outs, scales

    register_op('silu_mul_quant_kunpeng', shape_infer, eager_fn)


def _setup_moe_silu_mul_quant_kunpeng():
    def shape_infer(gateup, outs, scales, experts_offset):
        return []

    def eager_fn(gateup, outs, scales, experts_offset):
        recv_tokens = int(experts_offset[-1].item())
        torch.ops.sgl_kernel.silu_mul_quant_kunpeng(
            gateup[:recv_tokens], outs[:recv_tokens], scales[:recv_tokens])
        return None

    register_op('moe_silu_mul_quant_kunpeng', shape_infer, eager_fn)


def _setup_moe_dispatch_send_kunpeng():
    def shape_infer(x, topk_idx, num_experts, num_max_dispatch_tokens_per_rank,
                    parallel_policy, num_tokens, batch_id):
        return []

    def eager_fn(x, topk_idx, num_experts, num_max_dispatch_tokens_per_rank,
                 parallel_policy, num_tokens, batch_id):
        torch.ops.sgl_kernel.moe_dispatch_send_kunpeng(
            x, topk_idx, num_experts, num_max_dispatch_tokens_per_rank,
            parallel_policy, num_tokens, batch_id)
        return None

    register_op('moe_dispatch_send_kunpeng', shape_infer, eager_fn)


def _setup_moe_dispatch_recv_kunpeng():
    def shape_infer(batch_id):
        return []

    def eager_fn(batch_id):
        torch.ops.sgl_kernel.moe_dispatch_recv_kunpeng(batch_id)
        return None

    register_op('moe_dispatch_recv_kunpeng', shape_infer, eager_fn)


def _setup_moe_combine_send_kunpeng():
    def shape_infer(x, count, src_info, src_info_bak, num_max_dispatch_tokens_per_rank,
                    num_experts, hidden, parallel_sizes, batch_id,
                    combined_x, topk_idx, topk_weights, num_tokens,
                    num_topk, enable_allgather):
        return []

    def eager_fn(x, count, src_info, src_info_bak, num_max_dispatch_tokens_per_rank,
                 num_experts, hidden, parallel_sizes, batch_id,
                 combined_x, topk_idx, topk_weights, num_tokens,
                 num_topk, enable_allgather):
        torch.ops.sgl_kernel.moe_combine_send_kunpeng(
            x, count, src_info, src_info_bak, num_max_dispatch_tokens_per_rank,
            num_experts, hidden, parallel_sizes, batch_id,
            combined_x, topk_idx, topk_weights, num_tokens,
            num_topk, enable_allgather)
        return None

    register_op('moe_combine_send_kunpeng', shape_infer, eager_fn)


def _setup_moe_combine_recv_kunpeng():
    def shape_infer(combined_x, topk_idx, topk_weights, num_tokens,
                    num_max_dispatch_tokens_per_rank, num_topk, hidden,
                    batch_id):
        return []

    def eager_fn(combined_x, topk_idx, topk_weights, num_tokens,
                 num_max_dispatch_tokens_per_rank, num_topk, hidden,
                 batch_id):
        torch.ops.sgl_kernel.moe_combine_recv_kunpeng(
            combined_x, topk_idx, topk_weights, num_tokens,
            num_max_dispatch_tokens_per_rank, num_topk, hidden,
            batch_id)
        return None

    register_op('moe_combine_recv_kunpeng', shape_infer, eager_fn)


def _setup_moe_local_dispatch_kunpeng():
    def shape_infer(topk_idx, token_ids, experts_offset, token_src,
                    packed_recv_x, dispatch_send_buf, num_experts,
                    num_local_experts, num_tokens, batch_size, hidden):
        return []

    def eager_fn(topk_idx, token_ids, experts_offset, token_src,
                 packed_recv_x, dispatch_send_buf, num_experts,
                 num_local_experts, num_tokens, batch_size, hidden):
        torch.ops.sgl_kernel.moe_local_dispatch_kunpeng(
            topk_idx, token_ids, experts_offset, token_src, packed_recv_x,
            dispatch_send_buf, num_experts, num_local_experts,
            num_tokens, batch_size, hidden)
        return None

    register_op('moe_local_dispatch_kunpeng', shape_infer, eager_fn)


def _setup_moe_local_combine_send_kunpeng():
    def shape_infer(moe_down, token_ids, experts_offset, token_src,
                    combined_x, topk_idx, num_local_experts, hidden,
                    batch_size):
        return []

    def eager_fn(moe_down, token_ids, experts_offset, token_src,
                 combined_x, topk_idx, num_local_experts, hidden,
                 batch_size):
        torch.ops.sgl_kernel.moe_local_combine_send_kunpeng(
            moe_down, token_ids, experts_offset, token_src, combined_x,
            topk_idx, num_local_experts, hidden, batch_size)
        return None

    register_op('moe_local_combine_send_kunpeng', shape_infer, eager_fn)


def _setup_moe_local_combine_recv_kunpeng():
    def shape_infer(combined_x, topk_idx, topk_weights, num_local_experts,
                    hidden, batch_size):
        return []

    def eager_fn(combined_x, topk_idx, topk_weights, num_local_experts,
                 hidden, batch_size):
        torch.ops.sgl_kernel.moe_local_combine_recv_kunpeng(
            combined_x, topk_idx, topk_weights, num_local_experts,
            hidden, batch_size)
        return None

    register_op('moe_local_combine_recv_kunpeng', shape_infer, eager_fn)


def _setup_moe_local_sum_kunpeng():
    def shape_infer(moe_down, topk_ids_index, topk_weights, token_weights,
                    token_ids, output, num_local_experts, hidden, batch_size):
        return []

    def eager_fn(moe_down, topk_ids_index, topk_weights, token_weights,
                 token_ids, output, num_local_experts, hidden, batch_size):
        torch.ops.sgl_kernel.moe_local_sum_kunpeng(
            moe_down, topk_ids_index, topk_weights, token_weights, token_ids,
            output, num_local_experts, hidden, batch_size)
        return None

    register_op('moe_local_sum_kunpeng', shape_infer, eager_fn)


def _setup_moe_etp_dispatch_share_kunpeng():
    def shape_infer(
        packed_recv_x,
        token_ids,
        experts_offset,
        dense_buf,
        etp_experts_offset,
        etp_total,
        etp_seq,
        row_bytes,
        moe_tp_size,
    ):
        return []

    def eager_fn(
        packed_recv_x,
        token_ids,
        experts_offset,
        dense_buf,
        etp_experts_offset,
        etp_total,
        etp_seq,
        row_bytes,
        moe_tp_size,
    ):
        torch.ops.sgl_kernel.moe_etp_dispatch_share_kunpeng(
            packed_recv_x,
            token_ids,
            experts_offset,
            dense_buf,
            etp_experts_offset,
            etp_total,
            etp_seq,
            row_bytes,
            moe_tp_size,
        )
        return None

    register_op("moe_etp_dispatch_share_kunpeng", shape_infer, eager_fn)


def _setup_moe_etp_reduce_kunpeng():
    def shape_infer(moe_down, etp_total, etp_seq, hidden, moe_tp_size):
        return []

    def eager_fn(moe_down, etp_total, etp_seq, hidden, moe_tp_size):
        torch.ops.sgl_kernel.moe_etp_reduce_kunpeng(
            moe_down, etp_total, etp_seq, hidden, moe_tp_size
        )
        return None

    register_op("moe_etp_reduce_kunpeng", shape_infer, eager_fn)


def _setup_etp_remap_topk_ids_kunpeng():
    def shape_infer(
        topk_ids, topk_ids_index_buf, num_tokens, topk, num_local_experts, moe_tp_size
    ):
        return []

    def eager_fn(
        topk_ids, topk_ids_index_buf, num_tokens, topk, num_local_experts, moe_tp_size
    ):
        torch.ops.sgl_kernel.etp_remap_topk_ids_kunpeng(
            topk_ids,
            topk_ids_index_buf,
            num_tokens,
            topk,
            num_local_experts,
            moe_tp_size,
        )
        return None

    register_op("etp_remap_topk_ids_kunpeng", shape_infer, eager_fn)


def _setup_moe_etp_silu_quant_publish_pair_kunpeng():
    def shape_infer(
        gateup, experts_offset, silu_buf, peak_buf, scale_buf, etp_seq, moe_tp_size
    ):
        return []

    def eager_fn(
        gateup, experts_offset, silu_buf, peak_buf, scale_buf, etp_seq, moe_tp_size
    ):
        torch.ops.sgl_kernel.moe_etp_silu_quant_publish_pair_kunpeng(
            gateup, experts_offset, silu_buf, peak_buf, scale_buf, etp_seq, moe_tp_size
        )
        return None

    register_op("moe_etp_silu_quant_publish_pair_kunpeng", shape_infer, eager_fn)


def _setup_moe_etp_down_reduce_scatter_kunpeng():
    def shape_infer(partial, moe_down, etp_total, etp_seq, hidden, moe_tp_size):
        return []

    def eager_fn(partial, moe_down, etp_total, etp_seq, hidden, moe_tp_size):
        torch.ops.sgl_kernel.moe_etp_down_reduce_scatter_kunpeng(
            partial, moe_down, etp_total, etp_seq, hidden, moe_tp_size
        )
        return None

    register_op("moe_etp_down_reduce_scatter_kunpeng", shape_infer, eager_fn)


def _setup_kupl_sdma_memcpy_chunked():
    def shape_infer(
        dst,
        src,
        event_tensor,
        event_num_tensor,
        dst_byte_offset,
        src_byte_offset,
        total_bytes,
        chunk_bytes,
        max_pending_events,
    ):
        return []

    def eager_fn(
        dst,
        src,
        event_tensor,
        event_num_tensor,
        dst_byte_offset,
        src_byte_offset,
        total_bytes,
        chunk_bytes,
        max_pending_events,
    ):
        torch.ops.sgl_kernel.kupl_sdma_memcpy_chunked(
            dst,
            src,
            event_tensor,
            event_num_tensor,
            dst_byte_offset,
            src_byte_offset,
            total_bytes,
            chunk_bytes,
            max_pending_events,
        )
        return None

    register_op("kupl_sdma_memcpy_chunked", shape_infer, eager_fn)


def _setup_kupl_sdma_kv_swapin():
    def shape_infer(
        dst,
        src,
        event_tensor,
        event_num_tensor,
        total_bytes,
    ):
        return []

    def eager_fn(
        dst,
        src,
        event_tensor,
        event_num_tensor,
        total_bytes,
    ):
        torch.ops.sgl_kernel.kupl_sdma_kv_swapin(
            dst,
            src,
            event_tensor,
            event_num_tensor,
            total_bytes,
        )
        return None

    register_op("kupl_sdma_kv_swapin", shape_infer, eager_fn)


def _setup_kupl_sdma_gqa_pages():
    def shape_infer(*args):
        return []

    # Separate Qwen opt-in operations; default/DeepSeek operations are unchanged.
    for name in (
        "kupl_sdma_gqa_prepare_pages", "kupl_sdma_gqa_prepare_pages_cached", "kupl_sdma_gqa_copy_pages",
        "qwen_draft_reuse_prepare", "qwen_draft_reuse_commit",
        "qwen_draft_reuse_invalidate", "qwen_draft_reuse_prepare_v2",
        "qwen_draft_reuse_commit_v2",
    ):
        def eager(*args, _name=name, **kwargs):
            return getattr(torch.ops.sgl_kernel, _name)(*args, **kwargs)

        register_op(name, shape_infer, eager)


def _setup_kupl_sdma_kv_block_swapin():
    def shape_infer(
        dst_hbm,
        src_ddr,
        ddr_block_ids,
        hbw_block_ids,
        block_bytes,
        event_tensor,
        event_num_tensor,
    ):
        return []

    def eager_fn(
        dst_hbm,
        src_ddr,
        ddr_block_ids,
        hbw_block_ids,
        block_bytes,
        event_tensor,
        event_num_tensor,
    ):
        torch.ops.sgl_kernel.kupl_sdma_kv_block_swapin(
            dst_hbm,
            src_ddr,
            ddr_block_ids,
            hbw_block_ids,
            block_bytes,
            event_tensor,
            event_num_tensor,
        )
        return None

    register_op("kupl_sdma_kv_block_swapin", shape_infer, eager_fn)


def _setup_kupl_sdma_wait_all():
    def shape_infer(event_tensor, event_num_tensor):
        return []

    def eager_fn(event_tensor, event_num_tensor):
        torch.ops.sgl_kernel.kupl_sdma_wait_all(event_tensor, event_num_tensor)
        return None

    register_op("kupl_sdma_wait_all", shape_infer, eager_fn)


def _setup_kupl_sdma_set_kv_buffer():
    def shape_infer(kv_buffer, loc, cache_k, event_tensor, event_num_tensor):
        return []

    def eager_fn(kv_buffer, loc, cache_k, event_tensor, event_num_tensor):
        torch.ops.sgl_kernel.kupl_sdma_set_kv_buffer(
            kv_buffer,
            loc,
            cache_k,
            event_tensor,
            event_num_tensor,
        )
        return None

    register_op("kupl_sdma_set_kv_buffer", shape_infer, eager_fn)


def _setup_cat_kunpeng():
    def shape_infer(a, b, dim):
        shape = list(a.shape)
        shape[dim] += b.shape[dim]
        return [(tuple(shape), a.dtype)]

    def eager_fn(a, b, dim):
        return torch.cat([a, b], dim=dim)

    register_op('cat_kunpeng', shape_infer, eager_fn)


def _setup_contiguous_kunpeng():
    def shape_infer(x):
        return [(x.shape, x.dtype)]

    def eager_fn(x):
        return x.contiguous()

    register_op('contiguous_kunpeng', shape_infer, eager_fn)


def _setup_layernorm_kunpeng():
    # Standard LayerNorm (weight + bias) over the last dim, SVE kernel
    # (norm/layernorm.cpp: bf16 in -> bf16 out, fp32 accumulation), so it
    # becomes graph-trackable. weight/bias must share the input dtype (the
    # caller constructs bf16 params on 920F). NOTE: a LayerNorm with bias,
    # NOT an RMSNorm (the DSA indexer's k_norm; do not rename into the
    # rmsnorm_kunpeng family).
    def shape_infer(x, weight, bias, eps):
        return [(x.shape, x.dtype)]

    def eager_fn(x, weight, bias, eps):
        out = torch.empty(x.shape, dtype=x.dtype)
        torch.ops.sgl_kernel.layernorm_kunpeng(x, weight, bias, eps, out)
        return out

    register_op('layernorm_kunpeng', shape_infer, eager_fn)


def _setup_repeat_interleave_kunpeng():
    def shape_infer(x, repeats):
        # torch.repeat_interleave(x, repeats) with dim=None flattens then
        # repeats, producing a 1-D output of numel * repeats entries. The
        # output shape must be fixed per (input shape, repeats) so it can be
        # baked into a captured graph.
        return [((x.numel() * repeats,), x.dtype)]

    def eager_fn(x, repeats):
        out = torch.empty((x.numel() * repeats,), dtype=x.dtype)
        torch.ops.sgl_kernel.repeat_interleave_kunpeng(x, out, repeats)
        return out

    register_op('repeat_interleave_kunpeng', shape_infer, eager_fn)


def _setup_set_kv_buffer_kunpeng():
    def shape_infer(kv_buffer, loc, cache_k):
        return []

    def eager_fn(kv_buffer, loc, cache_k):
        torch.ops.sgl_kernel.set_kv_buffer_kunpeng(kv_buffer, loc, cache_k)
        return None

    register_op('set_kv_buffer_kunpeng', shape_infer, eager_fn)


def _setup_set_kv_buffer_2_kunpeng():
    def shape_infer(kv_buffer, loc, k_nope, k_pe):
        return []

    def eager_fn(kv_buffer, loc, k_nope, k_pe):
        torch.ops.sgl_kernel.set_kv_buffer_2_kunpeng(
            kv_buffer, loc, k_nope, k_pe)
        return None

    register_op('set_kv_buffer_2_kunpeng', shape_infer, eager_fn)


def _setup_kupl_sdma_set_kv_buffer_2():
    def shape_infer(kv_buffer, loc, k_nope, k_pe, event_tensor, event_num_tensor):
        return []

    def eager_fn(kv_buffer, loc, k_nope, k_pe, event_tensor, event_num_tensor):
        torch.ops.sgl_kernel.kupl_sdma_set_kv_buffer_2(
            kv_buffer, loc, k_nope, k_pe, event_tensor, event_num_tensor)
        return None

    register_op('kupl_sdma_set_kv_buffer_2', shape_infer, eager_fn)


def _setup_copy_kunpeng():
    def shape_infer(dst, src):
        return []

    def eager_fn(dst, src):
        torch.ops.sgl_kernel.copy_kunpeng(dst, src)
        return None

    register_op('copy_kunpeng', shape_infer, eager_fn)


def _setup_print_hash_kunpeng():
    def shape_infer(t, name=''):
        return []

    def eager_fn(t, name=''):
        torch.ops.sgl_kernel.print_hash_kunpeng(t, name)
        return None

    register_op('print_hash', shape_infer, eager_fn)
    register_op('print_hash_kunpeng', shape_infer, eager_fn)


def _setup_flash_attention_with_workspace_kunpeng():
    def shape_infer(q, k, v, workspace, extend_seq_lens,
                    causal, softmax_scale, chunked_prefill_size):
        return [((q.shape[0], q.shape[1], v.shape[2]), q.dtype)]

    def eager_fn(q, k, v, workspace, extend_seq_lens,
                 causal, softmax_scale, chunked_prefill_size):
        qsl = torch.zeros(extend_seq_lens.shape[0] + 1,
                          dtype=torch.int32, device=extend_seq_lens.device)
        qsl[1:] = torch.cumsum(extend_seq_lens, dim=0)
        ksl = qsl.clone()
        cur_lens = (qsl[1:] - qsl[:-1]).tolist()
        if causal:
            seq_lens = cur_lens
        else:
            # Non-causal (vision) calls must move the kernel's causal
            # anchor past the whole K range. The SME flash kernel masks
            # k_pos > q_pos unconditionally (it has no causal flag) and
            # anchors every query at prefill_start = seq_lens[i] -
            # cur_lens[i] (+ the intra-sequence q offset). Handing it a
            # per-sequence "prefix" equal to the sequence's own K length
            # (seq_lens = 2 * cur_lens) pushes that anchor beyond k_len
            # for every query, so the mask condition never fires and each
            # image attends bidirectionally. qsl/ksl (the real Q/K row
            # bounds used for slicing and packing) are untouched. The C++
            # wrapper applies the same shift for non-causal calls; the two
            # compose harmlessly (any anchor past the K range works).
            # Causal (text prefill) callers are unchanged.
            seq_lens = [2 * c for c in cur_lens]

        out = torch.empty(q.shape[0], q.shape[1], v.shape[2], dtype=q.dtype)
        torch.ops.sgl_kernel.flash_attention_with_workspace(
            q=q, k=k, v=v, out=out, workspace=workspace,
            causal=causal, softmax_scale=softmax_scale,
            query_start_loc=qsl, key_start_loc=ksl,
            chunked_prefill_size=chunked_prefill_size,
            cur_lens=cur_lens, seq_lens=seq_lens)
        return out

    register_op('flash_attention_with_workspace_kunpeng', shape_infer, eager_fn)


def _setup_gather_split_latent_paged_kunpeng():
    # Gather the paged MLA latent cache via block_table and split rows into
    # kv_a / k_pe. Decomposed from the old flash_attention_paged_kunpeng.
    # Takes extend_seq_lens / prefix_lens (registered graph inputs) and
    # derives per-sequence totals in the kernel. The cache is
    # [num_tokens, 1, kv_lora_rank + qk_rope_head_dim] (head_num=1 for MLA),
    # so k_pe width comes from the qk_rope_head_dim scalar, never from
    # latent_cache.shape[1].
    def shape_infer(latent_cache, block_table, extend_seq_lens, prefix_lens,
                    page_size, kv_lora_rank, qk_rope_head_dim, total_kv):
        return [((total_kv, kv_lora_rank), latent_cache.dtype),
                ((total_kv, qk_rope_head_dim), latent_cache.dtype)]

    def eager_fn(latent_cache, block_table, extend_seq_lens, prefix_lens,
                 page_size, kv_lora_rank, qk_rope_head_dim, total_kv):
        kv_a = torch.empty((total_kv, kv_lora_rank), dtype=latent_cache.dtype)
        k_pe = torch.empty((total_kv, qk_rope_head_dim), dtype=latent_cache.dtype)
        torch.ops.sgl_kernel.gather_split_latent_paged_kunpeng(
            latent_cache=latent_cache, block_table=block_table,
            extend_seq_lens=extend_seq_lens, prefix_lens=prefix_lens,
            kv_a=kv_a, k_pe=k_pe,
            page_size=int(page_size), kv_lora_rank=int(kv_lora_rank),
            qk_rope_head_dim=int(qk_rope_head_dim),
            total_kv=int(total_kv))
        return kv_a, k_pe

    register_op('gather_split_latent_paged_kunpeng', shape_infer, eager_fn)


def _setup_gather_split_latent_paged_quant_kunpeng():
    # gather_split_latent_paged + per-row int8 quantize of kv_a in one kernel.
    # Returns (kv_a_int8 [total_kv, kv_lora_rank] int8, kv_a_scale [total_kv]
    # float32, k_pe [total_kv, qk_rope_head_dim] bf16). Replaces the
    # separate gather + quant_rows_kunpeng chain in the chunked-prefill kv_b
    # projection.
    def shape_infer(latent_cache, block_table, extend_seq_lens, prefix_lens,
                    page_size, kv_lora_rank, qk_rope_head_dim, total_kv):
        return [((total_kv, kv_lora_rank), torch.int8),
                ((total_kv,), torch.float32),
                ((total_kv, qk_rope_head_dim), latent_cache.dtype)]

    def eager_fn(latent_cache, block_table, extend_seq_lens, prefix_lens,
                 page_size, kv_lora_rank, qk_rope_head_dim, total_kv):
        kv_a_int8 = torch.empty((total_kv, kv_lora_rank), dtype=torch.int8)
        kv_a_scale = torch.empty((total_kv,), dtype=torch.float32)
        k_pe = torch.empty((total_kv, qk_rope_head_dim), dtype=latent_cache.dtype)
        torch.ops.sgl_kernel.gather_split_latent_paged_quant_kunpeng(
            latent_cache=latent_cache, block_table=block_table,
            extend_seq_lens=extend_seq_lens, prefix_lens=prefix_lens,
            kv_a_int8=kv_a_int8, kv_a_scale=kv_a_scale, k_pe=k_pe,
            page_size=int(page_size), kv_lora_rank=int(kv_lora_rank),
            qk_rope_head_dim=int(qk_rope_head_dim),
            total_kv=int(total_kv))
        return kv_a_int8, kv_a_scale, k_pe

    register_op('gather_split_latent_paged_quant_kunpeng', shape_infer, eager_fn)


def _setup_flash_attention_varlen_with_workspace_kunpeng():
    # Varlen flash attention with prefix support on pre-packed K/V.
    # Eager path delegates to the existing flash_attention_with_workspace
    # torch op; graph path hits the C++ graph kernel of the same name.
    # `out` is allocated (and optionally zeroed) by the caller so the
    # unfilled-tail contents are under the call site's control.
    def shape_infer(q, k, v, workspace, extend_seq_lens, prefix_seq_lens,
                    out, causal, softmax_scale):
        return []

    def eager_fn(q, k, v, workspace, extend_seq_lens, prefix_seq_lens,
                 out, causal, softmax_scale):
        bs = extend_seq_lens.shape[0]
        ext = extend_seq_lens.to(torch.int32)
        if prefix_seq_lens is None:
            pfx = torch.zeros(bs, dtype=torch.int32)
        else:
            pfx = prefix_seq_lens.to(torch.int32)
        total = pfx + ext
        live_total = int(total.sum())

        # k/v may be max-sized buffers (graph-capture sizing); the kernel
        # must see exactly the live rows, so narrow to a zero-copy view.
        k = k.narrow(0, 0, live_total)
        v = v.narrow(0, 0, live_total)

        qsl = torch.zeros(bs + 1, dtype=torch.int32)
        qsl[1:] = torch.cumsum(ext, dim=0)
        ksl = torch.zeros(bs + 1, dtype=torch.int32)
        ksl[1:] = torch.cumsum(total, dim=0)

        torch.ops.sgl_kernel.flash_attention_with_workspace(
            q=q, k=k, v=v, out=out, workspace=workspace,
            causal=bool(causal), softmax_scale=float(softmax_scale),
            query_start_loc=qsl, key_start_loc=ksl,
            chunked_prefill_size=int(total.max()),
            seq_lens=total.tolist(), cur_lens=ext.tolist())
        return out

    register_op('flash_attention_varlen_with_workspace_kunpeng',
                shape_infer, eager_fn)


def _setup_quant_rows_kunpeng():
    # Live-bounded quantize: only the first live rows (extend+prefix total)
    # of the max-sized input are processed.
    def shape_infer(input, extend_seq_lens, prefix_lens):
        return [((input.shape[0], input.shape[1]), torch.int8),
                ((input.shape[0],), torch.float32)]

    def eager_fn(input, extend_seq_lens, prefix_lens):
        out = torch.empty(input.shape, dtype=torch.int8)
        scale = torch.empty(input.shape[0], dtype=torch.float32)
        torch.ops.sgl_kernel.quant_rows_kunpeng(
            input, extend_seq_lens, prefix_lens, out, scale)
        return out, scale

    register_op('quant_rows_kunpeng', shape_infer, eager_fn)


def _setup_s8_gemm_pack_rows_kunpeng():
    def shape_infer(input, extend_seq_lens, prefix_lens, split_r, split_c):
        return [((input.shape[0], input.shape[1]), input.dtype)]

    def eager_fn(input, extend_seq_lens, prefix_lens, split_r, split_c):
        out = torch.empty(input.shape, dtype=input.dtype)
        torch.ops.sgl_kernel.s8_gemm_pack_rows_kunpeng(
            input, extend_seq_lens, prefix_lens, out,
            int(split_r), int(split_c))
        return out

    register_op('s8_gemm_pack_rows_kunpeng', shape_infer, eager_fn)


def _setup_s8_s8_packed_gemm_bf16_dq_rows_kunpeng():
    def shape_infer(input, weight, weight_scale, scale, workspace,
                    extend_seq_lens, prefix_lens, tile_m, tile_n, tile_k):
        return [((input.shape[0], weight.shape[0]), torch.bfloat16)]

    def eager_fn(input, weight, weight_scale, scale, workspace,
                 extend_seq_lens, prefix_lens, tile_m, tile_n, tile_k):
        output = torch.empty((input.shape[0], weight.shape[0]),
                             dtype=torch.bfloat16)
        torch.ops.sgl_kernel.s8_s8_packed_gemm_bf16_dq_rows_kunpeng(
            input, weight, weight_scale, scale, workspace,
            extend_seq_lens, prefix_lens, output,
            int(tile_m), int(tile_n), int(tile_k))
        return output

    register_op('s8_s8_packed_gemm_bf16_dq_rows_kunpeng', shape_infer, eager_fn)


def _setup_cat_rows_kunpeng():
    def shape_infer(a, b, dim, extend_seq_lens, prefix_lens):
        shape = list(a.shape)
        shape[dim] += b.shape[dim]
        return [(tuple(shape), a.dtype)]

    def eager_fn(a, b, dim, extend_seq_lens, prefix_lens):
        shape = list(a.shape)
        shape[dim] += b.shape[dim]
        out = torch.empty(tuple(shape), dtype=a.dtype)
        torch.ops.sgl_kernel.cat_rows_kunpeng(
            a, b, extend_seq_lens, prefix_lens, out, int(dim))
        return out

    register_op('cat_rows_kunpeng', shape_infer, eager_fn)


def _setup_contiguous_rows_kunpeng():
    def shape_infer(x, extend_seq_lens, prefix_lens):
        return [(x.shape, x.dtype)]

    def eager_fn(x, extend_seq_lens, prefix_lens):
        out = torch.empty(x.shape, dtype=x.dtype)
        torch.ops.sgl_kernel.contiguous_rows_kunpeng(
            x, extend_seq_lens, prefix_lens, out)
        return out

    register_op('contiguous_rows_kunpeng', shape_infer, eager_fn)


def _setup_bf16_gemm_pack_rows_kunpeng():
    # Live-bounded bf16 pack (GLM-5 unquantized kv_b chain). split_c is the
    # tile_k of the {N,K}-keyed bgemm tiling plan, which is M-independent.
    def shape_infer(input, extend_seq_lens, prefix_lens, split_c):
        return [((input.shape[0], input.shape[1]), input.dtype)]

    def eager_fn(input, extend_seq_lens, prefix_lens, split_c):
        out = torch.empty(input.shape, dtype=input.dtype)
        torch.ops.sgl_kernel.bf16_gemm_pack_rows_kunpeng(
            input, extend_seq_lens, prefix_lens, out, int(split_c))
        return out

    register_op('bf16_gemm_pack_rows_kunpeng', shape_infer, eager_fn)


def _setup_bf16_packed_gemm_rows_kunpeng():
    # Live-bounded bf16 GEMM: out[:live] = packed_input[:live] @ weight.T.
    # The tiling plan is re-derived inside the kernel from the live extent.
    def shape_infer(input, weight, workspace, extend_seq_lens, prefix_lens):
        return [((input.shape[0], weight.shape[0]), torch.bfloat16)]

    def eager_fn(input, weight, workspace, extend_seq_lens, prefix_lens):
        output = torch.empty((input.shape[0], weight.shape[0]),
                             dtype=torch.bfloat16)
        torch.ops.sgl_kernel.bf16_packed_gemm_rows_kunpeng(
            input, weight, workspace, extend_seq_lens, prefix_lens, output)
        return output

    register_op('bf16_packed_gemm_rows_kunpeng', shape_infer, eager_fn)


def _setup_flash_mla_dense_decode_kunpeng():
    def shape_infer(q, kcache, block_table, seqlens_kv,
                    softmax_scale, is_causal, extra_buffer, meta,
                    head_dim_v):
        bsz = q.shape[0]
        seq_len = q.shape[1]
        n_heads = q.shape[2]
        return [((bsz, seq_len, n_heads, head_dim_v), torch.bfloat16),
                ((bsz, seq_len, n_heads), torch.float32)]

    def eager_fn(q, kcache, block_table, seqlens_kv,
                 softmax_scale, is_causal, extra_buffer, meta,
                 head_dim_v):
        bsz = q.shape[0]
        seq_len = q.shape[1]
        n_heads = q.shape[2]
        o = torch.empty((bsz, seq_len, n_heads, head_dim_v), dtype=torch.bfloat16)
        softmax_lse = torch.empty((bsz, seq_len, n_heads), dtype=torch.float32)
        torch.ops.sgl_kernel.flash_mla_dense_decode_kunpeng(
            q, kcache, None,
            block_table, seqlens_kv,
            o, softmax_lse,
            float(softmax_scale), bool(is_causal),
            extra_buffer, meta)
        return o, softmax_lse

    register_op('flash_mla_dense_decode_kunpeng', shape_infer, eager_fn)


def _setup_flash_mla_sparse_decode_kunpeng():
    # Sparse paged MLA decode (long-context decode CP + DSA). Writes O/LSE
    # directly into the caller-provided persistent SHM region views (fixed
    # storage), so shape_infer returns nothing -- the outputs are inputs.
    # extra_kvcache/extra_indices/extra_topk_length (window KV set) and
    # attn_sink (per-head sink logits) mirror the sparse prefill op's
    # semantics; all optional (LC passes None).
    def shape_infer(q, kcache, indices, topk_length, extra_kvcache,
                    extra_indices, extra_topk_length, attn_sink, o,
                    softmax_lse, softmax_scale, extra_buffer, meta):
        return []

    def eager_fn(q, kcache, indices, topk_length, extra_kvcache,
                 extra_indices, extra_topk_length, attn_sink, o,
                 softmax_lse, softmax_scale, extra_buffer, meta):
        torch.ops.sgl_kernel.flash_mla_sparse_decode_kunpeng(
            q, kcache, indices, topk_length,
            extra_kvcache, extra_indices, extra_topk_length, attn_sink,
            o, softmax_lse,
            float(softmax_scale), extra_buffer, meta)
        return None

    register_op('flash_mla_sparse_decode_kunpeng', shape_infer, eager_fn)


def _setup_dsa_topk_slots_kunpeng():
    # DSA (NSA) index transform: indexer top-k token positions -> flat
    # KV-cache slot ids (+ per-sequence valid counts) for the sparse flash
    # MLA kernel, read straight from req_to_token (remapped_block_table =
    # HBM page table under block-wise KV swap, None otherwise). Direct-
    # write outputs (bmm-style: eager allocates, capture registers via
    # shape_infer; the C++ graph registrar lists [inputs..., outputs...]
    # in the same order).
    def _out_shapes(req_pool_indices, topk_indices):
        bs = req_pool_indices.shape[0]
        if topk_indices.dim() == 3:
            n = topk_indices.shape[1]
            topk = topk_indices.shape[2]
        else:
            n = 1
            topk = topk_indices.shape[1]
        return bs, n, topk

    def shape_infer(req_to_token, req_pool_indices, remapped_block_table,
                    topk_indices, seq_lens, page_size, row_start):
        bs, n, topk = _out_shapes(req_pool_indices, topk_indices)
        return [((bs, n, topk), torch.int32), ((bs,), torch.int32)]

    def eager_fn(req_to_token, req_pool_indices, remapped_block_table,
                 topk_indices, seq_lens, page_size, row_start):
        bs, n, topk = _out_shapes(req_pool_indices, topk_indices)
        slots = torch.empty((bs, n, topk), dtype=torch.int32)
        topk_length = torch.empty((bs,), dtype=torch.int32)
        torch.ops.sgl_kernel.dsa_topk_slots_kunpeng(
            req_to_token, req_pool_indices, remapped_block_table,
            topk_indices, seq_lens, page_size, row_start,
            slots, topk_length)
        return slots, topk_length

    register_op('dsa_topk_slots_kunpeng', shape_infer, eager_fn)


def _setup_fake_indexer_topk_kunpeng():
    # Fake indexer (920F DSA bring-up): all-ids selection
    # ([0..seq_len) per row, -1 padded to topk) -- exact when
    # seq_len <= index_topk. Output consumed by dsa_topk_slots_kunpeng.
    # Direct-write output (bmm-style).
    def shape_infer(seq_lens, topk):
        return [((seq_lens.shape[0], topk), torch.int32)]

    def eager_fn(seq_lens, topk):
        indices = torch.empty((seq_lens.shape[0], topk), dtype=torch.int32)
        torch.ops.sgl_kernel.fake_indexer_topk_kunpeng(seq_lens, topk, indices)
        return indices

    register_op('fake_indexer_topk_kunpeng', shape_infer, eager_fn)


def _setup_fake_indexer_topk_mtp_kunpeng():
    # Fake indexer, MTP (TARGET_VERIFY / DRAFT_EXTEND) variant: fixed n
    # query rows per sequence in the [B, n, topk] layout consumed by
    # dsa_topk_slots_kunpeng. seq_lens carries the FULL window of the last
    # query row (verify: context + n; draft-extend: full context);
    # extend_seq_lens carries the live rows per sequence and is None for
    # TARGET_VERIFY (all rows live). Direct-write output.
    def shape_infer(seq_lens, extend_seq_lens, num_rows, topk):
        return [((seq_lens.shape[0], int(num_rows), int(topk)), torch.int32)]

    def eager_fn(seq_lens, extend_seq_lens, num_rows, topk):
        indices = torch.empty(
            (seq_lens.shape[0], int(num_rows), int(topk)), dtype=torch.int32)
        torch.ops.sgl_kernel.fake_indexer_topk_mtp_kunpeng(
            seq_lens, extend_seq_lens, int(num_rows), int(topk), indices)
        return indices

    register_op('fake_indexer_topk_mtp_kunpeng', shape_infer, eager_fn)


def _setup_paged_mqa_logits_topk_kunpeng():
    # Real DSA indexer scoring kernel (kutacc, bf16): per-head ReLU-gated
    # MQA logits over the paged index-K cache -> deterministic top-k ids
    # (score descending, ties -> smaller id, -1 padding). Direct-write
    # output (flash_mla_sparse_decode style: caller allocates, shape_infer
    # returns no extra outputs). output_coord: 0 = absolute paged slot
    # (decode), 1 = in-sequence position (sparse prefill consumer with
    # key_start_loc; also feeds dsa_topk_slots_kunpeng). mode: 0 =
    # kTokenBalance (prefill), 1 = kSplitKV (decode/verify/draft-extend).
    # row_start/row_rows: TP-sharded scoring window into the effective row
    # stream [0, sum(cur_lens)); rows outside the window are neither read
    # nor written (each attn-TP rank scores its own window on the
    # shared-shape full-batch inputs). row_rows < 0 = to the end of the
    # stream; (0, -1) = full stream (legacy behavior). All three scalars
    # are frozen per graph: they are pure geometry of quantities already in
    # the graph cache key (forward_mode / batch_size / absorbed_flat_rows),
    # so baked scalar_args are always correct per cached graph.
    def shape_infer(q, cur_kv_cache, weight, block_tables, seq_lens,
                    cur_lens, output, workspace, topk, output_coord,
                    mode, row_start, row_rows):
        return []

    def eager_fn(q, cur_kv_cache, weight, block_tables, seq_lens,
                 cur_lens, output, workspace, topk, output_coord,
                 mode, row_start, row_rows):
        torch.ops.sgl_kernel.paged_mqa_logits_topk_kunpeng(
            q, cur_kv_cache, weight, block_tables, seq_lens, cur_lens,
            output, workspace, topk, output_coord, mode, row_start,
            row_rows)
        return None

    register_op('paged_mqa_logits_topk_kunpeng', shape_infer, eager_fn)


def _setup_paged_mqa_logits_topk_fp8_kunpeng():
    # Real DSA indexer scoring kernel (kutacc, fp8 e4m3 index-K cache): the
    # decoded codes are exact in bf16 and the per-slot ue8m0 scale (2^(b-127),
    # decoded from one byte) folds after the head sum inside the kernel; q /
    # weight stay bf16. Same direct-write / scheduling / row-window contract
    # as the bf16 op, with the k_scale [num_slots] tensor inserted after
    # cur_kv_cache.
    def shape_infer(q, cur_kv_cache, k_scale, weight, block_tables, seq_lens,
                    cur_lens, output, workspace, topk, output_coord, mode,
                    row_start, row_rows):
        return []

    def eager_fn(q, cur_kv_cache, k_scale, weight, block_tables, seq_lens,
                 cur_lens, output, workspace, topk, output_coord, mode,
                 row_start, row_rows):
        torch.ops.sgl_kernel.paged_mqa_logits_topk_fp8_kunpeng(
            q, cur_kv_cache, k_scale, weight, block_tables, seq_lens,
            cur_lens, output, workspace, topk, output_coord, mode,
            row_start, row_rows)
        return None

    register_op('paged_mqa_logits_topk_fp8_kunpeng', shape_infer, eager_fn)


def _setup_paged_mqa_logits_scores_kunpeng():
    # Scores-only scoring of the distributed radix selection: writes the dense
    # LOCAL score vector all_scores [T, C] fp32, the per-row valid length
    # slot_counts [T] int32 and the round-0 histogram round0_hist [T, 256] int32
    # (the padding columns are never written), and runs no selection.
    # Direct-write.
    def shape_infer(q, cur_kv_cache, weight, block_tables, seq_lens, cur_lens,
                    all_scores, slot_counts, round0_hist, workspace, mode,
                    row_start, row_rows, page_shard_pos_pages):
        return []

    def eager_fn(q, cur_kv_cache, weight, block_tables, seq_lens, cur_lens,
                 all_scores, slot_counts, round0_hist, workspace, mode,
                 row_start, row_rows, page_shard_pos_pages):
        torch.ops.sgl_kernel.paged_mqa_logits_scores_kunpeng(
            q, cur_kv_cache, weight, block_tables, seq_lens, cur_lens,
            all_scores, slot_counts, round0_hist, workspace, mode, row_start,
            row_rows, page_shard_pos_pages)
        return None

    register_op('paged_mqa_logits_scores_kunpeng', shape_infer, eager_fn)


def _setup_paged_mqa_logits_scores_fp8_kunpeng():
    # fp8 (e4m3 index-K cache + per-slot ue8m0 scale) variant of the op above.
    def shape_infer(q, cur_kv_cache, k_scale, weight, block_tables, seq_lens,
                    cur_lens, all_scores, slot_counts, round0_hist, workspace,
                    mode, row_start, row_rows, page_shard_pos_pages):
        return []

    def eager_fn(q, cur_kv_cache, k_scale, weight, block_tables, seq_lens,
                 cur_lens, all_scores, slot_counts, round0_hist, workspace,
                 mode, row_start, row_rows, page_shard_pos_pages):
        torch.ops.sgl_kernel.paged_mqa_logits_scores_fp8_kunpeng(
            q, cur_kv_cache, k_scale, weight, block_tables, seq_lens, cur_lens,
            all_scores, slot_counts, round0_hist, workspace, mode, row_start,
            row_rows, page_shard_pos_pages)
        return None

    register_op('paged_mqa_logits_scores_fp8_kunpeng', shape_infer, eager_fn)


def _setup_indexer_radix_select_kunpeng():
    # Distributed radix selection over the local score vector. All five ops
    # are direct-write on
    # caller-allocated (capture-time, graph-pool) buffers, so they are replayed
    # like every other registered op -- the MLA runner has no automatic ATen
    # capture, so nothing here may be a plain torch op.

    def _init_shape(topk, scoring_seq_lens, rows_per_seq, state, real_rows):
        return []

    def _init_eager(topk, scoring_seq_lens, rows_per_seq, state, real_rows):
        torch.ops.sgl_kernel.indexer_radix_init_kunpeng(
            topk, scoring_seq_lens, rows_per_seq, state, real_rows)
        return None

    register_op('indexer_radix_init_kunpeng', _init_shape, _init_eager)

    def _hist_shape(scores, slot_counts, state, digit, hist):
        return []

    def _hist_eager(scores, slot_counts, state, digit, hist):
        torch.ops.sgl_kernel.indexer_radix_hist_kunpeng(
            scores, slot_counts, state, digit, hist)
        return None

    register_op('indexer_radix_hist_kunpeng', _hist_shape, _hist_eager)

    def _select_shape(hist_gathered, num_ranks, topk, tie_cap, digit, gathered_rows,
                      state, counts, flag):
        return []

    def _select_eager(hist_gathered, num_ranks, topk, tie_cap, digit, gathered_rows,
                      state, counts, flag):
        torch.ops.sgl_kernel.indexer_radix_select_kunpeng(
            hist_gathered, num_ranks, topk, tie_cap, digit, gathered_rows,
            state, counts, flag)
        return None

    register_op('indexer_radix_select_kunpeng', _select_shape, _select_eager)

    def _emit_shape(scores, slot_counts, pos_pages, block_size, rows_per_seq,
                    state, ids, ids_n, ties, ties_n):
        return []

    def _emit_eager(scores, slot_counts, pos_pages, block_size, rows_per_seq,
                    state, ids, ids_n, ties, ties_n):
        torch.ops.sgl_kernel.indexer_radix_emit_kunpeng(
            scores, slot_counts, pos_pages, block_size, rows_per_seq, state,
            ids, ids_n, ties, ties_n)
        return None

    register_op('indexer_radix_emit_kunpeng', _emit_shape, _emit_eager)

    def _finish_shape(counts, state, topk, output, tie_buf):
        return []

    def _finish_eager(counts, state, topk, output, tie_buf):
        torch.ops.sgl_kernel.indexer_radix_finish_kunpeng(
            counts, state, topk, output, tie_buf)
        return None

    register_op('indexer_radix_finish_kunpeng', _finish_shape, _finish_eager)


def _setup_shm_scatter_topk_kunpeng():
    # Scatter of the selection's winners / tie candidates into EVERY rank's
    # output / tie_buf. shm_fn marks both so capture upgrades them to the graph
    # SHM pool and the replay writes straight into the peers' buffers.
    def shape_infer(ids, ids_n, ties, ties_n, counts, state, topk, num_ranks,
                    output, tie_buf):
        return []

    def eager_fn(ids, ids_n, ties, ties_n, counts, state, topk, num_ranks,
                 output, tie_buf):
        torch.ops.sgl_kernel.shm_scatter_topk_kunpeng(
            ids, ids_n, ties, ties_n, counts, state, topk, num_ranks, output,
            tie_buf)
        return None

    register_op('shm_scatter_topk_kunpeng', shape_infer, eager_fn,
                # shm_fn is called with (tensor args, output tensors, scalar
                # args) -- NOT in the op's signature order -- so output and
                # tie_buf come before topk / num_ranks here. Getting this wrong
                # silently upgrades nothing and the replay then takes the eager
                # fallback, which dies with "Not enough shared memory".
                shm_fn=lambda ids, ids_n, ties, ties_n, counts, state, output,
                tie_buf, topk, num_ranks: [output, tie_buf])


def _setup_shm_allgather_rows_kunpeng():
    # Row-limited histogram all-gather: only the first rows[0] rows of every
    # rank are transferred (the padded rows carry nothing), gathered rank-major
    # with rows[0] rows per rank.
    def shape_infer(input, output, rows):
        return []  # in-place on output

    def eager_fn(input, output, rows):
        torch.ops.sgl_kernel.shm_allgather_rows_kunpeng(input, output, rows)
        return None

    register_op('shm_allgather_rows_kunpeng', shape_infer, eager_fn,
                shm_fn=lambda input, output, rows: [input, output])


def _setup_shm_allgather_if_kunpeng():
    # Conditional all-gather: the flag is written by
    # indexer_radix_select_kunpeng from the all-gathered histograms, so every
    # rank holds the same value and the skip is collective.
    def shape_infer(input, output, flag, rows):
        return []  # in-place on output

    def eager_fn(input, output, flag, rows):
        torch.ops.sgl_kernel.shm_allgather_if_kunpeng(input, output, flag, rows)
        return None

    register_op('shm_allgather_if_kunpeng', shape_infer, eager_fn,
                shm_fn=lambda input, output, flag, rows: [input, output])


def _setup_index_k_shard_write_locs_kunpeng():
    # Owner filter of the sharded index-K store: local row of the owned slots,
    # -1 for every other slot; shape and dtype preserved. One output, allocated
    # here in eager mode and by shape_infer under capture.
    def shape_infer(loc, group_size, page_size, rank):
        return [(loc.shape, loc.dtype)]

    def eager_fn(loc, group_size, page_size, rank):
        out = torch.empty(loc.shape, dtype=loc.dtype)
        torch.ops.sgl_kernel.index_k_shard_write_locs_kunpeng(
            loc, group_size, page_size, rank, out)
        return out

    register_op('index_k_shard_write_locs_kunpeng', shape_infer, eager_fn)


def _setup_set_index_k_fp8_buffer_kunpeng():
    # DSA indexer store-side fp8 quantization: bf16 rows [T, D] -> e4m3 codes
    # scattered into the uint8 pool buffer at slots `loc` (loc < 0 skipped,
    # graph-replay safe) plus one ue8m0 scale byte per token at the same slot
    # (2^ceil(log2(amax/448)) as 2^(b-127); byte 0 -> 0.0f).
    def shape_infer(kv_buffer, k_scale_buffer, loc, cache_k):
        return []

    def eager_fn(kv_buffer, k_scale_buffer, loc, cache_k):
        torch.ops.sgl_kernel.set_index_k_fp8_buffer_kunpeng(
            kv_buffer, k_scale_buffer, loc, cache_k)
        return None

    register_op('set_index_k_fp8_buffer_kunpeng', shape_infer, eager_fn)


def _setup_batched_bgemm_kunpeng():
    # SME bf16 batched GEMM for the bf16 kv_b_proj MLA absorb path (e.g.
    # GLM-5): out = input @ weight^T per batch item. weight is the
    # batched_bgemm_prepack_kunpeng SME-packed output ([B, N, K]); input [B, M, K]
    # (outer dims may be strided views). workspace is a caller-allocated,
    # contiguous [B*M*K] bf16 buffer that receives the per-call act SME pack:
    # passing it in keeps the temporary in HBW (eager) / in a graph-owned
    # buffer (capture+replay) instead of allocating DDR inside the kernel.
    def shape_infer(input, weight, workspace):
        B, M, K = input.shape
        N = weight.shape[1]
        return [((B, M, N), input.dtype)]

    def eager_fn(input, weight, workspace):
        B, M, K = input.shape
        N = weight.shape[1]
        out = torch.empty((B, M, N), dtype=input.dtype, device=input.device)
        torch.ops.sgl_kernel.batched_bgemm_kunpeng(
            input, weight, out, workspace)
        return out

    register_op('batched_bgemm_kunpeng', shape_infer, eager_fn)


def _setup_batched_bgemm_inplace_kunpeng():
    # In-place variant of batched_bgemm_kunpeng: the caller provides the
    # output tensor, typically a strided (B, M, N) view over a (M, B, N)
    # buffer or a column slice of a wider row (e.g. the latent nope prefix
    # of q_combined). The GEMM then writes the value's final resting layout
    # directly (the C++ side already honors output.stride(0/1); only the
    # last dim must be contiguous), so the post-GEMM transpose+contiguous
    # /cat passes disappear. Same calling convention as
    # batched_gemm_woqs8_allthreads_inplace_kunpeng. workspace is the
    # caller-allocated act SME pack buffer (see above).
    def shape_infer(input, weight, workspace, out):
        return []

    def eager_fn(input, weight, workspace, out):
        torch.ops.sgl_kernel.batched_bgemm_kunpeng(
            input, weight, out, workspace)
        return None

    register_op('batched_bgemm_inplace_kunpeng', shape_infer, eager_fn)


def _setup_shm_mla_o_alltoall_long_context_kunpeng():
    # Zero-copy pure-read exchange over the persistent SHM regions (the
    # flash MLA writes O/LSE into them directly via lc_stage_base_buffers).
    def shape_infer(o_out, lse_out):
        return []

    def eager_fn(o_out, lse_out):
        torch.ops.sgl_kernel.shm_mla_o_alltoall_long_context_kunpeng(o_out, lse_out)
        return None

    register_op(
        'shm_mla_o_alltoall_long_context_kunpeng',
        shape_infer,
        eager_fn,
    )


def _setup_lc_mark_empty_lse_kunpeng():
    # Overwrite staged LSE with +INFINITY for rows whose local KV count is 0
    # (empty shard => weight 0 in flash_mla_reduce).
    def shape_infer(lse, real_topk_length):
        return []

    def eager_fn(lse, real_topk_length):
        torch.ops.sgl_kernel.lc_mark_empty_lse_kunpeng(lse, real_topk_length)
        return None

    register_op('lc_mark_empty_lse_kunpeng', shape_infer, eager_fn)


def _setup_flash_mla_reduce_kunpeng():
    def shape_infer(input, softmax_lse, out):
        return []

    def eager_fn(input, softmax_lse, out):
        torch.ops.sgl_kernel.flash_mla_reduce_kunpeng(input, softmax_lse, out)
        return None

    register_op('flash_mla_reduce_kunpeng', shape_infer, eager_fn)


def _setup_pad_q_left_mtp_kunpeng():
    # DTYPE-AGNOSTIC left-pad with an explicit fill value (byte memcpy of
    # the real rows; the WHOLE dst is filled first, so the pad region and
    # empty-sequence rows carry an explicit value). Two consumers:
    #   - MTP draft-extend q (bf16 [T, H, D]): fill_value=0 (the pad rows
    #     are computed then discarded by unpad_o_right; 0 is just more
    #     deterministic than the previous uninitialized buffer);
    #   - DSA indexer draft-extend / absorbed-prefill top-k indices
    #     ([T, topk] int32): fill_value=-1 (the sparse kernel trims the
    #     all -1 pad rows).
    # fill_value carries a Python-side default so the existing 3-arg q call
    # sites stay unchanged.
    def shape_infer(src, seq_lens, max_seq_len, fill_value=0):
        bsz = seq_lens.shape[0]
        tail = list(src.shape[1:])
        return [((bsz, max_seq_len, *tail), src.dtype)]

    def eager_fn(src, seq_lens, max_seq_len, fill_value=0):
        bsz = seq_lens.shape[0]
        tail = list(src.shape[1:])
        dst = torch.empty((bsz, max_seq_len, *tail), dtype=src.dtype)
        torch.ops.sgl_kernel.pad_q_left_mtp_kunpeng(
            src, seq_lens, dst, int(fill_value))
        return dst

    def capture_scalar_args(src, seq_lens, max_seq_len, fill_value=0):
        # max_seq_len determines the output shape only. The native kernel
        # receives (src, seq_lens, dst, fill_value), including when the caller
        # supplies fill_value by keyword or relies on the default Q padding.
        return [int(fill_value)]

    register_op(
        'pad_q_left_mtp_kunpeng', shape_infer, eager_fn,
        capture_scalar_args=capture_scalar_args)


def _setup_fill_mtp_pad_prefix_kunpeng():
    # Overwrite the left-pad PREFIX rows of a block-layout MTP tensor
    # ([bs, n, ...], right-aligned live rows -- the layout pad_q_left
    # produces) with an explicit value; the trailing live rows are
    # untouched. Direct-write on the in-graph dst (paged_mqa style:
    # shape_infer returns no extra outputs). Used by the real indexer's
    # DRAFT_EXTEND path (TP-sharded scoring): q/weights are pre-padded
    # (fill=0) so the scoring row window is geometric (row_start = ts*nv),
    # the scorer covers ALL bs*n rows, and the pad rows come out as
    # garbage top-k ids (q=0 -> all-tie -> smallest valid positions, which
    # dsa_topk_slots' pos < seq_len filter cannot reject) -- this restores
    # the all -1 pad-row contract right at the producer. fill_value is the
    # only scalar and is baked per graph (constant -1 at the call site).
    def shape_infer(dst, ext_lens, fill_value):
        return []

    def eager_fn(dst, ext_lens, fill_value):
        torch.ops.sgl_kernel.fill_mtp_pad_prefix_kunpeng(
            dst, ext_lens, int(fill_value))
        return None

    register_op('fill_mtp_pad_prefix_kunpeng', shape_infer, eager_fn)


def _setup_unpad_o_right_mtp_kunpeng():
    def shape_infer(o, seq_lens, sum_seq_len):
        n_heads = o.shape[2]
        head_dim = o.shape[3]
        return [((sum_seq_len, n_heads, head_dim), o.dtype)]

    def eager_fn(o, seq_lens, sum_seq_len):
        n_heads = o.shape[2]
        head_dim = o.shape[3]
        o_flat = torch.empty((sum_seq_len, n_heads, head_dim), dtype=o.dtype)
        torch.ops.sgl_kernel.unpad_o_right_mtp_kunpeng(o, seq_lens, o_flat)
        return o_flat

    register_op('unpad_o_right_mtp_kunpeng', shape_infer, eager_fn)


def _setup_topk_convert_kunpeng():
    def shape_infer(count, src_info, src_info_bak, token_ids, experts_offset, num_ranks,
                    num_local_experts, num_max_dispatch_tokens_per_rank, max_tokens, multiple, is_prefill):
        return []

    def eager_fn(count, src_info, src_info_bak, token_ids, experts_offset, num_ranks,
                 num_local_experts, num_max_dispatch_tokens_per_rank, max_tokens, multiple, is_prefill):
        torch.ops.sgl_kernel.topk_convert_kunpeng(
            count, src_info, src_info_bak, token_ids, experts_offset, num_ranks,
            num_local_experts, num_max_dispatch_tokens_per_rank, max_tokens, multiple, is_prefill)
        return None

    register_op('topk_convert_kunpeng', shape_infer, eager_fn)


def _setup_igemm_fusedmoe_gateup_kunpeng():
    def shape_infer(act, scale, experts_w13, experts_w13_scale,
                    token_ids, experts_offset, moe_gateup,
                    tmpx, tmpy, tmp_scales):
        return []

    def eager_fn(act, scale, experts_w13, experts_w13_scale,
                 token_ids, experts_offset, moe_gateup,
                 tmpx, tmpy, tmp_scales):
        recv_tokens = int(experts_offset[-1].item())
        torch.ops.sgl_kernel.igemm_fusedmoe_gateup_kunpeng(
            act[:recv_tokens], scale[:recv_tokens],
            experts_w13, experts_w13_scale,
            token_ids[:recv_tokens], experts_offset,
            moe_gateup, tmpx, tmpy, tmp_scales)
        return None

    register_op('igemm_fusedmoe_gateup_kunpeng', shape_infer, eager_fn)


def _setup_igemm_fusedmoe_down_kunpeng():
    def shape_infer(moe_silu_int8, experts_w2, moe_silu_scale, experts_w2_scale,
                    token_ids, experts_offset, moe_down,
                    tmpx, tmpy, tmp_scales):
        return []

    def eager_fn(moe_silu_int8, experts_w2, moe_silu_scale, experts_w2_scale,
                 token_ids, experts_offset, moe_down,
                 tmpx, tmpy, tmp_scales):
        recv_tokens = int(experts_offset[-1].item())
        torch.ops.sgl_kernel.igemm_fusedmoe_down_kunpeng(
            moe_silu_int8[:recv_tokens], experts_w2,
            moe_silu_scale[:recv_tokens], experts_w2_scale,
            token_ids[:recv_tokens], experts_offset,
            moe_down, tmpx, tmpy, tmp_scales)
        return None

    register_op('igemm_fusedmoe_down_kunpeng', shape_infer, eager_fn)


def _setup_record_expert_activation_kunpeng():
    # Accumulates per-local-expert activation counts into ``counter`` in-place.
    # Runs on every graph replay (unlike Python-side counting, which only
    # executes once during capture), so per-step token counts can be recovered
    # afterwards by diffing ``counter`` against a saved snapshot.
    def shape_infer(experts_offset, counter, layer_id, num_local_experts):
        return []

    def eager_fn(experts_offset, counter, layer_id, num_local_experts):
        torch.ops.sgl_kernel.record_expert_activation_kunpeng(
            experts_offset, counter, int(layer_id), int(num_local_experts))
        return None

    register_op('record_expert_activation_kunpeng', shape_infer, eager_fn)


def _setup_record_padded_expert_activation_kunpeng():
    # In-place padding-token expert histogram, subtracted in the offline merge.
    def shape_infer(topk_ids, num_token_non_padded, counter, layer_id, num_experts,
                    slice_offset):
        return []

    def eager_fn(topk_ids, num_token_non_padded, counter, layer_id, num_experts,
                 slice_offset):
        torch.ops.sgl_kernel.record_padded_expert_activation_kunpeng(
            topk_ids, num_token_non_padded, counter, int(layer_id), int(num_experts),
            int(slice_offset))
        return None

    register_op('record_padded_expert_activation_kunpeng', shape_infer, eager_fn)


def _setup_moe_comm_barrier_kunpeng():
    def shape_infer():
        return []

    def eager_fn():
        torch.ops.sgl_kernel.moe_comm_barrier_kunpeng()
        return None

    register_op('moe_comm_barrier_kunpeng', shape_infer, eager_fn)


def _setup_mul_scalar_add_kunpeng():
    def shape_infer(src, dst, alpha):
        return []

    def eager_fn(src, dst, alpha):
        torch.ops.sgl_kernel.mul_scalar_add_kunpeng(src, dst, alpha)
        return None

    register_op('mul_scalar_add_kunpeng', shape_infer, eager_fn)


def setup():
    _setup_fused_add_rmsnorm_kunpeng()
    _setup_fused_add_rmsnorm_quant_kunpeng()
    _setup_rmsnorm_kunpeng()
    _setup_rmsnorm_quant_kunpeng()
    _setup_quant_kunpeng()
    _setup_quant_inplace_kunpeng()
    _setup_batched_gemm_pack_allthreads_kunpeng()
    _setup_batched_gemm_woqs8_allthreads_kunpeng()
    _setup_batched_gemm_woqs8_allthreads_inplace_kunpeng()
    _setup_rope_kunpeng()
    _setup_rope_inplace_kunpeng()
    _setup_s8_gemm_pack_kunpeng()
    _setup_alloc_buffer()
    _setup_zero_()
    _setup_last_tokens()
    _setup_s8_s8_packed_gemm_bf16_dq_kunpeng()
    _setup_s8_s8_gemm_bf16_dq_kunpeng()
    _setup_bf16_gemm_pack_kunpeng()
    _setup_bf16_packed_gemm_kunpeng()
    _setup_bf16_small_output_gemm_kunpeng()
    _setup_bf16_small_output_gemm_workspace_kunpeng()
    _setup_bf16_packed_gemm_f32_kunpeng()
    _setup_grouped_topk_kunpeng()
    _setup_grouped_topk_inplace_kunpeng()
    _setup_load_balance_padded_tokens_kunpeng()
    _setup_remap_topk_ids_to_rank_slot_kunpeng()
    _setup_remap_topk_ids_to_rank_slot_dynamic_kunpeng()
    _setup_multinomial_kunpeng()
    _setup_shm_batched_allgather_kunpeng()
    _setup_shm_mla_q_alltoall_kunpeng()
    _setup_shm_mla_o_alltoall_kunpeng()
    _setup_shm_allreduce_kunpeng()
    _setup_shm_rdma_allreduce_kunpeng()
    _setup_shm_fence_kunpeng()
    _setup_shm_index_k_gather_kunpeng()
    _setup_shm_reduce_scatter_kunpeng()
    _setup_shm_dual_allgather_kunpeng()
    _setup_shm_allgather_kunpeng()
    _setup_bmm_kunpeng()
    _setup_embedding_kunpeng()
    _setup_silu_mul_quant_kunpeng()
    _setup_moe_silu_mul_quant_kunpeng()
    _setup_mul_scalar_add_kunpeng()
    _setup_moe_comm_barrier_kunpeng()
    _setup_moe_dispatch_send_kunpeng()
    _setup_moe_dispatch_recv_kunpeng()
    _setup_moe_combine_send_kunpeng()
    _setup_moe_combine_recv_kunpeng()
    _setup_moe_local_dispatch_kunpeng()
    _setup_moe_local_combine_send_kunpeng()
    _setup_moe_local_combine_recv_kunpeng()
    _setup_moe_local_sum_kunpeng()
    _setup_kupl_sdma_memcpy_chunked()
    _setup_kupl_sdma_kv_swapin()
    _setup_kupl_sdma_gqa_pages()
    _setup_kupl_sdma_kv_block_swapin()
    _setup_kupl_sdma_wait_all()
    _setup_kupl_sdma_set_kv_buffer()
    _setup_cat_kunpeng()
    _setup_contiguous_kunpeng()
    _setup_layernorm_kunpeng()
    _setup_repeat_interleave_kunpeng()
    _setup_set_kv_buffer_kunpeng()
    _setup_set_kv_buffer_2_kunpeng()
    _setup_kupl_sdma_set_kv_buffer_2()
    _setup_copy_kunpeng()
    _setup_print_hash_kunpeng()
    _setup_flash_mla_dense_decode_kunpeng()
    _setup_flash_mla_sparse_decode_kunpeng()
    _setup_dsa_topk_slots_kunpeng()
    _setup_fake_indexer_topk_kunpeng()
    _setup_fake_indexer_topk_mtp_kunpeng()
    _setup_paged_mqa_logits_topk_kunpeng()
    _setup_paged_mqa_logits_topk_fp8_kunpeng()
    _setup_paged_mqa_logits_scores_kunpeng()
    _setup_paged_mqa_logits_scores_fp8_kunpeng()
    _setup_indexer_radix_select_kunpeng()
    _setup_shm_scatter_topk_kunpeng()
    _setup_shm_allgather_rows_kunpeng()
    _setup_shm_allgather_if_kunpeng()
    _setup_index_k_shard_write_locs_kunpeng()
    _setup_set_index_k_fp8_buffer_kunpeng()
    _setup_batched_bgemm_kunpeng()
    _setup_batched_bgemm_inplace_kunpeng()
    _setup_shm_mla_o_alltoall_long_context_kunpeng()
    _setup_lc_mark_empty_lse_kunpeng()
    _setup_flash_mla_reduce_kunpeng()
    _setup_flash_attention_with_workspace_kunpeng()
    _setup_gather_split_latent_paged_kunpeng()
    _setup_gather_split_latent_paged_quant_kunpeng()
    _setup_flash_attention_varlen_with_workspace_kunpeng()
    _setup_quant_rows_kunpeng()
    _setup_s8_gemm_pack_rows_kunpeng()
    _setup_s8_s8_packed_gemm_bf16_dq_rows_kunpeng()
    _setup_cat_rows_kunpeng()
    _setup_contiguous_rows_kunpeng()
    _setup_bf16_gemm_pack_rows_kunpeng()
    _setup_bf16_packed_gemm_rows_kunpeng()
    _setup_pad_q_left_mtp_kunpeng()
    _setup_fill_mtp_pad_prefix_kunpeng()
    _setup_unpad_o_right_mtp_kunpeng()
    _setup_topk_convert_kunpeng()
    _setup_igemm_fusedmoe_gateup_kunpeng()
    _setup_igemm_fusedmoe_down_kunpeng()
    _setup_record_expert_activation_kunpeng()
    _setup_record_padded_expert_activation_kunpeng()
    _setup_moe_etp_dispatch_share_kunpeng()
    _setup_moe_etp_reduce_kunpeng()
    _setup_etp_remap_topk_ids_kunpeng()
    _setup_moe_etp_silu_quant_publish_pair_kunpeng()
    _setup_moe_etp_down_reduce_scatter_kunpeng()


setup()


# General tensor operations with explicit graph-owned output storage.
def _setup_tensor_operations():
    def unary_shape(x, kind):
        return [(tuple(x.shape), x.dtype)]
    def binary_shape(x, y, kind):
        return [(tuple(torch.broadcast_shapes(x.shape, y.shape)), x.dtype)]
    def scalar_shape(x, value, kind):
        return [(tuple(x.shape), torch.bool if kind == 2 else x.dtype)]
    def mean_shape(x):
        return [(tuple(x.shape[:-1]) + (1,), x.dtype)]
    def select_shape(x, indices):
        return [((indices.numel(),) + tuple(x.shape[1:]), x.dtype)]
    def where_shape(condition, x, y):
        return [(tuple(torch.broadcast_shapes(condition.shape, x.shape, y.shape)), x.dtype)]
    # Eager functions use the same algebra; registered C++ dispatch uses out APIs.
    unary = (torch.square, torch.sqrt, torch.reciprocal, torch.exp, torch.sigmoid,
             torch.nn.functional.silu)
    register_op('tensor_unary', unary_shape, lambda x, kind: unary[kind](x))
    register_op('tensor_binary', binary_shape,
                lambda x, y, kind: x + y if kind == 0 else x * y)
    register_op('tensor_scalar', scalar_shape,
                lambda x, value, kind: (x + value if kind == 0 else
                                       x * value if kind == 1 else x > value))
    register_op('tensor_mean_last', mean_shape, lambda x: x.mean(-1, keepdim=True))
    register_op('tensor_softplus', lambda x, beta, threshold: [(tuple(x.shape), x.dtype)],
                lambda x, beta, threshold: torch.nn.functional.softplus(x, beta, threshold))
    register_op('tensor_select', select_shape, lambda x, indices: x.index_select(0, indices))
    register_op('tensor_scatter', lambda *args: [],
                lambda x, indices, source: x.index_copy_(0, indices, source))
    register_op('tensor_where', where_shape, torch.where)

_setup_tensor_operations()


def _setup_bf16_small_output_gemm_kunpeng():
    def shape_infer(input, weight):
        assert input.dtype == weight.dtype == torch.bfloat16
        assert input.device.type == weight.device.type == "cpu"
        assert input.ndim == weight.ndim == 2
        assert input.is_contiguous() and weight.is_contiguous()
        assert 1 <= input.shape[0] <= 32 and input.shape[1] == 5120
        assert tuple(weight.shape) == (6, 5120)
        return [((input.shape[0], weight.shape[0]), input.dtype)]

    def eager_fn(input, weight):
        output = torch.empty((input.shape[0], weight.shape[0]), dtype=input.dtype)
        torch.ops.sgl_kernel.bf16_small_output_gemm_kunpeng(input, weight, output)
        return output

    register_op("bf16_small_output_gemm_kunpeng", shape_infer, eager_fn)


def _setup_bf16_small_output_gemm_workspace_kunpeng():
    def shape_infer(input, weight, workspace):
        assert input.dtype == weight.dtype == workspace.dtype == torch.bfloat16
        assert input.device.type == weight.device.type == workspace.device.type == "cpu"
        assert input.ndim == weight.ndim == 2 and workspace.ndim == 1
        assert (
            input.is_contiguous()
            and weight.is_contiguous()
            and workspace.is_contiguous()
        )
        assert 1 <= input.shape[0] <= 4096 and input.shape[1] == 5120
        assert tuple(weight.shape) == (6, 5120)
        assert workspace.numel() >= input.shape[0] * 32
        return [((input.shape[0], 6), input.dtype)]

    def eager_fn(input, weight, workspace):
        output = torch.empty((input.shape[0], 6), dtype=input.dtype)
        torch.ops.sgl_kernel.bf16_small_output_gemm_kunpeng.workspace(
            input, weight, workspace, output
        )
        return output

    register_op("bf16_small_output_gemm_workspace_kunpeng", shape_infer, eager_fn)

_setup_bf16_small_output_gemm_kunpeng()
_setup_bf16_small_output_gemm_workspace_kunpeng()

register_op('tensor_mm', lambda x, w: [((x.shape[0], w.shape[0]), x.dtype)],
            lambda x, w: torch.nn.functional.linear(x, w))
