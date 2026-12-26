# Copyright 2023-2024 SGLang Team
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

"""Inference-only DeepSeek NextN Speculative Decoding."""

import contextlib
import logging
import os
from typing import Iterable, Optional, Tuple

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.configs.model_config import is_deepseek_nsa
from sglang.srt.distributed import get_pp_group, get_tensor_model_parallel_world_size
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
from sglang.srt.layers.attention.nsa.utils import (
    can_nsa_cp_split,
    is_nsa_enable_prefill_cp,
    nsa_use_prefill_cp,
)
from sglang.srt.layers.dp_attention import (
    get_attention_cp_rank,
    get_attention_cp_size,
    get_attention_tp_group,
    get_attention_tp_rank,
    get_attention_tp_size,
    is_dp_attention_enabled,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ColumnParallelLinear, ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization import Fp8Config
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.cp_utils import (
    cp_all_gather_rerange_output,
    cp_split_and_rebuild_data,
    cp_split_and_rebuild_position,
    prepare_context_parallel_metadata,
)
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.graph import ops as kunpeng
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.deepseek_common.utils import enable_nextn_moe_bf16_cast_to_fp8
from sglang.srt.models.deepseek_v2 import DeepseekV2DecoderLayer, DeepseekV3ForCausalLM
from sglang.srt.models.utils import WeightsMapper
from sglang.srt.server_args import get_global_server_args
from sglang.srt.utils import BumpAllocator, add_prefix, is_cpu_920f, is_cuda, is_npu

logger = logging.getLogger(__name__)


_is_cuda = is_cuda()
_is_npu = is_npu()
_is_cpu_920f = is_cpu_920f()


class DeepseekModelNextN(nn.Module):

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if enable_nextn_moe_bf16_cast_to_fp8(quant_config):
            # refer to real DeepSeek V3 quant config
            moe_quant_config_override = Fp8Config(
                is_checkpoint_fp8_serialized=True,
                weight_block_size=[128, 128],
            )
        else:
            moe_quant_config_override = None

        if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
            logger.warning(
                "Overriding DeepseekV3ForCausalLMNextN quant config for modelopt_fp4 Deepseek model."
            )
            quant_config = None

        self.vocab_size = config.vocab_size

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            use_attn_tp_group=is_dp_attention_enabled(),
            prefix=add_prefix("embed_tokens", prefix),
        )

        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if _is_cpu_920f:
            self.eh_proj = ColumnParallelLinear(
                2 * config.hidden_size,
                config.hidden_size,
                bias=False,
                gather_output=False,
                quant_config=None,
                params_dtype=torch.bfloat16,
                prefix=add_prefix("eh_proj", prefix),
                tp_rank=get_attention_tp_rank(),
                tp_size=get_attention_tp_size(),
            )
        elif quant_config is not None and quant_config.get_name() == "quark":
            self.eh_proj = ReplicatedLinear(
                2 * config.hidden_size,
                config.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("eh_proj", prefix),
            )
        else:
            self.eh_proj = nn.Linear(
                2 * config.hidden_size, config.hidden_size, bias=False
            )

        self.rot_weight = None
        self.rot_weight_gemm = None
        if _is_npu or _is_cpu_920f:
            rot_weight_path = get_global_server_args().model_path + "/rot.safetensors"
            if os.path.isfile(rot_weight_path):
                self.rot_weight = load_file(rot_weight_path)
                self.rot_weight = self.rot_weight["rot.weight"]
                if _is_npu:
                    self.rot_weight = self.rot_weight.npu()
                elif _is_cpu_920f:
                    self.rot_weight_gemm = (
                        self.rot_weight.t().to(torch.bfloat16).contiguous()
                    )
                    torch.ops.sgl_kernel.bf16_gemm_prepack_kunpeng(
                        self.rot_weight_gemm,
                        get_global_server_args().max_prefill_tokens,
                    )

        self.alt_stream = (
            torch.cuda.Stream()
            if _is_cuda or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
            else None
        )

        layer_name = "decoder"
        if _is_npu and (
            get_global_server_args().speculative_draft_model_path
            == get_global_server_args().model_path
        ):
            layer_name = "layers." + str(config.num_hidden_layers)

        self.quant_config = quant_config
        self.decoder = DeepseekV2DecoderLayer(
            config,
            0,
            quant_config=quant_config,
            moe_quant_config_override=moe_quant_config_override,
            is_nextn=True,
            prefix=add_prefix(layer_name, prefix),
            alt_stream=self.alt_stream,
        )

        self.shared_head = nn.Module()
        self.shared_head.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.nsa_enable_prefill_cp = is_nsa_enable_prefill_cp()
        if self.nsa_enable_prefill_cp:
            self.cp_size = get_attention_cp_size()
        else:
            self.cp_size = None

        if _is_cpu_920f:
            from sglang.srt.hardware_backend.cpu_kunpeng.swap_manager import (
                KunpengSwapManager,
            )

            self.swap_mgr = KunpengSwapManager.get_instance()
            self.swap_moe_layer_indices = [0]

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
    ) -> torch.Tensor:
        if _is_npu and self.quant_config is None:
            os.environ["SGLANG_DEEPEP_BF16_DISPATCH"] = "1"
            os.environ["DEEP_NORMAL_MODE_USE_INT8_QUANT"] = "0"
        zero_allocator = BumpAllocator(
            buffer_size=2,
            dtype=torch.float32,
            device=(
                input_embeds.device if input_embeds is not None else input_ids.device
            ),
        )

        if _is_cpu_920f and self.swap_moe_layer_indices:
            self.swap_mgr.swap_expert_layer(
                0,
                self.decoder.mlp.experts.w13_weight,
                self.decoder.mlp.experts.w2_weight,
            )
        if _is_cpu_920f:
            self.swap_mgr.swap_kv_layer(
                0, forward_batch.token_to_kv_pool.get_key_buffer(0)
            )
            # DSA index-K: prefetch up to two draft full layers into the
            # ping-pong HBM mirrors (the MTP pool has at most one full layer).
            self.swap_mgr.swap_first_index_k_layers(forward_batch)

        if input_embeds is None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = input_embeds

        if hidden_states.shape[0] > 0:
            e_input = self.enorm(hidden_states)
            h_cond = forward_batch.spec_info.hidden_states
            if self.rot_weight is not None:
                if _is_cpu_920f:
                    h_in = h_cond
                    M, K = h_in.shape
                    N = self.rot_weight_gemm.shape[0]
                    tile_m, tile_n, tile_k = (
                        torch.ops.sgl_kernel.bgemm_find_optimal_tiling_plan(M, N, K)
                    )
                    blocks_in_k = K // tile_k
                    ws_numel = blocks_in_k * M * N + 1024 if blocks_in_k > 1 else 0
                    packed_h = kunpeng.bf16_gemm_pack_kunpeng(h_in, tile_m, tile_k)
                    h_cond = kunpeng.bf16_packed_gemm_kunpeng(
                        packed_h,
                        self.rot_weight_gemm,
                        kunpeng.alloc_buffer(
                            ws_numel,
                            dtype=torch.bfloat16,
                            alignment=envs.SGLANG_KUNPENG_MEMORY_ALIGNMENT.get(),
                        ),
                        32,
                        profile_name="bf16_packed_gemm_kunpeng@nextn.rot_weight",
                    )
                else:
                    h_cond = torch.matmul(h_cond, self.rot_weight)
            h_input = self.hnorm(h_cond)
            eh_input = kunpeng.cat_kunpeng(e_input, h_input, -1)

            if _is_cpu_920f:
                M, K = eh_input.shape
                N = self.eh_proj.weight.shape[0]
                tile_m, tile_n, tile_k = (
                    torch.ops.sgl_kernel.bgemm_find_optimal_tiling_plan(M, N, K)
                )
                blocks_in_k = K // tile_k
                ws_numel = blocks_in_k * M * N + 1024 if blocks_in_k > 1 else 0
                packed_eh = kunpeng.bf16_gemm_pack_kunpeng(eh_input, tile_m, tile_k)
                hidden_states = kunpeng.bf16_packed_gemm_kunpeng(
                    packed_eh,
                    self.eh_proj.weight,
                    kunpeng.alloc_buffer(
                        ws_numel,
                        dtype=torch.bfloat16,
                        alignment=envs.SGLANG_KUNPENG_MEMORY_ALIGNMENT.get(),
                    ),
                    32,
                    profile_name="bf16_packed_gemm_kunpeng@nextn.eh_proj",
                )
                hidden_states = get_attention_tp_group().batch_all_gather(
                    hidden_states,
                    dim=-1,
                    profile_name="shm_batched_allgather_kunpeng@nextn.eh_proj",
                )
            elif isinstance(self.eh_proj, ReplicatedLinear):
                hidden_states, _ = self.eh_proj(eh_input)
            else:
                hidden_states = self.eh_proj(eh_input)

        if nsa_use_prefill_cp(forward_batch, self.nsa_enable_prefill_cp):
            hidden_states = cp_split_and_rebuild_data(forward_batch, hidden_states)
            positions = cp_split_and_rebuild_position(forward_batch, positions)
        residual = None
        # DSA (NSA): read the top-k carried across MTP draft iterations
        # (IndexTopKShareState.mtp_iteration wraps EAGLEWorker.draft_forward;
        # step 0 sees None and recomputes via should_run_indexer's NextN
        # fallback, later steps reuse the published step-0 top-k).
        index_topk_share = IndexTopKShareState.from_mtp_carry(forward_batch)
        # Dedicated MTP row: record draft heat/pad; otherwise keep it excluded.
        record_draft = False
        if _is_cpu_920f and get_global_server_args().moe_a2a_backend == "kunpeng_cpu":
            from sglang.srt.eplb.expert_location import (
                get_global_expert_location_metadata,
            )

            metadata = get_global_expert_location_metadata()
            record_draft = metadata is not None and metadata.has_draft_layer
        record_ctx = (
            contextlib.nullcontext()
            if record_draft
            else get_global_expert_distribution_recorder().disable_this_region()
        )
        with record_ctx:
            hidden_states, residual, topk_indices = self.decoder(
                positions,
                hidden_states,
                forward_batch,
                residual,
                zero_allocator,
                prev_topk_indices=index_topk_share.topk_indices,
            )
        index_topk_share.update(topk_indices)
        index_topk_share.publish()

        if not forward_batch.forward_mode.is_idle():
            if residual is not None:
                hidden_states, _ = self.shared_head.norm(hidden_states, residual)
            else:
                hidden_states = self.shared_head.norm(hidden_states)

            if nsa_use_prefill_cp(forward_batch, self.nsa_enable_prefill_cp):
                # allgather + rerrange
                hidden_states = cp_all_gather_rerange_output(
                    hidden_states,
                    self.cp_size,
                    forward_batch,
                    torch.cuda.current_stream(),
                )

        if _is_npu and self.quant_config is None:
            os.environ["SGLANG_DEEPEP_BF16_DISPATCH"] = "0"
            os.environ["DEEP_NORMAL_MODE_USE_INT8_QUANT"] = "1"
        return hidden_states


class DeepseekV3ForCausalLMNextN(DeepseekV3ForCausalLM):

    # Support amd/DeepSeek-R1-0528-MXFP4 renaming: model.layers.61*.
    # Ref: HF config.json for amd/DeepSeek-R1-0528-MXFP4
    # https://huggingface.co/amd/DeepSeek-R1-0528-MXFP4/blob/main/config.json
    hf_to_sglang_mapper = WeightsMapper(
        orig_to_new_substr={
            "model.layers.61": "model.decoder",
        },
    )

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        self.config = config
        self.tp_size = get_tensor_model_parallel_world_size()
        self.quant_config = quant_config
        # if not set, model load will be broken in DeepseekV3ForCausalLM load_weights()
        self.pp_group = get_pp_group()
        self.determine_num_fused_shared_experts("DeepseekV3ForCausalLMNextN")
        self.use_nsa = is_deepseek_nsa(config)
        self.nsa_enable_prefill_cp = is_nsa_enable_prefill_cp()
        if self.nsa_enable_prefill_cp:
            self.cp_rank = get_attention_cp_rank()
            self.cp_size = get_attention_cp_size()
        else:
            self.cp_rank = None
            self.cp_size = None

        nextn_quant_config = quant_config
        # For quark, if the MTP layer is listed in exclude_layers, set quant_config to None.
        if nextn_quant_config is not None and nextn_quant_config.get_name() == "quark":
            from sglang.srt.layers.quantization.quark.utils import should_ignore_layer

            ckpt_prefix = f"model.layers.{config.num_hidden_layers}"
            mapped_prefix = self.hf_to_sglang_mapper._map_name(ckpt_prefix)
            if should_ignore_layer(mapped_prefix, nextn_quant_config.exclude_layers):
                nextn_quant_config = None

        self.model = DeepseekModelNextN(
            config, nextn_quant_config, prefix=add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("model.shared_head.head", prefix),
            use_attn_tp_group=get_global_server_args().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(config)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        # TODO current just support prefill batch=1 and len(input_ids) > self.cp_size * 2
        if self.nsa_enable_prefill_cp:
            if can_nsa_cp_split(
                len(input_ids), self.cp_size, self.use_nsa, forward_batch
            ):
                forward_batch.attn_cp_metadata = prepare_context_parallel_metadata(
                    len(input_ids),
                    self.cp_rank,
                    self.cp_size,
                    forward_batch.seq_lens_cpu.tolist(),
                )
        hidden_states = self.model(input_ids, positions, forward_batch)
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        super().load_weights(weights, is_nextn=True)


EntryClass = [DeepseekV3ForCausalLMNextN]
