from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.configs.model_config import (
    dsa_layer_skips_topk,
    get_nsa_index_head_dim,
    is_deepseek_nsa,
    leading_full_indexer_layers,
    leading_indexer_layer_ids,
)
from sglang.srt.distributed.parallel_state import (
    get_pp_group,
    get_tp_group,
    get_world_group,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import get_attention_tp_size
from sglang.srt.mem_cache.allocator import (
    PagedTokenToKVPoolAllocator,
    TokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.hisparse_memory_pool import (
    HiSparseNSATokenToKVPool,
    HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    HybridReqToTokenPool,
    MHATokenToKVPool,
    MHATokenToKVPoolFP4,
    MLATokenToKVPool,
    MLATokenToKVPoolFP4,
    NSATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool, SWATokenToKVPoolAllocator
from sglang.srt.utils.common import (
    get_available_gpu_memory,
    is_cpu_920f,
    is_float4_e2m1fn_x2,
    is_hip,
    is_kunpeng_swap_index_k_in,
    is_npu,
    is_cpu,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig


# the ratio of mamba cache pool size to max_running_requests
MAMBA_CACHE_SIZE_MAX_RUNNING_REQUESTS_RATIO = 3
MAMBA_CACHE_V2_ADDITIONAL_RATIO_OVERLAP = 2
MAMBA_CACHE_V2_ADDITIONAL_RATIO_NO_OVERLAP = 1

logger = logging.getLogger(__name__)

_is_npu = is_npu()
_is_hip = is_hip()
_is_cpu_920f = is_cpu_920f()


class ModelRunnerKVCacheMixin:

    def _profile_available_bytes(self: ModelRunner, pre_model_load_memory: int) -> int:
        if self.pp_size > 1:
            pp_group = get_pp_group()
            post_model_load_memory = get_available_gpu_memory(
                self.device,
                self.gpu_id,
                distributed=True,
                cpu_group=pp_group.cpu_group,
            )

            # In PP mode each stage only holds a slice of the layers, but the
            # MoE stages still load tens of GB of expert weights plus the PP/EP
            # comm buffers, so post_model_load_memory is already close to zero.
            # The original reservation pre * (1 - mem_fraction_static) is
            # anchored on the total free memory and can exceed post, producing a
            # negative rest_memory. Anchor the activation headroom on post
            # instead so the KV cache stays non-negative.
            rest_memory = post_model_load_memory * self.mem_fraction_static
        else:
            post_model_load_memory = get_available_gpu_memory(
                self.device,
                self.gpu_id,
                distributed=get_tp_group().world_size > 1,
                cpu_group=get_tp_group().cpu_group,
            )

            rest_memory = post_model_load_memory - pre_model_load_memory * (
                1 - self.mem_fraction_static
            )
        if self.mambaish_config is not None:
            rest_memory = self.handle_max_mamba_cache(rest_memory)

        rest_bytes = int(rest_memory * (1 << 30))  # return in bytes
        self._log_profile(pre_model_load_memory, post_model_load_memory, rest_bytes)
        shared_bytes = self._shared_pool_available_bytes()
        if shared_bytes is None:
            return rest_bytes
        logger.info(
            "[kv-share] KV pool budget %.2f GiB from the group's NUMA nodes "
            "(the per-rank profiled value was %.2f GiB); --max-total-tokens "
            "still caps it",
            shared_bytes / 2**30,
            rest_bytes / 2**30,
        )
        return shared_bytes

    def _log_profile(
        self: ModelRunner,
        pre_model_load_memory: float,
        post_model_load_memory: float,
        rest_bytes: int,
    ) -> None:
        """Print every term of the per-rank memory profile.

        ``get_available_gpu_memory`` describes "device memory free after the
        weights are loaded" and, on the CPU platform, that figure already
        counts tmpfs pages (our own /dev/shm segments included) as used. With
        no visibility into the arithmetic, a small ``rest`` looks like a bug,
        so log the formula and each input.
        """
        formula = (
            f"post({post_model_load_memory:.2f}) * mem_fraction_static"
            f"({self.mem_fraction_static:.2f})"
            if self.pp_size > 1
            else f"post({post_model_load_memory:.2f}) - "
            f"pre({pre_model_load_memory:.2f}) * "
            f"(1 - {self.mem_fraction_static:.2f})"
        )
        cpu_note = (
            "; on CPU each figure is psutil available / NUMA node count, and "
            "tmpfs (/dev/shm) segments already count as used"
            if self.device == "cpu"
            else ""
        )
        logger.info(
            "KV cache memory profile: %s = %.2f GiB%s%s",
            formula,
            rest_bytes / 2**30,
            " (mamba cache already subtracted)" if self.mambaish_config else "",
            cpu_note,
        )

    def _shared_pool_available_bytes(self: ModelRunner) -> Optional[int]:
        """Budget for the group-shared KV pool / index-K shard, else ``None``.

        One segment serves the whole group, so the ceiling is the free memory
        of the group's NUMA nodes -- not the per-rank figure profiled above,
        which would otherwise clamp ``--max-total-tokens`` back to a single
        rank's share and cancel the benefit of sharing.

        In index-K slice mode the pool is NOT shared: every rank's shard sits
        entirely on its own node, so the ceiling is that single node's free
        memory (see ``index_k_shard.slice_pool_budget_bytes``).

        All ranks must agree (the pools are built with identical geometry and
        the header check compares them), so take a MIN over the same tp group
        ``get_available_gpu_memory`` uses: every rank ends up with the tightest
        group on the host instead of its own number.
        """
        from sglang.srt.hardware_backend.cpu_kunpeng.index_k_shard import (
            slice_pool_budget_bytes,
        )
        from sglang.srt.hardware_backend.cpu_kunpeng.shared_kv_pool import (
            group_pool_budget_bytes,
        )

        budget = group_pool_budget_bytes(self)
        if budget is None:
            budget = slice_pool_budget_bytes(self)
        if budget is None:
            return None
        if get_tp_group().world_size > 1:
            tensor = torch.tensor(budget, dtype=torch.int64)
            torch.distributed.all_reduce(
                tensor,
                op=torch.distributed.ReduceOp.MIN,
                group=get_tp_group().cpu_group,
            )
            budget = int(tensor.item())
        return budget

    def handle_max_mamba_cache(self: ModelRunner, total_rest_memory):
        config = self.mambaish_config
        server_args = self.server_args
        assert config is not None

        # reserve the memory for the intermediate mamba states used for spec dec
        if not self.spec_algorithm.is_none():
            assert server_args.speculative_num_draft_tokens is not None
            assert server_args.max_running_requests is not None

            max_running_requests = server_args.max_running_requests // (
                self.dp_size if server_args.enable_dp_attention else 1
            )
            mamba_state_intermediate_size = (
                config.mamba2_cache_params.mamba_cache_per_req
                * max_running_requests
                * server_args.speculative_num_draft_tokens
            )
            total_rest_memory = total_rest_memory - (
                mamba_state_intermediate_size / (1 << 30)
            )

        if server_args.max_mamba_cache_size is not None:
            # Use explicitly set max_mamba_cache_size
            server_args.max_mamba_cache_size = server_args.max_mamba_cache_size // (
                server_args.dp_size if server_args.enable_dp_attention else 1
            )
        elif (
            server_args.disable_radix_cache
            and server_args.max_running_requests is not None
        ):
            # Use explicitly set max_running_requests when radix cache is disabled
            server_args.max_mamba_cache_size = server_args.max_running_requests // (
                server_args.dp_size if server_args.enable_dp_attention else 1
            )
        else:
            # Use ratio-based calculation to auto-fit available memory
            assert config.mamba2_cache_params.mamba_cache_per_req > 0

            # allocate the memory based on the ratio between mamba state memory vs. full kv cache memory
            # solve the equations:
            # 1. mamba_state_memory + full_kv_cache_memory == total_rest_memory
            # 2. mamba_state_memory / full_kv_cache_memory == server_args.mamba_full_memory_ratio
            mamba_state_memory_raw = (
                total_rest_memory
                * server_args.mamba_full_memory_ratio
                / (1 + server_args.mamba_full_memory_ratio)
            )
            # calculate the max_mamba_cache_size based on the given total mamba memory
            server_args.max_mamba_cache_size = int(
                (mamba_state_memory_raw * (1 << 30))
                // config.mamba2_cache_params.mamba_cache_per_req
            )

        mamba_state_memory = (
            server_args.max_mamba_cache_size
            * config.mamba2_cache_params.mamba_cache_per_req
            / (1 << 30)
        )
        return total_rest_memory - mamba_state_memory

    def calculate_mla_kv_cache_dim(self: ModelRunner) -> int:
        is_nsa_model = is_deepseek_nsa(self.model_config.hf_config)
        kv_cache_dtype = self.kv_cache_dtype
        kv_lora_rank = self.model_config.kv_lora_rank
        qk_rope_head_dim = self.model_config.qk_rope_head_dim
        kv_cache_dim = kv_lora_rank + qk_rope_head_dim  # default mla kv cache dim

        # For non-NSA models, MLA kv cache dim is simply kv_lora_rank + qk_rope_head_dim
        if not is_nsa_model:
            return kv_cache_dim

        # TRTLLM backend does not override kv_cache_dim for MLA kv cache
        # Assuming nsa prefill and decode backends are the same when using trtllm MLA backend,
        # since it is not compatible for trtllm and other mla attn backend due to the different
        # kv cache layout.
        if (
            self.server_args.nsa_prefill_backend == "trtllm"
            or self.server_args.nsa_decode_backend == "trtllm"
        ):
            return kv_cache_dim

        # On HIP with TileLang backend, keep the default MLA KV cache dimension.
        # FP8 attention uses the nope(512 fp8) + rope(64 fp8) layout, without extra per-block scales.
        if _is_hip and (
            self.server_args.nsa_prefill_backend == "tilelang"
            or self.server_args.nsa_decode_backend == "tilelang"
        ):
            return kv_cache_dim

        quant_block_size = NSATokenToKVPool.quant_block_size
        rope_storage_dtype = NSATokenToKVPool.rope_storage_dtype
        # Calculate override_kv_cache_dim for FP8 storage in backends that use scaled KV layout (excluding TRTLLM and HIP+TileLang).
        # kv_lora_rank + scale storage (kv_lora_rank // quant_block_size * 4 bytes) + rope dimension storage
        # Note: rope dimension is stored in original dtype (bf16), not quantized to fp8
        if kv_cache_dtype == torch.float8_e4m3fn:
            assert (
                kv_lora_rank % quant_block_size == 0
            ), f"kv_lora_rank {kv_lora_rank} must be multiple of quant_block_size {quant_block_size}"

            return (
                kv_lora_rank
                + kv_lora_rank // quant_block_size * 4
                + qk_rope_head_dim * rope_storage_dtype.itemsize
            )

        return kv_cache_dim

    def _calculate_mamba_ratio(self: ModelRunner) -> int:
        if self.server_args.disable_radix_cache:
            return 1

        additional_ratio = 0
        if self.server_args.enable_mamba_extra_buffer():
            # ping-pong buffer size is 2 when overlap schedule is on, 1 otherwise.
            if not self.server_args.disable_overlap_schedule:
                additional_ratio = MAMBA_CACHE_V2_ADDITIONAL_RATIO_OVERLAP
            else:
                additional_ratio = MAMBA_CACHE_V2_ADDITIONAL_RATIO_NO_OVERLAP

        return MAMBA_CACHE_SIZE_MAX_RUNNING_REQUESTS_RATIO + additional_ratio

    def _init_pools(self: ModelRunner):
        """Initialize the memory pools."""
        max_num_reqs = self.max_running_requests

        # Initialize req_to_token_pool
        if self.req_to_token_pool is None:
            # FIXME(lsyin): this is the temporary fix for the context length issue when using speculative decoding
            extra_max_context_len = 4
            if self.server_args.speculative_num_draft_tokens is not None:
                extra_max_context_len += self.server_args.speculative_num_draft_tokens

            if self.server_args.disaggregation_mode == "decode":
                from sglang.srt.disaggregation.decode import (
                    DecodeReqToTokenPool,
                    HybridMambaDecodeReqToTokenPool,
                )

                pre_alloc_size = envs.SGLANG_DISAGGREGATION_NUM_PRE_ALLOCATE_REQS.get()
                # Only the opt-in Kunpeng Qwen recipe changes the small-pool
                # override. Other models retain the upstream 2x rule.
                qwen_capacity = (
                    _is_cpu_920f and os.environ.get("SGLANG_KUNPENG_QWEN") == "1"
                    and envs.SGLANG_DISAGGREGATION_NUM_PRE_ALLOCATE_REQS.is_set()
                )
                if max_num_reqs <= 32 and not qwen_capacity:
                    pre_alloc_size = max_num_reqs * 2
                if qwen_capacity and pre_alloc_size < 0:
                    raise ValueError("SGLANG_DISAGGREGATION_NUM_PRE_ALLOCATE_REQS must be nonnegative")
                if config := self.mambaish_config:
                    self.req_to_token_pool = HybridMambaDecodeReqToTokenPool(
                        size=max_num_reqs,
                        max_context_len=self.model_config.context_len
                        + extra_max_context_len,
                        device=self.device,
                        enable_memory_saver=self.server_args.enable_memory_saver,
                        cache_params=config.mamba2_cache_params,
                        mamba_layer_ids=(
                            [
                                i
                                for i in config.mamba2_cache_params.layers
                                if self.start_layer <= i < self.end_layer
                            ]
                        ),
                        speculative_num_draft_tokens=self.server_args.speculative_num_draft_tokens,
                        enable_mamba_extra_buffer=self.server_args.enable_mamba_extra_buffer(),
                        pre_alloc_size=pre_alloc_size,
                        enable_overlap_schedule=not self.server_args.disable_overlap_schedule,
                        mamba_size=self.server_args.max_mamba_cache_size,
                        start_layer=self.start_layer,
                    )
                else:
                    self.req_to_token_pool = DecodeReqToTokenPool(
                        size=max_num_reqs,
                        max_context_len=self.model_config.context_len
                        + extra_max_context_len,
                        device=self.device,
                        enable_memory_saver=self.server_args.enable_memory_saver,
                        pre_alloc_size=pre_alloc_size,
                    )
            elif config := self.mambaish_config:
                from sglang.srt.mem_cache.memory_pool import MambaPool
                factory = getattr(self.model, "get_mamba_pool_type", None)
                self.req_to_token_pool = HybridReqToTokenPool(
                    mamba_pool_type=(factory(self.device, self.server_args.enable_mamba_extra_buffer())
                                     if factory else MambaPool),
                    size=max_num_reqs,
                    mamba_size=self.server_args.max_mamba_cache_size,
                    mamba_spec_state_size=max_num_reqs,
                    max_context_len=self.model_config.context_len
                    + extra_max_context_len,
                    device=self.device,
                    enable_memory_saver=self.server_args.enable_memory_saver,
                    cache_params=config.mamba2_cache_params,
                    mamba_layer_ids=(
                        [
                            i
                            for i in config.mamba2_cache_params.layers
                            if self.start_layer <= i < self.end_layer
                        ]
                    ),
                    enable_mamba_extra_buffer=self.server_args.enable_mamba_extra_buffer(),
                    speculative_num_draft_tokens=self.server_args.speculative_num_draft_tokens,
                    enable_overlap_schedule=not self.server_args.disable_overlap_schedule,
                    start_layer=self.start_layer,
                )
            else:
                self.req_to_token_pool = ReqToTokenPool(
                    size=max_num_reqs,
                    max_context_len=self.model_config.context_len
                    + extra_max_context_len,
                    device=self.device,
                    enable_memory_saver=self.server_args.enable_memory_saver,
                )
        else:
            # Draft worker shares req_to_token_pool with the target worker.
            assert self.is_draft_worker

        # Initialize token_to_kv_pool
        is_nsa_model = is_deepseek_nsa(self.model_config.hf_config)

        # Check out-of-tree platform (plugin system) first
        from sglang.srt.platforms import current_platform

        # Hybrid target and MHA draft use the same storage contract. Leave
        # external platforms and non-MHA pool selection to their own branches.
        mha_factory, bind_index = None, None
        if self.device == "cpu" and not self.use_mla_backend and not current_platform.is_out_of_tree():
            factory = getattr(self.model, "get_mha_pool_factory", None)
            if factory is not None:
                mha_factory, bind_index = factory(self)

        if current_platform.is_out_of_tree() and not self.mambaish_config:
            if self.use_mla_backend and is_nsa_model:
                PoolCls = current_platform.get_nsa_kv_pool_cls()
                self.token_to_kv_pool = PoolCls(
                    self.max_total_num_tokens,
                    page_size=self.page_size,
                    dtype=self.kv_cache_dtype,
                    kv_lora_rank=self.model_config.kv_lora_rank,
                    qk_rope_head_dim=self.model_config.qk_rope_head_dim,
                    layer_num=self.num_effective_layers,
                    device=self.device,
                    kv_cache_dim=self.calculate_mla_kv_cache_dim(),
                    enable_memory_saver=self.server_args.enable_memory_saver,
                    start_layer=self.start_layer,
                    end_layer=self.end_layer,
                    index_head_dim=get_nsa_index_head_dim(self.model_config.hf_config),
                )
            elif self.use_mla_backend:
                PoolCls = current_platform.get_mla_kv_pool_cls()
                self.token_to_kv_pool = PoolCls(
                    self.max_total_num_tokens,
                    page_size=self.page_size,
                    dtype=self.kv_cache_dtype,
                    kv_lora_rank=self.model_config.kv_lora_rank,
                    qk_rope_head_dim=self.model_config.qk_rope_head_dim,
                    index_head_dim=(
                        self.model_config.index_head_dim if is_nsa_model else None
                    ),
                    layer_num=self.num_effective_layers,
                    device=self.device,
                    enable_memory_saver=self.server_args.enable_memory_saver,
                    start_layer=self.start_layer,
                    end_layer=self.end_layer,
                )
            else:
                PoolCls = current_platform.get_mha_kv_pool_cls()
                self.token_to_kv_pool = PoolCls(
                    self.max_total_num_tokens,
                    page_size=self.page_size,
                    dtype=self.kv_cache_dtype,
                    head_num=self.model_config.get_num_kv_heads(
                        get_attention_tp_size()
                    ),
                    head_dim=self.model_config.head_dim,
                    layer_num=self.num_effective_layers,
                    device=self.device,
                    enable_memory_saver=self.server_args.enable_memory_saver,
                    start_layer=self.start_layer,
                    end_layer=self.end_layer,
                )
        elif (
            self.server_args.attention_backend == "ascend" and not self.mambaish_config
        ):
            if self.is_hybrid_swa:
                from sglang.srt.hardware_backend.npu.memory_pool_npu import (
                    NPUMHATokenToKVPool,
                )

                kwargs = {}
                if self.is_hybrid_swa_compress:
                    kwargs = {
                        "swa_head_num": max(
                            1,
                            self.model_config.hf_text_config.swa_num_key_value_heads
                            // get_attention_tp_size(),
                        ),
                        "swa_head_dim": self.model_config.hf_text_config.swa_head_dim,
                        "swa_v_head_dim": self.model_config.hf_text_config.swa_v_head_dim,
                        "v_head_dim": self.model_config.hf_text_config.v_head_dim,
                    }
                self.token_to_kv_pool = SWAKVPool(
                    size=self.full_max_total_num_tokens,
                    size_swa=self.swa_max_total_num_tokens,
                    page_size=self.page_size,
                    dtype=self.kv_cache_dtype,
                    head_num=self.model_config.get_num_kv_heads(
                        get_attention_tp_size()
                    ),
                    head_dim=self.model_config.head_dim,
                    swa_attention_layer_ids=self.model_config.swa_attention_layer_ids,
                    full_attention_layer_ids=self.model_config.full_attention_layer_ids,
                    enable_kvcache_transpose=False,
                    device=self.device,
                    token_to_kv_pool_class=NPUMHATokenToKVPool,
                    **kwargs,
                )
            elif self.use_mla_backend:
                from sglang.srt.hardware_backend.npu.memory_pool_npu import (
                    NPUMLATokenToKVPool,
                )

                self.token_to_kv_pool = NPUMLATokenToKVPool(
                    self.max_total_num_tokens,
                    page_size=self.page_size,
                    dtype=self.kv_cache_dtype,
                    kv_lora_rank=self.model_config.kv_lora_rank,
                    qk_rope_head_dim=self.model_config.qk_rope_head_dim,
                    index_head_dim=(
                        self.model_config.index_head_dim if is_nsa_model else None
                    ),
                    layer_num=self.num_effective_layers,
                    device=self.device,
                    enable_memory_saver=self.server_args.enable_memory_saver,
                    start_layer=self.start_layer,
                    end_layer=self.end_layer,
                )
            else:
                from sglang.srt.hardware_backend.npu.memory_pool_npu import (
                    NPUMHATokenToKVPool,
                )

                self.token_to_kv_pool = NPUMHATokenToKVPool(
                    self.max_total_num_tokens,
                    page_size=self.page_size,
                    dtype=self.kv_cache_dtype,
                    head_num=self.model_config.get_num_kv_heads(
                        get_attention_tp_size()
                    ),
                    head_dim=self.model_config.head_dim,
                    layer_num=self.num_effective_layers,
                    device=self.device,
                    enable_memory_saver=self.server_args.enable_memory_saver,
                    start_layer=self.start_layer,
                    end_layer=self.end_layer,
                )
        elif self.use_mla_backend and is_nsa_model:
            nsa_pool_kwargs = dict(
                size=self.max_total_num_tokens,
                page_size=self.page_size,
                dtype=self.kv_cache_dtype,
                kv_lora_rank=self.model_config.kv_lora_rank,
                qk_rope_head_dim=self.model_config.qk_rope_head_dim,
                layer_num=self.num_effective_layers,
                device=self.device,
                kv_cache_dim=self.calculate_mla_kv_cache_dim(),
                enable_memory_saver=self.server_args.enable_memory_saver,
                start_layer=self.start_layer,
                end_layer=self.end_layer,
                index_head_dim=get_nsa_index_head_dim(self.model_config.hf_config),
            )
            if self.enable_hisparse:
                from sglang.srt.mem_cache.sparsity import parse_hisparse_config

                hisparse_cfg = parse_hisparse_config(self.server_args)
                nsa_pool_kwargs["host_to_device_ratio"] = (
                    hisparse_cfg.host_to_device_ratio
                )
                self.token_to_kv_pool = HiSparseNSATokenToKVPool(**nsa_pool_kwargs)
            elif _is_cpu_920f:
                # Kunpeng 920F: flat index-K pool (bf16 or fp8 e4m3 with
                # SGLANG_KUNPENG_INDEXER_K_FP8); shared (skip-topk) layers
                # get no index-K buffer.
                from sglang.srt.hardware_backend.cpu_kunpeng.memory_pool_kunpeng import (
                    KunpengNSATokenToKVPool,
                )

                # fp8 index-K + PD disaggregation is supported: the codes
                # transfer via get_state_buf_infos (one entry per layer) and
                # the per-token ue8m0 scale bytes via the parallel
                # get_state_scale_buf_infos list, both sliced identically by
                # the PD layer mapping. The transfer is raw bytes, so a
                # prefill/decode flag mismatch is rejected per-request at
                # registration time (see maybe_send_extra).

                kunpeng_kwargs = {
                    k: v for k, v in nsa_pool_kwargs.items() if k != "kv_cache_dim"
                }
                kunpeng_kwargs["skip_topk_layers"] = [
                    dsa_layer_skips_topk(self.model_config.hf_config, layer_id)
                    for layer_id in range(
                        self.start_layer,
                        self.start_layer + self.num_effective_layers,
                    )
                ]

                # Leading FULL indexers (GLM-5.3: layers 0/1/2) run
                # back-to-back, so the single recycled HBM index-K swap buffer
                # cannot hide its whole-pool DDR->HBM DMA under shared-layer
                # compute. Keep that leading run in DDR (direct read/write)
                # and start the swap at the 4th indexer (the first full layer
                # after a shared gap). Derived from the model config: models
                # without a shared gap (or with a single leading full indexer)
                # keep legacy behaviour.
                # With block-wise index-K swap these layers must keep the
                # ORIGINAL DDR indexer block table; only the swapped layers
                # use the compacted remapped one (see nsa_indexer.py and
                # kunpeng_graph_runner._build_graph_inputs).
                if is_kunpeng_swap_index_k_in():
                    leading_count = leading_full_indexer_layers(
                        self.model_config.hf_config
                    )
                    # The direct-DDR run is exactly the leading run (GLM-5.3:
                    # 0/1/2). Degenerate models (no leading run) keep their
                    # legacy all-swap behaviour rather than silently turning
                    # layer 0 into a direct layer.
                    leading_ids = leading_indexer_layer_ids(
                        self.model_config.hf_config, leading_count
                    )
                    kunpeng_kwargs["index_k_direct_layers"] = leading_ids
                    kunpeng_kwargs["index_k_leading_direct_layers"] = leading_ids
                    logger.info(
                        "Kunpeng index-K swap: direct-DDR layers %s "
                        "(the leading run); swap starts at the next "
                        "full indexer",
                        sorted(leading_ids),
                    )

                # --- shared pools (920F GLM-5) ---------------------------
                # Two independent switches, both off by default: the KV pool
                # (SGLANG_KUNPENG_KV_SHARE_GROUP) and the DSA index-K pool
                # (SGLANG_KUNPENG_INDEXER_SHARE_GROUP). Each enabled kind is
                # built DIRECTLY on its own POSIX shm segment: the group leader
                # creates it on its own NUMA node, the other ranks attach, and
                # NO rank allocates a private buffer of that kind. Any failure
                # raises SharedKvPoolError and aborts startup -- there is
                # deliberately NO fallback to per-rank pools.
                # With both switches off this block is a no-op. A value of 1
                # means no sharing (alias of 0) and is skipped as well; only
                # group sizes > 1 enter the shared-pool path.
                if (
                    envs.SGLANG_KUNPENG_KV_SHARE_GROUP.get() > 1
                    or envs.SGLANG_KUNPENG_INDEXER_SHARE_GROUP.get() > 1
                ):
                    from sglang.srt.hardware_backend.cpu_kunpeng.shared_kv_pool import (
                        shared_pool_requests,
                    )

                    kunpeng_kwargs["shared_pool_requests"] = shared_pool_requests(
                        self
                    )

                # --- private index-K sharding (920F GLM-5) ----------------
                # SGLANG_KUNPENG_INDEXER_SLICE_GROUP>1: every rank keeps only
                # its own 1/N of the index-K rows in a private MPOL_BIND-ed
                # segment instead of sharing one interleaved segment. Built
                # before the pool so a misconfiguration aborts before any
                # memory is touched; mutually exclusive with the shared
                # index-K segment above (the request builder rejects that).
                from sglang.srt.hardware_backend.cpu_kunpeng.index_k_shard import (
                    index_k_slice_request,
                )

                kunpeng_kwargs["index_k_slice_request"] = index_k_slice_request(self)

                self.token_to_kv_pool = KunpengNSATokenToKVPool(**kunpeng_kwargs)
            else:
                self.token_to_kv_pool = NSATokenToKVPool(**nsa_pool_kwargs)
        elif self.use_mla_backend and not self.mambaish_config:
            assert not is_nsa_model
            if is_float4_e2m1fn_x2(self.kv_cache_dtype):
                self.token_to_kv_pool = MLATokenToKVPoolFP4(
                    self.max_total_num_tokens,
                    page_size=self.page_size,
                    dtype=self.kv_cache_dtype,
                    kv_lora_rank=self.model_config.kv_lora_rank,
                    qk_rope_head_dim=self.model_config.qk_rope_head_dim,
                    layer_num=self.num_effective_layers,
                    device=self.device,
                    enable_memory_saver=self.server_args.enable_memory_saver,
                    start_layer=self.start_layer,
                    end_layer=self.end_layer,
                )
            else:
                self.token_to_kv_pool = MLATokenToKVPool(
                    self.max_total_num_tokens,
                    page_size=self.page_size,
                    dtype=self.kv_cache_dtype,
                    kv_lora_rank=self.model_config.kv_lora_rank,
                    qk_rope_head_dim=self.model_config.qk_rope_head_dim,
                    layer_num=self.num_effective_layers,
                    device=self.device,
                    enable_memory_saver=self.server_args.enable_memory_saver,
                    start_layer=self.start_layer,
                    end_layer=self.end_layer,
                )
        else:
            if self.is_hybrid_swa:
                kwargs = {}
                if self.is_hybrid_swa_compress:
                    kwargs = {
                        "swa_head_num": max(
                            1,
                            self.model_config.hf_text_config.swa_num_key_value_heads
                            // get_attention_tp_size(),
                        ),
                        "swa_head_dim": self.model_config.hf_text_config.swa_head_dim,
                        "swa_v_head_dim": self.model_config.hf_text_config.swa_v_head_dim,
                        "v_head_dim": self.model_config.hf_text_config.v_head_dim,
                    }
                self.token_to_kv_pool = SWAKVPool(
                    size=self.full_max_total_num_tokens,
                    size_swa=self.swa_max_total_num_tokens,
                    page_size=self.page_size,
                    dtype=self.kv_cache_dtype,
                    head_num=self.model_config.get_num_kv_heads(
                        get_attention_tp_size()
                    ),
                    head_dim=self.model_config.head_dim,
                    swa_attention_layer_ids=self.model_config.swa_attention_layer_ids,
                    full_attention_layer_ids=self.model_config.full_attention_layer_ids,
                    enable_kvcache_transpose=False,
                    device=self.device,
                    **kwargs,
                )
            elif config := self.mambaish_config:
                extra_args = {}
                if self.use_mla_backend:
                    extra_args = {
                        "kv_lora_rank": self.model_config.kv_lora_rank,
                        "qk_rope_head_dim": self.model_config.qk_rope_head_dim,
                    }
                if mha_factory is not None:
                    extra_args["mha_pool_factory"] = mha_factory
                self.token_to_kv_pool = HybridLinearKVPool(
                    page_size=self.page_size,
                    size=self.max_total_num_tokens,
                    dtype=self.kv_cache_dtype,
                    head_num=self.model_config.get_num_kv_heads(
                        get_attention_tp_size()
                    ),
                    head_dim=self.model_config.head_dim,
                    # if draft worker, we only need 1 attention layer's kv pool
                    full_attention_layer_ids=(
                        [0]
                        if self.is_draft_worker
                        else [
                            i
                            for i in config.full_attention_layer_ids
                            if self.start_layer <= i < self.end_layer
                        ]
                    ),
                    enable_kvcache_transpose=False,
                    device=self.device,
                    mamba_pool=self.req_to_token_pool.mamba_pool,
                    enable_memory_saver=self.server_args.enable_memory_saver,
                    use_mla=self.use_mla_backend,
                    start_layer=self.start_layer,
                    end_layer=self.end_layer,
                    **extra_args,
                )
            else:
                if is_float4_e2m1fn_x2(self.kv_cache_dtype):
                    self.token_to_kv_pool = MHATokenToKVPoolFP4(
                        self.max_total_num_tokens,
                        page_size=self.page_size,
                        dtype=self.kv_cache_dtype,
                        head_num=self.model_config.get_num_kv_heads(
                            get_attention_tp_size()
                        ),
                        head_dim=self.model_config.head_dim,
                        v_head_dim=self.model_config.v_head_dim,
                        layer_num=self.num_effective_layers,
                        device=self.device,
                        enable_memory_saver=self.server_args.enable_memory_saver,
                        start_layer=self.start_layer,
                        end_layer=self.end_layer,
                        enable_alt_stream=not self.server_args.enable_pdmux,
                        enable_kv_cache_copy=(
                            self.server_args.speculative_algorithm is not None
                            and not (
                                self.device == "cpu"
                                and getattr(self, "borrowed_qwen_target_runner", None)
                                is not None
                            )
                        ),
                    )
                else:
                    self.token_to_kv_pool = (mha_factory or MHATokenToKVPool)(
                        self.max_total_num_tokens,
                        page_size=self.page_size,
                        dtype=self.kv_cache_dtype,
                        head_num=self.model_config.get_num_kv_heads(
                            get_attention_tp_size()
                        ),
                        head_dim=self.model_config.head_dim,
                        v_head_dim=self.model_config.v_head_dim,
                        layer_num=self.num_effective_layers,
                        device=self.device,
                        enable_memory_saver=self.server_args.enable_memory_saver,
                        start_layer=self.start_layer,
                        end_layer=self.end_layer,
                        enable_alt_stream=not self.server_args.enable_pdmux,
                        enable_kv_cache_copy=(
                            self.server_args.speculative_algorithm is not None
                            and not (
                                self.device == "cpu"
                                and getattr(self, "borrowed_qwen_target_runner", None)
                                is not None
                            )
                        ),
                    )

        if bind_index is not None:
            bind_index()

        # Initialize token_to_kv_pool_allocator
        need_sort = self.server_args.disaggregation_mode in ("decode", "prefill")
        if self.token_to_kv_pool_allocator is None:
            if current_platform.is_out_of_tree():
                AllocatorCls = current_platform.get_paged_allocator_cls()
                self.token_to_kv_pool_allocator = AllocatorCls(
                    self.max_total_num_tokens,
                    page_size=self.page_size,
                    dtype=self.kv_cache_dtype,
                    device=self.device,
                    kvcache=self.token_to_kv_pool,
                    need_sort=need_sort,
                )
            elif _is_npu and (
                self.server_args.attention_backend == "ascend"
                or self.hybrid_gdn_config is not None
            ):
                if self.is_hybrid_swa:
                    self.token_to_kv_pool_allocator = SWATokenToKVPoolAllocator(
                        self.full_max_total_num_tokens,
                        self.swa_max_total_num_tokens,
                        page_size=self.page_size,
                        dtype=self.kv_cache_dtype,
                        device=self.device,
                        kvcache=self.token_to_kv_pool,
                        need_sort=need_sort,
                    )
                else:
                    from sglang.srt.hardware_backend.npu.allocator_npu import (
                        NPUPagedTokenToKVPoolAllocator,
                    )

                    self.token_to_kv_pool_allocator = NPUPagedTokenToKVPoolAllocator(
                        self.max_total_num_tokens,
                        page_size=self.page_size,
                        dtype=self.kv_cache_dtype,
                        device=self.device,
                        kvcache=self.token_to_kv_pool,
                        need_sort=need_sort,
                    )
            else:
                if self.is_hybrid_swa:
                    self.token_to_kv_pool_allocator = SWATokenToKVPoolAllocator(
                        self.full_max_total_num_tokens,
                        self.swa_max_total_num_tokens,
                        page_size=self.page_size,
                        dtype=self.kv_cache_dtype,
                        device=self.device,
                        kvcache=self.token_to_kv_pool,
                        need_sort=need_sort,
                    )
                else:
                    if self.enable_hisparse:
                        from sglang.srt.mem_cache.sparsity import (
                            parse_hisparse_config,
                        )

                        hisparse_cfg = parse_hisparse_config(self.server_args)
                        self.token_to_kv_pool_allocator = (
                            HiSparseTokenToKVPoolAllocator(
                                self.max_total_num_tokens,
                                page_size=self.page_size,
                                dtype=self.kv_cache_dtype,
                                device=self.device,
                                kvcache=self.token_to_kv_pool,
                                need_sort=need_sort,
                                host_to_device_ratio=hisparse_cfg.host_to_device_ratio,
                            )
                        )
                    elif self.page_size == 1:
                        self.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
                            self.max_total_num_tokens,
                            dtype=self.kv_cache_dtype,
                            device=self.device,
                            kvcache=self.token_to_kv_pool,
                            need_sort=need_sort,
                        )
                    else:
                        # 添加鲲鹏分支，要保留原生分支
                        if is_cpu():
                            from sglang.srt.hardware_backend.cpu_kunpeng.allocator.kunpeng_allocator import (
                                KunpengPagedTokenToKVPoolAllocator,
                            )

                            self.token_to_kv_pool_allocator = (
                                KunpengPagedTokenToKVPoolAllocator(
                                    self.max_total_num_tokens,
                                    page_size=self.page_size,
                                    dtype=self.kv_cache_dtype,
                                    device=self.device,
                                    kvcache=self.token_to_kv_pool,
                                    need_sort=need_sort,
                                )
                            )
                        else:
                            self.token_to_kv_pool_allocator = (
                                PagedTokenToKVPoolAllocator(
                                    self.max_total_num_tokens,
                                    page_size=self.page_size,
                                    dtype=self.kv_cache_dtype,
                                    device=self.device,
                                    kvcache=self.token_to_kv_pool,
                                    need_sort=need_sort,
                                )
                            )

        else:
            assert self.is_draft_worker
            if self.is_hybrid_swa:
                assert (
                    self.token_to_kv_pool_allocator.__class__
                    == SWATokenToKVPoolAllocator
                )
                self.token_to_kv_pool.full_to_swa_index_mapping = (
                    self.token_to_kv_pool_allocator.full_to_swa_index_mapping
                )

    def _apply_token_constraints(self: ModelRunner, token_capacity: int) -> int:
        """Apply external constraints to token capacity: user cap, PP sync.

        Page alignment is handled by the configurator, not here.
        If constraints change the value, the configurator re-runs and re-aligns.
        """
        user_limit = self.server_args.max_total_tokens

        # Apply user-specified upper bound
        if user_limit is not None:
            if user_limit > token_capacity:
                logging.warning(
                    f"max_total_tokens={user_limit} is larger than the profiled value "
                    f"{token_capacity}. Use the profiled value instead."
                )
            token_capacity = min(token_capacity, user_limit)

        # Sync across PP ranks (each may have different layer counts)
        if self.pp_size > 1:
            tensor = torch.tensor(token_capacity, dtype=torch.int64)
            torch.distributed.all_reduce(
                tensor,
                op=torch.distributed.ReduceOp.MIN,
                group=get_pp_group().cpu_group,
            )
            token_capacity = tensor.item()

        return token_capacity

    def _resolve_max_num_reqs(self: ModelRunner, token_capacity: int) -> int:
        """Compute max concurrent requests (per dp worker) from the finalized
        token capacity."""
        # Estimate pool size (used as upper bound when user specifies max_running_requests)
        estimated = int(token_capacity / self.model_config.context_len * 512)
        estimated = max(min(estimated, 4096), 2048)

        max_num_reqs = self.server_args.max_running_requests
        if max_num_reqs is not None:
            max_num_reqs = min(max_num_reqs // self.dp_size, estimated)
        else:
            max_num_reqs = min(estimated, token_capacity // 2)

        if self.mambaish_config is not None:
            ratio = self._calculate_mamba_ratio()
            max_num_reqs = min(
                max_num_reqs, self.server_args.max_mamba_cache_size // ratio
            )

        return max_num_reqs

    def _apply_memory_pool_config(self: ModelRunner, config: MemoryPoolConfig):
        """Apply a resolved MemoryPoolConfig and initialize pools."""
        self.max_total_num_tokens = config.max_total_num_tokens
        self.max_running_requests = config.max_running_requests
        if self.is_hybrid_swa:
            self.full_max_total_num_tokens = config.full_max_total_num_tokens
            self.swa_max_total_num_tokens = config.swa_max_total_num_tokens

        self._init_pools()

    def _resolve_memory_pool_config(
        self: ModelRunner, pre_model_load_memory: int
    ) -> MemoryPoolConfig:
        """Profile GPU memory and resolve all pool parameters into a config."""
        from sglang.srt.model_executor.pool_configurator import (
            create_memory_pool_configurator,
        )

        available_bytes = self._profile_available_bytes(pre_model_load_memory)
        page_size = self.server_args.page_size

        configurator = create_memory_pool_configurator(self)
        config = configurator.calculate_pool_sizes(available_bytes, page_size)
        profiled_tokens = config.max_total_num_tokens

        # Print the full arithmetic behind the profiled capacity so the
        # "profiled value" quoted by the --max-total-tokens warning is
        # traceable: bytes budget, per-token cost, page alignment.
        cell_size = int(getattr(configurator, "_cell_size", 0))
        logger.info(
            "Profiled max_total_num_tokens=%d: available_bytes=%d B (%.2f GiB) "
            "// cell_size=%s = %d raw tokens, aligned to page_size=%d",
            profiled_tokens,
            available_bytes,
            available_bytes / 2**30,
            f"{cell_size} B/token ({cell_size / 1024:.1f} KiB/token)"
            if cell_size
            else "n/a",
            available_bytes // cell_size if cell_size else 0,
            page_size,
        )

        # Apply external constraints (user cap, page alignment, PP sync)
        constrained = self._apply_token_constraints(config.max_total_num_tokens)
        if constrained != config.max_total_num_tokens:
            config = configurator.calculate_pool_sizes_from_max_tokens(
                constrained, page_size
            )

        config.max_running_requests = self._resolve_max_num_reqs(
            config.max_total_num_tokens
        )
        config.mem_fraction_static = self.server_args.mem_fraction_static
        return config

    def init_memory_pool(self: ModelRunner, pre_model_load_memory: int):
        if not self.spec_algorithm.is_none() and self.is_draft_worker:
            assert (
                self.memory_pool_config is not None
            ), "Draft worker requires memory_pool_config"
        else:
            self.memory_pool_config = self._resolve_memory_pool_config(
                pre_model_load_memory
            )

        self._apply_memory_pool_config(self.memory_pool_config)

        logger.info(
            f"Memory pool end. "
            f"avail mem={get_available_gpu_memory(self.device, self.gpu_id):.2f} GB"
        )
