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

from __future__ import annotations

import logging
import os
import threading
import time
from typing import NamedTuple, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

from sglang.srt.distributed import (
    get_attn_tensor_model_parallel_rank,
    get_attn_tensor_model_parallel_world_size,
    get_attn_tp_group,
    get_moe_expert_parallel_rank,
    get_moe_expert_parallel_world_size,
    get_moe_tensor_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from sglang.srt.environ import envs
from sglang.srt.graph import ops as kunpeng
from sglang.srt.hardware_backend.cpu_kunpeng.distributed.rank_layout import (
    KUNPENG_RANKS_PER_NODE,
)
from sglang.srt.hardware_backend.cpu_kunpeng.profiler import KunpengProfiler
from sglang.srt.layers.moe.token_dispatcher.base import BaseDispatcher
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopKOutput, TopKOutputChecker
from sglang.srt.server_args import get_global_server_args
from sglang.srt.utils import is_kunpeng_flash_comm

kernel = torch.ops.sgl_kernel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom dispatch output / combine input types for RDMA pipeline
# ---------------------------------------------------------------------------


class KunpengDispatchOutput(NamedTuple):
    num_tokens: int
    packed_recv_x: torch.Tensor
    combine_send_buf: torch.Tensor
    recv_token_ids_buf: torch.Tensor
    recv_experts_offset: torch.Tensor
    max_dispatch_tokens_per_rank: int


class KunpengCombineInput(NamedTuple):
    num_tokens: int


# ---------------------------------------------------------------------------
# Process-level singleton for RDMA MoE communication state.
# All MoE layers share the same communication domain, buffers, and
# dispatch/combine initialization.  This avoids re-creating RDMA resources
# per layer and ensures buffer addresses remain stable for RDMA.
# ---------------------------------------------------------------------------
class _KunpengDispatcherState:
    """Holds all process-global RDMA MoE state, initialized exactly once."""

    _instance: Optional["_KunpengDispatcherState"] = None
    _lock = threading.Lock()

    def __init__(self):
        # Communication
        self.rdma_initialized = False
        # True only when the RDMA communication domain (g_ds_conn_info) was
        # actually created via moe_comm_create_kunpeng.  Local SHM dispatch
        # (single-node pp) does not create it, and ranks without any MoE layer
        # never create it either; the DP-attention allgather must fall back to
        # torch.all_gather_into_tensor in those cases.
        self.rdma_comm_created = False
        self.dispatch_initialized = False
        self.combine_initialized = False

        # Buffers (shared across all layers)
        self.dispatch_send_buf: Optional[torch.Tensor] = None
        self.dispatch_recv_buf: Optional[torch.Tensor] = None
        self.combine_send_buf: Optional[torch.Tensor] = None
        self.combine_recv_buf: Optional[torch.Tensor] = None

        # Views into dispatch_recv_buf
        self.packed_recv_x: Optional[torch.Tensor] = None
        self.recv_src_info: Optional[torch.Tensor] = None
        self.recv_src_info_bak: Optional[torch.Tensor] = None
        self.combined_x: Optional[torch.Tensor] = None

        # topk_convert outputs (filled after dispatch_recv)
        self.recv_token_ids_buf: Optional[torch.Tensor] = None
        self.recv_experts_offset: Optional[torch.Tensor] = None
        # moe_local_sum workspace: token_weights (float32, [capacity]) written by
        # the local-path token_convert; capacity == recv_token_ids_buf rows.
        self.moe_sum_token_weights: Optional[torch.Tensor] = None

        self.topk_weights_buf: Optional[torch.Tensor] = None
        self.topk_ids_index_buf: Optional[torch.Tensor] = None
        # Contiguous [max_tokens_per_mb, router_topk] int16 SHM buffer holding the
        # router's topk ids.  The router computes each rank's token slice
        # into this buffer, then shm_dual_allgather merges all slices into
        # one consistent full table; afterwards the ids are published as
        # (peer rank, local expert slot) pairs into topk_ids_index_buf for
        # the RDMA / local SHM dispatchers.
        self.topk_ids_flat_buf: Optional[torch.Tensor] = None

        # Size info
        self.dispatch_recv_size: int = 0
        self.combine_recv_size: int = 0
        self.recv_src_info_count: int = 0

        # Config captured at init time
        self.ep_size: int = 0
        self.ep_rank: int = 0
        self.num_experts: int = 0
        self.num_local_experts: int = 0
        self.hidden_size: int = 0
        self.max_tokens_per_mb: int = 0
        self.num_max_dispatch_tokens_per_rank: int = 0

        self.dispatch_call_count: torch.Tensor = torch.tensor([0], dtype=torch.int64)
        # Persistent per-logical-expert counter for the dynamic redundant-expert
        # remap (round-robin advance / LCG RNG state).  Allocated once so its
        # address is stable across graph captures; sized to the full logical
        # expert count (>= the routed rows of the EPLB all-physical map).
        self.dynamic_remap_counter: Optional[torch.Tensor] = None
        # Explicit int64 logical->physical gather table used by the non-EPLB
        # (trivial layout) publish path of remap_topk_ids_to_rank_slot_kunpeng.
        # logical id == physical slot, so it is a plain arange.  Allocated once
        # (stable address for graph capture) and passed instead of ``None``:
        # a captured None is replayed as an undefined tensor, which the remap
        # kernel rejects as a non-int64 dispatch map.
        self.identity_dispatch_map: Optional[torch.Tensor] = None
        self.router_topk: int = 0
        self.attn_tp_size: int = 0
        self.attn_tp_rank: int = 0
        self.use_static_route: bool = False
        self.parallel_policy: Optional[torch.Tensor] = None
        # Flash-comm SP mode: hidden states handed to dispatch/combine are
        # already this rank's token slice; the topk tables are merged with
        # shm_dual_allgather instead of being computed redundantly.
        self.use_sp: bool = False

        # ETP (expert tensor parallel, moe_tp_size > 1) state.  Each MOE_TP
        # group (moe_tp_size consecutive ranks, node-local) holds the full
        # local expert set with weights split 1/moe_tp_size along the
        # intermediate dim.  The group leader (moe_tp_rank == 0) receives the
        # RDMA dispatch, compacts the received slot rows into a dense buffer
        # and broadcasts it to its peers over node SHM; after the down-proj
        # GEMM the peers' partial outputs are reduced onto the leader, whose
        # combine_send is the only one putting data back to the token sources.
        self.comm_size: int = 0
        self.moe_tp_size: int = 1
        self.moe_tp_rank: int = 0
        self.etp_enabled: bool = False
        self.etp_dense_max: int = 0
        self.etp_dense_buf: Optional[torch.Tensor] = None
        self.etp_token_ids_buf: Optional[torch.Tensor] = None
        self.etp_experts_offset: Optional[torch.Tensor] = None
        self.etp_total: Optional[torch.Tensor] = None
        self.etp_seq: Optional[torch.Tensor] = None
        # ETP down 4K x 2N hybrid split
        # (SGLANG_KUNPENG_ETP_DOWN_HYBRID_SPLIT, on by default).
        self.etp_down_hybrid_split: bool = False
        self.moe_intermediate_size_per_partition: int = 0
        # [etp_dense_max, 2*inter_shard] int8: pair of gateup shards
        # (SHM-symmetric so each rank's down GEMM sees its pair's row).
        self.etp_silu_buf: Optional[torch.Tensor] = None
        # [etp_dense_max] float: this rank's per-row absmax over its own shard
        # (SHM-symmetric, read by the partner to derive the shared row scale).
        self.etp_peak_buf: Optional[torch.Tensor] = None
        # [etp_dense_max] float: the pair-wide row scale handed to down.
        self.etp_silu_scale: Optional[torch.Tensor] = None
        # [etp_dense_max, hidden/2] bf16 SHM: hybrid-split K-partial of this
        # rank's output half; the fused reduce-scatter reads the K-partials of
        # a half from their peers' copies.
        self.etp_down_partial_buf: Optional[torch.Tensor] = None
        # Expert count that parameterizes the C++ slot space (each rank
        # covers num_local_experts experts x comm_size source ranks);
        # C++ derives num_local_experts = num_experts / comm_size from it.
        self.slot_space_num_experts: int = 0

    @classmethod
    def get(cls) -> "_KunpengDispatcherState":
        """Return the singleton instance, creating it if necessary."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def is_initialized(cls) -> bool:
        return cls._instance is not None and cls._instance.rdma_initialized


def _ensure_rdma_initialized(
    group: dist.ProcessGroup,
    router_topk: int,
    num_experts: int,
    num_local_experts: int,
    hidden_size: int,
    max_tokens_per_mb: int,
    num_max_dispatch_tokens_per_rank: int,
    use_static_route: bool,
    moe_intermediate_size_per_partition: Optional[int] = None,
) -> _KunpengDispatcherState:
    """Initialize the process-level RDMA state exactly once.

    Called from every KunpengDispatcher.__init__, but only the first
    call performs the actual initialization.  Subsequent calls are no-ops.
    """
    state = _KunpengDispatcherState.get()

    if state.rdma_initialized:
        return state

    with _KunpengDispatcherState._lock:
        state.ep_size = get_moe_expert_parallel_world_size()
        state.ep_rank = get_moe_expert_parallel_rank()
        state.num_experts = num_experts
        state.num_local_experts = num_local_experts
        state.hidden_size = hidden_size
        state.max_tokens_per_mb = max_tokens_per_mb
        state.num_max_dispatch_tokens_per_rank = num_max_dispatch_tokens_per_rank
        state.router_topk = router_topk
        state.attn_tp_size = get_attn_tensor_model_parallel_world_size()
        state.attn_tp_rank = get_attn_tensor_model_parallel_rank()
        state.use_static_route = use_static_route
        # Legacy per-expert recv multiplier from DeepSeek-V3-Sample
        # (context.h: moe_token_multiple = 2).  Prefill now shares the decode
        # worst-case per-(expert, rank) slot layout, so this value no longer
        # participates in buffer sizing; it is still passed to kutacc
        # moe_dispatch_init / topk_convert for signature compatibility only.
        state.moe_token_multiple = int(
            os.environ.get("SGLANG_KUNPENG_MOE_TOKEN_MULTIPLE", "2")
        )
        state.is_prefill = os.environ.get("IS_PREFILL", "1") == "1"
        # Use local (intra-node SHM) dispatch/combine only when all dispatcher
        # ranks are on a single node (e.g. single-node pp=16).  In this mode
        # the RDMA communication domain is NOT created: both the MoE dispatch
        # and the DP-attention sync run over local SHM / torch collective.
        state.use_local_dis_com = (
            state.is_prefill
            and state.ep_size == get_tensor_model_parallel_world_size()
            and get_tensor_model_parallel_world_size() == state.attn_tp_size
            # Single-node only: local SHM dispatch/combine runs over intra-node
            # shared memory, so all dispatcher (TP) ranks must sit on one node.
            # ``ep == tp == attn_tp`` alone does NOT imply single-node (e.g.
            # prefill PP=4/TP=64 has ep==tp==attn_tp==64 but spans 4 nodes), so
            # gate it by the per-node process count to force the RDMA path.
            and get_tensor_model_parallel_world_size() <= KUNPENG_RANKS_PER_NODE
        )

        state.parallel_policy = torch.empty(3, dtype=torch.int16)
        state.parallel_policy[0] = state.ep_size  # moe_ep
        state.parallel_policy[1] = (
            get_tensor_model_parallel_world_size() // state.attn_tp_size
        )  # moe_dp
        state.parallel_policy[2] = (
            get_tensor_model_parallel_world_size() // state.ep_size
        )  # moe_tp

        # ETP (expert tensor parallel) capture.  The MoE RDMA communication
        # domain spans the full TP group, so the C++ slot-space sizing must be
        # derived from comm_size (== tp_size), not ep_size.
        state.comm_size = get_tensor_model_parallel_world_size()
        state.moe_tp_size = state.comm_size // state.ep_size
        state.moe_tp_rank = get_moe_tensor_parallel_rank()
        state.etp_enabled = state.moe_tp_size > 1
        if state.etp_enabled:
            if state.is_prefill:
                raise ValueError(
                    "Kunpeng ETP v1 only supports the decode (non-prefill) role; "
                    "run prefill instances with ep_size == tp_size"
                )
            if state.use_static_route:
                raise ValueError(
                    "Kunpeng ETP v1 does not support static routing "
                    "(ENABLE_STATIC_ROUTING must be 0)"
                )
            if os.environ.get(
                "SGLANG_KUNPENG_MOE_FORCE_LOAD_BALANCE", "false"
            ).lower() in (
                "1",
                "true",
            ):
                # Perf-test only (see server_args._validate_kunpeng_etp): the
                # balance rewrite targets logical expert ids in the shared
                # topk postprocess, before ETP group-slot mapping.
                logger.warning(
                    "Kunpeng ETP with SGLANG_KUNPENG_MOE_FORCE_LOAD_BALANCE "
                    "is perf-test only (routing correctness not preserved)."
                )
            # Worst-case dense rows received by one MOE_TP group leader.  The
            # global microbatch is dp_size * max_tokens_per_mb tokens (each
            # node's DP group contributes up to max_tokens_per_mb), and each
            # token activates at most min(topk, num_local_experts) experts of
            # one group.  This equals the group's slot-space bound
            # (num_local_experts * comm_size * max_dispatch) whenever
            # topk >= num_local_experts, and is tighter otherwise.
            dp_size = state.comm_size // state.attn_tp_size
            dense_default = (
                dp_size * max_tokens_per_mb * min(router_topk, state.num_local_experts)
            )
            state.etp_dense_max = int(
                os.environ.get("SGLANG_KUNPENG_ETP_DENSE_MAX", str(dense_default))
            )
            state.etp_down_hybrid_split = (
                envs.SGLANG_KUNPENG_ETP_DOWN_HYBRID_SPLIT.get()
            )
            if state.etp_down_hybrid_split:
                if state.moe_tp_size % 2 != 0:
                    raise ValueError(
                        f"ETP down hybrid split requires an even moe_tp_size "
                        f"(got {state.moe_tp_size})"
                    )
                if not moe_intermediate_size_per_partition:
                    raise ValueError(
                        "SGLANG_KUNPENG_ETP_DOWN_HYBRID_SPLIT requires the MoE "
                        "intermediate size per partition to size the published "
                        "silu buffer"
                    )
                if state.hidden_size % 2 != 0:
                    raise ValueError(
                        f"ETP down hybrid split requires an even hidden_size "
                        f"(got {state.hidden_size})"
                    )
                state.moe_intermediate_size_per_partition = int(
                    moe_intermediate_size_per_partition
                )
                logger.info(
                    "[KunpengMoE] ETP down hybrid split enabled: inter_shard=%d "
                    "pair_k=%d down_n=%d k_groups=%d",
                    state.moe_intermediate_size_per_partition,
                    state.moe_intermediate_size_per_partition * 2,
                    state.hidden_size // 2,
                    state.moe_tp_size // 2,
                )
        state.slot_space_num_experts = (
            state.num_local_experts * state.comm_size
            if state.etp_enabled
            else state.num_experts
        )

        # Flash-comm SP: prefill role only; requires a sliced attention-TP
        # domain > 1. Supported on BOTH dispatch backends and with PP > 1
        # (e.g. prefill pp=16):
        # - RDMA dispatch: the combine writes each token's result to its home
        #   rank only (allgather=False), the minimal-communication mode.
        # - Local SHM dispatch (single node per PP stage): dispatch still
        #   assembles the full packed_recv_x (every rank's quantized slice is
        #   gathered over node SHM) and moe_local_sum + shm_allreduce still
        #   produce full combined_x rows; combine_recv then extracts this
        #   rank's home slice. The home-slice WRITE optimization stays
        #   RDMA-only, but the per-rank router/topk savings apply unchanged.
        # PP > 1: non-last stages hand (hidden_states, residual) token slices
        # to the next stage via PPProxyTensors; the receiving stage's first
        # layer gathers full rows in prepare_attn (its layer_input_mode is
        # SCATTERED -- statically for a sparse predecessor, or via the
        # flash-comm input-mode patch in deepseek_v2.py for a dense
        # predecessor, both keyed on the global layer_id). The Kunpeng graph
        # runner expects the sliced payload (see _pp_row_mismatch).
        state.use_sp = is_kunpeng_flash_comm()
        if state.use_sp:
            if state.attn_tp_size <= 1:
                raise ValueError(
                    "Kunpeng flash-comm SP requires attention-TP > 1 "
                    "(token slicing over the attn-TP group)"
                )
            if state.etp_enabled:
                raise ValueError(
                    "Kunpeng flash-comm SP is incompatible with ETP "
                    "(run prefill with ep_size == tp_size)"
                )

        # Step 1: RDMA communication domain.  Only needed when MoE dispatch/
        # combine actually runs over RDMA (i.e. not local SHM dispatch).  When
        # it is created we set rdma_comm_created so the DP-attention sync can
        # select the RDMA allgather; otherwise the DP-attention sync falls back
        # to torch.all_gather_into_tensor.
        if not state.use_local_dis_com:
            _init_rdma_comm(group, state.ep_size, state.ep_rank)
            state.rdma_comm_created = True

        # Step 2: Buffers
        _init_buffers(state)

        # Dynamic redundant-expert remap counter: one int64 slot per logical
        # expert, allocated once so the address stays stable for graph capture.
        state.dynamic_remap_counter = torch.zeros(state.num_experts, dtype=torch.int64)

        # Identity logical->physical gather table for the non-EPLB publish
        # path.  Sized like the num_physical_experts passed there
        # (num_local_experts * ep_size) so the remap kernel's bounds check and
        # the physical/rank decode stay identical to the previous None path.
        state.identity_dispatch_map = torch.arange(
            state.num_local_experts * state.ep_size, dtype=torch.int64
        )

        # Step 3: Dispatch & combine init
        if state.use_local_dis_com:
            # Local (intra-node SHM) dispatch/combine init
            torch.ops.sgl_kernel.moe_local_dispatch_init_kunpeng(
                state.dispatch_send_buf,
                state.combined_x,
                state.attn_tp_rank,
                state.attn_tp_size,
            )
            state.dispatch_initialized = True
            state.combine_initialized = True
        else:
            torch.ops.sgl_kernel.moe_dispatch_init_kunpeng(
                state.dispatch_send_buf,
                state.recv_src_info,
                state.recv_src_info_bak,
                state.slot_space_num_experts,
                state.num_max_dispatch_tokens_per_rank,
                state.dispatch_send_buf.size(1),
                state.dispatch_send_buf.size(0),
                state.recv_src_info_count,
                state.attn_tp_size,
                state.moe_token_multiple,
                state.dispatch_recv_buf,
            )
            state.dispatch_initialized = True

            # For ETP the combine buffer holds only the dense received rows
            # (etp_dense_max), which can differ from the slot-count-derived MR
            # size the C++ side would register by default; pass the explicit
            # override.
            combine_reg_size = (
                state.etp_dense_max * state.hidden_size * 2 if state.etp_enabled else 0
            )
            torch.ops.sgl_kernel.moe_combine_init_kunpeng(
                state.combine_send_buf,
                state.combined_x,
                state.dispatch_send_buf.size(0),
                state.slot_space_num_experts,
                state.num_max_dispatch_tokens_per_rank,
                state.router_topk,
                state.hidden_size,
                state.attn_tp_rank,
                state.attn_tp_size,
                state.combine_recv_buf,
                state.use_static_route,
                combine_reg_size,
            )
            state.combine_initialized = True

        state.rdma_initialized = True
        logger.info(
            "[KunpengMoE] Global RDMA state initialized (ep_rank=%s)",
            state.ep_rank,
        )

        from sglang.srt.distributed.parallel_state import get_pp_group

        try:
            pp_group = get_pp_group()
            if pp_group.kunpeng_pp_communicator is not None:
                pp_group.kunpeng_pp_communicator.init_pp_domain()
                logger.info(
                    "[KunpengMoE] PP domain initialized, pp_init done " "(ep_rank=%s)",
                    state.ep_rank,
                )
        except Exception as e:
            logger.warning(
                "[KunpengMoE] PP domain init skipped " "(ep_rank=%s, error=%s)",
                state.ep_rank,
                e,
            )

    return state


# ---------------------------------------------------------------------------
# Initialization helpers (module-level, called once)
# ---------------------------------------------------------------------------


def _init_rdma_comm(group: dist.ProcessGroup, ep_size: int, ep_rank: int):
    from sgl_kernel import pg_helper

    from sglang.srt.distributed.parallel_state import get_pp_group, get_world_group

    pg_ptr = pg_helper.get_process_group_ptr(group)
    logger.info(
        "[KunpengMoE] _init_rdma_comm " "(pg_ptr=0x%s, ep_size=%s, ep_rank=%s)",
        format(pg_ptr, "x"),
        ep_size,
        ep_rank,
    )

    try:
        pp_group = get_pp_group()
        use_kunpeng_pp = (
            pp_group.kunpeng_pp_communicator is not None
            and pp_group.use_kunpeng_pp_communicator
        )
    except Exception:
        use_kunpeng_pp = False

    if use_kunpeng_pp:
        # Skip moe_comm_create_all_kunpeng if pp_comm_init already created it
        if not pp_group.kunpeng_pp_communicator._pp_initialized:
            from sglang.srt.distributed.parallel_state import get_world_group
            global_pg_ptr = pg_helper.get_process_group_ptr(
                get_world_group().cpu_group
            )
            torch.ops.sgl_kernel.moe_comm_create_all_kunpeng(global_pg_ptr, pg_ptr)
        logger.info(
            "[KunpengMoE] MoE global + sub-domain created (ep_rank=%s)",
            ep_rank,
        )
    else:
        torch.ops.sgl_kernel.moe_comm_create_kunpeng(pg_ptr)
        logger.info(
            "[KunpengMoE] MoE sub-domain created, no global (ep_rank=%s)",
            ep_rank,
        )


def _hbw_pool_or_none():
    """Return the process HBW pool if already initialized, else None.

    The pool is created by KunpengGraphRunner.create() during ModelRunner
    init, which runs before model loading (and thus before this module's
    _init_buffers).  get_instance() without a size raises ValueError when
    the pool does not exist (SGLANG_ENABLE_HBW_POOL=0).
    """
    try:
        from sglang.srt.hardware_backend.cpu_kunpeng.allocator.kunpeng_hbw_allocator import (
            KunpengHBWPool,
        )

        return KunpengHBWPool.get_instance()
    except (ImportError, ValueError):
        return None


def _init_buffers(state: _KunpengDispatcherState):
    # The MoE RDMA communication domain covers the full TP group, so the
    # source-rank dimension of the recv slot layout is comm_size (== tp_size).
    # For the non-ETP deployment ep_size == tp_size, so this is unchanged.
    num_ranks = state.comm_size
    max_dispatch_tokens = state.num_max_dispatch_tokens_per_rank

    # Communication buffers live on the HBW (on-package) pool when available,
    # matching DeepSeek-V3-Sample init_low_latency() which allocates
    # dispatch/combine buffers from on_package_memory.  Falls back to normal
    # DDR tensors when the pool is disabled or not yet initialized.
    # Prefill's worst-case buffers (~1.4GB/rank at 32p: tp=256, attn_tp=16,
    # EP=256, 4K tokens: dispatch_recv 449MiB + combine_send 896MiB) can
    # crowd the HBW weights pool (~3.4GB/rank). They stay on HBW by default
    # and move to DDR only when SGLANG_KUNPENG_MOE_PREFILL_FORCE_DDR=1.
    hbw = _hbw_pool_or_none()
    prefill_force_ddr = (
        os.environ.get("SGLANG_KUNPENG_MOE_PREFILL_FORCE_DDR", "0") == "1"
    )

    def _zeros(shape, dtype, name, force_ddr=False):
        if hbw is not None and not force_ddr:
            t = hbw.alloc(shape, dtype)
            t.zero_()
            logger.info(
                "[KunpengMoE rank=%s] %s allocated on HBW: ptr=%#x, shape=%s, "
                "%d bytes (pool used=%d MB / %d MB)",
                state.ep_rank,
                name,
                t.data_ptr(),
                tuple(t.shape),
                t.numel() * t.element_size(),
                hbw.used_bytes // (1024 * 1024),
                hbw.pool_size // (1024 * 1024),
            )
            return t
        logger.info(
            "[KunpengMoE rank=%s] %s allocated on DDR (%s)",
            state.ep_rank,
            name,
            "forced for prefill" if force_ddr else "HBW pool unavailable",
        )
        return torch.zeros(shape, dtype=dtype)

    # activation data (hidden_size) + scale (4 bytes float32)
    # Use SHM tensor so peer ranks can access it for local (intra-node) dispatch
    state.dispatch_send_buf = kernel.create_shm_tensor_kunpeng(
        torch.uint8, [state.max_tokens_per_mb, state.hidden_size + 4]
    )

    # Prefill (RDMA) and decode share the same worst-case per-(expert, rank)
    # slot layout: every rank can send at most max_dispatch_tokens tokens to
    # any single expert, so num_experts * max_dispatch_tokens rows per expert
    # region bounds the routing exactly (no statistical capacity estimate).
    # The legacy prefill sizing (num_local_experts * moe_token_multiple *
    # max_tokens_per_mb) overflowed when a hot expert gathered tokens from
    # all DP ranks (e.g. 32p: 16 DP x 4096 tokens on one expert).
    #
    # Exception — pp16 single-node local SHM dispatch (one DP group): the
    # per-expert fan-in is bounded by the chunked-prefill size, so the legacy
    # tight-packing layout (multiple * max_tokens_per_mb rows per expert)
    # can never overflow.  It is kept there to avoid the worst-case memory
    # footprint and preserve the original local dispatch/combine mode.
    local_layout = state.use_local_dis_com

    if local_layout:
        # Local (single-node SHM) mode now uses the Sample-style full-token
        # layout: packed_recv_x = [max_tokens_per_mb, hidden+4] allgathered
        # data, moe_down = [max_tokens_per_mb * router_topk, hidden] dense rows
        # (each token contributes at most router_topk rows to its local rank).
        state.dispatch_recv_size = (
            state.max_tokens_per_mb * (state.hidden_size + 4)
            + state.num_experts * (max_dispatch_tokens * 2 + 1) * 2 * 3
        )
        state.dispatch_recv_buf = _zeros(
            (state.dispatch_recv_size,),
            torch.uint8,
            "dispatch_recv_buf",
            force_ddr=prefill_force_ddr,
        )
        state.combine_send_buf = _zeros(
            (state.max_tokens_per_mb * state.router_topk, state.hidden_size),
            torch.bfloat16,
            "combine_send_buf",
            force_ddr=prefill_force_ddr,
        )
    else:
        # RDMA (prefill + decode) worst-case per-(expert, rank) slot layout.
        # With ETP the slot space is num_local_experts * comm_size
        # (= slot_space_num_experts): each of the comm_size ranks allocates slot
        # regions for all num_local_experts experts it (partially) hosts.
        state.dispatch_recv_size = (
            state.slot_space_num_experts * max_dispatch_tokens * (state.hidden_size + 4)
            + state.slot_space_num_experts * (max_dispatch_tokens * 2 + 1) * 2 * 3
        )
        state.dispatch_recv_buf = _zeros(
            (state.dispatch_recv_size,),
            torch.uint8,
            "dispatch_recv_buf",
            force_ddr=state.is_prefill,
        )
        if state.etp_enabled:
            # ETP combine buffer: dense rows actually received by the group
            # (worst case etp_dense_max), node-shared SHM so the leader can
            # reduce peers' partial down-proj outputs into it before
            # combine_send.  Must be SHM-symmetric across the MOE_TP group for
            # get_peer_shm_baseptr-based peer access.
            state.combine_send_buf = kernel.create_shm_tensor_kunpeng(
                torch.bfloat16, [state.etp_dense_max, state.hidden_size]
            )
        else:
            state.combine_send_buf = _zeros(
                (state.num_experts * max_dispatch_tokens, state.hidden_size),
                torch.bfloat16,
                "combine_send_buf",
                force_ddr=state.is_prefill,
            )

    if state.use_static_route:
        state.combine_recv_size = (
            state.max_tokens_per_mb * state.router_topk * state.hidden_size * 2
        )
        state.combine_recv_buf = kernel.create_shm_tensor_kunpeng(
            torch.uint8, [state.combine_recv_size]
        )
        state.combine_recv_buf.zero_()
    else:
        state.combine_recv_size = (
            max_dispatch_tokens * state.router_topk * state.hidden_size * 2
        )
        state.combine_recv_buf = _zeros(
            (state.combine_recv_size,),
            torch.uint8,
            "combine_recv_buf",
            force_ddr=prefill_force_ddr,
        )

    if local_layout:
        packed_recv_x_bytes = state.max_tokens_per_mb * (state.hidden_size + 4)
        state.packed_recv_x = state.dispatch_recv_buf[:packed_recv_x_bytes].view(
            state.max_tokens_per_mb,
            (state.hidden_size + 4),
        )
    else:
        packed_recv_x_bytes = (
            state.num_local_experts
            * num_ranks
            * max_dispatch_tokens
            * (state.hidden_size + 4)
        )
        state.packed_recv_x = state.dispatch_recv_buf[:packed_recv_x_bytes].view(
            state.num_local_experts,
            num_ranks * max_dispatch_tokens,
            (state.hidden_size + 4),
        )

    state.recv_src_info_count = (
        state.num_local_experts * num_ranks * (max_dispatch_tokens * 2 + 1)
    )
    recv_src_info_bytes = state.recv_src_info_count * 2
    state.recv_src_info = (
        state.dispatch_recv_buf[
            packed_recv_x_bytes : packed_recv_x_bytes + recv_src_info_bytes
        ]
        .view(torch.int16)
        .view(state.num_local_experts, num_ranks * (max_dispatch_tokens * 2 + 1))
    )
    state.recv_src_info_bak = (
        state.dispatch_recv_buf[
            packed_recv_x_bytes
            + recv_src_info_bytes : packed_recv_x_bytes
            + recv_src_info_bytes * 2
        ]
        .view(torch.int16)
        .view(state.num_local_experts, num_ranks * (max_dispatch_tokens * 2 + 1))
    )

    if local_layout:
        state.recv_token_ids_buf = torch.zeros(
            state.max_tokens_per_mb * state.router_topk,
            dtype=torch.int32,
        )
        state.moe_sum_token_weights = torch.zeros(
            state.max_tokens_per_mb * state.router_topk,
            dtype=torch.float32,
        )
    else:
        # Slot indices go up to num_local_experts * num_ranks * max_dispatch
        # (= slot_space_num_experts * max_dispatch).
        state.recv_token_ids_buf = torch.zeros(
            state.slot_space_num_experts * max_dispatch_tokens, dtype=torch.int32
        )
        state.moe_sum_token_weights = None
    state.recv_experts_offset = torch.zeros(
        state.num_local_experts + 1, dtype=torch.int32
    )
    state.recv_token_src_buf = torch.zeros_like(state.recv_token_ids_buf)

    state.combined_x = kernel.create_shm_tensor_kunpeng(
        torch.bfloat16, [state.max_tokens_per_mb, state.hidden_size]
    )
    # Local path runs an in-place shm_allreduce over the FULL combined_x, so
    # the padding rows beyond batch_size must start at zero (moe_local_sum only
    # overwrites [0, batch_size)); otherwise the allreduce sums stale padding.
    state.combined_x.zero_()

    state.topk_weights_buf = kernel.create_shm_tensor_kunpeng(
        torch.float32, [state.max_tokens_per_mb, state.router_topk]
    )
    state.topk_ids_flat_buf = kernel.create_shm_tensor_kunpeng(
        torch.int16, [state.max_tokens_per_mb, state.router_topk]
    )
    state.topk_ids_index_buf = kernel.create_shm_tensor_kunpeng(
        torch.int16, [state.max_tokens_per_mb, state.router_topk * 2]
    )
    state.topk_ids_index_buf.zero_()

    if state.etp_enabled:
        # ETP node-shared buffers (SHM-symmetric across the MOE_TP group so
        # peers reach them via get_peer_shm_baseptr).  Allocated after all
        # non-ETP SHM buffers to keep the allocation sequence identical on
        # every rank of the deployment.
        # - etp_dense_buf: compacted received rows (int8 act + fp32 scale),
        #   written only by the group leader; peers read the leader's copy
        #   directly (pull-A redirect in igemm_fusedmoe_gateup_kunpeng).
        # - etp_experts_offset / etp_total: broadcast segment metadata.
        # - etp_seq: [bcast_seq, reduce_seq] monotonically increasing
        #   counters used for leader<->peer synchronization.
        state.etp_dense_buf = kernel.create_shm_tensor_kunpeng(
            torch.uint8, [state.etp_dense_max, state.hidden_size + 4]
        )
        state.etp_experts_offset = kernel.create_shm_tensor_kunpeng(
            torch.int32, [state.num_local_experts + 1]
        )
        state.etp_total = kernel.create_shm_tensor_kunpeng(torch.int32, [1])
        # [0] = broadcast sequence (leader writes).  K-split path:
        # [1] = down-GEMM-done sequence (each rank writes its own), [2] =
        # row-segment reduce-done sequence (each rank writes its own), [3] =
        # whole-reduce-done sequence (leader writes after seeing all segments;
        # peers wait on it before combine_send reads the leader's moe_down).
        # Hybrid split: publish reuses [1]/[2] pairwise, the fused
        # reduce-scatter uses [4] = partial-done, [5] = segment-done,
        # [6] = all-done.  Monotonic int64, only one path is active per
        # process.
        state.etp_seq = kernel.create_shm_tensor_kunpeng(torch.int64, [8])
        # Identity gather index: after the leader's compaction, dense row i is
        # consumed directly as IGEMM input row i.
        state.etp_token_ids_buf = torch.arange(state.etp_dense_max, dtype=torch.int32)
        if state.etp_down_hybrid_split:
            # Hybrid down-split buffers.  silu_buf / peak_buf / partial must be
            # SHM-symmetric (peers write into them); scale is rank-local but
            # still allocated once here so its address stays stable for graph
            # capture.
            inter_shard = state.moe_intermediate_size_per_partition
            silu_width = inter_shard * 2
            down_width = state.hidden_size // 2
            state.etp_silu_buf = kernel.create_shm_tensor_kunpeng(
                torch.int8, [state.etp_dense_max, silu_width]
            )
            state.etp_peak_buf = kernel.create_shm_tensor_kunpeng(
                torch.float32, [state.etp_dense_max]
            )
            state.etp_silu_scale = torch.zeros(
                state.etp_dense_max, dtype=torch.float32
            )
            state.etp_down_partial_buf = kernel.create_shm_tensor_kunpeng(
                torch.bfloat16, [state.etp_dense_max, down_width]
            )

    logger.info(
        f"[KunpengMoE rank={state.ep_rank}] _init_buffers: "
        f"max_dispatch_tokens={max_dispatch_tokens}, max_tokens_per_mb={state.max_tokens_per_mb}, "
        f"num_experts={state.num_experts}, num_local_experts={state.num_local_experts}, "
        f"use_static_route={state.use_static_route}, "
        f"dispatch_send_buf={state.dispatch_send_buf.shape}({state.dispatch_send_buf.dtype}), "
        f"dispatch_recv_buf={state.packed_recv_x.shape}({state.packed_recv_x.dtype}), "
        f"combine_send_buf={state.combine_send_buf.shape}({state.combine_send_buf.dtype}), "
        f"combined_x={state.combined_x.shape}({state.combined_x.dtype}), "
        f"recv_src_info={state.recv_src_info.shape}({state.recv_src_info.dtype}), "
        f"topk_weights_buf={state.topk_weights_buf.shape}({state.topk_weights_buf.dtype}), "
        f"topk_ids_index_buf={state.topk_ids_index_buf.shape}({state.topk_ids_index_buf.dtype})"
    )


# ---------------------------------------------------------------------------
# Dispatcher class (per-layer, but shares global RDMA state)
# ---------------------------------------------------------------------------


class KunpengDispatcher(BaseDispatcher):
    """
    MoE all-to-all token dispatcher for Kunpeng CPU platforms using RDMA.

    This dispatcher uses kutacc's kurmcl RDMA communication library for
    low-latency inter-rank token routing, replacing the default
    torch.distributed.all_to_all_single with RDMA-based dispatch/combine.

    Pipeline:
        dispatch  → quantize + dispatch_send + dispatch_recv
                   Returns raw RDMA buffers (packed_recv_x, recv_src_info)
                   without dequantization.  The caller (KunpengMoE.forward)
                   handles dequant, expert compute, and combine.

        combine   → combine_send + combine_recv
                   Uses kutacc's RDMA combine to send expert outputs back
                   to source ranks and perform weighted reduction.

    Key design decisions:
    - Communication domain (kurmcl_comm_create) is initialized once per
      process and shared across all MoE layers.  Buffers are also process-
      global so that RDMA remote addresses remain stable.
    - dispatch only does quantization + RDMA send/recv; dequantization and
      expert computation happen outside the dispatcher.
    - combine uses kutacc's RDMA combine_send/recv for weighted reduction,
      replacing the previous alltoall-based approach.

    Usage:
        --moe-a2a-backend kunpeng_cpu
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        router_topk: int,
        num_experts: int,
        num_local_experts: int,
        hidden_size: int,
        params_dtype: torch.dtype,
        num_max_dispatch_tokens_per_rank: Optional[int] = None,
        use_static_route: Optional[bool] = False,
        moe_intermediate_size_per_partition: Optional[int] = None,
    ):
        super().__init__()
        self.group = group
        self.router_topk = router_topk
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.hidden_size = hidden_size
        self.params_dtype = params_dtype
        self.ep_size = get_moe_expert_parallel_world_size()
        self.ep_rank = get_moe_expert_parallel_rank()
        self.expert_per_rank = self.num_experts // self.ep_size
        self.max_tokens_per_mb = int(
            os.environ.get("SGLANG_KUNPENG_MAX_SEQ_NUM", "4")
        ) * int(os.environ.get("SGLANG_KUNPENG_MAX_CUR_LEN", "1024"))
        self.attn_tp_size = get_attn_tensor_model_parallel_world_size()
        self.attn_tp_rank = get_attn_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.dp_size = self.tp_size // self.attn_tp_size
        # Static routing is configured via ENABLE_STATIC_ROUTING (same env as
        # kutacc's cfg.use_static_route, so both sides always agree).  Matches
        # DeepSeek-V3-Sample: enabled for decode with dp >= 32 (64p/128p),
        # unsupported for prefill.
        env_static = os.environ.get("ENABLE_STATIC_ROUTING", "0") == "1"
        if env_static and os.environ.get("IS_PREFILL", "1") == "1":
            raise ValueError(
                "ENABLE_STATIC_ROUTING=1 is not supported for prefill "
                "(same limitation as DeepSeek-V3-Sample)"
            )
        self.use_static_route = env_static or use_static_route

        if num_max_dispatch_tokens_per_rank is None:
            # Per-(expert, source-rank) slot capacity.  Each rank sends
            # max_tokens_per_mb / attn_tp_size tokens (its dtp duty slice) and
            # all of them may target one expert, so the slot bound is the
            # per-rank send share.  DeepSeek-V3-Sample also multiplies by
            # min(moe_comm_size / moe_ep, n_activated); that factor is dropped
            # here because ETP dispatch is single-destination (the expert
            # group leader) followed by a node-local SHM broadcast, which does
            # not enlarge any per-(expert, src) slot.  For the non-ETP
            # deployment (tp // ep == 1) the result is identical to the
            # reference formula.
            self.num_max_dispatch_tokens_per_rank = (
                self.max_tokens_per_mb // self.attn_tp_size
            )
        else:
            self.num_max_dispatch_tokens_per_rank = num_max_dispatch_tokens_per_rank

        # State stashed by dispatch_send() for dispatch_recv(); allows
        # shared experts computation to be inserted between send and recv.
        self._dispatch_pending: Optional[dict] = None

        # State stashed by combine_send() for combine_recv(); allows
        # shared experts allreduce to be inserted between send and recv.
        self._combine_pending: Optional[dict] = None

        # Initialize process-global RDMA state (idempotent)
        self._state = _ensure_rdma_initialized(
            group=self.group,
            router_topk=self.router_topk,
            num_experts=self.num_experts,
            num_local_experts=self.num_local_experts,
            hidden_size=self.hidden_size,
            max_tokens_per_mb=self.max_tokens_per_mb,
            num_max_dispatch_tokens_per_rank=self.num_max_dispatch_tokens_per_rank,
            use_static_route=self.use_static_route,
            moe_intermediate_size_per_partition=moe_intermediate_size_per_partition,
        )

    @KunpengProfiler(depth=2)
    def dispatch_send(
        self, hidden_states: torch.Tensor, topk_output: TopKOutput
    ) -> None:
        """Phase 1 of dispatch: quantize + barrier + RDMA send.

        Call ``dispatch_recv()`` afterwards to complete the dispatch and
        obtain ``KunpengDispatchOutput``.  Splitting send/recv allows shared
        experts computation to be overlapped with the RDMA network transfer.
        """
        if not TopKOutputChecker.format_is_standard(topk_output):
            raise ValueError(
                f"KunpengDispatcher only supports standard topk output, "
                f"got {type(topk_output)}"
            )

        t_total_start = time.perf_counter()

        state = self._state
        if state.use_sp:
            # Flash-comm SP: hidden_states is already this rank's token slice.
            num_tokens = hidden_states.shape[0]
            batch_size = num_tokens * self.attn_tp_size
        else:
            batch_size = hidden_states.shape[0]
            num_tokens = batch_size // self.attn_tp_size

        # Each TP rank writes to its own slice of the shared send buffer.
        # num_tokens is the per-TP-rank count after reduce-scatter;
        # the actual batch_size = num_tokens * attn_tp_size.
        # TP rank i writes into rows [i * num_tokens : (i+1) * num_tokens].
        t_quant_and_copy_start = time.perf_counter()
        norm_int8_and_scale = state.dispatch_send_buf[: self.max_tokens_per_mb]
        _tp_offset = self.attn_tp_rank * num_tokens
        _tp_count = num_tokens

        norm_int8 = norm_int8_and_scale[
            _tp_offset : _tp_offset + _tp_count, : hidden_states.shape[1]
        ].view(torch.int8)
        norm_scale = norm_int8_and_scale[
            _tp_offset : _tp_offset + _tp_count, hidden_states.shape[1] :
        ].view(torch.float32)

        if state.use_sp:
            # The input tensor is already the local slice (rows [0, num_tokens)).
            kunpeng.quant_inplace_kunpeng(hidden_states, norm_int8, norm_scale)
        else:
            kunpeng.quant_inplace_kunpeng(
                hidden_states[_tp_offset : _tp_offset + _tp_count],
                norm_int8,
                norm_scale,
            )

        t_quant_and_copy_end = time.perf_counter()

        kunpeng.moe_comm_barrier_kunpeng()

        # Dispatch send
        t_send_start = time.perf_counter()
        batch_id = 0
        if state.use_local_dis_com:
            # Local dispatch: no RDMA, just build token_ids/experts_offset
            # and copy quantized data from peers' SHM dispatch_send_buf
            kunpeng.moe_local_dispatch_kunpeng(
                state.topk_ids_index_buf,
                state.recv_token_ids_buf,
                state.recv_experts_offset,
                state.recv_token_src_buf,
                state.packed_recv_x,
                state.dispatch_send_buf,
                state.num_experts,
                state.num_local_experts,
                num_tokens,
                batch_size,
                state.hidden_size,
            )
        else:
            kunpeng.moe_dispatch_send_kunpeng(
                norm_int8_and_scale,
                state.topk_ids_index_buf,
                state.slot_space_num_experts,
                state.num_max_dispatch_tokens_per_rank,
                state.parallel_policy,
                batch_size,
                batch_id,
            )
        t_send_end = time.perf_counter()

        # Stash state needed by dispatch_recv().
        self._dispatch_pending = {
            "num_tokens": num_tokens,
            "batch_size": batch_size,
            "batch_id": batch_id,
            "t_total_start": t_total_start,
        }

        if envs.SGLANG_KUNPENG_PROFILE.get():
            logger.info(
                f"|   |---dispatch_send timing (ms): "
                f"quant_and_copy={1000*(t_quant_and_copy_end - t_quant_and_copy_start):.2f}, "
                f"dispatch_send={1000*(t_send_end - t_send_start):.2f}, "
                f"num_tokens={num_tokens}, batch_size={batch_size}"
            )

    @KunpengProfiler(depth=2)
    def dispatch_recv(self) -> KunpengDispatchOutput:
        """Phase 2 of dispatch: RDMA recv + topk_convert.

        Must be called after ``dispatch_send()``.  Inserting shared experts
        computation between ``dispatch_send()`` and ``dispatch_recv()``
        overlaps it with the RDMA network transfer.
        """
        state = self._state
        pending = self._dispatch_pending
        num_tokens = pending["num_tokens"]
        batch_size = pending["batch_size"]
        batch_id = pending["batch_id"]
        t_total_start = pending["t_total_start"]

        # Dispatch recv
        t_recv_start = time.perf_counter()
        if not state.use_local_dis_com:
            kunpeng.moe_dispatch_recv_kunpeng(
                batch_id,
            )
        t_recv_end = time.perf_counter()

        # Build token_ids and experts_offset from recv_src_info.
        t_convert_start = time.perf_counter()
        if not state.use_local_dis_com:
            kunpeng.topk_convert_kunpeng(
                state.dispatch_call_count,
                state.recv_src_info,
                state.recv_src_info_bak,
                state.recv_token_ids_buf,
                state.recv_experts_offset,
                state.comm_size,
                state.num_local_experts,
                state.num_max_dispatch_tokens_per_rank,
                state.max_tokens_per_mb,
                state.moe_token_multiple,
                state.is_prefill,
            )
        t_convert_end = time.perf_counter()

        if state.etp_enabled:
            # ETP (pull-A): the group leader compacts the received slot rows
            # into its node-shared dense buffer and pushes only the segment
            # metadata to its MOE_TP peers; peers spin on the broadcast
            # sequence counter and then read the leader's rows directly
            # inside gateup (C++ redirect, no per-peer data copy).
            t_share_start = time.perf_counter()
            kunpeng.moe_etp_dispatch_share_kunpeng(
                state.packed_recv_x,
                state.recv_token_ids_buf,
                state.recv_experts_offset,
                state.etp_dense_buf,
                state.etp_experts_offset,
                state.etp_total,
                state.etp_seq,
                state.hidden_size + 4,
                state.moe_tp_size,
            )
            t_share_end = time.perf_counter()
            if envs.SGLANG_KUNPENG_PROFILE.get():
                logger.info(
                    f"|   |---etp_dispatch_share timing (ms): "
                    f"{1000*(t_share_end - t_share_start):.2f}"
                )

        t_total_end = time.perf_counter()
        if envs.SGLANG_KUNPENG_PROFILE.get():
            logger.info(
                f"|   |---dispatch_recv timing (ms): "
                f"dispatch_recv={1000*(t_recv_end - t_recv_start):.2f}, "
                f"topk_convert={1000*(t_convert_end - t_convert_start):.2f}, "
                f"total_dispatch={1000*(t_total_end - t_total_start):.2f}, "
                f"num_tokens={num_tokens}, batch_size={batch_size}"
            )

        self._dispatch_pending = None

        if state.etp_enabled:
            return KunpengDispatchOutput(
                num_tokens=num_tokens,
                packed_recv_x=state.etp_dense_buf,
                combine_send_buf=state.combine_send_buf,
                recv_token_ids_buf=state.etp_token_ids_buf,
                recv_experts_offset=state.etp_experts_offset,
                max_dispatch_tokens_per_rank=state.num_max_dispatch_tokens_per_rank,
            )

        return KunpengDispatchOutput(
            num_tokens=num_tokens,
            packed_recv_x=state.packed_recv_x,
            combine_send_buf=state.combine_send_buf,
            recv_token_ids_buf=state.recv_token_ids_buf,
            recv_experts_offset=state.recv_experts_offset,
            max_dispatch_tokens_per_rank=state.num_max_dispatch_tokens_per_rank,
        )

    def dispatch(
        self, hidden_states: torch.Tensor, topk_output: TopKOutput
    ) -> KunpengDispatchOutput:
        """Full dispatch: send + recv (convenience wrapper).

        For overlapping shared experts with the RDMA transfer, call
        ``dispatch_send()`` and ``dispatch_recv()`` separately instead.
        """
        self.dispatch_send(hidden_states, topk_output)
        return self.dispatch_recv()

    @KunpengProfiler(depth=2)
    def combine_send(self, combine_input: KunpengCombineInput) -> None:
        """Phase 1 of combine: quantize + RDMA-write expert outputs to peers.

        Non-blocking. To overlap shared-expert allreduce with RDMA transfer,
        call combine_send() first, run the allreduce, then call combine_recv().
        """
        state = self._state
        topk_weights = state.topk_weights_buf
        topk_ids_index = state.topk_ids_index_buf
        num_tokens = combine_input.num_tokens
        batch_size = num_tokens * self.attn_tp_size

        t_send_start = time.perf_counter()
        batch_id = 0
        if state.use_local_dis_com:
            # Local combine send: fold combine_send + combine_recv into a single
            # local moe_sum (token_convert + SVE weighted reduce), mirroring
            # DeepSeek-V3-Sample's local-path moe_sum.  combine_recv() then only
            # runs the cross-rank shm_allreduce over combined_x.
            kunpeng.moe_local_sum_kunpeng(
                state.combine_send_buf,
                state.topk_ids_index_buf,
                state.topk_weights_buf,
                state.moe_sum_token_weights,
                state.recv_token_ids_buf,
                state.combined_x,
                state.num_local_experts,
                state.hidden_size,
                batch_size,
            )
        else:
            kunpeng.moe_combine_send_kunpeng(
                state.combine_send_buf,
                state.dispatch_call_count,
                state.recv_src_info,
                state.recv_src_info_bak,
                state.num_max_dispatch_tokens_per_rank,
                state.slot_space_num_experts,
                state.hidden_size,
                state.parallel_policy,
                batch_id,
                state.combined_x,
                topk_ids_index,
                topk_weights,
                batch_size,
                topk_ids_index.shape[1] // 2,
                # SP: the combine writes each token's result back to its
                # home rank only; outside SP it allgathers the full batch.
                not state.use_sp,
            )
        t_send_end = time.perf_counter()

        # Stash state needed by combine_recv().
        self._combine_pending = {
            "num_tokens": num_tokens,
            "batch_size": batch_size,
            "batch_id": batch_id,
            "t_send_start": t_send_start,
            "t_send_end": t_send_end,
        }

    @KunpengProfiler(depth=2)
    def combine_recv(self) -> torch.Tensor:
        """Phase 2 of combine: wait for RDMA + weighted reduction.

        Must be called after ``combine_send()``. Inserting shared-expert allreduce
        between ``combine_send()`` and ``combine_recv()`` overlaps it with the RDMA network transfer.
        """
        state = self._state
        pending = self._combine_pending
        num_tokens = pending["num_tokens"]
        batch_size = pending["batch_size"]
        batch_id = pending["batch_id"]
        t_send_start = pending["t_send_start"]
        t_send_end = pending["t_send_end"]

        t_recv_start = time.perf_counter()
        if state.use_local_dis_com:
            kunpeng.allreduce(
                state.combined_x,
                profile_name="shm_allreduce_kunpeng@moe_local_combine",
            )
        else:
            kunpeng.moe_combine_recv_kunpeng(
                state.combined_x,
                state.topk_ids_index_buf,
                state.topk_weights_buf,
                batch_size,
                state.num_max_dispatch_tokens_per_rank,
                state.topk_ids_index_buf.shape[1] // 2,
                state.hidden_size,
                batch_id,
            )
        t_recv_end = time.perf_counter()

        result = state.combined_x[:batch_size]
        if state.use_sp:
            # SP: only this rank's token slice of combined_x is valid; the
            # view is a defensive no-op if kutacc already wrote only the
            # home slice.
            result = result[
                self.attn_tp_rank * num_tokens : (self.attn_tp_rank + 1) * num_tokens
            ]

        self._combine_pending = None
        return result

    @KunpengProfiler(depth=2)
    def combine(self, combine_input: KunpengCombineInput) -> torch.Tensor:
        """Full combine: send + recv (convenience wrapper).

        For overlapping shared experts allreduce with the RDMA transfer, call
        ``combine_send()`` and ``combine_recv()`` separately instead.
        """
        self.combine_send(combine_input)
        return self.combine_recv()

    def __del__(self):
        # Only finalize when the process is shutting down.
        # Since the state is process-global, we only clean up once.
        try:
            state = _KunpengDispatcherState._instance
            if state is not None and state.rdma_initialized:
                if state.dispatch_initialized:
                    torch.ops.sgl_kernel.moe_dispatch_finalize_kunpeng()
                    state.dispatch_initialized = False
                if state.combine_initialized:
                    torch.ops.sgl_kernel.moe_combine_finalize_kunpeng()
                    state.combine_initialized = False
                if state.rdma_initialized:
                    torch.ops.sgl_kernel.moe_comm_finalize_kunpeng()
                    state.rdma_initialized = False
        except Exception:
            pass
