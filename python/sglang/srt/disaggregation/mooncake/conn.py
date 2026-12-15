from __future__ import annotations

import concurrent.futures
import ctypes
import dataclasses
import logging
import os
import struct
import threading
import time
from collections import defaultdict
from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
)
from sglang.srt.disaggregation.common.utils import (
    FastQueue,
    group_concurrent_contiguous,
)
from sglang.srt.disaggregation.mooncake.utils import (
    check_mooncake_custom_mem_pool_enabled,
)
from sglang.srt.disaggregation.utils import (
    DisaggregationMode,
    filter_kv_indices_for_cp_rank,
)
from sglang.srt.distributed.parallel_state import get_mooncake_transfer_engine
from sglang.srt.environ import envs
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.common import is_cpu_920f
from sglang.srt.utils.network import NetworkAddress

logger = logging.getLogger(__name__)

_is_cpu_920f = is_cpu_920f()

# SGLANG_KUNPENG_LOG_KV_WAIT_TIMING=1: print per-stage KV transfer timings
# (prefill enqueue -> worker pick -> RDMA write -> status success, and
# decode-side per-rank status arrival). Verbose, debug only.
_KV_WAIT_TIMING = envs.SGLANG_KUNPENG_LOG_KV_WAIT_TIMING.get()


class KVTransferError(Exception):
    def __init__(self, bootstrap_room: int, failure_reason: str):
        super().__init__(failure_reason)
        self.bootstrap_room = bootstrap_room
        self.failure_reason = failure_reason

    def __str__(self):
        return f"KVTransferError(bootstrap_room={self.bootstrap_room}): {self.failure_reason}"


# prefill
@dataclasses.dataclass
class TransferKVChunk:
    room: int
    prefill_kv_indices: npt.NDArray[np.int32]
    index_slice: slice
    is_last_chunk: bool
    prefill_aux_index: Optional[int]
    state_indices: Optional[List[int]]
    # perf_counter() at enqueue time, for SGLANG_KUNPENG_LOG_KV_WAIT_TIMING.
    enqueue_ts: float = 0.0


from sglang.srt.disaggregation.common.staging_handler import (
    DecodeStagingContext,
    PrefillStagingContext,
    StagingRegisterInfo,
    StagingTransferInfo,
)


# decode
@dataclasses.dataclass
class TransferInfo:
    room: int
    endpoint: str
    dst_port: int
    mooncake_session_id: str
    dst_kv_indices: npt.NDArray[np.int32]
    dst_aux_index: int
    dst_state_indices: List[int]
    required_dst_info_num: int
    is_dummy: bool
    # PD KV layer sharding over a shared decode KV pool. Both default to 0 for
    # the legacy 8-frame metadata (every rank receives a full KV copy).
    # count > 0 and id == 0: aux only, this rank owns no layer shard.
    # id in [1, count]: receive exactly that disjoint layer shard.
    kv_shard_id: int = 0
    kv_shard_count: int = 0
    # PD index-K (NSA state) layer sharding over a shared decode index-K pool.
    # Independent of the KV shard above: both default to 0, which means every
    # rank needs a full index-K copy (private index-K cache).
    state_shard_id: int = 0
    state_shard_count: int = 0
    # Note: always put the optional staging field at the final (it will be set through 'STAGING_RSP' pkg when needed)
    staging: Optional[StagingTransferInfo] = None

    @classmethod
    def from_zmq(cls, msg: List[bytes]):
        if msg[4] == b"" and msg[5] == b"":
            is_dummy = True
            dst_kv_indices = np.array([], dtype=np.int32)
            dst_aux_index = None
            dst_state_indices = []
        else:
            dst_kv_indices = np.frombuffer(msg[4], dtype=np.int32)
            dst_aux_index = int(msg[5].decode("ascii"))
            if msg[6] == b"":
                dst_state_indices = []
            else:
                dst_state_indices = list(np.frombuffer(msg[6], dtype=np.int32))
            is_dummy = False

        # Frames 8-11 are appended by decode whenever one of its pools is shared
        # by a group; a decode without shared pools sends the legacy 8 frames.
        # KV and index-K are sharded by their OWN group, so the two specs are
        # independent. The counts are just how many disjoint layer shards the
        # sender split each pool into -- no capability negotiation is involved.
        kv_shard_id = int(msg[8]) if len(msg) > 8 and msg[8] else 0
        kv_shard_count = int(msg[9]) if len(msg) > 9 and msg[9] else 0
        if kv_shard_count < 0 or not (0 <= kv_shard_id <= kv_shard_count):
            raise ValueError(
                f"invalid PD KV shard {kv_shard_id}/{kv_shard_count}"
            )
        state_shard_id = int(msg[10]) if len(msg) > 10 and msg[10] else 0
        state_shard_count = int(msg[11]) if len(msg) > 11 and msg[11] else 0
        if state_shard_count < 0 or not (
            0 <= state_shard_id <= state_shard_count
        ):
            raise ValueError(
                f"invalid PD index-K shard {state_shard_id}/{state_shard_count}"
            )
        return cls(
            room=int(msg[0].decode("ascii")),
            endpoint=msg[1].decode("ascii"),
            dst_port=int(msg[2].decode("ascii")),
            mooncake_session_id=msg[3].decode("ascii"),
            dst_kv_indices=dst_kv_indices,
            dst_aux_index=dst_aux_index,
            dst_state_indices=dst_state_indices,
            required_dst_info_num=int(msg[7].decode("ascii")),
            is_dummy=is_dummy,
            kv_shard_id=kv_shard_id,
            kv_shard_count=kv_shard_count,
            state_shard_id=state_shard_id,
            state_shard_count=state_shard_count,
        )


# decode
@dataclasses.dataclass
class KVArgsRegisterInfo:
    room: str
    endpoint: str
    dst_port: int
    mooncake_session_id: str
    dst_kv_ptrs: list[int]
    dst_aux_ptrs: list[int]
    dst_state_data_ptrs: list[int]
    dst_tp_rank: int
    dst_attn_tp_size: int
    dst_kv_item_len: int
    # for mamba state different tp slice transfer
    dst_state_item_lens: list[int]
    dst_state_dim_per_tensor: list[int]
    # HiSparse: decode host pool stores KV at token granularity
    enable_hisparse: bool = False
    # decode-side layer info, used to slice prefill src when prefill pp != decode pp
    decode_start_layer: int = 0
    decode_num_layers: int = 0
    # fp8 (e4m3) index-K only: per-layer ue8m0 scale-byte buffers of the
    # decode pool, parallel to dst_state_data_ptrs (one entry per layer,
    # layer-aligned). Empty lists when the decode side runs bf16 -- the
    # prefill side rejects a mixed fp8/bf16 pair loudly.
    dst_state_scale_data_ptrs: list = dataclasses.field(default_factory=list)
    dst_state_scale_item_lens: list = dataclasses.field(default_factory=list)
    # Note: the staging fields follow; the optional fp8 scale frames are
    # appended after them (frames 17/18, strictly length-guarded), so an
    # older peer still parses the staging frames at their historical
    # positions.
    staging: Optional[StagingRegisterInfo] = None

    @classmethod
    def from_zmq(cls, msg: List[bytes]):
        return cls(
            room=str(msg[0].decode("ascii")),
            endpoint=msg[1].decode("ascii"),
            dst_port=int(msg[2].decode("ascii")),
            mooncake_session_id=msg[3].decode("ascii"),
            dst_kv_ptrs=list(struct.unpack(f"{len(msg[4])//8}Q", msg[4])),
            dst_aux_ptrs=list(struct.unpack(f"{len(msg[5])//8}Q", msg[5])),
            dst_state_data_ptrs=list(struct.unpack(f"{len(msg[6])//8}Q", msg[6])),
            dst_tp_rank=int(msg[7].decode("ascii")),
            dst_attn_tp_size=int(msg[8].decode("ascii")),
            dst_kv_item_len=int(msg[9].decode("ascii")),
            dst_state_item_lens=(
                list(struct.unpack(f"{len(msg[10])//4}I", msg[10]))
                if len(msg) > 10 and len(msg[10]) > 0
                else []
            ),
            dst_state_dim_per_tensor=(
                list(struct.unpack(f"{len(msg[11])//4}I", msg[11]))
                if len(msg) > 11 and len(msg[11]) > 0
                else []
            ),
            enable_hisparse=(
                msg[12].decode("ascii") == "1" if len(msg) > 12 else False
            ),
            decode_start_layer=(
                int(msg[13].decode("ascii"))
                if len(msg) > 13 and len(msg[13]) > 0
                else 0
            ),
            decode_num_layers=(
                int(msg[14].decode("ascii"))
                if len(msg) > 14 and len(msg[14]) > 0
                else 0
            ),
            dst_state_scale_data_ptrs=(
                list(struct.unpack(f"{len(msg[17])//8}Q", msg[17]))
                if len(msg) > 17 and len(msg[17]) > 0
                else []
            ),
            dst_state_scale_item_lens=(
                list(struct.unpack(f"{len(msg[18])//4}I", msg[18]))
                if len(msg) > 18 and len(msg[18]) > 0
                else []
            ),
            staging=StagingRegisterInfo.from_zmq_fields(msg, 15),
        )


class AuxDataCodec:
    """Handles serialization and deserialization of auxiliary data buffers"""

    @staticmethod
    def serialize_data_from_buffer(src_addr, data_length):
        """Serialize data from memory buffer to bytes"""
        buffer = (ctypes.c_byte * data_length).from_address(src_addr)
        return bytes(buffer)

    @staticmethod
    def deserialize_data_to_buffer(kv_args, buffer_index, aux_index, data):
        """Deserialize bytes into target memory buffer"""
        dst_aux_ptr = kv_args.aux_data_ptrs[buffer_index]
        item_len = kv_args.aux_item_lens[buffer_index]
        dst_addr = dst_aux_ptr + item_len * aux_index
        buffer = (ctypes.c_byte * len(data)).from_address(dst_addr)
        buffer[:] = data
        return


class MooncakeKVManager(CommonKVManager):
    AUX_DATA_HEADER = b"AUX_DATA"

    def __init__(
        self,
        args: KVArgs,
        disaggregation_mode: DisaggregationMode,
        server_args: ServerArgs,
        is_mla_backend: Optional[bool] = False,
    ):
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)
        self.init_engine()
        self.register_buffer_to_engine()
        self.enable_staging = envs.SGLANG_DISAGG_STAGING_BUFFER.get()
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self.start_prefill_thread()
            self.session_failures = defaultdict(int)
            self.failed_sessions = set()
            self.session_lock = threading.Lock()
            # Determine the number of threads to use for kv sender
            cpu_count = os.cpu_count()
            transfer_thread_pool_size = (
                envs.SGLANG_DISAGGREGATION_THREAD_POOL_SIZE.get()
            )
            if transfer_thread_pool_size is None:
                transfer_thread_pool_size = min(max(4, int(0.5 * cpu_count) // 8), 12)
            transfer_queue_size = envs.SGLANG_DISAGGREGATION_QUEUE_SIZE.get()
            self.transfer_queues: List[FastQueue] = [
                FastQueue() for _ in range(transfer_queue_size)
            ]
            assert transfer_thread_pool_size >= transfer_queue_size, (
                f"The environment variable SGLANG_DISAGGREGATION_THREAD_POOL_SIZE={transfer_thread_pool_size} must be "
                f"greater than or equal to SGLANG_DISAGGREGATION_QUEUE_SIZE={transfer_queue_size}."
            )
            self.executors = [
                concurrent.futures.ThreadPoolExecutor(
                    transfer_thread_pool_size // transfer_queue_size
                )
                for _ in range(transfer_queue_size)
            ]
            self.enable_custom_mem_pool, self.custom_mem_pool_type = (
                check_mooncake_custom_mem_pool_enabled()
            )
            self._staging_ctx = PrefillStagingContext() if self.enable_staging else None
            if self.enable_staging:
                self._init_staging_buffers(len(self.transfer_queues))
            for i, (queue, executor) in enumerate(
                zip(self.transfer_queues, self.executors)
            ):
                threading.Thread(
                    target=self.transfer_worker,
                    args=(
                        queue,
                        executor,
                        (
                            self._staging_ctx.buffers[i]
                            if self.enable_staging and self._staging_ctx.buffers
                            else None
                        ),
                    ),
                    daemon=True,
                ).start()
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            self._log_pd_kv_shard_decision()
            self._staging_ctx = DecodeStagingContext() if self.enable_staging else None
            if self.enable_staging:
                self._init_staging_allocator()
                self._staging_handler = None
                self._chunk_writer_counts: dict = defaultdict(lambda: defaultdict(list))
            self.start_decode_thread()

    def _log_pd_kv_shard_decision(self):
        """Startup record of the PD shard decisions of this decode process.

        Sharding is decided solely from the process-local shared-pool state, so
        if the receiver ever runs where a pool was not opened it silently falls
        back to one full copy per rank. KV and index-K are sharded by their OWN
        group, so both decisions are logged. Logging them once at startup makes
        the fallback visible instead of showing up only as missing transfer
        bandwidth.
        """
        env_kv = envs.SGLANG_KUNPENG_KV_SHARE_GROUP.get()
        env_indexer = envs.SGLANG_KUNPENG_INDEXER_SHARE_GROUP.get()
        # 0 and 1 both mean "not shared": nothing to shard, nothing to log.
        if env_kv <= 1 and env_indexer <= 1:
            return
        from sglang.srt.hardware_backend.cpu_kunpeng.shared_kv_pool import (
            POOL_KIND_INDEXER,
            POOL_KIND_KV,
            get_share_state,
            pd_indexer_shard_spec,
            pd_kv_shard_spec,
        )

        def _describe(spec) -> str:
            if spec is None:
                return "legacy: every rank receives a full copy"
            if spec[0] == 0:
                return f"aux only, none (shard 0/{spec[1]})"
            return f"layer shard {spec[0]}/{spec[1]}"

        kv_spec = pd_kv_shard_spec()
        state_spec = pd_indexer_shard_spec()
        kv_state = get_share_state(POOL_KIND_KV)
        indexer_state = get_share_state(POOL_KIND_INDEXER)
        logger.info(
            "[pd-kv-shard] decode rank=%d env_kv_group=%d env_indexer_group=%d "
            "kv{enabled=%s group_size=%d intra=%d -> %s} "
            "indexer{enabled=%s group_size=%d intra=%d -> %s}",
            self.kv_args.engine_rank,
            env_kv,
            env_indexer,
            kv_state["enabled"],
            kv_state["group_size"],
            kv_state["intra_group_rank"],
            _describe(kv_spec),
            indexer_state["enabled"],
            indexer_state["group_size"],
            indexer_state["intra_group_rank"],
            _describe(state_spec),
        )

    def init_engine(self):
        self.engine = get_mooncake_transfer_engine()

    def register_buffer_to_engine(self):
        # Batch register KV data buffers
        if self.kv_args.kv_data_ptrs and self.kv_args.kv_data_lens:
            self.engine.batch_register(
                self.kv_args.kv_data_ptrs, self.kv_args.kv_data_lens
            )

        # Batch register auxiliary data buffers
        if self.kv_args.aux_data_ptrs and self.kv_args.aux_data_lens:
            self.engine.batch_register(
                self.kv_args.aux_data_ptrs, self.kv_args.aux_data_lens
            )

        # Batch register state/extra pool data buffers
        def _register_unique(ptrs: list[int], lens: list[int]):
            # state_data_ptrs (and its fp8 scale sibling) is layer-aligned
            # (one entry per layer) so the PD layer mapping can slice it by
            # absolute layer id -- see get_mla_kv_ptrs_with_pp. Kunpeng DSA
            # pools fill the shared (skip-topk) layers with a single shared
            # placeholder buffer, so the same region can appear many times in
            # the list. mooncake rejects overlapping regions and aborts the
            # WHOLE batch, which leaves even the real layer buffers
            # unregistered; the index-K (NSA state) transfer then fails with
            # "Failed to get segment descriptor". Register unique regions
            # only; the layer-aligned list is kept as-is for addressing.
            if not ptrs or not lens:
                return
            uniq_ptrs: list[int] = []
            uniq_lens: list[int] = []
            seen: set = set()
            for ptr, length in zip(ptrs, lens):
                key = (ptr, length)
                if key in seen:
                    continue
                seen.add(key)
                uniq_ptrs.append(ptr)
                uniq_lens.append(length)
            self.engine.batch_register(uniq_ptrs, uniq_lens)

        _register_unique(self.kv_args.state_data_ptrs, self.kv_args.state_data_lens)
        # fp8 index-K: per-layer ue8m0 scale buffers, same placeholder-dedupe
        # contract as the code buffers.
        _register_unique(
            getattr(self.kv_args, "state_scale_data_ptrs", []),
            getattr(self.kv_args, "state_scale_data_lens", []),
        )

    # ------------------------------------------------------------------
    # Staging buffer methods (all delegate to staging_handler.py)
    # ------------------------------------------------------------------

    def register_staging_room_bootstrap(self, room, bootstrap_infos, receiver):
        self._staging_ctx.room_bootstrap[room] = bootstrap_infos
        self._staging_ctx.room_receivers[room] = receiver

    def set_kv_buffer_tensors(self, k_buffers: list, v_buffers: list, page_size: int):
        self.kv_buffer_tensors = {
            "k_buffers": k_buffers,
            "v_buffers": v_buffers,
            "page_size": page_size,
        }

    def _init_staging_buffers(self, count: int):
        from sglang.srt.disaggregation.common.staging_handler import (
            init_staging_buffers,
        )

        self._staging_ctx.buffers = init_staging_buffers(
            self.engine, self.kv_args, count
        )
        self.kv_buffer_tensors = None

    def _init_staging_allocator(self):
        from sglang.srt.disaggregation.common.staging_handler import (
            init_staging_allocator,
        )

        self._staging_ctx.allocator = init_staging_allocator(self.engine, self.kv_args)
        self.kv_buffer_tensors = None

    def _handle_staging_req(self, msg):
        from sglang.srt.disaggregation.common.staging_handler import (
            handle_staging_req,
        )

        room = int(msg[1].decode("ascii"))
        session_id = msg[4].decode("ascii")
        handler = self._staging_handler
        assert (
            handler is not None
        ), "STAGING_REQ received before staging handler initialized"
        decode_req = handler._room_to_decode_req.get(room)
        if decode_req is None:
            logger.warning(
                "STAGING_REQ received for unregistered room=%s, skipping",
                room,
            )
            return
        prefill_tp = decode_req.kv_receiver.prefill_info.attn_tp_size
        handle_staging_req(
            msg,
            self._staging_ctx.allocator,
            self.kv_args,
            self.attn_tp_size,
            prefill_tp,
            getattr(self, "kv_buffer_tensors", None),
            self._staging_ctx.room_receivers,
            self._staging_ctx.room_bootstrap,
        )

        receiver = self._staging_ctx.room_receivers.get(room)
        if receiver is not None:
            handler.register_wm_subscriber(receiver, session_id)

    def _is_watermark_ready(
        self, session_id: str, alloc_round: int, alloc_end: int
    ) -> bool:
        from sglang.srt.disaggregation.common.staging_handler import (
            is_watermark_ready,
        )

        return is_watermark_ready(self._staging_ctx, session_id, alloc_round, alloc_end)

    def _try_create_staging_strategy(self, staging_buffer):
        if not self.enable_staging or self.kv_buffer_tensors is None:
            return None
        from sglang.srt.disaggregation.common.staging_handler import (
            PrefillStagingStrategy,
        )

        return PrefillStagingStrategy(self, staging_buffer)

    def _send_chunk_ready(self, req, chunk_idx, kv_chunk, prefill_unique_rank):
        """Notify decode that a non-last staging chunk RDMA is complete."""
        try:
            na = NetworkAddress(req.endpoint, req.dst_port)
            self._connect(
                na.to_tcp(),
                is_ipv6=na.is_ipv6,
            ).send_multipart(
                [
                    b"CHUNK_READY",
                    str(req.room).encode("ascii"),
                    str(chunk_idx).encode("ascii"),
                    str(kv_chunk.index_slice.start).encode("ascii"),
                    str(len(kv_chunk.prefill_kv_indices)).encode("ascii"),
                    req.mooncake_session_id.encode("ascii"),
                    str(prefill_unique_rank).encode("ascii"),
                ]
            )
        except Exception:
            pass

    def _do_staging_transfer(
        self,
        staging_strategy,
        kv_chunk,
        req,
        target_info,
        chunked_dst_kv_indice,
        executor,
        queue,
        prefill_unique_rank,
    ):
        """Execute staging transfer for one chunk. Returns (ret, deferred).

        Handles readiness check, transfer, fallback, and CHUNK_READY notification.
        deferred=True means caller should re-enqueue and break.
        """
        _tp = self.attn_tp_rank
        ready, chunk_idx, c_offset, _, _ = staging_strategy.check_ready(
            req,
            kv_chunk.index_slice.start,
            len(kv_chunk.prefill_kv_indices),
        )
        if not ready:
            from sglang.srt.disaggregation.common.staging_buffer import StagingAllocator

            if c_offset == StagingAllocator.ALLOC_OVERSIZED:
                raise RuntimeError(
                    f"[Staging] Chunk staging allocation permanently failed: "
                    f"chunk exceeds ring buffer total size (room={kv_chunk.room}). "
                    f"Increase SGLANG_DISAGG_STAGING_POOL_SIZE_MB."
                )
            queue.put(kv_chunk)
            return (-1, True)

        ret = staging_strategy.transfer(
            req.mooncake_session_id,
            kv_chunk.prefill_kv_indices,
            target_info.staging.base_ptr + c_offset,
            target_info.staging.total_size - c_offset,
            target_info,
        )
        if ret == -1:
            logger.warning(
                f"[Staging][tp{_tp}] Falling back to per-token slice path "
                f"(room={kv_chunk.room})"
            )
            ret = self.send_kvcache_slice(
                req.mooncake_session_id,
                kv_chunk.prefill_kv_indices,
                target_info.dst_kv_ptrs,
                chunked_dst_kv_indice,
                target_info.dst_tp_rank,
                target_info.dst_attn_tp_size,
                target_info.dst_kv_item_len,
                executor,
                decode_start_layer=getattr(target_info, "decode_start_layer", 0),
                decode_num_layers=getattr(target_info, "decode_num_layers", 0),
            )
        elif ret == 0 and not kv_chunk.is_last_chunk:
            self._send_chunk_ready(req, chunk_idx, kv_chunk, prefill_unique_rank)
        return (ret, False)

    def _prefetch_staging_reqs(self, room: int):
        if not self.enable_staging or self.kv_buffer_tensors is None:
            return

        room_infos = self.transfer_infos.get(room, {})
        needs_staging = any(
            not tinfo.is_dummy
            and self.decode_kv_args_table.get(tinfo.mooncake_session_id) is not None
            and self.decode_kv_args_table[tinfo.mooncake_session_id].dst_attn_tp_size
            != self.attn_tp_size
            for tinfo in room_infos.values()
        )
        if not needs_staging:
            return

        from sglang.srt.disaggregation.common.staging_handler import (
            prefetch_staging_reqs,
        )

        prefetch_staging_reqs(
            room,
            self.transfer_infos,
            self.kv_buffer_tensors,
            self.server_args.chunked_prefill_size,
            self._staging_ctx.prefetch_requested,
            self._staging_ctx.prefetch_sockets,
        )

    def send_kvcache_staged(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_staging_ptr: int,
        dst_staging_size: int,
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        dst_kv_item_len: int,
        staging_buffer=None,
    ) -> int:
        """Transfer KV cache via staging buffers (gather -> bulk RDMA -> scatter on decode)."""
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
            compute_staging_layout,
            resolve_total_kv_heads,
        )

        if self.kv_buffer_tensors is None or staging_buffer is None:
            return -1

        k_buffers = self.kv_buffer_tensors["k_buffers"]
        v_buffers = self.kv_buffer_tensors["v_buffers"]
        page_size = self.kv_buffer_tensors["page_size"]
        num_layers = len(k_buffers)
        head_dim = k_buffers[0].shape[-1]
        dtype_size = k_buffers[0].element_size()

        total_kv_heads = resolve_total_kv_heads(self.kv_args, self.attn_tp_size)

        local_tp_rank = self.kv_args.engine_rank % self.attn_tp_size
        src_head_start, num_heads_to_send, _, _ = compute_head_slice_params(
            self.attn_tp_size,
            dst_attn_tp_size,
            local_tp_rank,
            dst_tp_rank,
            total_kv_heads,
        )

        num_tokens = len(prefill_kv_indices) * page_size
        per_layer_bytes = num_tokens * num_heads_to_send * head_dim * dtype_size
        per_rank_bytes = per_layer_bytes * num_layers * 2

        num_writers, writer_rank_bytes, total_staging_needed = compute_staging_layout(
            self.attn_tp_size,
            dst_attn_tp_size,
            dst_tp_rank,
            total_kv_heads,
            num_tokens,
            head_dim * dtype_size,
            num_layers,
        )
        writer_idx = local_tp_rank % num_writers if num_writers > 1 else 0
        rank_offset = sum(writer_rank_bytes[:writer_idx])

        if not staging_buffer.fits(per_rank_bytes):
            logger.warning(
                f"Prefill staging too small for {per_rank_bytes} bytes, falling back"
            )
            return -1
        if dst_staging_size < total_staging_needed:
            logger.warning(
                f"Decode staging too small: need {total_staging_needed} bytes "
                f"({num_writers if self.attn_tp_size > dst_attn_tp_size else 1} writers "
                f"x {per_rank_bytes} bytes/rank), have {dst_staging_size}, falling back"
            )
            return -1

        from sglang.srt.disaggregation.common.staging_buffer import (
            gather_all_layers_to_staging,
        )

        gather_all_layers_to_staging(
            k_buffers,
            v_buffers,
            prefill_kv_indices,
            staging_buffer,
            src_head_start,
            num_heads_to_send,
            page_size,
            self.kv_args.gpu_id,
        )

        dst_write_ptr = dst_staging_ptr + rank_offset
        ret = self._transfer_data(
            mooncake_session_id,
            [(staging_buffer.get_ptr(), dst_write_ptr, per_rank_bytes)],
        )
        if ret != 0:
            raise RuntimeError(
                f"[Staging] Bulk RDMA transfer failed with ret={ret}. "
                f"src_ptr=0x{staging_buffer.get_ptr():x}, "
                f"dst_ptr=0x{dst_write_ptr:x}, size={per_rank_bytes}. "
                f"The decode staging buffer may not be properly registered."
            )
        return ret

    def _transfer_data(self, mooncake_session_id, transfer_blocks):
        if not transfer_blocks:
            return 0

        src_addrs, dst_addrs, lengths = zip(*transfer_blocks)
        if _KV_WAIT_TIMING:
            t0 = time.perf_counter()
            ret = self.engine.batch_transfer_sync(
                mooncake_session_id, list(src_addrs), list(dst_addrs), list(lengths)
            )
            logger.info(
                "[kv-timing] WRITE blocks=%d bytes=%.2fMB dur=%.1fms ret=%d",
                len(lengths),
                sum(lengths) / 1e6,
                (time.perf_counter() - t0) * 1e3,
                ret,
            )
            return ret
        return self.engine.batch_transfer_sync(
            mooncake_session_id, list(src_addrs), list(dst_addrs), list(lengths)
        )

    def _send_kvcache_generic(
        self,
        mooncake_session_id: str,
        src_data_ptrs: list[int],
        dst_data_ptrs: list[int],
        item_lens: list[int],
        prefill_data_indices: npt.NDArray[np.int32],
        dst_data_indices: npt.NDArray[np.int32],
        executor: concurrent.futures.ThreadPoolExecutor,
        decode_start_layer: Optional[int] = None,
        decode_num_layers: Optional[int] = None,
        layer_shard: Optional[Tuple[int, int]] = None,
    ) -> int:
        """
        Generic KV cache transfer supporting both MHA and MLA architectures.
        This method is used by both send_kvcache (full pool) and maybe_send_extra.

        ``layer_shard`` is ``(shard_id, shard_count)`` when the decode side owns
        a shared KV pool: only this shard of the (post PP-mapping) layer list
        is written, so two prefill ranks can transfer one KV copy in parallel.
        """
        valid_dst = dst_data_indices >= 0
        if not valid_dst.all():
            prefill_data_indices = prefill_data_indices[valid_dst]
            dst_data_indices = dst_data_indices[valid_dst]
        if decode_start_layer is None:
            decode_start_layer = getattr(self.kv_args, "decode_start_layer", 0)
        if decode_num_layers is None:
            decode_num_layers = getattr(self.kv_args, "decode_num_layers", 0)
        # Group by indices for optimization
        prefill_kv_blocks, dst_kv_blocks = group_concurrent_contiguous(
            prefill_data_indices, dst_data_indices
        )

        layers_params = None

        # Decode pp size should be equal to prefill pp size or 1
        if self.is_mla_backend:
            src_layer_indices, dst_layer_indices = (
                self.get_mla_kv_layer_indices_with_pp(
                    len(src_data_ptrs),
                    len(dst_data_ptrs),
                    decode_start_layer=decode_start_layer,
                    decode_num_layers=decode_num_layers,
                )
            )
            layers_current_pp_stage = len(src_layer_indices)
            # Pointers and byte strides must use the same source indices,
            # including appended draft layers and nonzero prefill offsets.
            if (
                layers_current_pp_stage != len(dst_layer_indices)
                or any(i >= len(item_lens) for i in src_layer_indices)
            ):
                logger.error(
                    "[mooncake-pp][mla_layer_mismatch] refusing to transfer: "
                    f"layers_current_pp_stage={layers_current_pp_stage} "
                    f"len(src_data_ptrs)={len(src_data_ptrs)} "
                    f"len(dst_data_ptrs)={len(dst_data_ptrs)} "
                    f"len(dst_layer_indices)={len(dst_layer_indices)} "
                    f"decode_start_layer={decode_start_layer} "
                    f"decode_num_layers={decode_num_layers} "
                    f"prefill_start_layer={getattr(self.kv_args, 'prefill_start_layer', 0)} "
                    f"len(item_lens)={len(item_lens)} "
                    f"prefill_attn_tp={self.attn_tp_size} "
                    f"session={mooncake_session_id}"
                )
                return -1
            layers_params = [
                (
                    src_data_ptrs[src_index],
                    dst_data_ptrs[dst_index],
                    item_lens[src_index],
                )
                for src_index, dst_index in zip(src_layer_indices, dst_layer_indices)
            ]
        elif getattr(self.kv_args, "qwen_pp_full_indices", None) is not None:
            # Wire layout is [target K, target V, optional draft K, draft V].
            # A hybrid stage's absolute layer span is not its compact KV span.
            if self.is_mla_backend or decode_start_layer != 0:
                raise ValueError("Qwen hybrid PP transfer currently requires a full PP1 decode pool")
            local_ids = self.kv_args.qwen_pp_full_indices
            src_n = self.kv_args.prefill_num_layers
            dst_n = self.kv_args.qwen_pp_full_count
            if decode_num_layers != dst_n or len(local_ids) != src_n:
                raise ValueError("Qwen hybrid PP KV layer metadata mismatch")
            src_tail = len(src_data_ptrs) - 2 * src_n
            dst_tail = len(dst_data_ptrs) - 2 * dst_n
            if src_tail not in (0, dst_tail) or src_tail % 2 or dst_tail < 0:
                raise ValueError("Qwen hybrid PP draft KV layout mismatch")
            pairs = [(i, dst_i) for i, dst_i in enumerate(local_ids)]
            pairs += [(src_n + i, dst_n + dst_i) for i, dst_i in enumerate(local_ids)]
            pairs += [(2 * src_n + i, 2 * dst_n + i) for i in range(src_tail)]
            if len(item_lens) != len(src_data_ptrs):
                raise ValueError("Qwen hybrid PP KV strides do not match pointers")
            layers_params = [(src_data_ptrs[i], dst_data_ptrs[j], item_lens[i]) for i, j in pairs]
        else:
            src_k_ptrs, src_v_ptrs, dst_k_ptrs, dst_v_ptrs, layers_current_pp_stage = (
                self.get_mha_kv_ptrs_with_pp(
                    src_data_ptrs,
                    dst_data_ptrs,
                    decode_start_layer=decode_start_layer,
                    decode_num_layers=decode_num_layers,
                )
            )
            # item_lens structure: [k_layer0, k_layer1, ..., k_layerN, v_layer0, v_layer1, ..., v_layerN]
            total_item_layers = len(item_lens) // 2
            # slice item_lens to match sliced src (MHA: K and V parts)
            if decode_num_layers > 0 and decode_num_layers < total_item_layers:
                k_item_lens = item_lens[
                    decode_start_layer : decode_start_layer + decode_num_layers
                ]
                v_item_lens = item_lens[
                    total_item_layers
                    + decode_start_layer : total_item_layers
                    + decode_start_layer
                    + decode_num_layers
                ]
                sliced_item_lens = list(k_item_lens) + list(v_item_lens)
            else:
                sliced_item_lens = item_lens
            if layers_current_pp_stage > len(dst_k_ptrs):
                logger.error(
                    "Prefill transfer kvcache error, layers_current_pp_stage is out of range: "
                    f"layers_current_pp_stage={layers_current_pp_stage}, len(dst_k_ptrs)={len(dst_k_ptrs)}"
                )
                return -1
            layers_params = [
                (
                    src_k_ptrs[layer_id],
                    dst_k_ptrs[layer_id],
                    sliced_item_lens[layer_id],  # K item length
                )
                for layer_id in range(layers_current_pp_stage)
            ] + [
                (
                    src_v_ptrs[layer_id],
                    dst_v_ptrs[layer_id],
                    sliced_item_lens[
                        layers_current_pp_stage + layer_id
                    ],  # V item length
                )
                for layer_id in range(layers_current_pp_stage)
            ]
        assert layers_params is not None

        if layer_shard is not None:
            # PD KV sharding over a shared decode pool: this prefill rank owns
            # one disjoint contiguous slice of the layer list. Slice by
            # POSITION (after PP mapping), not by absolute layer id, so the
            # main KV and the NSA index-K list stay aligned with each other.
            if not self.is_mla_backend:
                raise RuntimeError(
                    "PD KV layer sharding is only supported on the MLA backend"
                )
            from sglang.srt.hardware_backend.cpu_kunpeng.shared_kv_pool import (
                pd_layer_shard_range,
            )

            shard_id, shard_count = layer_shard
            lo, hi = pd_layer_shard_range(
                len(layers_params), shard_id, shard_count
            )
            logger.debug(
                "[pd-kv-shard] session=%s shard=%d/%d layers=[%d,%d) of %d",
                mooncake_session_id,
                shard_id,
                shard_count,
                lo,
                hi,
                len(layers_params),
            )
            layers_params = layers_params[lo:hi]

        def set_transfer_blocks(
            src_ptr: int, dst_ptr: int, item_len: int
        ) -> List[Tuple[int, int, int]]:
            transfer_blocks = []
            for prefill_index, decode_index in zip(prefill_kv_blocks, dst_kv_blocks):
                src_addr = src_ptr + int(prefill_index[0]) * item_len
                dst_addr = dst_ptr + int(decode_index[0]) * item_len
                length = item_len * len(prefill_index)
                transfer_blocks.append((src_addr, dst_addr, length))
            return transfer_blocks

        # Worker function for processing a single layer
        def process_layer(src_ptr: int, dst_ptr: int, item_len: int) -> int:
            # Bind executor worker to dedicated CPU (same as transfer_worker).
            if _is_cpu_920f:
                os.sched_setaffinity(0, {self.attn_tp_rank * 38 + 19})

            transfer_blocks = set_transfer_blocks(src_ptr, dst_ptr, item_len)
            return self._transfer_data(mooncake_session_id, transfer_blocks)

        # Worker function for processing all layers in a batch
        def process_layers(layers_params: List[Tuple[int, int, int]]) -> int:
            transfer_blocks = []
            for src_ptr, dst_ptr, item_len in layers_params:
                transfer_blocks.extend(set_transfer_blocks(src_ptr, dst_ptr, item_len))
            return self._transfer_data(mooncake_session_id, transfer_blocks)

        if self.enable_custom_mem_pool:
            futures = [
                executor.submit(
                    process_layer,
                    src_ptr,
                    dst_ptr,
                    item_len,
                )
                for (src_ptr, dst_ptr, item_len) in layers_params
            ]
            for future in concurrent.futures.as_completed(futures):
                status = future.result()
                if status != 0:
                    for f in futures:
                        f.cancel()
                    return status
            return 0
        else:
            # Combining all layers' params in one batch transfer is more efficient
            # compared to using multiple threads
            return process_layers(layers_params)

    def send_kvcache(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_ptrs: list[int],
        dst_kv_indices: npt.NDArray[np.int32],
        executor: concurrent.futures.ThreadPoolExecutor,
        decode_start_layer: Optional[int] = None,
        decode_num_layers: Optional[int] = None,
        layer_shard: Optional[Tuple[int, int]] = None,
    ):
        return self._send_kvcache_generic(
            mooncake_session_id=mooncake_session_id,
            src_data_ptrs=self.kv_args.kv_data_ptrs,
            dst_data_ptrs=dst_kv_ptrs,
            item_lens=self.kv_args.kv_item_lens,
            prefill_data_indices=prefill_kv_indices,
            dst_data_indices=dst_kv_indices,
            executor=executor,
            decode_start_layer=decode_start_layer,
            decode_num_layers=decode_num_layers,
            layer_shard=layer_shard,
        )

    def send_kvcache_hisparse(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_ptrs: list[int],
        dst_kv_indices: npt.NDArray[np.int32],
        page_index_slice: slice,
        executor: concurrent.futures.ThreadPoolExecutor,
        decode_start_layer: Optional[int] = None,
        decode_num_layers: Optional[int] = None,
    ):
        """HiSparse transfer: prefill page_size > decode host page_size=1.

        Receives page-level prefill_kv_indices and the full token-level
        dst_kv_indices.  Expands both to token granularity before transfer.
        """
        page_size = self.kv_args.page_size
        per_token_item_lens = [il // page_size for il in self.kv_args.kv_item_lens]

        # Expand page-level src indices to token-level
        base = np.repeat(prefill_kv_indices * page_size, page_size)
        offsets = np.tile(np.arange(page_size, dtype=np.int32), len(prefill_kv_indices))
        expanded_src = base + offsets

        # Expand page-level index_slice to token-level for dst
        token_start = page_index_slice.start * page_size
        token_end = min(page_index_slice.stop * page_size, len(dst_kv_indices))
        expanded_dst = dst_kv_indices[token_start:token_end]

        # Clip src to match dst length (last page may be partial)
        expanded_src = expanded_src[: len(expanded_dst)]

        logger.debug(
            f"Send KVCache for hisparse: {expanded_src.shape} -> {expanded_dst.shape}"
        )
        return self._send_kvcache_generic(
            mooncake_session_id=mooncake_session_id,
            src_data_ptrs=self.kv_args.kv_data_ptrs,
            dst_data_ptrs=dst_kv_ptrs,
            item_lens=per_token_item_lens,
            prefill_data_indices=expanded_src,
            dst_data_indices=expanded_dst,
            executor=executor,
            decode_start_layer=decode_start_layer,
            decode_num_layers=decode_num_layers,
        )

    def send_kvcache_slice(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_ptrs: list[int],
        dst_kv_indices: npt.NDArray[np.int32],
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        dst_kv_item_len: int,
        executor: concurrent.futures.ThreadPoolExecutor,
        decode_start_layer: Optional[int] = None,
        decode_num_layers: Optional[int] = None,
    ):
        """
        Sends KV cache slices from this Prefill rank to a target Decode rank,
        supporting generic M-to-N TP size configurations.

        NOTE: This implementation calls the transfer engine for each token slot within
        each page to ensure correctness for any page_size and head-slicing configuration.
        This may introduce performance overhead (increased TTFT) for long sequences.
        """
        # Extract configuration
        local_tp_rank_in_group = self.kv_args.engine_rank % self.attn_tp_size
        src_kv_item_len = self.kv_args.kv_item_lens[0]
        dst_tp_rank_in_group = dst_tp_rank % dst_attn_tp_size
        page_size = self.kv_args.page_size

        # Use total KV head count (not per-rank) for correct head distribution.
        # Per-rank kv_head_num is max(1, total//tp) which loses info when total < tp.
        total_kv_heads = getattr(self.kv_args, "total_kv_head_num", 0)
        if total_kv_heads <= 0:
            total_kv_heads = self.kv_args.kv_head_num * self.attn_tp_size

        src_heads_per_rank = max(1, total_kv_heads // self.attn_tp_size)
        dst_heads_per_rank = max(1, total_kv_heads // dst_attn_tp_size)
        bytes_per_head_slice_to_send = (
            dst_kv_item_len // page_size // dst_heads_per_rank
        )

        # GQA replication: how many prefill ranks share the same KV head
        src_replication = max(1, self.attn_tp_size // total_kv_heads)

        # Determine slicing parameters based on TP configuration
        if self.attn_tp_size > dst_attn_tp_size:
            # Send KVCache from multiple prefill instances to 1 decode instance
            src_head_start_offset = 0
            num_heads_to_send = src_heads_per_rank
            unique_head_idx = local_tp_rank_in_group // src_replication
            dst_head_start_offset = (
                unique_head_idx * src_heads_per_rank
            ) % dst_heads_per_rank
        else:
            # Send KVCache from 1 prefill instance to multiple decode instances
            src_head_start_offset = (
                dst_tp_rank_in_group * dst_heads_per_rank
            ) % src_heads_per_rank
            num_heads_to_send = dst_heads_per_rank
            dst_head_start_offset = 0

        src_k_ptrs, src_v_ptrs, dst_k_ptrs, dst_v_ptrs, layers_current_pp_stage = (
            self.get_mha_kv_ptrs_with_pp(
                self.kv_args.kv_data_ptrs,
                dst_kv_ptrs,
                decode_start_layer=decode_start_layer,
                decode_num_layers=decode_num_layers,
            )
        )
        # Bounds guard: the per-layer loops below index src/dst ptr lists; a
        # decode stage with fewer registered layers would raise IndexError.
        if (
            layers_current_pp_stage > len(dst_k_ptrs)
            or layers_current_pp_stage > len(dst_v_ptrs)
            or layers_current_pp_stage > len(src_k_ptrs)
            or layers_current_pp_stage > len(src_v_ptrs)
        ):
            logger.error(
                "[mooncake-pp][mha_layer_mismatch] refusing to transfer: "
                f"layers_current_pp_stage={layers_current_pp_stage} "
                f"len(src_k_ptrs)={len(src_k_ptrs)} len(dst_k_ptrs)={len(dst_k_ptrs)} "
                f"len(src_v_ptrs)={len(src_v_ptrs)} len(dst_v_ptrs)={len(dst_v_ptrs)} "
                f"decode_start_layer={decode_start_layer} "
                f"decode_num_layers={decode_num_layers} "
                f"session={mooncake_session_id}"
            )
            return -1

        # Calculate precise byte offset and length for the sub-slice within the token
        src_head_slice_offset = src_head_start_offset * bytes_per_head_slice_to_send
        dst_head_slice_offset = dst_head_start_offset * bytes_per_head_slice_to_send
        heads_bytes_per_token_to_send = num_heads_to_send * bytes_per_head_slice_to_send

        # Sanity check: The data sub-slice to be sent should fit into the dst buffer.
        # This means heads_bytes_per_token_to_send <= (dst_kv_item_len // page_size)
        if heads_bytes_per_token_to_send > (dst_kv_item_len // page_size):
            logger.error(
                f"[{mooncake_session_id}] slice size ({heads_bytes_per_token_to_send}) exceeds "
                f"target token slot size ({dst_kv_item_len // page_size})"
            )
            return -1

        prefill_page_indices = prefill_kv_indices.reshape(-1, 1).astype(np.int64)
        decode_page_indices = dst_kv_indices.reshape(-1, 1).astype(np.int64)
        tokens_per_page = np.arange(page_size, dtype=np.int64).reshape(1, -1)
        bytes_per_token_on_prefill = src_kv_item_len // page_size
        bytes_per_token_on_decode = dst_kv_item_len // page_size
        src_token_slot_offsets = (
            tokens_per_page * bytes_per_token_on_prefill + src_head_slice_offset
        )
        dst_token_slot_offsets = (
            tokens_per_page * bytes_per_token_on_decode + dst_head_slice_offset
        )

        def process_layer_tp_aware(src_layer_ptr, dst_layer_ptr):
            # Bind executor worker to dedicated CPU (same as transfer_worker).
            if _is_cpu_920f:
                os.sched_setaffinity(0, {self.attn_tp_rank * 38 + 19})

            src_page_base_addrs = src_layer_ptr + prefill_page_indices * src_kv_item_len
            dst_page_base_addrs = dst_layer_ptr + decode_page_indices * dst_kv_item_len
            src_slice_addrs = src_page_base_addrs + src_token_slot_offsets
            dst_slice_addrs = dst_page_base_addrs + dst_token_slot_offsets

            src_addr_list = src_slice_addrs.reshape(-1).tolist()
            if not src_addr_list:
                # Nothing to transfer for this layer.
                return 0
            dst_addr_list = dst_slice_addrs.reshape(-1).tolist()
            total_slices = len(src_addr_list)
            length_list = [heads_bytes_per_token_to_send] * total_slices
            return self.engine.batch_transfer_sync(
                mooncake_session_id, src_addr_list, dst_addr_list, length_list
            )

        futures = []
        for i in range(layers_current_pp_stage):
            futures.append(
                executor.submit(process_layer_tp_aware, src_k_ptrs[i], dst_k_ptrs[i])
            )
        for i in range(layers_current_pp_stage):
            futures.append(
                executor.submit(process_layer_tp_aware, src_v_ptrs[i], dst_v_ptrs[i])
            )

        for future in concurrent.futures.as_completed(futures):
            status = future.result()
            if status != 0:
                for f in futures:
                    f.cancel()
                return status

        return 0

    def send_aux(
        self,
        req: TransferInfo,
        prefill_aux_index: int,
        dst_aux_ptrs: list[int],
    ):
        # TODO(shangming): Fix me when nvlink_transport of Mooncake is bug-free
        if (
            self.enable_custom_mem_pool
            and self.custom_mem_pool_type in ("NVLINK", "INTRA_NODE_NVLINK")
        ) or envs.SGLANG_MOONCAKE_SEND_AUX_TCP.get():
            return self.send_aux_tcp(req, prefill_aux_index, dst_aux_ptrs)

        transfer_blocks = []
        prefill_aux_ptrs = self.kv_args.aux_data_ptrs
        prefill_aux_item_lens = self.kv_args.aux_item_lens

        for i, dst_aux_ptr in enumerate(dst_aux_ptrs):
            length = prefill_aux_item_lens[i]
            src_addr = prefill_aux_ptrs[i] + length * prefill_aux_index
            dst_addr = dst_aux_ptrs[i] + length * req.dst_aux_index
            transfer_blocks.append((src_addr, dst_addr, length))

        return self._transfer_data(req.mooncake_session_id, transfer_blocks)

    def send_aux_tcp(
        self,
        req: TransferInfo,
        prefill_aux_index: int,
        dst_aux_ptrs: list[int],
    ):
        prefill_aux_ptrs = self.kv_args.aux_data_ptrs
        prefill_aux_item_lens = self.kv_args.aux_item_lens

        for i in range(len(prefill_aux_ptrs)):
            length = prefill_aux_item_lens[i]
            src_addr = prefill_aux_ptrs[i] + length * prefill_aux_index
            data = AuxDataCodec.serialize_data_from_buffer(src_addr, length)

            self.send_aux_data_to_endpoint(
                remote=req.endpoint,
                dst_port=req.dst_port,
                room=req.room,
                buffer_index=i,
                aux_index=req.dst_aux_index,
                data=data,
            )

        return 0

    def send_aux_data_to_endpoint(
        self,
        remote: str,
        dst_port: int,
        room: int,
        buffer_index: int,
        aux_index: int,
        data: bytes,
    ):
        na = NetworkAddress(remote, dst_port)
        socket = self._connect(na.to_tcp(), is_ipv6=na.is_ipv6)

        socket.send_multipart(
            [
                MooncakeKVManager.AUX_DATA_HEADER,
                str(room).encode("ascii"),
                str(buffer_index).encode("ascii"),
                str(aux_index).encode("ascii"),
                struct.pack(">I", len(data)),
                data,
            ]
        )

    def _handle_aux_data(self, msg: List[bytes]):
        """Handle AUX_DATA messages received by the decode thread."""
        room = int(msg[1].decode("ascii"))
        buffer_index = int(msg[2].decode("ascii"))
        aux_index = int(msg[3].decode("ascii"))
        data_length = struct.unpack(">I", msg[4])[0]
        data = msg[5]

        if len(data) != data_length:
            logger.error(f"AUX_DATA length mismatch for bootstrap_room {room}")
            return

        AuxDataCodec.deserialize_data_to_buffer(
            self.kv_args, buffer_index, aux_index, data
        )

        logger.debug(
            f"Received AUX_DATA for bootstrap_room {room} with length:{len(data)}"
        )

    def maybe_send_extra(
        self,
        req: TransferInfo,
        prefill_state_indices: list[int],
        dst_state_data_ptrs: list[int],
        executor: concurrent.futures.ThreadPoolExecutor,
        target_rank_registration_info: Optional[KVArgsRegisterInfo] = None,
        layer_shard: Optional[Tuple[int, int]] = None,
    ):
        """Send state or extra pool data with type-specific handling."""
        state_type = getattr(self.kv_args, "state_type", "none")

        if state_type == "mamba":
            # Check if we need slice transfer for different TP sizes
            if (
                target_rank_registration_info is not None
                and self.attn_tp_size != target_rank_registration_info.dst_attn_tp_size
            ):
                return self._send_mamba_state_slice(
                    req,
                    prefill_state_indices,
                    dst_state_data_ptrs,
                    target_rank_registration_info.dst_state_item_lens,
                    target_rank_registration_info.dst_state_dim_per_tensor,
                    target_rank_registration_info.dst_tp_rank,
                    target_rank_registration_info.dst_attn_tp_size,
                )
            else:
                return self._send_mamba_state(
                    req,
                    prefill_state_indices,
                    dst_state_data_ptrs,
                )
        elif state_type in ["swa", "nsa"]:
            # SWA and NSA hybrid models do not support different TP sizes yet
            if (
                target_rank_registration_info is not None
                and not self.is_mla_backend
                and self.attn_tp_size != target_rank_registration_info.dst_attn_tp_size
            ):
                raise RuntimeError(
                    f"PD Disaggregation does NOT support PD different TP sizes for non-MLA {state_type.upper()} hybrid models yet."
                )
            dst_state_indices = req.dst_state_indices
            # With private index-K sharding (SGLANG_KUNPENG_INDEXER_SLICE_GROUP)
            # the decode side mapped its destination pages to the LOCAL shard
            # and left -1 for the pages another rank owns. NEVER compact those
            # placeholders here: the length alignment below pairs prefill and
            # decode entries 1:1, and _send_kvcache_generic drops the -1 entries
            # on BOTH sides (dst_data_indices >= 0), so only the owner's pages
            # are transferred.
            if len(prefill_state_indices) > len(dst_state_indices):
                logger.warning(
                    f"len(prefill_state_indices) = {len(prefill_state_indices)}, len(dst_state_indices) = {len(dst_state_indices)}"
                )
                prefill_state_indices = prefill_state_indices[: len(dst_state_indices)]
            elif len(prefill_state_indices) < len(dst_state_indices):
                logger.warning(
                    f"len(prefill_state_indices) = {len(prefill_state_indices)}, len(dst_state_indices) = {len(dst_state_indices)}"
                )
                dst_state_indices = dst_state_indices[: len(prefill_state_indices)]
            # Reuse _send_kvcache_generic interface to send extra pool data
            prefill_state_indices = np.array(prefill_state_indices, dtype=np.int32)
            dst_state_indices = np.array(dst_state_indices, dtype=np.int32)
            # Per-request decode layer info from the registration (do NOT read
            # the shared self.kv_args here: racy between transfer threads).
            decode_start_layer = (
                getattr(target_rank_registration_info, "decode_start_layer", 0)
                if target_rank_registration_info is not None
                else None
            )
            decode_num_layers = (
                getattr(target_rank_registration_info, "decode_num_layers", 0)
                if target_rank_registration_info is not None
                else None
            )
            # fp8 (e4m3) index-K: per-token ue8m0 scale bytes travel in a
            # PARALLEL pass. Both the code and the scale list are
            # layer-aligned (one entry per layer, target + draft), so the
            # same page indices, layer mapping, and layer shard slice the
            # two lists identically. Validate BEFORE any bytes move: the
            # codes pass below addresses the decode buffers with the
            # PREFILL-side item_len, so a fp8/bf16 mismatch (or a scale
            # list not exactly as long as the code list) would already
            # corrupt the decode pool during that first pass.
            src_scale_ptrs = getattr(self.kv_args, "state_scale_data_ptrs", [])
            dst_scale_ptrs = (
                getattr(
                    target_rank_registration_info, "dst_state_scale_data_ptrs", []
                )
                if target_rank_registration_info is not None
                else []
            )
            if (src_scale_ptrs or dst_scale_ptrs) and (
                not src_scale_ptrs or not dst_scale_ptrs
            ):
                # Raw-byte transfer: prefill and decode must run the same
                # SGLANG_KUNPENG_INDEXER_K_FP8 setting, else the D side
                # would score codes without scales (or vice versa).
                raise RuntimeError(
                    "PD index-K transfer dtype mismatch: "
                    f"prefill has {'fp8' if src_scale_ptrs else 'bf16'} index-K "
                    f"while decode has {'fp8' if dst_scale_ptrs else 'bf16'} -- "
                    "SGLANG_KUNPENG_INDEXER_K_FP8 must be identical on the "
                    "prefill and decode sides (raw-byte transfer, no conversion)."
                )
            if src_scale_ptrs and (
                len(src_scale_ptrs) != len(self.kv_args.state_data_ptrs)
                or len(dst_scale_ptrs) != len(dst_state_data_ptrs)
            ):
                raise RuntimeError(
                    "PD index-K scale list is not layer-aligned with the code "
                    f"list: src {len(src_scale_ptrs)} vs {len(self.kv_args.state_data_ptrs)}, "
                    f"dst {len(dst_scale_ptrs)} vs {len(dst_state_data_ptrs)} -- "
                    "the scale pass would slice a different layer range than "
                    "the codes pass (mixed target/draft pool types?)"
                )
            # The scale pass addresses BOTH sides with the prefill-side scale
            # item_len (see _send_kvcache_generic: the same item_len computes
            # src_addr and dst_addr), so the decode-side scale item lens sent
            # at registration (frame 18) must agree. Every value is
            # page_size by contract (1 B/token per row, one page per item);
            # a deviation (different page_size on the decode side, corrupted
            # registration) would scatter the scale bytes across wrong
            # slots on the decode side.
            if src_scale_ptrs:
                src_scale_item_lens = getattr(
                    self.kv_args, "state_scale_item_lens", []
                )
                dst_scale_item_lens = (
                    getattr(
                        target_rank_registration_info,
                        "dst_state_scale_item_lens",
                        [],
                    )
                    if target_rank_registration_info is not None
                    else []
                )
                if len(src_scale_item_lens) != len(src_scale_ptrs) or len(
                    dst_scale_item_lens
                ) != len(dst_scale_ptrs):
                    raise RuntimeError(
                        "PD index-K scale item_len list is not layer-aligned "
                        "with the scale pointers: src "
                        f"{len(src_scale_item_lens)} lens vs {len(src_scale_ptrs)} ptrs, "
                        f"dst {len(dst_scale_item_lens)} lens vs "
                        f"{len(dst_scale_ptrs)} ptrs"
                    )
                if len(set(src_scale_item_lens) | set(dst_scale_item_lens)) != 1:
                    raise RuntimeError(
                        "PD index-K scale item_len mismatch: prefill "
                        f"{sorted(set(src_scale_item_lens))} vs decode "
                        f"{sorted(set(dst_scale_item_lens))} -- the transfer "
                        "addresses both sides with one item_len (== "
                        "page_size), so every layer must agree"
                    )
            ret = self._send_kvcache_generic(
                mooncake_session_id=req.mooncake_session_id,
                src_data_ptrs=self.kv_args.state_data_ptrs,
                dst_data_ptrs=dst_state_data_ptrs,
                item_lens=self.kv_args.state_item_lens,
                prefill_data_indices=prefill_state_indices,
                dst_data_indices=dst_state_indices,
                executor=executor,
                decode_start_layer=decode_start_layer,
                decode_num_layers=decode_num_layers,
                layer_shard=layer_shard,
            )
            if ret != 0:
                return ret
            if src_scale_ptrs:
                return self._send_kvcache_generic(
                    mooncake_session_id=req.mooncake_session_id,
                    src_data_ptrs=src_scale_ptrs,
                    dst_data_ptrs=dst_scale_ptrs,
                    item_lens=getattr(self.kv_args, "state_scale_item_lens", []),
                    prefill_data_indices=prefill_state_indices,
                    dst_data_indices=dst_state_indices,
                    executor=executor,
                    decode_start_layer=decode_start_layer,
                    decode_num_layers=decode_num_layers,
                    layer_shard=layer_shard,
                )
            return ret
        else:
            return 0

    def _fail_send_chunk(
        self,
        req: TransferInfo,
        room: str,
        prefill_unique_rank: int,
        what: str,
    ) -> None:
        """Per-chunk transfer failure handling shared by the main KV send and
        the index-K state send: dead-letter the session, mark the room Failed
        and tell the decode endpoint so the request is failed loudly."""
        with self.session_lock:
            self.session_failures[req.mooncake_session_id] += 1
            # Failures should never happen if the session is not dead, if the session fails once, mark it as failed
            if self.session_failures[req.mooncake_session_id] >= 1:
                self.failed_sessions.add(req.mooncake_session_id)
                logger.error(f"Session {req.mooncake_session_id} failed.")
        self.record_failure(
            room,
            f"Failed to send {what} of {room} to "
            f"{NetworkAddress(req.endpoint, req.dst_port).to_host_port_str()}",
        )
        self.update_status(room, KVPoll.Failed)
        self.sync_status_to_decode_endpoint(
            req.endpoint,
            req.dst_port,
            req.room,
            KVPoll.Failed,
            prefill_unique_rank,
        )

    def _send_mamba_state(
        self,
        req: TransferInfo,
        prefill_mamba_index: list[int],
        dst_state_data_ptrs: list[int],
    ):
        """Transfer Mamba states."""
        assert len(prefill_mamba_index) == 1, "Mamba should have single state index"

        transfer_blocks = []
        prefill_state_data_ptrs = self.kv_args.state_data_ptrs
        prefill_state_item_lens = self.kv_args.state_item_lens

        if getattr(self.kv_args, "qwen_pp_state_indices", None) is not None:
            local_ids = self.kv_args.qwen_pp_state_indices
            local_n = len(local_ids)
            total_n = self.kv_args.qwen_pp_state_count
            if not local_n or len(prefill_state_data_ptrs) % local_n:
                raise ValueError("Qwen hybrid PP state source layout mismatch")
            kinds = len(prefill_state_data_ptrs) // local_n
            if len(dst_state_data_ptrs) != kinds * total_n:
                raise ValueError("Qwen hybrid PP state transfer requires a full PP1 decode pool")
            indices = (
                (kind * local_n + local_i, kind * total_n + global_i)
                for kind in range(kinds)
                for local_i, global_i in enumerate(local_ids)
            )
        else:
            indices = ((i, i) for i in range(len(dst_state_data_ptrs)))
        for i, j in indices:
            length = prefill_state_item_lens[i]
            src_addr = prefill_state_data_ptrs[i] + length * int(prefill_mamba_index[0])
            dst_addr = dst_state_data_ptrs[j] + length * int(req.dst_state_indices[0])
            transfer_blocks.append((src_addr, dst_addr, length))

        return self._transfer_data(req.mooncake_session_id, transfer_blocks)

    def _send_mamba_state_slice(
        self,
        req: TransferInfo,
        prefill_mamba_index: list[int],
        dst_state_data_ptrs: list[int],
        dst_state_item_lens: list[int],
        dst_state_dim_per_tensor: list[int],
        dst_tp_rank: int,
        dst_attn_tp_size: int,
    ):
        """Transfer Mamba states with TP slice support.

        Mamba state layout:
        - conv_state: [num_layers, size+1, conv_dim/tp, conv_kernel-1]
        - temporal_state: [num_layers, size+1, num_heads/tp, head_dim, state_size]

        The 3rd dimension is sliced by TP. When prefill and decode have different
        attn_tp_size, we need to slice the state accordingly.
        """
        logger.warning_once(
            "Using Mamba state slice transfer for different TP sizes between prefill and decode. "
            f"Prefill attn_tp_size={self.attn_tp_size}, Decode attn_tp_size={dst_attn_tp_size}. "
            "Performance may be affected."
        )
        assert len(prefill_mamba_index) == 1, "Mamba should have single state index"

        transfer_blocks = []
        prefill_state_data_ptrs = self.kv_args.state_data_ptrs
        prefill_state_item_lens = self.kv_args.state_item_lens
        src_state_dim_per_tensor = getattr(self.kv_args, "state_dim_per_tensor", [])

        # If no dimension info available, fall back to regular transfer
        if not src_state_dim_per_tensor or not dst_state_dim_per_tensor:
            return self._send_mamba_state(req, prefill_mamba_index, dst_state_data_ptrs)

        local_tp_rank_in_group = self.kv_args.engine_rank % self.attn_tp_size
        dst_tp_rank_in_group = dst_tp_rank % dst_attn_tp_size

        for i, dst_state_ptr in enumerate(dst_state_data_ptrs):
            src_item_len = prefill_state_item_lens[i]
            dst_item_len = dst_state_item_lens[i]
            src_dim = src_state_dim_per_tensor[i]
            dst_dim = dst_state_dim_per_tensor[i]

            # Calculate bytes per dimension slice
            # item_len = dim * trailing_dims_size, so trailing_dims_size = item_len / dim
            src_bytes_per_dim = src_item_len // src_dim
            dst_bytes_per_dim = dst_item_len // dst_dim

            # Determine slicing parameters based on TP configuration
            if self.attn_tp_size > dst_attn_tp_size:
                # Multiple prefill ranks send to 1 decode rank
                # Each prefill sends all its dims to the appropriate offset in decode
                src_dim_start = 0
                num_dims_to_send = src_dim
                writers_per_decode = self.attn_tp_size // dst_attn_tp_size
                local_writer_idx = local_tp_rank_in_group % writers_per_decode
                dst_dim_start = local_writer_idx * src_dim
            else:
                # 1 prefill rank sends to multiple decode ranks
                # Prefill sends a slice of its dims to each decode rank
                src_dim_start = (dst_tp_rank_in_group * dst_dim) % src_dim
                num_dims_to_send = dst_dim
                dst_dim_start = 0

            # Calculate byte offsets
            src_dim_offset = src_dim_start * src_bytes_per_dim
            dst_dim_offset = dst_dim_start * dst_bytes_per_dim
            bytes_to_send = num_dims_to_send * src_bytes_per_dim

            # Calculate addresses for this state tensor
            src_addr = (
                prefill_state_data_ptrs[i]
                + src_item_len * int(prefill_mamba_index[0])
                + src_dim_offset
            )
            dst_addr = (
                dst_state_ptr
                + dst_item_len * int(req.dst_state_indices[0])
                + dst_dim_offset
            )

            transfer_blocks.append((src_addr, dst_addr, bytes_to_send))

        return self._transfer_data(req.mooncake_session_id, transfer_blocks)

    def sync_status_to_decode_endpoint(
        self, remote: str, dst_port: int, room: int, status: int, prefill_rank: int
    ):
        na = NetworkAddress(remote, dst_port)
        self._connect(na.to_tcp(), is_ipv6=na.is_ipv6).send_multipart(
            [
                str(room).encode("ascii"),
                str(status).encode("ascii"),
                str(prefill_rank).encode("ascii"),
            ]
        )

    def transfer_worker(
        self,
        queue: FastQueue,
        executor: concurrent.futures.ThreadPoolExecutor,
        staging_buffer=None,
    ):
        staging_strategy = None
        # Bind transfer_worker to a dedicated CPU to avoid CPU 0 contention.
        if _is_cpu_920f:
            os.sched_setaffinity(0, {self.attn_tp_rank * 38 + 19})

        while True:
            try:
                kv_chunk: TransferKVChunk = queue.get()
                if (
                    self.enable_staging
                    and staging_strategy is None
                    and staging_buffer is not None
                ):
                    staging_strategy = self._try_create_staging_strategy(staging_buffer)
                in_transfer_infos = kv_chunk.room in self.transfer_infos
                # Snapshot before iterating: bootstrap_thread concurrently adds
                # entries (self.transfer_infos[room][session]) while a chunk for
                # the same room is being processed. Iterating the live view
                # raised "dictionary changed size during iteration" and killed
                # this thread (common with decode pp>1: 2 sessions per room).
                reqs_to_be_processed = (
                    list(self.transfer_infos[kv_chunk.room].values())
                    if in_transfer_infos
                    else []
                )
                if _KV_WAIT_TIMING:
                    logger.info(
                        "[kv-timing] PICK room=%s last=%s queued=%.1fms dsts=%d",
                        kv_chunk.room,
                        kv_chunk.is_last_chunk,
                        (
                            (time.perf_counter() - kv_chunk.enqueue_ts) * 1e3
                            if kv_chunk.enqueue_ts
                            else -1.0
                        ),
                        len(reqs_to_be_processed),
                    )
                    if not reqs_to_be_processed:
                        logger.warning(
                            "[kv-timing] DROP room=%s last=%s: room has no transfer_infos",
                            kv_chunk.room,
                            kv_chunk.is_last_chunk,
                        )
                polls = []
                dst_ranks_infos = []
                # Unique id per prefill sender so decode's response set size matches expected_response_num.
                prefill_unique_rank = (
                    self.attn_tp_rank * (self.pp_size * self.attn_cp_size)
                    + self.pp_rank * self.attn_cp_size
                    + self.attn_cp_rank
                )
                # When staging transfer is not yet ready (watermark/allocation pending),
                # the chunk is re-enqueued and we break out of the req loop to retry later.
                staging_deferred = False
                for req in reqs_to_be_processed:
                    if not req.is_dummy:
                        # Early exit if the request has failed
                        with self.session_lock:
                            if req.mooncake_session_id in self.failed_sessions:
                                self.record_failure(
                                    kv_chunk.room,
                                    f"Decode instance could be dead, remote mooncake session {req.mooncake_session_id} is not alive",
                                )
                                self.update_status(kv_chunk.room, KVPoll.Failed)
                                self.sync_status_to_decode_endpoint(
                                    req.endpoint,
                                    req.dst_port,
                                    req.room,
                                    KVPoll.Failed,
                                    prefill_unique_rank,
                                )
                                break

                        chunked_dst_kv_indice = req.dst_kv_indices[kv_chunk.index_slice]

                        # NOTE: This is temporarily a workaround to deal with the case where the prefill_kv_indices
                        # is mismatched with the dst_kv_indices when page size > 1, this should never happen.
                        if len(chunked_dst_kv_indice) < len(
                            kv_chunk.prefill_kv_indices
                        ):
                            logger.warning(
                                f"len(chunked_dst_kv_indice) = {len(chunked_dst_kv_indice)}, len(kv_chunk.prefill_kv_indices) = {len(kv_chunk.prefill_kv_indices)}"
                            )
                            kv_chunk.prefill_kv_indices = kv_chunk.prefill_kv_indices[
                                : len(chunked_dst_kv_indice)
                            ]

                        target_rank_registration_info: KVArgsRegisterInfo = (
                            self.decode_kv_args_table[req.mooncake_session_id]
                        )
                        skip_kv = req.kv_shard_count > 0 and req.kv_shard_id == 0
                        layer_shard = (
                            (req.kv_shard_id, req.kv_shard_count)
                            if req.kv_shard_count > 0 and not skip_kv
                            else None
                        )
                        # index-K (state) is sharded by the INDEXER group, which
                        # is independent of the KV group: a shared index-K pool
                        # needs only its two shard owners to receive it, while a
                        # private per-rank index-K cache needs every rank to get
                        # a full copy (state_shard_count == 0).
                        skip_state = (
                            req.state_shard_count > 0 and req.state_shard_id == 0
                        )
                        state_layer_shard = (
                            (req.state_shard_id, req.state_shard_count)
                            if req.state_shard_count > 0 and not skip_state
                            else None
                        )
                        if layer_shard is not None and not self.is_mla_backend:
                            raise RuntimeError(
                                "PD KV layer sharding requires the MLA backend"
                            )
                        if (
                            layer_shard is not None
                            and target_rank_registration_info.enable_hisparse
                        ):
                            raise RuntimeError(
                                "PD KV layer sharding is incompatible with HiSparse"
                            )
                        if skip_kv:
                            # This decode rank shares the group's KV pool but
                            # owns no layer shard: skip the KV RDMA write while
                            # keeping aux + status so the group's MIN
                            # all_reduce converges. Indices stay real (only the
                            # write is skipped), so the shared kv_chunk is
                            # never truncated by the length guard above.
                            ret = 0
                        elif self.is_mla_backend or (
                            self.attn_tp_size
                            == target_rank_registration_info.dst_attn_tp_size
                        ):
                            # Per-request decode layer info passed explicitly.
                            # Previously this wrote the shared self.kv_args,
                            # which raced between concurrent transfer threads
                            # (rooms targeting different decode PP stages) and
                            # caused the MLA layer-slice mismatch IndexError.
                            if target_rank_registration_info.enable_hisparse:
                                ret = self.send_kvcache_hisparse(
                                    req.mooncake_session_id,
                                    kv_chunk.prefill_kv_indices,
                                    target_rank_registration_info.dst_kv_ptrs,
                                    req.dst_kv_indices,
                                    kv_chunk.index_slice,
                                    executor,
                                    decode_start_layer=getattr(
                                        target_rank_registration_info,
                                        "decode_start_layer",
                                        0,
                                    ),
                                    decode_num_layers=getattr(
                                        target_rank_registration_info,
                                        "decode_num_layers",
                                        0,
                                    ),
                                )
                            else:
                                ret = self.send_kvcache(
                                    req.mooncake_session_id,
                                    kv_chunk.prefill_kv_indices,
                                    target_rank_registration_info.dst_kv_ptrs,
                                    chunked_dst_kv_indice,
                                    executor,
                                    decode_start_layer=getattr(
                                        target_rank_registration_info,
                                        "decode_start_layer",
                                        0,
                                    ),
                                    decode_num_layers=getattr(
                                        target_rank_registration_info,
                                        "decode_num_layers",
                                        0,
                                    ),
                                    layer_shard=layer_shard,
                                )
                        elif (
                            self.enable_staging
                            and staging_strategy is not None
                            and target_rank_registration_info.staging is not None
                        ):
                            ret, deferred = self._do_staging_transfer(
                                staging_strategy,
                                kv_chunk,
                                req,
                                target_rank_registration_info,
                                chunked_dst_kv_indice,
                                executor,
                                queue,
                                prefill_unique_rank,
                            )
                            if deferred:
                                staging_deferred = True
                                # Chunk re-enqueued; stop processing remaining reqs for this chunk
                                break
                        else:
                            ret = self.send_kvcache_slice(
                                req.mooncake_session_id,
                                kv_chunk.prefill_kv_indices,
                                target_rank_registration_info.dst_kv_ptrs,
                                chunked_dst_kv_indice,
                                target_rank_registration_info.dst_tp_rank,
                                target_rank_registration_info.dst_attn_tp_size,
                                target_rank_registration_info.dst_kv_item_len,
                                executor,
                                decode_start_layer=getattr(
                                    target_rank_registration_info,
                                    "decode_start_layer",
                                    0,
                                ),
                                decode_num_layers=getattr(
                                    target_rank_registration_info,
                                    "decode_num_layers",
                                    0,
                                ),
                            )
                        if ret != 0:
                            self._fail_send_chunk(
                                req, kv_chunk.room, prefill_unique_rank, "kv chunk"
                            )
                            break

                        if kv_chunk.is_last_chunk:
                            if kv_chunk.state_indices is not None and not skip_state:
                                ret = self.maybe_send_extra(
                                    req,
                                    kv_chunk.state_indices,
                                    target_rank_registration_info.dst_state_data_ptrs,
                                    executor,
                                    target_rank_registration_info,
                                    layer_shard=state_layer_shard,
                                )
                                if ret != 0:
                                    # The fp8 index-K state is a two-pass
                                    # (codes + scale) transfer and NOT atomic:
                                    # a failed scale pass may have already
                                    # landed the codes on the decode side.
                                    # Report the room Failed -- a Success
                                    # would let decode score codes without
                                    # (or with stale) scale bytes.
                                    self._fail_send_chunk(
                                        req,
                                        kv_chunk.room,
                                        prefill_unique_rank,
                                        "index-K state",
                                    )
                                    break

                            # Only the last chunk we need to send the aux data
                            ret = self.send_aux(
                                req,
                                kv_chunk.prefill_aux_index,
                                target_rank_registration_info.dst_aux_ptrs,
                            )
                            polls.append(True if ret == 0 else False)
                            dst_ranks_infos.append(
                                (req.endpoint, req.dst_port, req.room)
                            )

                            # sync status when all dst ranks received KV, or
                            # one room maps to multiple dst sessions (prefill pp=1, decode pp>1)
                            num_dst_sessions = len(
                                self.transfer_infos.get(kv_chunk.room, {})
                            )
                            should_sync = len(polls) == req.required_dst_info_num or (
                                req.required_dst_info_num == 1 and num_dst_sessions > 1
                            )
                            if should_sync:
                                status = KVPoll.Success if all(polls) else KVPoll.Failed
                                if _KV_WAIT_TIMING:
                                    logger.info(
                                        "[kv-timing] DONE room=%s status=%s since_enqueue=%.1fms dsts=%d",
                                        req.room,
                                        status,
                                        (
                                            (time.perf_counter() - kv_chunk.enqueue_ts)
                                            * 1e3
                                            if kv_chunk.enqueue_ts
                                            else -1.0
                                        ),
                                        len(dst_ranks_infos),
                                    )
                                t_sync = time.perf_counter()
                                self.update_status(req.room, status)
                                for endpoint, dst_port, room in dst_ranks_infos:
                                    self.sync_status_to_decode_endpoint(
                                        endpoint,
                                        dst_port,
                                        room,
                                        status,
                                        prefill_unique_rank,
                                    )
                                if _KV_WAIT_TIMING:
                                    logger.info(
                                        "[kv-timing] STATUS_SENT room=%s dur=%.1fms",
                                        req.room,
                                        (time.perf_counter() - t_sync) * 1e3,
                                    )
                                # reset accumulators so each dst session gets its own sync_status
                                polls = []
                                dst_ranks_infos = []
                    else:
                        # Dummy request means the decode instance is not used, so its status can be marked as success directly
                        # Dummy request does not need to sync status to decode endpoint
                        if kv_chunk.is_last_chunk and req.room in self.request_status:
                            self.update_status(req.room, KVPoll.Success)

                if staging_deferred:
                    continue

                if (
                    kv_chunk.room not in self.request_status
                    or self.check_status(kv_chunk.room) == KVPoll.Success
                ):
                    if kv_chunk.room in self.transfer_infos:
                        self.transfer_infos.pop(kv_chunk.room)

            except Exception as e:
                # Do NOT let the transfer thread die: a dead thread stalls every
                # later request routed to this queue (observed as aisbench stuck
                # at ~90% + bootstrap timeouts + "Aborted by AbortReq"). Fail
                # only the in-flight room and keep serving.
                room = kv_chunk.room if "kv_chunk" in locals() else None
                logger.error(
                    f"Transfer thread exception (prefill bootstrap_port={self.bootstrap_port}, "
                    f"room={room}): {e!r}",
                    exc_info=True,
                )
                if room is not None:
                    try:
                        self.record_failure(
                            room, f"Transfer thread exception: {e!r}"
                        )
                        self.update_status(room, KVPoll.Failed)
                        with self.session_lock:
                            self.transfer_infos.pop(room, None)
                    except Exception:
                        logger.exception(
                            f"Failed to mark room={room} as failed after transfer exception"
                        )

    def start_prefill_thread(self):
        def bootstrap_thread():
            """This thread recvs pre-alloc notification from the decode engine"""
            # Bind to dedicated CPU (attn_tp_rank * 38 + 19) to avoid CPU 0 contention.
            if _is_cpu_920f:
                os.sched_setaffinity(0, {self.attn_tp_rank * 38 + 19})

            # KVPoll.Bootstrapping -> KVPoll.WaitingForInput
            while True:
                waiting_req_bytes = self.server_socket.recv_multipart()
                # Do NOT let this thread die: it is the ONLY consumer of the
                # decode-side metadata (send_metadata) and KVArgs registrations.
                # A dead thread leaves every later request stuck in
                # KVPoll.Bootstrapping on the prefill side until
                # SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT (observed as bootstrap
                # timeouts + "Aborted by AbortReq" wedges).
                room_repr = None
                try:
                    room = waiting_req_bytes[0].decode("ascii")
                    room_repr = room
                    # Staging: decode reports consumption watermark back to prefill
                    if room == "WATERMARK":
                        wm_round = int(waiting_req_bytes[1].decode("ascii"))
                        wm_tail = int(waiting_req_bytes[2].decode("ascii"))
                        wm_session = (
                            waiting_req_bytes[3].decode("ascii")
                            if len(waiting_req_bytes) > 3
                            else ""
                        )
                        with self._staging_ctx.watermark_cv:
                            prev = self._staging_ctx.remote_watermarks.get(
                                wm_session, (0, 0)
                            )
                            if (wm_round, wm_tail) > prev:
                                self._staging_ctx.remote_watermarks[wm_session] = (
                                    wm_round,
                                    wm_tail,
                                )
                                self._staging_ctx.watermark_cv.notify_all()
                        continue
                    # Staging: decode replies with allocated staging offset
                    if room == "STAGING_RSP":
                        stg_room = int(waiting_req_bytes[1].decode("ascii"))
                        stg_chunk_idx = int(waiting_req_bytes[2].decode("ascii"))
                        stg_offset = int(waiting_req_bytes[3].decode("ascii"))
                        stg_round = int(waiting_req_bytes[4].decode("ascii"))
                        stg_end = int(waiting_req_bytes[5].decode("ascii"))
                        stg_session = waiting_req_bytes[6].decode("ascii")
                        room_infos = self.transfer_infos.get(stg_room, {})
                        tinfo = room_infos.get(stg_session)
                        if tinfo is not None:
                            if tinfo.staging is None:
                                tinfo.staging = StagingTransferInfo()
                            tinfo.staging.set_chunk(
                                stg_chunk_idx, stg_offset, stg_round, stg_end
                            )
                        else:
                            logger.warning(
                                "STAGING_RSP RECV but tinfo=None room=%s chunk=%d session=%s",
                                stg_room,
                                stg_chunk_idx,
                                stg_session,
                            )
                        continue
                    mooncake_session_id = waiting_req_bytes[3].decode("ascii")
                    if room == "None":
                        reg_info = KVArgsRegisterInfo.from_zmq(waiting_req_bytes)
                        self.decode_kv_args_table[mooncake_session_id] = reg_info
                        with self.session_lock:
                            if mooncake_session_id in self.failed_sessions:
                                self.failed_sessions.remove(mooncake_session_id)
                            if mooncake_session_id in self.session_failures:
                                del self.session_failures[mooncake_session_id]
                        logger.debug(
                            f"Register KVArgs from {mooncake_session_id} successfully"
                        )
                        continue
                    else:
                        required_dst_info_num = int(
                            waiting_req_bytes[7].decode("ascii")
                        )
                        room = int(room)
                        room_repr = str(room)
                        if room not in self.transfer_infos:
                            self.transfer_infos[room] = {}

                        tinfo = TransferInfo.from_zmq(waiting_req_bytes)
                        self.transfer_infos[room][mooncake_session_id] = tinfo
                        # NOTE: after bootstrapping we can mark the req as waiting for input
                        if len(self.transfer_infos[room]) == required_dst_info_num:
                            self.update_status(room, KVPoll.WaitingForInput)
                except Exception as e:
                    logger.error(
                        f"Prefill bootstrap thread exception (bootstrap_port={self.bootstrap_port}, "
                        f"room={room_repr}): {e!r}",
                        exc_info=True,
                    )
                    # Fail the affected room fast (when identifiable) so its
                    # request errors out immediately instead of waiting for
                    # SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT.
                    try:
                        room_int = int(room_repr)
                        self.record_failure(
                            room_int, f"Prefill bootstrap thread exception: {e!r}"
                        )
                        self.update_status(room_int, KVPoll.Failed)
                    except (TypeError, ValueError):
                        pass

        threading.Thread(target=bootstrap_thread).start()

    def start_decode_thread(self):
        def decode_thread():
            # Bind to dedicated CPU (attn_tp_rank * 38 + 19) to avoid CPU 0 contention.
            if _is_cpu_920f:
                os.sched_setaffinity(0, {self.attn_tp_rank * 38 + 19})

            while True:
                msg = self.server_socket.recv_multipart()
                # Do NOT let this thread die: it is the ONLY consumer of the
                # prefill transfer-status notifications. A dead thread leaves
                # every later request stuck in KVPoll.WaitingForInput until
                # SGLANG_DISAGGREGATION_WAITING_TIMEOUT.
                room_repr = None
                try:
                    if msg[0] == MooncakeKVManager.AUX_DATA_HEADER:
                        self._handle_aux_data(msg)
                        continue

                    # Staging: prefill notifies a chunk written to staging buffer
                    if msg[0] == b"CHUNK_READY":
                        room = int(msg[1].decode("ascii"))
                        room_repr = str(room)
                        chunk_idx = int(msg[2].decode("ascii"))
                        page_start = int(msg[3].decode("ascii"))
                        num_pages = int(msg[4].decode("ascii"))
                        session_id = msg[5].decode("ascii")
                        self._chunk_writer_counts[room][chunk_idx].append(
                            (page_start, num_pages, session_id)
                        )
                        handler = self._staging_handler
                        assert (
                            handler is not None
                        ), "CHUNK_READY received before staging handler initialized"
                        writers_arrived = len(self._chunk_writer_counts[room][chunk_idx])
                        decode_req = handler._room_to_decode_req.get(room)
                        if decode_req is None:
                            logger.warning(
                                "CHUNK_READY received for unregistered room=%s chunk=%d, skipping",
                                room,
                                chunk_idx,
                            )
                            continue
                        num_writers = handler.num_writers_for(decode_req)
                        if writers_arrived >= num_writers:
                            handler.submit_chunk_scatter(
                                room, chunk_idx, page_start, num_pages
                            )
                            del self._chunk_writer_counts[room][chunk_idx]
                        continue

                    # Staging: prefill pre-requests staging allocation before forward
                    if msg[0] == b"STAGING_REQ":
                        self._handle_staging_req(msg)
                        continue

                    bootstrap_room, status, prefill_rank = msg
                    status = int(status.decode("ascii"))
                    bootstrap_room = int(bootstrap_room.decode("ascii"))
                    room_repr = str(bootstrap_room)
                    prefill_rank = int(prefill_rank.decode("ascii"))

                    if status == KVPoll.Success:
                        if bootstrap_room in self.request_status:
                            self.prefill_response_tracker[bootstrap_room].add(prefill_rank)
                            expected_response_num = (
                                self.required_prefill_response_num_table.get(
                                    bootstrap_room, -1
                                )
                            )
                            arrived_response_num = len(
                                self.prefill_response_tracker[bootstrap_room]
                            )
                            if _KV_WAIT_TIMING:
                                logger.info(
                                    "[kv-timing] DECODE_STATUS room=%s prefill_rank=%s arrived=%d/%d",
                                    bootstrap_room,
                                    prefill_rank,
                                    arrived_response_num,
                                    expected_response_num,
                                )
                            if arrived_response_num == expected_response_num:
                                if self.enable_staging:
                                    handler = self._staging_handler
                                    if handler.is_staging_room(bootstrap_room):
                                        handler.submit_last_scatter_async(bootstrap_room)
                                    self._chunk_writer_counts.pop(bootstrap_room, None)
                                self.update_status(bootstrap_room, KVPoll.Success)
                    elif status == KVPoll.Failed:
                        self.record_failure(
                            bootstrap_room,
                            "Failed to get kvcache from prefill instance, it might be dead",
                        )
                        self.update_status(bootstrap_room, status)
                except Exception as e:
                    logger.error(
                        f"Decode status thread exception (room={room_repr}): {e!r}",
                        exc_info=True,
                    )
                    # Fail the affected room fast (when identifiable) so its
                    # request errors out immediately instead of waiting for
                    # SGLANG_DISAGGREGATION_WAITING_TIMEOUT.
                    try:
                        room_int = int(room_repr)
                        self.record_failure(
                            room_int, f"Decode status thread exception: {e!r}"
                        )
                        self.update_status(room_int, KVPoll.Failed)
                    except (TypeError, ValueError):
                        pass

        def heartbeat_checker():
            # Bind to dedicated CPU (attn_tp_rank * 38 + 19) to avoid CPU 0 contention.
            if _is_cpu_920f:
                os.sched_setaffinity(0, {self.attn_tp_rank * 38 + 19})

            while True:
                time.sleep(self.heartbeat_interval)
                with self.connection_lock:
                    addresses = list(self.prefill_info_table.keys())

                for bootstrap_addr in addresses:
                    session = None
                    try:
                        with self.session_pool_lock:
                            session = self.session_pool[bootstrap_addr]
                        response = session.get(
                            f"http://{bootstrap_addr}/health",
                            timeout=(2, 3),
                            headers={"Connection": "keep-alive"},
                        )
                        if response.status_code == 200:
                            self.heartbeat_failures[bootstrap_addr] = 0

                            current_rooms = self.addr_to_rooms_tracker[
                                bootstrap_addr
                            ].copy()

                            for bootstrap_room in current_rooms:
                                # Remove KVPoll.Success requests from the tracker
                                if bootstrap_room not in self.request_status:
                                    self.addr_to_rooms_tracker[bootstrap_addr].discard(
                                        bootstrap_room
                                    )
                        else:
                            logger.info(
                                f"Attempting to reconnect to {bootstrap_addr}..."
                            )
                            self.heartbeat_failures[bootstrap_addr] = (
                                self.heartbeat_failures.get(bootstrap_addr, 0) + 1
                            )
                            with self.session_pool_lock:
                                if bootstrap_addr in self.session_pool:
                                    del self.session_pool[bootstrap_addr]
                    except Exception:
                        logger.info(f"Attempting to reconnect to {bootstrap_addr}...")
                        self.heartbeat_failures[bootstrap_addr] = (
                            self.heartbeat_failures.get(bootstrap_addr, 0) + 1
                        )

                    if (
                        self.heartbeat_failures.get(bootstrap_addr, 0)
                        >= self.max_failures
                    ):
                        self._handle_node_failure(bootstrap_addr)
                        with self.session_pool_lock:
                            if bootstrap_addr in self.session_pool:
                                del self.session_pool[bootstrap_addr]

        threading.Thread(target=decode_thread).start()
        threading.Thread(target=heartbeat_checker).start()

    def add_transfer_request(
        self,
        bootstrap_room: int,
        kv_indices: npt.NDArray[np.int32],
        index_slice: slice,
        is_last_chunk: bool,
        aux_index: Optional[int] = None,
        state_indices: Optional[List[int]] = None,
    ):
        assert self.disaggregation_mode == DisaggregationMode.PREFILL
        assert not is_last_chunk or (is_last_chunk and aux_index is not None)

        if (
            bootstrap_room not in self.request_status
            or self.check_status(bootstrap_room) == KVPoll.Failed
        ):
            logger.debug(
                "Request with bootstrap_room=%s already failed", bootstrap_room
            )
            return

        if bootstrap_room not in self.transfer_infos:
            # This means that the current rank is a dummy rank for this request,
            # and it has already been marked as success, so there is no need to
            # add further chunks into the transfer queue.
            return

        # NOTE(shangming): sharding according to the dst_infos to make sure
        # requests with the same dst_sessions will be added into the same
        # queue, which enables early abort with failed sessions.
        # Snapshot: bootstrap_thread may add sessions to this room's dict
        # concurrently (decode pp>1 -> multiple sessions per room).
        dst_infos = list(self.transfer_infos[bootstrap_room].keys())
        session_port_sum = sum(int(session.rsplit(":", 1)[1]) for session in dst_infos)
        shard_idx = session_port_sum % len(self.transfer_queues)

        self.transfer_queues[shard_idx].put(
            TransferKVChunk(
                room=bootstrap_room,
                prefill_kv_indices=kv_indices,
                index_slice=index_slice,
                is_last_chunk=is_last_chunk,
                prefill_aux_index=aux_index,
                state_indices=state_indices,
                enqueue_ts=time.perf_counter(),
            )
        )
        if _KV_WAIT_TIMING:
            logger.info(
                "[kv-timing] ENQUEUE room=%s last=%s pages=%d q=%d dsts=%d",
                bootstrap_room,
                is_last_chunk,
                len(kv_indices),
                shard_idx,
                len(dst_infos),
            )

    def get_session_id(self):
        return self.engine.get_session_id()

    def _handle_node_failure(self, failed_bootstrap_addr):
        with self.connection_lock:
            keys_to_remove = [
                k for k in self.connection_pool if k.startswith(failed_bootstrap_addr)
            ]
            for k in keys_to_remove:
                del self.connection_pool[k]

            possible_affected_rooms = self.addr_to_rooms_tracker.get(
                failed_bootstrap_addr, []
            )
            self.prefill_info_table.pop(failed_bootstrap_addr, None)
            self.addr_to_rooms_tracker.pop(failed_bootstrap_addr, None)

        # Report the requests associated with the failed bootstrap addr and mark their status as KVPoll.Failed
        affected_rooms = []
        for room in possible_affected_rooms:
            if (
                room in self.request_status
                and self.check_status(room) != KVPoll.Success
            ):
                self.record_failure(
                    room,
                    f"Losing connection with prefill instance (bootstrap_addr: {failed_bootstrap_addr})",
                )
                self.update_status(room, KVPoll.Failed)
                affected_rooms.append(room)
        logger.error(
            f"Losing connection with prefill instance (bootstrap_addr: {failed_bootstrap_addr}), {len(affected_rooms)} requests affected"
        )


class MooncakeKVSender(CommonKVSender):

    def __init__(
        self,
        mgr: MooncakeKVManager,
        bootstrap_addr: str,
        bootstrap_room: int,
        dest_tp_ranks: List[int],
        pp_rank: int,
    ):
        super().__init__(mgr, bootstrap_addr, bootstrap_room, dest_tp_ranks, pp_rank)
        self.conclude_state = None
        self.init_time = time.time()

    def send(
        self,
        kv_indices: npt.NDArray[np.int32],
        state_indices: Optional[List[int]] = None,
    ):
        index_slice = slice(self.curr_idx, self.curr_idx + len(kv_indices))
        self.curr_idx += len(kv_indices)
        is_last_chunk = self.curr_idx == self.num_kv_indices

        # Special handling for cp
        if self.kv_mgr.enable_all_cp_ranks_for_transfer:
            kv_indices, index_slice = filter_kv_indices_for_cp_rank(
                self.kv_mgr,
                kv_indices,
                index_slice,
            )
        elif self.kv_mgr.is_dummy_cp_rank:
            if not is_last_chunk:
                return
            else:
                self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Success)
                return

        if not is_last_chunk:
            self.kv_mgr.add_transfer_request(
                self.bootstrap_room,
                kv_indices,
                index_slice,
                False,
            )
        else:
            self.kv_mgr.add_transfer_request(
                self.bootstrap_room,
                kv_indices,
                index_slice,
                True,
                aux_index=self.aux_index,
                state_indices=state_indices,
            )

    def poll(self) -> KVPoll:
        if self.conclude_state is None:
            status = self.kv_mgr.check_status(self.bootstrap_room)
            if status in (KVPoll.Success, KVPoll.Failed):
                self.conclude_state = status
            elif status == KVPoll.Bootstrapping:
                if self.init_time is not None:
                    now = time.time()
                    elapsed = now - self.init_time
                    if elapsed >= self.kv_mgr.bootstrap_timeout:
                        logger.warning_once(
                            "Some requests timed out when bootstrapping, "
                            "which means prefill instances fail to receive the KV indices from the decode instance of this request. "
                            "If a greater mean TTFT is acceptable, you can 'export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600' (10 minutes) to relax the timeout condition. "
                        )
                        # Report how many decode sessions registered: under
                        # prefill pp=1 + decode pp>1 each decode PP stage sends
                        # one session, and prefill only leaves Bootstrapping
                        # after all of them arrive. A partial count (1 of 2)
                        # points at a stalled decode stage, not at prefill.
                        registered = len(
                            self.kv_mgr.transfer_infos.get(self.bootstrap_room, {})
                        )
                        self.kv_mgr.record_failure(
                            self.bootstrap_room,
                            f"Request {self.bootstrap_room} timed out after "
                            f"{elapsed:.1f}s in KVPoll.Bootstrapping with "
                            f"{registered} decode session(s) registered",
                        )
                        self.conclude_state = KVPoll.Failed
                        return KVPoll.Failed

            return status
        else:
            return self.conclude_state

    def clear(self) -> None:
        if self.bootstrap_room in self.kv_mgr.request_status:
            self.kv_mgr.request_status.pop(self.bootstrap_room)

    def failure_exception(self):
        # Explicitly set the status to failure since this request has failed in another rank
        if self.conclude_state is None:
            self.conclude_state = KVPoll.Failed

        self.clear()

        with self.kv_mgr.failure_lock:
            failure_reason = self.kv_mgr.failure_records.pop(
                self.bootstrap_room, "Failed due to an unknown reason from another rank"
            )
        raise KVTransferError(self.bootstrap_room, failure_reason)

    def abort(self):
        self.kv_mgr.record_failure(
            self.bootstrap_room,
            "Aborted by AbortReq.",
        )
        # Explicitly set the status to failure since this request has been aborted
        self.conclude_state = KVPoll.Failed


class MooncakeKVReceiver(CommonKVReceiver):
    def __init__(
        self,
        mgr: MooncakeKVManager,
        bootstrap_addr: str,
        bootstrap_room: Optional[int] = None,
    ):
        self.session_id = mgr.get_session_id()
        self.init_time = None
        super().__init__(mgr, bootstrap_addr, bootstrap_room)

    def _register_kv_args(self):
        for bootstrap_info in self.bootstrap_infos:
            packed_kv_data_ptrs = b"".join(
                struct.pack("Q", ptr) for ptr in self.kv_mgr.kv_args.kv_data_ptrs
            )
            packed_aux_data_ptrs = b"".join(
                struct.pack("Q", ptr) for ptr in self.kv_mgr.kv_args.aux_data_ptrs
            )
            packed_state_data_ptrs = b"".join(
                struct.pack("Q", ptr) for ptr in self.kv_mgr.kv_args.state_data_ptrs
            )
            # Pack state_item_lens and state_dim_per_tensor for mamba state slice transfer
            packed_state_item_lens = b"".join(
                struct.pack("I", item_len)
                for item_len in self.kv_mgr.kv_args.state_item_lens
            )
            state_dim_per_tensor = getattr(
                self.kv_mgr.kv_args, "state_dim_per_tensor", []
            )
            packed_state_dim_per_tensor = b"".join(
                struct.pack("I", dim) for dim in state_dim_per_tensor
            )
            # fp8 index-K: the per-layer ue8m0 scale-byte buffers, parallel to
            # packed_state_data_ptrs. Appended AFTER the staging frames (17/18)
            # with strict length guards, so an older prefill still parses the
            # staging frames at their historical positions.
            packed_state_scale_data_ptrs = b"".join(
                struct.pack("Q", ptr)
                for ptr in getattr(
                    self.kv_mgr.kv_args, "state_scale_data_ptrs", []
                )
            )
            packed_state_scale_item_lens = b"".join(
                struct.pack("I", item_len)
                for item_len in getattr(
                    self.kv_mgr.kv_args, "state_scale_item_lens", []
                )
            )
            # Note(shangming): No need to add pp rank here since decode pp size should be equal to prefill pp size or 1
            tp_rank = self.kv_mgr.kv_args.engine_rank
            kv_item_len = self.kv_mgr.kv_args.kv_item_lens[0]
            dst_tp_rank = str(tp_rank).encode("ascii")
            dst_attn_tp_size = str(self.kv_mgr.attn_tp_size).encode("ascii")
            dst_kv_item_len = str(kv_item_len).encode("ascii")

            enable_hisparse = b"1" if self.kv_mgr.server_args.enable_hisparse else b"0"

            if (
                self.kv_mgr.enable_staging
                and self.kv_mgr._staging_ctx.allocator is not None
            ):
                _alloc = self.kv_mgr._staging_ctx.allocator
                packed_staging_base_ptr = struct.pack("Q", _alloc.get_base_ptr())
                staging_total_size_str = str(_alloc.get_total_size()).encode("ascii")
            else:
                packed_staging_base_ptr = b""
                staging_total_size_str = b""

            sock, lock = self._connect_to_bootstrap_server(bootstrap_info)
            with lock:
                sock.send_multipart(
                    [
                        "None".encode("ascii"),
                        self.kv_mgr.local_ip.encode("ascii"),
                        str(self.kv_mgr.rank_port).encode("ascii"),
                        self.session_id.encode("ascii"),
                        packed_kv_data_ptrs,
                        packed_aux_data_ptrs,
                        packed_state_data_ptrs,
                        dst_tp_rank,
                        dst_attn_tp_size,
                        dst_kv_item_len,
                        packed_state_item_lens,
                        packed_state_dim_per_tensor,
                        enable_hisparse,
                        str(
                            getattr(self.kv_mgr.kv_args, "decode_start_layer", 0)
                        ).encode("ascii"),
                        str(
                            getattr(self.kv_mgr.kv_args, "decode_num_layers", 0)
                        ).encode("ascii"),
                        packed_staging_base_ptr,
                        staging_total_size_str,
                        packed_state_scale_data_ptrs,
                        packed_state_scale_item_lens,
                    ]
                )

    def init(
        self,
        prefill_dp_rank: int,
    ):
        super().init(prefill_dp_rank)

    def _count_sharing_decode_stages(self, bootstrap_info: dict) -> int:
        """Number of decode PP stages whose layer range overlaps this prefill PP rank.

        When prefill pp != decode pp and the stage boundaries do not nest (e.g.
        61 layers, prefill pp16 -> boundaries 0,3,...,29,33,...; decode pp2 ->
        0,36,61), one prefill rank can straddle two decode stages and must serve
        both: its layers are split between them. Each decode stage opens its own
        Mooncake session towards that prefill rank, and the prefill only marks a
        room as ready (and later releases it) once dst_session_num sessions have
        registered. Under-counting lets the prefill release after a partial set of
        sessions, so the remaining decode stages never receive their layers and
        hang until SGLANG_DISAGGREGATION_WAITING_TIMEOUT.
        """
        decode_layer_ranges = getattr(
            self.kv_mgr.kv_args, "decode_layer_ranges", None
        )
        start_layer = bootstrap_info.get("start_layer")
        num_layers = bootstrap_info.get("num_layers")
        # Same topology decision as the rank selection: the layer-overlap count is
        # used only when the prefill side is coarser than the decode side and both
        # sides reported their layer ranges. Every other topology falls through to
        # the legacy rank-ratio factor below, which is unchanged.
        if (
            _is_cpu_920f
            and (self.prefill_info.pp_size or 1) > self.kv_mgr.pp_size
            and self.kv_mgr.pp_size > 1
            and decode_layer_ranges
            and start_layer is not None
            and num_layers is not None
        ):
            prefill_end = start_layer + num_layers
            return max(
                1,
                sum(
                    1
                    for range_start, range_end in decode_layer_ranges
                    if start_layer < range_end and range_start < prefill_end
                ),
            )
        # Legacy fallback, used by every topology outside the one above (including
        # prefill pp == 1): keep the historical assumption that every decode stage
        # shares one prefill stage, which holds for prefill pp == 1 (and for
        # prefill pp == decode pp).
        return (
            self.kv_mgr.pp_size // (self.prefill_info.pp_size or 1)
            if self.kv_mgr.pp_size > (self.prefill_info.pp_size or 1)
            else 1
        )

    def send_metadata(
        self,
        kv_indices: npt.NDArray[np.int32],
        aux_index: Optional[int] = None,
        state_indices: Optional[List[int]] = None,
        decode_prefix_len: Optional[int] = None,
    ):
        if self.bootstrap_infos is None:
            self.kv_mgr.record_failure(
                self.bootstrap_room,
                f"Could not fetch prefill parallel info from bootstrap_addr: {self.bootstrap_addr}",
            )
            self.kv_mgr.update_status(self.bootstrap_room, KVPoll.Failed)
            return

        if (
            self.kv_mgr.enable_staging
            and self.kv_mgr._staging_ctx.allocator is not None
        ):
            self.chunk_staging_infos = []
            self.kv_mgr.register_staging_room_bootstrap(
                self.bootstrap_room, self.bootstrap_infos, self
            )

        # Sharding is decided solely by THIS decode process: when a pool is
        # shared by its group, every member of the group owns a disjoint layer
        # shard of that pool and receives only that shard, so the per-rank
        # transfer volume is 1/group_size of a full copy. Otherwise every rank
        # gets a full copy via the legacy 8-frame metadata. KV and index-K are
        # sharded by their OWN group, so the two specs are computed
        # independently; pd_*_shard_spec() returns None whenever that pool is
        # not actually shared, so no prefill-side capability negotiation is
        # involved.
        kv_shard_spec = None
        state_shard_spec = None
        # A group size of 1 (or 0) means no sharing, so the pool keeps the
        # legacy full-copy path; only > 1 enables layer sharding.
        if envs.SGLANG_KUNPENG_KV_SHARE_GROUP.get() > 1:
            from sglang.srt.hardware_backend.cpu_kunpeng.shared_kv_pool import (
                pd_kv_shard_spec,
            )

            kv_shard_spec = pd_kv_shard_spec()
        if envs.SGLANG_KUNPENG_INDEXER_SHARE_GROUP.get() > 1:
            from sglang.srt.hardware_backend.cpu_kunpeng.shared_kv_pool import (
                pd_indexer_shard_spec,
            )

            state_shard_spec = pd_indexer_shard_spec()
        send_shard_frames = kv_shard_spec is not None or state_shard_spec is not None

        for bootstrap_info in self.bootstrap_infos:
            sock, lock = self._connect_to_bootstrap_server(bootstrap_info)
            is_dummy = bootstrap_info["is_dummy"]
            if is_dummy:
                # A dummy connection carries no real indices and has its own
                # branch on the prefill side; it never transfers KV.
                shard_id, shard_count = 0, 0
                state_shard_id, state_shard_count = 0, 0
            else:
                shard_id, shard_count = kv_shard_spec if kv_shard_spec else (0, 0)
                state_shard_id, state_shard_count = (
                    state_shard_spec if state_shard_spec else (0, 0)
                )

            # Sessions per prefill rank: required_dst_info_num covers the
            # attn-tp dimension; decode PP stages sharing the same prefill PP
            # rank add a factor. Under-counting makes prefill release after the
            # first session, so late decode PP stages hang until timeout.
            dst_session_num = self.required_dst_info_num * (
                self._count_sharing_decode_stages(bootstrap_info)
            )

            with lock:
                sock.send_multipart(
                    [
                        str(self.bootstrap_room).encode("ascii"),
                        self.kv_mgr.local_ip.encode("ascii"),
                        str(self.kv_mgr.rank_port).encode("ascii"),
                        self.session_id.encode("ascii"),
                        kv_indices.tobytes() if not is_dummy else b"",
                        str(aux_index).encode("ascii") if not is_dummy else b"",
                        (
                            np.array(
                                state_indices,
                                dtype=np.int32,
                            ).tobytes()
                            if not is_dummy and state_indices is not None
                            else b""
                        ),
                        str(dst_session_num).encode("ascii"),
                    ]
                    + (
                        [
                            str(shard_id).encode("ascii"),
                            str(shard_count).encode("ascii"),
                            str(state_shard_id).encode("ascii"),
                            str(state_shard_count).encode("ascii"),
                        ]
                        if send_shard_frames
                        else []
                    )
                )
        self.init_time = time.time()

    def poll(self) -> KVPoll:
        if self.conclude_state is None:
            status = self.kv_mgr.check_status(self.bootstrap_room)
            if status in (KVPoll.Success, KVPoll.Failed):
                self.conclude_state = status
            elif status == KVPoll.WaitingForInput:
                if self.init_time is not None:
                    now = time.time()
                    elapsed = now - self.init_time
                    if elapsed >= self.kv_mgr.waiting_timeout:
                        logger.warning_once(
                            "Some requests fail to receive KV Cache transfer done signal after bootstrapping. "
                            "If a greater mean TTFT is acceptable, you can 'export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=600' (10 minutes) to relax the timeout condition. "
                        )
                        self.kv_mgr.record_failure(
                            self.bootstrap_room,
                            f"Request {self.bootstrap_room} timed out after {elapsed:.1f}s in KVPoll.WaitingForInput",
                        )
                        self.conclude_state = KVPoll.Failed
                        return KVPoll.Failed

            return status

        else:
            return self.conclude_state

    def clear(self) -> None:
        if self.bootstrap_room in self.kv_mgr.request_status:
            self.kv_mgr.request_status.pop(self.bootstrap_room)

        if self.bootstrap_room in self.kv_mgr.required_prefill_response_num_table:
            self.kv_mgr.required_prefill_response_num_table.pop(self.bootstrap_room)

        if self.bootstrap_room in self.kv_mgr.prefill_response_tracker:
            self.kv_mgr.prefill_response_tracker.pop(self.bootstrap_room)

    def failure_exception(self):
        # Explicitly set the status to failure since this request has failed in another rank
        if self.conclude_state is None:
            self.conclude_state = KVPoll.Failed

        self.clear()

        with self.kv_mgr.failure_lock:
            failure_reason = self.kv_mgr.failure_records.pop(
                self.bootstrap_room, "Failed due to an unknown reason from another rank"
            )
        raise KVTransferError(self.bootstrap_room, failure_reason)

    def abort(self):
        self.kv_mgr.record_failure(
            self.bootstrap_room,
            "Aborted by AbortReq.",
        )
        # Explicitly set the status to failure since this request has been aborted
        self.conclude_state = KVPoll.Failed


class MooncakeKVBootstrapServer(CommonKVBootstrapServer):
    pass
