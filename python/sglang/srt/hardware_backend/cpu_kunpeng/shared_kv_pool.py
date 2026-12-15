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
"""Shared KV / index-K pools for Kunpeng 920F.

Two independent switches, both default 0 (off):

``SGLANG_KUNPENG_KV_SHARE_GROUP``
    0 / 1        = every rank allocates its own KV pool (baseline); 1 is an
                   alias of 0 and means "no sharing"
    4 / 8 / 16   = that many consecutive TP ranks share ONE KV pool

``SGLANG_KUNPENG_INDEXER_SHARE_GROUP``
    0 / 1        = every rank allocates its own DSA index-K cache (baseline);
                   1 is an alias of 0 and means "no sharing"
    4 / 8 / 16   = that many consecutive TP ranks share ONE index-K pool

The two pools live in SEPARATE segments, so they may use DIFFERENT group
sizes: the index-K rows are identical on every attn-TP rank, which lets the
index-K pool be shared over a narrower (e.g. per-die) or wider group than the
KV pool without touching the other.

Group layout (``group_size`` of that pool's own switch)::

    group_base = tp_rank // group_size * group_size
    intra      = tp_rank - group_base        # 0 = leader, rest = followers

What happens with a switch on:

* The leader creates ONE POSIX shm segment for that pool, INTERLEAVES every
  page over the group's NUMA nodes (``MPOL_INTERLEAVE``), pre-faults all pages
  and checks via ``/proc/self/numa_maps`` that every page is resident (a page
  without backing would raise SIGBUS when touched). Placement is best-effort:
  a node that runs short simply spills to its neighbours, and pages outside
  the group are accepted silently (remote bandwidth only) before publishing
  the header's ``ready`` flag.
  Rank and NUMA node are 1:1 on 920F and the leader is the lowest rank of the
  group, so the group owns ``leader_node .. leader_node + group_size - 1``:
  rank0 / group=4 -> nodes 0-3, group=16 -> nodes 0-15. Each rank re-checks
  that its own affinity node is the expected one.
* The other ``group_size - 1`` ranks attach to that segment and build the exact
  same tensor views over it. They allocate nothing.
* A process may hold FOUR pools: the KV and index-K pools of the target model
  and of the MTP / draft model. They have different geometry (different layer
  ranges), so each gets its OWN segment; ``kind`` (``kv`` / ``indexer``) and
  ``role`` (``target`` / ``draft``) are both part of the segment name.

The segment is the SAME SIZE as the private pool each rank used to allocate, so
per-node demand never grows; only ``/dev/shm`` is new (checked up front).

Failure policy: NO FALLBACK. Every failure raises :class:`SharedKvPoolError`
and aborts startup -- one rank reading a private pool while its peers read the
shared one would serve stale KV, which is worse than not starting.

Not done yet (next steps, do NOT assume):
1. No write gating: every rank still writes the segment. The ranks of a group
   compute byte-identical KV / index-K for the same slot, so the bytes are
   correct and each rank reads what it wrote itself -- this step does not
   depend on cross-process write->read visibility. Leader-only writes require
   a group-level fence/drain and must land together.
2. Placement is INTERLEAVED over the group's nodes by the leader (one
   ``MPOL_INTERLEAVE`` policy + one full pre-fault), not sliced per rank. That
   keeps placement free of any new handshake, at the cost of every rank
   reading ``(group-1)/group`` of the segment remotely. A per-rank sliced
   variant (each rank faulting its own 1/group under a strict bind) would make
   access fully local but needs a per-rank "done" flag before ``ready``.
3. Attach uses polling + the ``ready`` flag, not a group barrier; there is no
   failure agreement (if the leader dies, followers wait until the timeout).
4. Memory budget / cell_size (D6), HiCache (D7) and runtime invariant checks
   are untouched: every rank still sizes its pools as if it were going to
   allocate the whole thing.
5. PD disaggregation (D9): one RDMA copy of each shared pool is enough, split
   into ``group_size`` disjoint layer shards with one shard per intra-group
   rank, so every member receives ``1/group_size`` of the copy. KV and index-K
   are sharded by their OWN group; see ``pd_kv_shard_spec()`` /
   ``pd_indexer_shard_spec()``; the wire protocol lives in
   ``disaggregation/mooncake/conn.py``.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import os
import re
import struct
import time
import zlib
from contextlib import contextmanager
from multiprocessing import shared_memory
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

KV_SHARE_GROUP_DISABLED: int = 0
#: A group size of 1 means a single-rank group, i.e. NOTHING is shared. It is
#: accepted on input but normalized to :data:`KV_SHARE_GROUP_DISABLED` in
#: :func:`get_share_group`, so every consumer only ever sees 0 or one of
#: :data:`KV_SHARE_GROUP_CHOICES`.
KV_SHARE_GROUP_NO_SHARE: int = 1
#: Legal ``SGLANG_KUNPENG_KV_SHARE_GROUP`` / ``..._INDEXER_SHARE_GROUP`` values
#: that actually turn sharing on (besides the no-share values 0 and 1).
KV_SHARE_GROUP_CHOICES: Tuple[int, ...] = (4, 8, 16)

#: The two pools a rank can share. Each kind has its own switch, its own group
#: (they may differ), its own POSIX shm segment and its own PD shard.
POOL_KIND_KV: str = "kv"
POOL_KIND_INDEXER: str = "indexer"
POOL_KINDS: Tuple[str, ...] = (POOL_KIND_KV, POOL_KIND_INDEXER)

#: One process can hold FOUR pools: the KV and index-K pools of the target
#: model and of the MTP/draft model. They have different geometry (different
#: layer ranges), so each gets its own segment; ``kind`` and ``role`` are both
#: part of the segment name.
POOL_ROLE_TARGET: str = "target"
POOL_ROLE_DRAFT: str = "draft"

#: Bumped whenever the byte layout changes; part of the shm name AND the header,
#: so a stale segment from an older build is never attached.
#: v3: the fp8 index-K segment (uint8 e4m3 codes) carries a separate per-token
#: ue8m0 scale-byte region after the code region (index_k_scale_bytes header
#: field).
_LAYOUT_VERSION: int = 3

#: Reserved header area at the start of the segment; data starts after it.
_HEADER_SIZE: int = 4096
_MAGIC: bytes = b"SGLKVS01"
# v2: adds index_k_scale_bytes (the fp8 index-K segment carries a separate
# per-token scale region -- ue8m0 scale bytes, see layout v3 -- after the
# code region).
_HEADER_VERSION: int = 2

_DTYPE_CANDIDATES: Tuple[Tuple[str, int], ...] = (
    ("bfloat16", 1),
    ("float16", 2),
    ("float32", 3),
    ("float8_e4m3fn", 4),
    ("float8_e5m2", 5),
    ("uint8", 6),
)

# (name, struct code) in byte order; little-endian, no padding.
_HEADER_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("magic", "8s"),
    ("version", "H"),
    ("header_size", "H"),
    ("group_size", "I"),
    ("group_base", "I"),
    ("dp_rank", "I"),
    ("pp_rank", "I"),
    ("pp_size", "I"),
    ("start_layer", "I"),
    ("layout_version", "I"),
    ("total_bytes", "Q"),
    ("kv_buffer_bytes", "Q"),
    ("index_k_bytes", "Q"),
    ("index_k_scale_bytes", "Q"),
    ("num_slots", "I"),
    ("page_size", "I"),
    ("layer_num", "I"),
    ("kv_cache_dim", "I"),
    ("index_head_dim", "I"),
    ("num_full_layers", "I"),
    ("store_dtype_code", "I"),
    ("index_k_dtype_code", "I"),
    ("numa_node", "i"),
    ("checksum", "I"),
    ("ready", "I"),
)
_FMT_SIZE = {"8s": 8, "H": 2, "I": 4, "i": 4, "Q": 8}
_HEADER_FORMAT: str = "<" + "".join(code for _, code in _HEADER_FIELDS)


def _compute_header_offsets() -> Dict[str, int]:
    offsets: Dict[str, int] = {}
    cursor = 0
    for name, code in _HEADER_FIELDS:
        offsets[name] = cursor
        cursor += _FMT_SIZE[code]
    return offsets


_HEADER_OFFSETS: Dict[str, int] = _compute_header_offsets()
_HEADER_NAMES: Tuple[str, ...] = tuple(name for name, _ in _HEADER_FIELDS)
_CHECKSUM_IDX: int = _HEADER_NAMES.index("checksum")
_CHECKSUM_OFFSET: int = _HEADER_OFFSETS["checksum"]
_READY_OFFSET: int = _HEADER_OFFSETS["ready"]
_HEADER_USED_BYTES: int = _READY_OFFSET + _FMT_SIZE["I"]
if _HEADER_USED_BYTES > _HEADER_SIZE:
    raise RuntimeError(
        f"KV-share header ({_HEADER_USED_BYTES} B) exceeds the reserved "
        f"area ({_HEADER_SIZE} B)"
    )

#: How long a follower waits for the leader to publish ``ready``.
_ATTACH_TIMEOUT_S: float = 300.0
_ATTACH_POLL_S: float = 0.5

#: Only "not published yet" is retryable; everything else is a hard mismatch.
_RETRYABLE_ERROR_PREFIXES = ("not_ready",)

#: Comparison order for the header check (semantic fields, then byte sizes).
_HEADER_COMPARE_ORDER: Tuple[str, ...] = (
    "group_size",
    "group_base",
    "dp_rank",
    "pp_rank",
    "pp_size",
    "start_layer",
    "layout_version",
    "num_slots",
    "page_size",
    "layer_num",
    "kv_cache_dim",
    "index_head_dim",
    "num_full_layers",
    "store_dtype_code",
    "index_k_dtype_code",
    "kv_buffer_bytes",
    "index_k_bytes",
    "index_k_scale_bytes",
    "total_bytes",
)

# ---------------------------------------------------------------------------
# Process-local state
# ---------------------------------------------------------------------------

#: kind -> published state of that pool in THIS process (see ``get_share_state``).
_STATES: Dict[str, Dict[str, Any]] = {}
#: (kind, role) -> segment name, for every pool opened in this process. A second
#: pool with a DIFFERENT role (target + MTP draft) is expected; the same
#: (kind, role) twice is a bug.
_OPENED_ROLES: Dict[Tuple[str, str], str] = {}

# Keeps ``shm.buf`` (and therefore every tensor built on it) alive for the whole
# process, so ``data_ptr()`` / ``untyped_storage()`` stay stable across graph
# capture and replay.
_LIVE_SEGMENTS: List[shared_memory.SharedMemory] = []
_CREATED_SEGMENTS: List[shared_memory.SharedMemory] = []


class SharedKvPoolError(RuntimeError):
    """Fatal error of the shared KV pool path (never recovered from)."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_share_group(kind: str = POOL_KIND_KV) -> int:
    """Group size of ``kind``; 0 means "this pool is not shared".

    ``kv`` reads ``SGLANG_KUNPENG_KV_SHARE_GROUP``, ``indexer`` reads
    ``SGLANG_KUNPENG_INDEXER_SHARE_GROUP``. The two switches are independent.

    A value of 1 ("one rank per group") shares nothing, so it is normalized to
    0 here and every consumer can keep treating 0 as the single off value.
    """
    try:
        from sglang.srt.environ import envs

        if kind == POOL_KIND_INDEXER:
            value = int(envs.SGLANG_KUNPENG_INDEXER_SHARE_GROUP.get())
        else:
            value = int(envs.SGLANG_KUNPENG_KV_SHARE_GROUP.get())
        return KV_SHARE_GROUP_DISABLED if value == KV_SHARE_GROUP_NO_SHARE else value
    except Exception:
        return KV_SHARE_GROUP_DISABLED


def get_kv_share_group() -> int:
    """Read ``SGLANG_KUNPENG_KV_SHARE_GROUP`` (0 = disabled; 1 reads back as 0)."""
    return get_share_group(POOL_KIND_KV)


def is_share_enabled(kind: str = POOL_KIND_KV) -> bool:
    """True iff this process' ``kind`` pool lives in a shared segment."""
    return bool(_STATES.get(kind, {}).get("enabled", False))


def is_kv_share_enabled() -> bool:
    """True iff this process' KV pool lives in the shared segment."""
    return is_share_enabled(POOL_KIND_KV)


def get_share_state(kind: str = POOL_KIND_KV) -> Dict[str, Any]:
    """Introspection helper for startup logging / QA."""
    state = _STATES.get(kind, {})
    return {
        "kind": kind,
        "enabled": bool(state.get("enabled", False)),
        "initialized": bool(state.get("initialized", False)),
        "group_size": int(state.get("group_size", KV_SHARE_GROUP_DISABLED)),
        "group_base": int(state.get("group_base", 0)),
        "intra_group_rank": int(state.get("intra_group_rank", 0)),
        "is_leader": bool(state.get("is_leader", True)),
        "numa_node": int(state.get("numa_node", -1)),
        "numa_nodes": list(state.get("numa_nodes", [])),
        "segment_bytes": int(state.get("segment_bytes", 0)),
        "roles": {
            role: name
            for (state_kind, role), name in _OPENED_ROLES.items()
            if state_kind == kind
        },
    }


def get_kv_share_state() -> Dict[str, Any]:
    """KV-pool state (kept for callers that only care about the KV switch)."""
    return get_share_state(POOL_KIND_KV)


def pd_shard_spec(kind: str = POOL_KIND_KV) -> Optional[Tuple[int, int]]:
    """``(shard_id, shard_count)`` for this rank's PD transfer of ``kind``.

    With a shared pool enabled, one RDMA copy of that pool is enough because
    every rank of the group maps the same POSIX shm segment. That copy is split
    by layer across the WHOLE group -- shard ``intra + 1`` of ``group_size`` --
    so each member writes a disjoint layer range into the shared pool and the
    per-rank transfer volume is ``1/group_size`` of a full copy, the same shape
    as the L3 -> L1 TP shard. ``None`` means the pool is not shared and every
    rank needs a full copy.

    Shards are disjoint and their union covers every layer by construction of
    :func:`pd_layer_shard_range`; a shard is empty when the stage has fewer
    layers than the group has ranks.
    """
    state = get_share_state(kind)
    if not state["enabled"]:
        return None
    group_size = int(state["group_size"])
    if group_size <= 0:
        raise SharedKvPoolError(
            f"PD {kind} sharding needs a share group, got group_size={group_size}"
        )
    return (int(state["intra_group_rank"]) + 1, group_size)


def pd_kv_shard_spec() -> Optional[Tuple[int, int]]:
    """PD KV shard of this rank (``None`` when the KV pool is private)."""
    return pd_shard_spec(POOL_KIND_KV)


def pd_indexer_shard_spec() -> Optional[Tuple[int, int]]:
    """PD index-K/state shard of this rank (``None`` when index-K is private).

    Returns ``None`` under PRIVATE index-K sharding
    (``SGLANG_KUNPENG_INDEXER_SLICE_GROUP``): there the transfer is split by
    PAGE OWNER -- the decode side maps its destination pages to the local shard
    and leaves ``-1`` for foreign pages -- so a layer shard on top of it would
    drop pages nobody transfers. Indexer sharing and sharding are mutually
    exclusive, so ``pd_shard_spec`` is already ``None``; this makes the
    invariant explicit instead of relying on that.
    """
    # Imported lazily: index_k_shard imports this module at import time.
    from sglang.srt.hardware_backend.cpu_kunpeng.index_k_shard import (
        get_slice_group,
    )

    if get_slice_group() > 0:
        return None
    return pd_shard_spec(POOL_KIND_INDEXER)


def pd_layer_shard_range(
    n_layers: int, shard_id: int, shard_count: int
) -> Tuple[int, int]:
    """Half-open ``[lo, hi)`` layer range owned by one PD KV shard.

    Pure function of the post-PP-mapping layer list length, so the caller
    slices the *position* in ``layers_params`` rather than absolute layer ids.
    Integer division on both bounds guarantees the shards are disjoint and
    their union is exactly ``[0, n_layers)``; a shard may legitimately be empty
    when ``n_layers < shard_count``.
    """
    if shard_count < 1 or not (1 <= shard_id <= shard_count):
        raise SharedKvPoolError(f"invalid PD KV shard {shard_id}/{shard_count}")
    if n_layers < 0:
        raise SharedKvPoolError(f"invalid layer count {n_layers}")
    return (
        n_layers * (shard_id - 1) // shard_count,
        n_layers * shard_id // shard_count,
    )


class SharedKvRequest:
    """Everything needed to open one segment, resolved once per rank.

    Built by :func:`shared_pool_requests` from the ``ModelRunner`` before the
    pools are constructed, consumed by :func:`open_shared_kv_storage` while a
    pool builds its buffers.
    """

    __slots__ = (
        "model_runner",
        "kind",
        "role",
        "group_size",
        "group_base",
        "intra_group_rank",
        "dp_rank",
        "pp_rank",
        "pp_size",
        "start_layer",
        "numa_node",
        "instance_key",
    )

    def __init__(
        self,
        model_runner: Any,
        kind: str,
        role: str,
        group_size: int,
        group_base: int,
        intra_group_rank: int,
        dp_rank: int,
        pp_rank: int,
        pp_size: int,
        start_layer: int,
        numa_node: int,
        instance_key: str,
    ) -> None:
        self.model_runner = model_runner
        self.kind = kind
        self.role = role
        self.group_size = int(group_size)
        self.group_base = int(group_base)
        self.intra_group_rank = int(intra_group_rank)
        self.dp_rank = int(dp_rank)
        self.pp_rank = int(pp_rank)
        self.pp_size = int(pp_size)
        self.start_layer = int(start_layer)
        self.numa_node = int(numa_node)
        self.instance_key = instance_key

    @property
    def is_leader(self) -> bool:
        return self.intra_group_rank == 0

    def __repr__(self) -> str:
        return (
            "SharedKvRequest("
            f"kind={self.kind}, role={self.role}, group={self.group_size}, "
            f"base={self.group_base}, intra={self.intra_group_rank}, "
            f"dp_rank={self.dp_rank}, pp_rank={self.pp_rank}, "
            f"pp_size={self.pp_size}, start_layer={self.start_layer}, "
            f"numa_node={self.numa_node}, instance={self.instance_key})"
        )


class SharedPoolRequests:
    """The per-kind requests of ONE process (either or both may be ``None``)."""

    __slots__ = ("kv", "indexer")

    def __init__(
        self, kv: Optional[SharedKvRequest], indexer: Optional[SharedKvRequest]
    ) -> None:
        self.kv = kv
        self.indexer = indexer

    @property
    def any(self) -> bool:
        return self.kv is not None or self.indexer is not None

    def __repr__(self) -> str:
        return f"SharedPoolRequests(kv={self.kv}, indexer={self.indexer})"


class KvShareLayout:
    """Byte layout of ONE segment, derived from the pool geometry.

    A segment holds exactly ONE kind: the main KV buffers (``kind="kv"``) or
    the DSA index-K buffers (``kind="indexer"``). The two kinds are separate
    segments with independent groups, so the size of each depends only on its
    own geometry.

    Everything here is a pure function of the (shared) pool geometry, so the
    leader and the followers compute the same layout and the header check is an
    exact comparison. The size does NOT depend on ``group_size``: the segment is
    exactly what one rank used to allocate privately.
    """

    def __init__(
        self,
        pool: Any,
        group_size: int,
        group_base: int,
        dp_rank: int,
        instance_key: str,
        pp_rank: int = 0,
        pp_size: int = 1,
        start_layer: int = 0,
        role: str = POOL_ROLE_TARGET,
        kind: str = POOL_KIND_KV,
    ) -> None:
        self.kind = kind
        self.role = role
        self.group_size = int(group_size)
        self.group_base = int(group_base)
        self.dp_rank = int(dp_rank)
        self.instance_key = instance_key
        self.pp_rank = int(pp_rank)
        self.pp_size = int(pp_size)
        self.start_layer = int(start_layer)
        self.layout_version = _LAYOUT_VERSION

        self.num_slots = int(pool.size) + int(pool.page_size)
        self.page_size = int(pool.page_size)
        self.layer_num = int(pool.layer_num)
        self.kv_cache_dim = int(pool.kv_cache_dim)
        self.store_dtype = pool.store_dtype
        self.store_dtype_code = _dtype_to_code(self.store_dtype)
        if self.store_dtype_code == 0:
            raise SharedKvPoolError(
                f"unsupported KV dtype {self.store_dtype} for the shared pool"
            )
        self.index_head_dim = int(pool.index_head_dim)
        self.index_k_dtype = pool.index_k_dtype
        self.index_k_dtype_code = _dtype_to_code(self.index_k_dtype)
        if self.index_k_dtype_code == 0:
            raise SharedKvPoolError(
                f"unsupported index-K dtype {self.index_k_dtype} for the "
                "shared pool"
            )
        # FP8 (e4m3) index-K storage: the codes region is followed by a
        # per-token ue8m0 scale-byte region (1 B/token). The flag lives in
        # the header via index_k_scale_bytes > 0, so a share group with
        # mixed SGLANG_KUNPENG_INDEXER_K_FP8 settings (or mixed fp32/ue8m0
        # scale layouts) fails the header check loudly instead of silently
        # misinterpreting the bytes.
        self.index_k_is_fp8 = bool(getattr(pool, "index_k_is_fp8", False))
        if self.index_k_is_fp8:
            self.index_k_scale_dtype = pool.index_k_scale_dtype
        self.skip_topk_layers: List[bool] = [bool(s) for s in pool.skip_topk_layers]
        if len(self.skip_topk_layers) != self.layer_num:
            raise SharedKvPoolError(
                f"skip_topk_layers length {len(self.skip_topk_layers)} != "
                f"layer_num {self.layer_num}"
            )
        self.num_full_layers = sum(1 for s in self.skip_topk_layers if not s)
        self.device = pool.device

        self.kv_layer_stride = (
            self.num_slots * self.kv_cache_dim * self.store_dtype.itemsize
        )
        self.index_layer_stride = (
            self.num_slots * self.index_head_dim * self.index_k_dtype.itemsize
        )
        # A segment carries ONE kind only; the other byte count stays 0 so the
        # header keeps one fixed format for both kinds.
        self.kv_buffer_bytes = (
            self.layer_num * self.kv_layer_stride if kind == POOL_KIND_KV else 0
        )
        self.index_k_bytes = (
            self.num_full_layers * self.index_layer_stride
            if kind == POOL_KIND_INDEXER
            else 0
        )
        self.index_k_scale_bytes = (
            self.num_full_layers
            * self.num_slots
            * self.index_k_scale_dtype.itemsize
            if (kind == POOL_KIND_INDEXER and self.index_k_is_fp8)
            else 0
        )

        #: Bytes added per token slot of THIS kind (one page slot is used as
        #: scratch/padding, hence ``max_total_num_tokens == num_slots -
        #: page_size``). Used to turn a free-memory figure back into a
        #: ``--max-total-tokens`` hint for this segment.
        self.per_slot_bytes = (
            self.layer_num * self.kv_cache_dim * self.store_dtype.itemsize
            if kind == POOL_KIND_KV
            else self.num_full_layers
            * self.index_head_dim
            * self.index_k_dtype.itemsize
            + (
                self.num_full_layers * self.index_k_scale_dtype.itemsize
                if self.index_k_is_fp8
                else 0
            )
        )
        self.max_total_tokens = self.num_slots - self.page_size

        self.kv_offset = _HEADER_SIZE
        self.index_k_offset = _align_up(self.kv_offset + self.kv_buffer_bytes)
        self.index_k_scale_offset = _align_up(
            self.index_k_offset + self.index_k_bytes
        )
        self.total_bytes = _align_up(
            self.index_k_scale_offset + self.index_k_scale_bytes
        )

        # ``sgkv`` / ``sgix`` keeps a stale segment of the other kind (or of the
        # old single-segment layout) from ever being attached.
        prefix = "sgkv" if kind == POOL_KIND_KV else "sgix"
        self.name = (
            f"{prefix}{self.group_size}_{instance_key}"
            f"_p{self.pp_rank}_{self.dp_rank}_{self.group_base}_{self.role}"
            f"_v{self.layout_version}"
        )

    def header_fields(self, numa_node: int) -> Dict[str, Any]:
        return {
            "magic": _MAGIC,
            "version": _HEADER_VERSION,
            "header_size": _HEADER_SIZE,
            "group_size": self.group_size,
            "group_base": self.group_base,
            "dp_rank": self.dp_rank,
            "pp_rank": self.pp_rank,
            "pp_size": self.pp_size,
            "start_layer": self.start_layer,
            "layout_version": self.layout_version,
            "total_bytes": self.total_bytes,
            "kv_buffer_bytes": self.kv_buffer_bytes,
            "index_k_bytes": self.index_k_bytes,
            "index_k_scale_bytes": self.index_k_scale_bytes,
            "num_slots": self.num_slots,
            "page_size": self.page_size,
            "layer_num": self.layer_num,
            "kv_cache_dim": self.kv_cache_dim,
            "index_head_dim": self.index_head_dim,
            "num_full_layers": self.num_full_layers,
            "store_dtype_code": self.store_dtype_code,
            "index_k_dtype_code": self.index_k_dtype_code,
            "numa_node": int(numa_node),
        }

    def __repr__(self) -> str:
        return (
            "KvShareLayout("
            f"name={self.name}, role={self.role}, total_bytes={self.total_bytes}, "
            f"kv_bytes={self.kv_buffer_bytes}, index_k_bytes={self.index_k_bytes}, "
            f"num_slots={self.num_slots}, layers={self.layer_num}, "
            f"full_layers={self.num_full_layers})"
        )


class SharedKvStorage:
    """The segment plus the tensors that alias it, for one rank.

    ``kv_views`` / ``index_k_views`` are installed into the pool in place of the
    private ``torch.zeros`` buffers. The segment is kept alive in
    ``_LIVE_SEGMENTS`` for the whole process.
    """

    __slots__ = (
        "layout",
        "shm",
        "kv_views",
        "index_k_views",
        "index_k_scale_views",
        "is_leader",
        "group_size",
        "group_base",
        "intra_group_rank",
        "dp_rank",
        "numa_node",
    )

    def __init__(
        self,
        layout: KvShareLayout,
        shm: shared_memory.SharedMemory,
        kv_views: List[torch.Tensor],
        index_k_views: List[Optional[torch.Tensor]],
        is_leader: bool,
        group_size: int,
        group_base: int,
        intra_group_rank: int,
        dp_rank: int,
        numa_node: int,
        index_k_scale_views: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> None:
        self.layout = layout
        self.shm = shm
        self.kv_views = kv_views
        self.index_k_views = index_k_views
        self.index_k_scale_views = (
            index_k_scale_views
            if index_k_scale_views is not None
            else [None] * len(index_k_views)
        )
        self.is_leader = is_leader
        self.group_size = group_size
        self.group_base = group_base
        self.intra_group_rank = intra_group_rank
        self.dp_rank = dp_rank
        self.numa_node = numa_node


# ---------------------------------------------------------------------------
# Entry points used by the model runner / the pool
# ---------------------------------------------------------------------------


def pool_role(model_runner: Any) -> str:
    """``"draft"`` for the MTP / speculative draft worker, else ``"target"``."""
    return (
        POOL_ROLE_DRAFT
        if bool(getattr(model_runner, "is_draft_worker", False))
        else POOL_ROLE_TARGET
    )


def _env_name(kind: str) -> str:
    return (
        "SGLANG_KUNPENG_INDEXER_SHARE_GROUP"
        if kind == POOL_KIND_INDEXER
        else "SGLANG_KUNPENG_KV_SHARE_GROUP"
    )


def _build_request(
    model_runner: Any, kind: str
) -> Optional[SharedKvRequest]:
    """Resolve ONE kind's request, or ``None`` when that switch is off."""
    group_size = get_share_group(kind)
    if group_size == KV_SHARE_GROUP_DISABLED:
        return None
    if group_size not in KV_SHARE_GROUP_CHOICES:
        raise SharedKvPoolError(
            f"{_env_name(kind)}={group_size} is not supported; "
            f"valid values are 0, 1 (no sharing) and {list(KV_SHARE_GROUP_CHOICES)}"
        )
    role = pool_role(model_runner)
    key = (kind, role)
    if key in _OPENED_ROLES:
        raise SharedKvPoolError(
            f"the {role} {kind} pool is already shared in this process "
            f"(segment {_OPENED_ROLES[key]}); a second pool with the same "
            "kind and role would need the same segment"
        )

    tp_rank = int(getattr(model_runner, "tp_rank", 0))
    group_base = (tp_rank // group_size) * group_size
    intra_group_rank = tp_rank - group_base
    ok, reasons = validate_share_preconditions(model_runner, group_size)
    if not ok:
        raise SharedKvPoolError(
            "%s=%d preconditions failed "
            "(tp_rank=%s tp_size=%s dp_rank=%s pp_rank=%s pp_size=%s "
            "start_layer=%s attn_tp_size=%s): %s"
            % (
                _env_name(kind),
                group_size,
                tp_rank,
                getattr(model_runner, "tp_size", 0),
                _resolve_dp_rank(model_runner),
                getattr(model_runner, "pp_rank", 0),
                getattr(model_runner, "pp_size", 1),
                getattr(model_runner, "start_layer", 0),
                _resolve_attn_tp_size(model_runner),
                ", ".join(reasons),
            )
        )

    # Only the leader allocates; the node is resolved on the leader. Followers
    # learn the leader's node from the header.
    numa_node = -1
    if intra_group_rank == 0:
        numa_node = resolve_leader_numa_node()

    return SharedKvRequest(
        model_runner=model_runner,
        kind=kind,
        role=role,
        group_size=group_size,
        group_base=group_base,
        intra_group_rank=intra_group_rank,
        dp_rank=_resolve_dp_rank(model_runner),
        pp_rank=int(getattr(model_runner, "pp_rank", 0)),
        pp_size=int(getattr(model_runner, "pp_size", 1)),
        start_layer=int(getattr(model_runner, "start_layer", 0)),
        numa_node=numa_node,
        instance_key=_instance_key(),
    )


def shared_pool_requests(model_runner: Any) -> Optional[SharedPoolRequests]:
    """Requests of every enabled kind, or ``None`` when both switches are off.

    Called from ``_init_pools`` before the 920F pool is constructed. The two
    switches are independent: either kind alone is enough to enter this path,
    and the other kind then keeps its per-rank allocation.

    The process can hold FOUR pools -- the KV and index-K pools of the target
    model and of the MTP / draft model. They have different geometry (different
    layer ranges), so each gets its OWN segment: ``kind`` and ``role`` are both
    part of the segment name and of the process state. Opening the same
    (kind, role) twice is a bug and is rejected.
    """
    requests = SharedPoolRequests(
        kv=_build_request(model_runner, POOL_KIND_KV),
        indexer=_build_request(model_runner, POOL_KIND_INDEXER),
    )
    if not requests.any:
        return None
    return requests


def open_shared_kv_storage(
    request: Optional[SharedKvRequest], pool_geometry: Any
) -> SharedKvStorage:
    """Create (leader) or attach to (follower) the segment of ``request.kind``.

    Called from ``KunpengNSATokenToKVPool`` INSTEAD of allocating the rank's
    private ``torch.zeros`` buffers for that kind, so with the switch on the
    process never holds a private pool of that kind at all. The other kind is
    unaffected (it has its own switch and its own segment).

    ``pool_geometry`` is the pool being constructed; only geometry attributes
    are read from it (``size`` / ``page_size`` / ``layer_num`` / ``kv_cache_dim``
    / ``store_dtype`` / ``index_head_dim`` / ``index_k_dtype`` /
    ``skip_topk_layers`` / ``device``).

    Every failure raises :class:`SharedKvPoolError`; nothing is ever silently
    downgraded to a per-rank pool.
    """
    if request is None:
        raise SharedKvPoolError("open_shared_kv_storage() called without a request")
    kind = request.kind
    role = request.role
    key = (kind, role)
    if key in _OPENED_ROLES:
        raise SharedKvPoolError(
            f"the {role} {kind} pool is already open in this process "
            f"(segment {_OPENED_ROLES[key]}); a pool has one segment per "
            "kind and role"
        )

    model_runner = request.model_runner
    ok, reasons = validate_share_preconditions(model_runner, request.group_size)

    if not ok:
        raise SharedKvPoolError(
            "preconditions failed at pool creation: " + ", ".join(reasons)
        )

    server_args = getattr(model_runner, "server_args", None)
    if server_args is not None and getattr(server_args, "enable_memory_saver", False):
        raise SharedKvPoolError(
            f"{_env_name(kind)} cannot be combined with --enable-memory-saver: "
            "the shm segment is not reclaimable per rank"
        )

    layout = KvShareLayout(
        pool_geometry,
        request.group_size,
        request.group_base,
        request.dp_rank,
        request.instance_key,
        pp_rank=request.pp_rank,
        pp_size=request.pp_size,
        start_layer=request.start_layer,
        role=role,
        kind=kind,
    )

    is_leader = request.is_leader
    created = False
    shm: Optional[shared_memory.SharedMemory] = None

    if is_leader:
        nodes = resolve_group_nodes(request.numa_node, request.group_size)
        # Return freed-but-resident glibc arena pages before the capacity check
        # and the placement below: a rank that just loaded weights still holds
        # GBs that neither MemFree nor MemAvailable account for, and the
        # trailing small segments (draft) otherwise spill onto the neighbouring
        # group's nodes and fail the placement verification.
        from sglang.srt.utils import trim_cpu_heap

        trim_cpu_heap()
        _check_capacity(layout, nodes)
        created = True
        shm = _create_segment(layout)
        _CREATED_SEGMENTS.append(shm)
        _LIVE_SEGMENTS.append(shm)
        try:
            pages = _place_on_group_nodes(shm, layout, nodes)
            _publish_header(shm, layout, request.numa_node)
        except BaseException:
            _release_segment(shm, created=True)
            raise
        numa_node = request.numa_node
        _log_rank(
            model_runner, request, layout, kind, role, True, numa_node, nodes, pages
        )
    else:
        shm = _attach_segment(layout)
        _LIVE_SEGMENTS.append(shm)
        numa_node = _read_header(shm)["numa_node"]
        nodes = resolve_group_nodes(numa_node, request.group_size)
        # rank <-> node is 1:1: this rank must own nodes[intra].
        own_node = _assert_own_node(
            nodes[request.intra_group_rank], request.intra_group_rank
        )
        _log_rank(
            model_runner,
            request,
            layout,
            kind,
            role,
            False,
            numa_node if own_node is None else own_node,
            nodes,
            # A follower has not faulted the pages itself, so this is usually
            # empty; it is still worth a try for the ranks that did touch some.
            _numa_maps_pages(shm.name) or None,
        )

    try:
        kv_views, index_views, index_scale_views = _build_shared_views(shm, layout)
    except BaseException:
        _release_segment(shm, created=created)
        raise

    state = _STATES.setdefault(kind, {})
    state.update(
        {
            "enabled": True,
            "initialized": True,
            "is_leader": is_leader,
            "group_size": request.group_size,
            "group_base": request.group_base,
            "intra_group_rank": request.intra_group_rank,
            "numa_node": int(numa_node),
            "numa_nodes": list(nodes),
        }
    )
    state["segment_bytes"] = int(state.get("segment_bytes", 0)) + layout.total_bytes
    _OPENED_ROLES[key] = layout.name

    return SharedKvStorage(
        layout=layout,
        shm=shm,
        kv_views=kv_views,
        index_k_views=index_views,
        is_leader=is_leader,
        group_size=request.group_size,
        group_base=request.group_base,
        intra_group_rank=request.intra_group_rank,
        dp_rank=request.dp_rank,
        numa_node=int(numa_node),
        index_k_scale_views=index_scale_views,
    )


# ---------------------------------------------------------------------------
# Preconditions
# ---------------------------------------------------------------------------


def validate_share_preconditions(
    model_runner: Any, group_size: int = 0
) -> Tuple[bool, List[str]]:
    """Legality checks; a non-empty ``reasons`` list is always fatal.

    The caller raises :class:`SharedKvPoolError`; there is no baseline fallback.
    PP (``PP_SIZE > 1``) is allowed as long as the whole group stays inside one
    PP stage; the definitive cross-process guarantee is the header, since a
    process can only observe its own ``pp_rank``.
    """
    reasons: List[str] = []
    if group_size <= 0:
        group_size = get_kv_share_group()

    tp_rank = int(getattr(model_runner, "tp_rank", 0))
    tp_size = int(getattr(model_runner, "tp_size", 0))
    pp_rank = int(getattr(model_runner, "pp_rank", 0))
    pp_size = int(getattr(model_runner, "pp_size", 1))
    start_layer = int(getattr(model_runner, "start_layer", 0))
    attn_tp_size = _resolve_attn_tp_size(model_runner)
    group_base = (tp_rank // group_size) * group_size if group_size > 0 else 0

    def _ctx() -> str:
        return (
            f"[pp_rank={pp_rank},pp_size={pp_size},start_layer={start_layer},"
            f"group_base={group_base},tp_rank={tp_rank},tp_size={tp_size},"
            f"attn_tp_size={attn_tp_size},group_size={group_size}]"
        )

    if group_size not in KV_SHARE_GROUP_CHOICES:
        reasons.append(f"group_size({group_size})_not_supported {_ctx()}")
    if not _is_920f_host():
        reasons.append("not_cpu_920f " + _ctx())
    if attn_tp_size <= 0 or attn_tp_size % group_size != 0:
        reasons.append(
            f"attn_tp_size({attn_tp_size})_mod_group_size({group_size})_ne_0 "
            + _ctx()
        )
    if attn_tp_size > 0 and (
        group_base // attn_tp_size
        != (group_base + group_size - 1) // attn_tp_size
    ):
        # The whole group must belong to the SAME attn-TP group, otherwise its
        # KV contents are fundamentally different.
        reasons.append("group_crosses_attn_tp_boundary " + _ctx())
    if tp_size > 0 and tp_size % group_size != 0:
        reasons.append("group_crosses_tp_boundary " + _ctx())

    stage_span = _resolve_pp_stage_span(pp_size, tp_size)
    if stage_span is not None and stage_span % group_size != 0:
        reasons.append(
            f"group_crosses_pp_stage:stage_span({stage_span})"
            f"%group_size({group_size})!=0 " + _ctx()
        )

    return (not reasons), reasons


def _resolve_pp_stage_span(pp_size: int, tp_size: int) -> Optional[int]:
    """Ranks per PP stage, or ``None`` when PP is off / not applicable."""
    if pp_size <= 1:
        return None
    layout = os.environ.get("SGLANG_KUNPENG_PP_LAYOUT", "").strip().lower()
    local_world = os.environ.get("LOCAL_WORLD_SIZE", "").strip()
    if layout in ("1", "interleave") and local_world.isdigit():
        world = int(local_world)
        if world > 0 and world % pp_size == 0:
            return world // pp_size
    return tp_size


def _resolve_attn_tp_size(model_runner: Any) -> int:
    try:
        from sglang.srt.layers.dp_attention import get_attention_tp_size

        return int(get_attention_tp_size())
    except Exception:
        pass
    tp_size = int(getattr(model_runner, "tp_size", 0) or 0)
    dp_size = int(getattr(model_runner, "dp_size", 1) or 1)
    if tp_size <= 0:
        return 0
    return max(1, tp_size // max(1, dp_size))


def _resolve_dp_rank(model_runner: Any) -> int:
    try:
        from sglang.srt.layers.dp_attention import get_attention_dp_rank

        return int(get_attention_dp_rank())
    except Exception:
        return int(getattr(model_runner, "dp_rank", 0) or 0)


def _is_920f_host() -> bool:
    try:
        from sglang.srt.utils.common import is_cpu_920f

        return bool(is_cpu_920f())
    except Exception:
        return False


#: Fraction of the group's free memory the shared pool may occupy. The rest is
#: left for activations, page cache and fragmentation.
_POOL_BUDGET_SAFETY = 0.95


def group_pool_budget_bytes(model_runner: Any) -> Optional[int]:
    """Bytes this group's shared KV pool may use, or ``None`` when KV is private.

    Called from ``_profile_available_bytes`` to REPLACE the per-rank profiled
    value: one segment serves the whole group, so the ceiling is the free
    memory of the group's own NUMA nodes, not what a single rank could take.
    Without this, ``--max-total-tokens`` is silently clamped to the per-rank
    figure and the sharing gain never materializes.

    Deliberately keyed on the KV switch only: it sizes ``--max-total-tokens``,
    which is bounded by the KV pool. When only the index-K pool is shared, the
    private KV pools still each fit into one rank's memory, so the per-rank
    figure is the right ceiling.

    Every failure raises: a silently smaller pool would look like a config
    problem instead of the bug it is.
    """
    group_size = get_kv_share_group()
    if group_size == KV_SHARE_GROUP_DISABLED:
        return None
    if group_size not in KV_SHARE_GROUP_CHOICES:
        raise SharedKvPoolError(
            f"SGLANG_KUNPENG_KV_SHARE_GROUP={group_size} is not supported; "
            f"valid values are 0, 1 (no sharing) and {list(KV_SHARE_GROUP_CHOICES)}"
        )
    if not _is_920f_host():
        return None

    tp_rank = int(getattr(model_runner, "tp_rank", 0))
    intra_group_rank = tp_rank - (tp_rank // group_size) * group_size
    # ``resolve_leader_numa_node`` is really "the NUMA node of THIS process";
    # rank <-> node is 1:1, so the leader of the group sits ``intra`` nodes
    # below us.
    own_node = resolve_leader_numa_node()
    leader_node = own_node - intra_group_rank
    if leader_node < 0:
        raise SharedKvPoolError(
            f"tp_rank={tp_rank} resolves its NUMA node to {own_node}, but a "
            f"group of {group_size} ranks would start at node {leader_node}; "
            "rank and NUMA node must be 1:1"
        )
    nodes = resolve_group_nodes(leader_node, group_size)
    values = [_node_available_bytes(node) for node in nodes]
    missing = [node for node, value in zip(nodes, values) if value is None]
    if missing:
        raise SharedKvPoolError(
            f"cannot read the memory of NUMA nodes {missing}; refusing to "
            "guess the shared KV pool budget"
        )
    return int(sum(values) * _POOL_BUDGET_SAFETY)


def _instance_key() -> str:
    """Identifier of THIS run; isolates co-located instances on one host."""
    raw = "_".join(
        part
        for part in (
            os.environ.get("MASTER_PORT", ""),
            os.environ.get("LOG_DATE", ""),
            os.environ.get("LOG_TIME", ""),
        )
        if part
    )
    if not raw:
        raw = f"ppid{os.getppid()}"
    key = re.sub(r"[^0-9A-Za-z]", "", raw)[:32]
    return key or "0"


# ---------------------------------------------------------------------------
# NUMA: resolve the leader's node, bind, place and verify
# ---------------------------------------------------------------------------


def resolve_leader_numa_node() -> int:
    """NUMA node the leader allocates on: the one its CPUs are bound to.

    Rank and NUMA node are 1:1 on 920F, so the process' CPU affinity is the
    single source of truth -- there is deliberately no env override, so a
    misconfiguration cannot silently place the segment on somebody else's node.
    The affinity must resolve to exactly ONE node; an unbound / multi-node
    process is an error rather than "pick some node".
    """
    try:
        from sglang.srt.utils.numa_utils import get_current_numa_node

        node = get_current_numa_node()
    except Exception as exc:
        raise SharedKvPoolError(
            "cannot import the NUMA helpers (numa_utils); the shared KV pool "
            f"needs libnuma to place pages: {exc}"
        ) from exc
    if node is None:
        raise SharedKvPoolError(
            "cannot determine a single NUMA node for this rank (libnuma "
            "unavailable, or the CPU affinity spans several nodes). Launch the "
            "rank pinned to its node (numactl --cpunodebind=N --membind=N)"
        )
    return node


def _check_capacity(layout: KvShareLayout, nodes: List[int]) -> None:
    """Fail before touching memory: the group's nodes and /dev/shm must fit.

    The check runs against AVAILABLE memory (free + reclaimable page cache):
    the model weights are page-cache resident, so judging on ``MemFree`` alone
    would reject pools that the kernel can actually satisfy by dropping clean
    file pages. tmpfs pages are excluded from "available" -- they are ours and
    cannot be reclaimed.
    """
    logger.info(
        "[kv-share] NUMA memory free+reclaimable: %s | group available=%s | "
        "host available=%s | segment needs=%s for %d tokens (%s/token)",
        _numa_memory_summary(nodes),
        _gib(_sum_available(nodes)),
        _gib(_host_available_bytes()),
        _gib(layout.total_bytes),
        layout.max_total_tokens,
        _kib(layout.per_slot_bytes),
    )
    avails = [(node, _node_available_bytes(node)) for node in nodes]
    if all(value is not None for _, value in avails):
        total_available = sum(value for _, value in avails)
        if layout.total_bytes > total_available:
            detail = ", ".join(
                f"node{node}={_gib(value)}" for node, value in avails
            )
            raise SharedKvPoolError(
                f"the shared KV segment needs {_gib(layout.total_bytes)} for "
                f"--max-total-tokens={layout.max_total_tokens} "
                f"({_kib(layout.per_slot_bytes)}/token), but NUMA nodes "
                f"{_node_span(nodes)} of this group have only "
                f"{_gib(total_available)} free+reclaimable ({detail})."
                f"{_suggest_max_tokens(layout, total_available)}"
                " Restart with SGLANG_KUNPENG_KV_SHARE_GROUP=0 to use "
                "per-rank pools."
            )
    shm_free = _dev_shm_free_bytes()
    if shm_free is not None and layout.total_bytes > shm_free:
        raise SharedKvPoolError(
            f"the shared KV segment needs {_gib(layout.total_bytes)} for "
            f"--max-total-tokens={layout.max_total_tokens}, but /dev/shm has "
            f"only {_gib(shm_free)} free."
            f"{_suggest_max_tokens(layout, shm_free)}"
            " Remove leaked sgkv* segments, or remount /dev/shm larger."
        )


def _node_free_bytes(node: int) -> Optional[int]:
    try:
        from sglang.srt.utils.numa_utils import get_node_free_bytes

        return get_node_free_bytes(node)
    except Exception:
        return None


def _gib(value: Optional[int]) -> str:
    return "?" if value is None else f"{value / 2**30:.1f}GiB"


def _kib(value: int) -> str:
    return f"{value / 1024:.1f}KiB"


def _node_span(nodes: List[int]) -> str:
    """``0-3`` for a contiguous range, else ``0,2,5``."""
    if len(nodes) > 1 and nodes == list(range(nodes[0], nodes[0] + len(nodes))):
        return f"{nodes[0]}-{nodes[-1]}"
    return ",".join(str(node) for node in nodes)


def _suggest_max_tokens(
    layout: "KvShareLayout", free_bytes: Optional[int]
) -> str:
    """Turn a free-memory figure into an actionable ``--max-total-tokens`` hint.

    The user picks ``--max-total-tokens`` by hand, so a bare GiB number means
    they have to divide by the per-token cost themselves. Round down to a
    multiple of ``page_size`` because the pool asserts page alignment.
    """
    if not free_bytes or layout.per_slot_bytes <= 0:
        return ""
    slots = int(free_bytes) // layout.per_slot_bytes
    if slots <= layout.page_size:
        return " Not even a single token fits there."
    tokens = (slots - layout.page_size) // layout.page_size * layout.page_size
    return (
        f" At most {tokens} tokens fit there; set --max-total-tokens to "
        f"<= {tokens} (page_size={layout.page_size})."
    )


def _node_available_bytes(node: int) -> Optional[int]:
    try:
        from sglang.srt.utils.numa_utils import get_node_available_bytes

        return get_node_available_bytes(node)
    except Exception:
        return None


def _sum_available(nodes: List[int]) -> Optional[int]:
    """Free + reclaimable memory of ``nodes``; ``None`` if unreadable."""
    values = [_node_available_bytes(node) for node in nodes]
    if any(value is None for value in values):
        return None
    return sum(values)


def _numa_memory_summary(nodes: List[int]) -> str:
    """``node0=10.4+5.2GiB`` -- free plus reclaimable page cache per node."""
    parts = []
    for node in nodes:
        free = _node_free_bytes(node)
        available = _node_available_bytes(node)
        if free is None or available is None:
            parts.append(f"node{node}=?")
        else:
            parts.append(
                f"node{node}={free / 2**30:.1f}+"
                f"{max(0, available - free) / 2**30:.1f}GiB"
            )
    return ", ".join(parts)


def _host_available_bytes() -> Optional[int]:
    """``MemAvailable`` of the whole host (all nodes), from /proc/meminfo."""
    try:
        with open("/proc/meminfo", "r") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def resolve_group_nodes(leader_node: int, group_size: int) -> List[int]:
    """NUMA nodes of a share group: ``leader_node .. leader_node + group - 1``.

    Rank and NUMA node are 1:1 on 920F and the leader is the LOWEST rank of the
    group, so the group's nodes are contiguous from the leader's node:
    rank0/group=4 -> nodes 0-3, group=16 -> nodes 0-15. Every rank verifies that
    its own affinity node is the expected one (see ``_assert_own_node``), so a
    launch that binds ranks differently fails loudly instead of placing pages
    on the wrong nodes.
    """
    if leader_node < 0:
        raise SharedKvPoolError(f"invalid NUMA node {leader_node}")
    nodes = [int(leader_node) + i for i in range(int(group_size))]
    max_node = _max_node()
    if max_node is not None and nodes[-1] > max_node:
        raise SharedKvPoolError(
            f"group_size={group_size} starting at NUMA node {leader_node} needs "
            f"nodes up to {nodes[-1]}, but this host has only {max_node + 1}"
        )
    return nodes


def _max_node() -> Optional[int]:
    try:
        from sglang.srt.utils.numa_utils import get_max_numa_node

        return get_max_numa_node()
    except Exception:
        return None


def _assert_own_node(expected: int, intra_group_rank: int) -> Optional[int]:
    """This rank must run on ``expected`` (rank <-> node is 1:1).

    Returns the node read from the CPU affinity, so callers can log it.
    """
    try:
        from sglang.srt.utils.numa_utils import get_current_numa_node

        own = get_current_numa_node()
    except Exception:
        own = None
    if own is None:
        logger.warning(
            "[kv-share] rank intra=%d: cannot read its own NUMA node; cannot "
            "verify it is node %d",
            intra_group_rank,
            expected,
        )
        return None
    if own != expected:
        raise SharedKvPoolError(
            f"rank intra={intra_group_rank} runs on NUMA node {own} but the "
            f"group expects node {expected}; rank and NUMA node must be 1:1 "
            "with the leader owning the lowest node"
        )
    return own


def _log_rank(
    model_runner: Any,
    request: "SharedKvRequest",
    layout: KvShareLayout,
    kind: str,
    role: str,
    is_leader: bool,
    numa_node: int,
    nodes: List[int],
    pages: Optional[Dict[int, int]] = None,
) -> None:
    """One line per rank, so a 16-rank launch can be read rank by rank."""
    logger.info(
        "[kv-share] rank=%s intra=%d node=%d kind=%s role=%s %s: %s %s "
        "(%.2f GiB, %d layers/%d with %s, %d tokens, group nodes %s%s)",
        getattr(model_runner, "tp_rank", "?"),
        request.intra_group_rank,
        numa_node,
        kind,
        role,
        "leader" if is_leader else "follower",
        "created" if is_leader else "attached",
        layout.name,
        layout.total_bytes / 2**30,
        layout.layer_num,
        layout.num_full_layers,
        "index-K" if kind == POOL_KIND_INDEXER else "KV",
        layout.max_total_tokens,
        nodes,
        (
            ", pages per node "
            f"{ {n: c for n, c in sorted(pages.items())} }"
            if pages is not None
            else ""
        ),
    )


def _place_on_group_nodes(
    shm: shared_memory.SharedMemory, layout: KvShareLayout, nodes: List[int]
) -> None:
    """Interleave every page over the group's nodes, fault them, restore.

    ``MPOL_INTERLEAVE`` over the group's node set: each page is placed
    round-robin, so every rank of the group reads ~1/group of the segment
    locally. The policy applies at fault time, which is why the leader
    pre-faults the whole segment before publishing ``ready``.
    """
    try:
        from sglang.srt.utils.numa_utils import (
            set_interleave_memory_policy_for_nodes,
            set_local_memory_policy,
        )
    except Exception as exc:
        raise SharedKvPoolError(f"cannot import the NUMA helpers: {exc}") from exc

    if not set_interleave_memory_policy_for_nodes(nodes):
        raise SharedKvPoolError(
            f"numa_set_interleave_mask(nodes={nodes}) failed; cannot spread the "
            "shared KV pages over the group's NUMA nodes"
        )
    started = time.monotonic()
    try:
        _prefault_region(shm, layout.total_bytes)
    finally:
        # Back to first-touch for everything this thread allocates later.
        set_local_memory_policy()
    elapsed = time.monotonic() - started
    pages = _verify_placement(shm, layout, nodes)
    logger.info(
        "[kv-share] prefaulted %.2f GiB in %.1fs over nodes %s",
        layout.total_bytes / 2**30,
        elapsed,
        nodes,
    )
    return pages


def _prefault_region(shm: shared_memory.SharedMemory, total_bytes: int) -> None:
    """Write every page so it is allocated now, under the current policy."""
    addr = ctypes.addressof(ctypes.c_char.from_buffer(shm.buf))
    try:
        ctypes.memset(ctypes.c_void_p(addr), 0, total_bytes)
    except Exception as exc:  # pragma: no cover - depends on the host
        raise SharedKvPoolError(
            f"pre-faulting {total_bytes} bytes of {shm.name} failed: {exc}"
        ) from exc


def _verify_placement(
    shm: shared_memory.SharedMemory, layout: KvShareLayout, nodes: List[int]
) -> Dict[int, int]:
    """Every page of the segment must have physical backing (be resident).

    ``/proc/self/numa_maps`` is the only reliable way to confirm that a memory
    policy actually took effect for the pages of an mmap'ed tmpfs file. It is
    used here to check residency: a page that is not resident has no physical
    backing, and touching it later would raise SIGBUS.

    NUMA placement is deliberately NOT enforced: ``MPOL_INTERLEAVE`` is
    best-effort, so when a node runs short the kernel spills to its neighbours.
    A page outside the group is still a valid, resident page -- it only costs
    remote bandwidth for the group's ranks, so it is not reported here.
    """
    pages = _numa_maps_pages(shm.name)
    total = sum(pages.values())
    if total <= 0:
        raise SharedKvPoolError(
            f"cannot find the numa_maps entry of /dev/shm/{shm.name}; cannot "
            f"verify that the shared KV pages are resident. "
            "Refusing to start unverified"
        )
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        page_size = 4096
    expected = (layout.total_bytes + page_size - 1) // page_size
    if total < expected:
        raise SharedKvPoolError(
            f"only {total} of {expected} shared KV pages are resident: "
            f"{expected - total} page(s) have no physical backing, touching "
            f"them would raise SIGBUS. pages per node "
            f"{ {n: c for n, c in sorted(pages.items())} }"
        )
    return pages


def _numa_maps_pages(shm_name: str) -> Dict[int, int]:
    """Per-node page counts of ``/dev/shm/<shm_name>`` in our own numa_maps."""
    target = f"file=/dev/shm/{shm_name}"
    pages: Dict[int, int] = {}
    try:
        with open("/proc/self/numa_maps", "r") as handle:
            for line in handle:
                if target not in line:
                    continue
                for token in line.split()[2:]:
                    if token.startswith("N") and "=" in token:
                        node_str, _, count = token[1:].partition("=")
                        if node_str.isdigit() and count.isdigit():
                            node = int(node_str)
                            pages[node] = pages.get(node, 0) + int(count)
    except OSError:
        return {}
    return pages


def _dev_shm_free_bytes() -> Optional[int]:
    try:
        stat = os.statvfs("/dev/shm")
    except (OSError, AttributeError):
        # AttributeError: os.statvfs does not exist off POSIX (QA stubs).
        return None
    return stat.f_bavail * stat.f_frsize


# ---------------------------------------------------------------------------
# Segment create / attach / release
# ---------------------------------------------------------------------------


def _create_segment(layout: KvShareLayout) -> shared_memory.SharedMemory:
    """Leader: create the segment. The header is UNPUBLISHED until later."""
    try:
        shm = shared_memory.SharedMemory(
            name=layout.name, create=True, size=layout.total_bytes
        )
    except FileExistsError:
        _remove_stale_segment(layout.name)
        try:
            shm = shared_memory.SharedMemory(
                name=layout.name, create=True, size=layout.total_bytes
            )
        except Exception as exc:
            raise SharedKvPoolError(
                f"cannot create the shared KV segment {layout.name} even after "
                f"removing the stale one: {exc}"
            ) from exc
    except Exception as exc:
        raise SharedKvPoolError(
            f"cannot create the shared KV segment {layout.name} "
            f"({layout.total_bytes} bytes): {exc}"
        ) from exc
    return shm


def _remove_stale_segment(name: str) -> None:
    """Best-effort unlink of a leftover segment with the same name."""
    shm = None
    try:
        with _untracked_shared_memory():
            shm = shared_memory.SharedMemory(name=name)
        if len(shm.buf) >= _READY_OFFSET + 4:
            # Clear ``ready`` first: a follower that opens the segment between
            # these two steps must not attach to a half-dead segment.
            shm.buf[_READY_OFFSET : _READY_OFFSET + 4] = struct.pack("<I", 0)
        shm.close()
        shm.unlink()
        logger.warning("[kv-share] removed stale segment %s", name)
    except FileNotFoundError:
        return
    except Exception as exc:
        logger.warning("[kv-share] failed to remove stale segment %s: %s", name, exc)
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass


def _attach_segment(layout: KvShareLayout) -> shared_memory.SharedMemory:
    """Follower: wait for the leader's segment and validate its header."""
    deadline = time.monotonic() + _ATTACH_TIMEOUT_S
    last_error = "segment_not_created"
    warned = False

    while True:
        shm: Optional[shared_memory.SharedMemory] = None
        try:
            with _untracked_shared_memory():
                shm = shared_memory.SharedMemory(name=layout.name)
        except FileNotFoundError:
            shm = None
        except Exception as exc:
            last_error = f"attach_exception:{exc}"

        if shm is not None:
            try:
                error = _validate_header(shm, layout)
            except Exception as exc:
                error = f"header_validation_exception:{exc}"
            if error is None:
                return shm
            last_error = error
            shm.close()
            if not error.startswith(_RETRYABLE_ERROR_PREFIXES):
                raise SharedKvPoolError(
                    f"refusing segment {layout.name}: {error}. Every rank of a "
                    "group must build an identical pool; fix the launch or "
                    "disable SGLANG_KUNPENG_KV_SHARE_GROUP"
                )

        if not warned:
            logger.info(
                "[kv-share] waiting for the group leader to publish %s ...",
                layout.name,
            )
            warned = True
        if time.monotonic() >= deadline:
            raise SharedKvPoolError(
                f"timed out after {_ATTACH_TIMEOUT_S:.0f}s waiting for the group "
                f"leader's segment {layout.name} (last error: {last_error})"
            )
        time.sleep(_ATTACH_POLL_S)


def _release_segment(shm: shared_memory.SharedMemory, created: bool) -> None:
    for registry in (_LIVE_SEGMENTS, _CREATED_SEGMENTS):
        if shm in registry:
            registry.remove(shm)
    try:
        shm.close()
    except Exception:
        pass
    if created:
        try:
            shm.unlink()
        except Exception:
            pass


@contextmanager
def _untracked_shared_memory():
    """Context manager disabling the resource_tracker for ONE SharedMemory.

    Python tracks every attached segment and would unlink a segment it did not
    create at interpreter exit. Same workaround as
    ``distributed/parallel_state.py:2855-2861``.
    """
    import multiprocessing.resource_tracker as resource_tracker

    original = resource_tracker.register
    resource_tracker.register = lambda *args, **kwargs: None
    try:
        yield
    finally:
        resource_tracker.register = original


@atexit.register
def _unlink_created_segments() -> None:
    for shm in list(_CREATED_SEGMENTS):
        try:
            shm.close()
            shm.unlink()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------


def _pack_header(values: Dict[str, Any]) -> bytes:
    """Serialise the header, computing the CRC over everything before it."""
    ordered: List[Any] = []
    for name, _ in _HEADER_FIELDS:
        # ``ready`` is written separately (last) by ``_publish_header``.
        ordered.append(0 if name in ("checksum", "ready") else values[name])
    payload = struct.pack(_HEADER_FORMAT, *ordered)
    ordered[_CHECKSUM_IDX] = zlib.crc32(payload[:_CHECKSUM_OFFSET]) & 0xFFFFFFFF
    return struct.pack(_HEADER_FORMAT, *ordered)


def _read_header(shm: shared_memory.SharedMemory) -> Dict[str, Any]:
    raw = bytes(shm.buf[:_HEADER_USED_BYTES])
    return dict(zip(_HEADER_NAMES, struct.unpack(_HEADER_FORMAT, raw)))


def _publish_header(
    shm: shared_memory.SharedMemory, layout: KvShareLayout, numa_node: int
) -> None:
    """Write every field, then ``ready`` LAST so followers never read garbage."""
    payload = _pack_header(layout.header_fields(numa_node))
    shm.buf[0 : len(payload)] = payload
    shm.buf[_READY_OFFSET : _READY_OFFSET + 4] = struct.pack("<I", 1)


def _validate_header(
    shm: shared_memory.SharedMemory, layout: KvShareLayout
) -> Optional[str]:
    """Return ``None`` when the header matches, else a reason string.

    ``ready`` is published last by the leader, so "not ready" simply means the
    leader is still pre-faulting; every other mismatch (version, CRC, geometry,
    PP stage, dtype) is FATAL -- retrying cannot fix it, and attaching to the
    wrong segment would make this rank read another stage's KV.
    """
    values = _read_header(shm)
    if values["ready"] != 1:
        return "not_ready"
    if values["magic"] != _MAGIC:
        return f"bad_magic:{values['magic']!r}"
    if values["version"] != _HEADER_VERSION:
        return f"version_mismatch:{values['version']}!={_HEADER_VERSION}"
    if values["header_size"] != _HEADER_SIZE:
        return f"header_size_mismatch:{values['header_size']}!={_HEADER_SIZE}"
    if values["layout_version"] != _LAYOUT_VERSION:
        return (
            f"layout_version_mismatch:{values['layout_version']}"
            f"!={_LAYOUT_VERSION}"
        )
    checksum = zlib.crc32(bytes(shm.buf[:_CHECKSUM_OFFSET])) & 0xFFFFFFFF
    if checksum != values["checksum"]:
        return f"checksum_mismatch:{checksum}!={values['checksum']}"

    expected = layout.header_fields(values["numa_node"])
    # Semantic fields first, then the derived byte sizes: the first mismatch is
    # what the operator will read in the log.
    for name in _HEADER_COMPARE_ORDER:
        if values[name] != expected[name]:
            return f"{name}_mismatch:{values[name]}!={expected[name]}"
    return None


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------


def _build_shared_views(
    shm: shared_memory.SharedMemory, layout: KvShareLayout
) -> Tuple[List[torch.Tensor], List[Optional[torch.Tensor]], List[Optional[torch.Tensor]]]:
    if layout.kind == POOL_KIND_KV:
        kv_views: List[torch.Tensor] = []
        for layer_idx in range(layout.layer_num):
            shape = (layout.num_slots, 1, layout.kv_cache_dim)
            offset = layout.kv_offset + layer_idx * layout.kv_layer_stride
            view = _make_view(shm, offset, shape, layout.store_dtype)
            _assert_view_geometry(
                view,
                shape,
                layout.store_dtype,
                layout.device,
                f"kv_buffer[{layer_idx}]",
            )
            kv_views.append(view)
        # One segment carries ONE kind; the other kind has its own segment.
        return kv_views, [], []

    index_views: List[Optional[torch.Tensor]] = []
    scale_views: List[Optional[torch.Tensor]] = []
    full_idx = 0
    for layer_idx, skip in enumerate(layout.skip_topk_layers):
        if skip:
            # Shared (skip-topk) layers have no index-K buffer in the baseline
            # either; keep the same ``None`` placeholder so the list stays
            # layer-aligned for get_state_buf_infos().
            index_views.append(None)
            scale_views.append(None)
            continue
        shape = (layout.num_slots, layout.index_head_dim)
        offset = layout.index_k_offset + full_idx * layout.index_layer_stride
        view = _make_view(shm, offset, shape, layout.index_k_dtype)
        _assert_view_geometry(
            view,
            shape,
            layout.index_k_dtype,
            layout.device,
            f"index_k_buffer[{layer_idx}]",
        )
        index_views.append(view)
        if layout.index_k_is_fp8:
            scale_shape = (layout.num_slots,)
            scale_stride = layout.num_slots * layout.index_k_scale_dtype.itemsize
            scale_offset = layout.index_k_scale_offset + full_idx * scale_stride
            scale_view = _make_view(
                shm, scale_offset, scale_shape, layout.index_k_scale_dtype
            )
            _assert_view_geometry(
                scale_view,
                scale_shape,
                layout.index_k_scale_dtype,
                layout.device,
                f"index_k_scale_buffer[{layer_idx}]",
            )
            scale_views.append(scale_view)
        else:
            scale_views.append(None)
        full_idx += 1
    return [], index_views, scale_views


def _make_view(
    shm: shared_memory.SharedMemory,
    offset: int,
    shape: Tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
    """``torch.frombuffer`` view with exactly the requested shape.

    Mirrors the CPU shm pattern of ``managers/cache_controller.py``. The
    returned tensor aliases ``shm.buf``; the segment is kept alive for the whole
    process so ``data_ptr()`` never changes (graph capture invariant).
    """
    count = 1
    for dim in shape:
        count *= int(dim)
    tensor = torch.frombuffer(shm.buf, dtype=dtype, count=count, offset=int(offset))
    return tensor.view(shape)


def _assert_view_geometry(
    view: torch.Tensor,
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    device: Any,
    label: str,
) -> None:
    """The shared view must be indistinguishable from the private buffer."""
    if tuple(view.shape) != tuple(shape):
        raise SharedKvPoolError(f"{label}: shape {tuple(view.shape)} != {shape}")
    if view.dtype != dtype:
        raise SharedKvPoolError(f"{label}: dtype {view.dtype} != {dtype}")
    if tuple(view.stride()) != tuple(_contiguous_stride(shape)):
        raise SharedKvPoolError(
            f"{label}: stride {tuple(view.stride())} is not contiguous"
        )
    if str(view.device) != str(device):
        raise SharedKvPoolError(f"{label}: device {view.device} != {device}")
    expected_numel = 1
    for dim in shape:
        expected_numel *= int(dim)
    if view.numel() != expected_numel:
        raise SharedKvPoolError(
            f"{label}: numel {view.numel()} != {expected_numel}"
        )


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _align_up(value: int, alignment: int = _HEADER_SIZE) -> int:
    return (value + alignment - 1) // alignment * alignment


def _contiguous_stride(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    stride = [1] * len(shape)
    acc = 1
    for idx in range(len(shape) - 1, -1, -1):
        stride[idx] = acc
        acc *= int(shape[idx])
    return tuple(stride)


def _dtype_to_code(dtype: torch.dtype) -> int:
    for attr, code in _DTYPE_CANDIDATES:
        candidate = getattr(torch, attr, None)
        if candidate is not None and dtype == candidate:
            return code
    return 0
