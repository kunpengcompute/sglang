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
"""Cross-rank (CP-style) gather layout for the DSA index-K cache.

The global index-K block space is split into ``group_size`` contiguous shards.
Rank ``r`` owns blocks ``[r*shard_blocks, (r+1)*shard_blocks)`` and SDMA-copies
that shard into its on-package SHM window. A rank's scoring window then needs
only its own request's blocks, which may live in any shard, so the compute side
gathers them into a local contiguous buffer.

This module builds that gather plan:

  sorted local blocks -> owner = block // shard_blocks
                      -> src = block % shard_blocks
                      -> dst = position in the sorted local set
  adjacent blocks with the SAME owner become one run (one memcpy)

``ddr_to_local`` maps every global block to its dst position (-1 when the block
is outside this rank's window), so the indexer block table can be remapped with
the same contract as the existing block-wise swap.

Pure tensor/list bookkeeping: no SDMA or SHM calls here, so it is unit-testable
without the Kunpeng runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch


@dataclass(frozen=True)
class CpRun:
    """One contiguous source range in one owner's shard."""

    owner: int
    src_block: int
    dst_block: int
    num_blocks: int


@dataclass
class CpLayout:
    runs: Tuple[CpRun, ...] = ()
    ddr_to_local: Optional[torch.Tensor] = None
    num_blocks: int = 0
    shard_blocks: int = 0
    rejected_reason: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.rejected_reason is None


def index_k_shard_blocks(num_blocks: int, group_size: int) -> int:
    """Blocks owned by one rank in the contiguous shard split."""
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    return (int(num_blocks) + int(group_size) - 1) // int(group_size)


def _block_owner(block: int, shard_blocks: int) -> int:
    return block // shard_blocks


def build_cp_layout(
    block_ids: torch.Tensor,
    num_blocks: int,
    group_size: int,
    max_runs: int,
    table_extent: int = 0,
) -> CpLayout:
    """Build the owner/src/dst run plan plus the compact block map.

    ``block_ids`` is this rank's local window page set. ``table_extent`` sizes
    ``ddr_to_local`` for the full block table / write-loc space so foreign
    pages resolve to -1 rather than indexing past the map.
    """
    if block_ids is None or block_ids.numel() == 0:
        device = block_ids.device if block_ids is not None else torch.device("cpu")
        return CpLayout(ddr_to_local=torch.empty(0, dtype=torch.int32, device=device))

    if group_size <= 0:
        return CpLayout(rejected_reason=f"invalid CP group_size {group_size}")
    shard_blocks = index_k_shard_blocks(num_blocks, group_size)
    if shard_blocks <= 0:
        return CpLayout(rejected_reason="CP shard has zero blocks")

    values = torch.unique(block_ids.to(torch.int64)).sort().values.tolist()
    n_blocks = len(values)
    extent = max(int(table_extent), int(values[-1]) + 1)
    ddr_to_local = torch.full(
        (extent,), -1, dtype=torch.int32, device=block_ids.device
    )
    ddr_to_local[torch.tensor(values, dtype=torch.int64, device=block_ids.device)] = (
        torch.arange(n_blocks, dtype=torch.int32, device=block_ids.device)
    )

    runs: List[CpRun] = []
    run_owner = _block_owner(values[0], shard_blocks)
    run_src = values[0] - run_owner * shard_blocks
    run_dst = 0
    run_len = 1
    prev = values[0]
    for dst, block in enumerate(values[1:], start=1):
        owner = _block_owner(block, shard_blocks)
        contiguous = block == prev + 1 and owner == run_owner
        if contiguous:
            run_len += 1
        else:
            runs.append(CpRun(run_owner, run_src, run_dst, run_len))
            run_owner = owner
            run_src = block - owner * shard_blocks
            run_dst = dst
            run_len = 1
        prev = block
    runs.append(CpRun(run_owner, run_src, run_dst, run_len))

    rejected = None
    if any(block >= num_blocks for block in values):
        rejected = f"window references block >= pool blocks ({num_blocks})"
    elif len(runs) > int(max_runs):
        rejected = (
            f"CP gather needs {len(runs)} runs (> cap {max_runs}); "
            "falling back to whole-layer index-K swap"
        )
    return CpLayout(
        runs=tuple(runs),
        ddr_to_local=ddr_to_local,
        num_blocks=n_blocks,
        shard_blocks=shard_blocks,
        rejected_reason=rejected,
    )
