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

"""Multi-process test for the Kunpeng RDMA allreduce (kutacc::shm_rdma_allreduce).

Mirrors the correctness matrix of kutacc's ``test/comm/bench_allreduce.cpp``:
four fill patterns (all ranks / single rank / single die / single socket), a
torch.distributed reference, a 16-rank hash consensus (allreduce means every
buffer is bit-identical), and a token-size matrix.  The default sizes stay
inside the 4MB NIC cap of the socket exchange (num_elements / 8 * 2B <= 4MB,
i.e. up to 16M elements); larger sizes can be exercised with
KUTACC_AR_TEST_TOKENS (the C++ layer splits them into <=16M-element chunks).

Each rank is launched individually with RANK / WORLD_SIZE / MASTER_ADDR /
MASTER_PORT set, like the companion ``run.sh`` does for the other tests.

Usage:
  source scripts/cpu_kunpeng/env.sh native
  SGLANG_KUNPENG_RDMA_ALLREDUCE=1 RANK=0 WORLD_SIZE=16 \
      MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 \
      python test/srt/cpu_kunpeng/test_allreduce_rdma.py
"""

import hashlib
import logging
import os
import time

import torch
import torch.distributed as dist

from sglang.test.test_utils import maybe_stub_sgl_kernel
from sglang.srt.distributed.device_communicators.kunpeng_communicator import (
    init_oob_comms,
    init_shm_pool,
)

maybe_stub_sgl_kernel()

kernel = torch.ops.sgl_kernel

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format=f"[%(asctime)s.%(msecs)03d] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True,
)

HIDDEN_SIZE = 7168
DEFAULT_TOKENS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
WARMUP_ITERS = 5
BENCH_ITERS = 20
TOLERANCE = 1e-5

FILL_ALL = 0
FILL_SINGLE_RANK = 1
FILL_SINGLE_DIE = 2
FILL_SINGLE_SOCKET = 3


def _rank_log(rank: int, msg: str, *args) -> None:
    if rank == 0:
        logger.info(msg, *args)


def _parse_tokens() -> list:
    text = os.environ.get("KUTACC_AR_TEST_TOKENS")
    if not text:
        return DEFAULT_TOKENS
    return [int(tok) for tok in text.split(",") if tok]


def _gen(numel: int, rank: int) -> torch.Tensor:
    """Small integers, exactly representable in bf16 (kutacc bench fill)."""
    idx = torch.arange(numel, dtype=torch.int64)
    return ((idx ^ rank) % 17).to(torch.bfloat16)


def _participating_ranks(mode: int, world_size: int) -> list:
    if mode == FILL_SINGLE_RANK:
        return [0]
    if mode == FILL_SINGLE_DIE:
        return [r for r in range(world_size) if r // 4 == 1]
    if mode == FILL_SINGLE_SOCKET:
        return [r for r in range(world_size) if r // 8 == 0]
    return list(range(world_size))


def _fill(data: torch.Tensor, rank: int, mode: int) -> None:
    if rank in _participating_ranks(mode, dist.get_world_size()):
        data.copy_(_gen(data.numel(), rank).view_as(data))
    else:
        data.zero_()


def _reference(data: torch.Tensor, mode: int, world_size: int) -> torch.Tensor:
    idx = torch.arange(data.numel(), dtype=torch.int64)
    expected = torch.zeros(data.numel(), dtype=torch.int64)
    for j in _participating_ranks(mode, world_size):
        expected += (idx ^ j) % 17
    return expected.to(torch.bfloat16).view_as(data)


def _hash_consensus(data: torch.Tensor, rank: int) -> str:
    digest = hashlib.blake2b(
        data.contiguous().view(torch.uint8).numpy().tobytes(), digest_size=8
    ).hexdigest()
    digests = [None] * dist.get_world_size()
    dist.all_gather_object(digests, digest)
    if len(set(digests)) != 1:
        raise AssertionError(f"[rank {rank}] hash consensus failed: {digests}")
    return digest


def _check_cell(data: torch.Tensor, rank: int, world_size: int) -> float:
    worst = 0.0
    for mode in (FILL_ALL, FILL_SINGLE_RANK, FILL_SINGLE_DIE, FILL_SINGLE_SOCKET):
        _fill(data, rank, mode)
        dist.barrier()
        kernel.shm_rdma_allreduce_kunpeng(data)
        expected = _reference(data, mode, world_size)
        worst = max(worst, (data.float() - expected.float()).abs().max().item())
        _hash_consensus(data, rank)
    return worst


def worker_main() -> None:
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    # The C++ layer reads both at shm_allreduce_init_kunpeng time.
    os.environ["SGLANG_KUNPENG_RDMA_ALLREDUCE"] = "1"
    os.environ.setdefault("MV2_COMM_WORLD_LOCAL_SIZE", str(world_size))
    # shm_pool_create_kunpeng requires a positive collective token budget; the
    # eager staging path sizes its buffers from it.
    os.environ.setdefault("SGLANG_KUNPENG_MAX_SEQ_NUM", "4")
    os.environ.setdefault("SGLANG_KUNPENG_MAX_CUR_LEN", "1024")

    dist.init_process_group(
        backend="gloo",
        init_method="env://",
        rank=rank,
        world_size=world_size,
    )

    tokens = _parse_tokens()
    max_num_elements = max(tokens) * HIDDEN_SIZE

    init_oob_comms(world_size)
    init_shm_pool(dist.group.WORLD)
    kernel.shm_allreduce_init_kunpeng(max_num_elements)
    _rank_log(
        rank,
        "init OK: world_size=%d max_num_elements=%d (NIC path needs world_size 16)",
        world_size,
        max_num_elements,
    )

    results = []
    for token_count in tokens:
        numel = token_count * HIDDEN_SIZE
        data = torch.empty((token_count, HIDDEN_SIZE), dtype=torch.bfloat16)

        worst_diff = _check_cell(data, rank, world_size)

        # Timing: the NIC entry against the pure-shm entry on the same request.
        timings = {}
        for name, op in (
            ("rdma", kernel.shm_rdma_allreduce_kunpeng),
            ("shm", kernel.shm_allreduce_kunpeng),
        ):
            samples = []
            for i in range(WARMUP_ITERS + BENCH_ITERS):
                _fill(data, rank, FILL_ALL)
                dist.barrier()
                t0 = time.perf_counter()
                op(data)
                t1 = time.perf_counter()
                if i >= WARMUP_ITERS:
                    samples.append((t1 - t0) * 1e3)
                dist.barrier()
            timings[name] = sum(samples) / len(samples)

        results.append((token_count, numel, worst_diff, timings))
        _rank_log(
            rank,
            "tokens=%d num_elements=%d max_diff=%.3e rdma=%.3f ms shm=%.3f ms",
            token_count,
            numel,
            worst_diff,
            timings["rdma"],
            timings["shm"],
        )
        if worst_diff > TOLERANCE:
            logger.error(
                "[rank %d] NUMERICAL MISMATCH at tokens=%d: max_diff=%.6e",
                rank,
                token_count,
                worst_diff,
            )

    if rank == 0:
        print("\n## RDMA allreduce (rank0, ms)\n")
        print("| tokens | num_elements | max_diff | rdma | shm | speedup |")
        print("|---|---|---|---|---|---|")
        for token_count, numel, worst_diff, timings in results:
            speedup = timings["shm"] / timings["rdma"] if timings["rdma"] else 0.0
            print(
                f"| {token_count} | {numel} | {worst_diff:.2e} | "
                f"{timings['rdma']:.3f} | {timings['shm']:.3f} | {speedup:.2f}x |"
            )

    kernel.shm_allreduce_finalize_kunpeng()
    kernel.shm_pool_destroy_kunpeng()
    dist.destroy_process_group()
    _rank_log(rank, "worker done")


if __name__ == "__main__":
    worker_main()
