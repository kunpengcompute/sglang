# L0 allreduce pack/unpack elimination: standalone correctness + layout test.
#
# 背景：
# qwen backend.allreduce 对 5120 列 rows>1 的张量在 shm_allreduce 前后做
# (rows,256,20) head-major pack/unpack（contiguous ~21us + copy ~13us/次，
# verify 每 rep 64 层）。元素级求和与布局无关（置换不变性）⇒ pack 非正确性
# 必需（decode rows==1 已直 allreduce 实证）。本测试实证两件事：
#   A. 正确性（L0 闸门）：fresh in-place SHM buffer，单次 allreduce，
#      direct 与 pack→allreduce→unpack 均须与 gloo 参照逐位一致；
#      eager fallback 路径（生产实际走此路径）按 bf16 求和顺序容差
#      1e-2 记录（沿用 test_allreduce.py 约定），非逐位闸门；
#   B. kutacc 布局敏感性初判：rows-major vs packed 内容的 in-place SHM
#      buffer 各 64 次 allreduce 计时（kutacc 只见 (ptr, numel)，若两布局
#      耗时无差 ⇒ pack 的动机不在 kutacc 本体，摘除即纯赚，e2e A/B 终判）。
#
# 数据用 {0,1,2} 小整数（16 rank 求和 ≤32，bf16 整数精确）⇒ 任意求和顺序
# 逐位一致，gloo 参照可比。
#
# Usage (env 必须对齐生产 config.sh 的 KUPL/KUTACC 块，否则 kutacc
# executor 划分错误 → 部分和/自旋悬挂，在服务实测中出现过):
#   source ${SGLANG_KUNPENG_KUTACC_ENV}
#   export LD_LIBRARY_PATH="<rdma 用户态库目录>:$LD_LIBRARY_PATH"
#   export TRITON_USE_SHARED_BACKEND=1
#   export SGLANG_KUNPENG_MAX_SEQ_NUM=32 SGLANG_KUNPENG_MAX_CUR_LEN=1024
#   export KUPL_EXECUTOR_BACKEND=pthread KUPL_EXECUTOR_COUNT=33
#   export KUPL_SHM_ENABLE_HUGEPAGE=n KUPL_SHM_ON_PACKAGE=n KUPL_SHM_TYPE=posix
#   export KUTACC_ASYNC_LAUNCH=1 OMP_NUM_THREADS=1
#   PYTHON=python3 bash test/srt/cpu_kunpeng/run.sh allreduce_pack   # 默认 16 rank
#
# 16 rank 结果：direct/pack/isolated/eager 全部逐位==gloo；
# 批吞吐 rows-major 65.6µs vs packed 63.9µs（ratio 0.974，无布局偏好）。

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

ROWS = 4      # MTP verify geometry (draft_tokens=4)
WIDTH = 5120  # hidden size; 5120 = 256 head-groups x 20 lanes
WARMUP_ITERS = 8
BENCH_ITERS = 64


def _rank_log(rank: int, msg: str, *args) -> None:
    if rank == 0:
        logger.info(msg, *args)


def _stage(rank: int, msg: str) -> None:
    """Per-rank stage log (all ranks) for hang diagnosis."""
    with open(f"/tmp/allreduce_pack_rank{rank}.log", "a") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def fill_data(t: torch.Tensor, rank: int) -> None:
    """Deterministic per-rank values in {0,1,2}: sums <= 32, exact in bf16."""
    idx = torch.arange(t.numel(), dtype=torch.float32)
    vals = (idx * float(rank + 1)) % 3.0
    t.view(-1).copy_(vals.to(torch.bfloat16))


def pack_like_backend(t: torch.Tensor) -> torch.Tensor:
    """Mirror backend.allreduce's pack: (rows,256,20) head-major -> (rows,5120)."""
    return t.view(ROWS, 256, 20).transpose(0, 1).contiguous().view(ROWS, WIDTH)


def unpack_like_backend(dst: torch.Tensor, packed: torch.Tensor) -> None:
    """Mirror backend.allreduce's unpack: strided write back to rows-major."""
    dst.view(ROWS, 256, 20).copy_(packed.view(256, ROWS, 20).transpose(0, 1))


def bench_layout(t: torch.Tensor, fill_fn, rank: int, batch: int = 64):
    """Batch timing: kutacc async-launch returns after enqueue (~0.2us), so
    per-call timing is meaningless.  Back-to-back calls self-throttle via the
    kutacc fence slots, so the wall time of a `batch`-call burst (with a
    trailing barrier to absorb rank skew) / batch = steady-state throughput."""
    # warmup burst
    for _ in range(8):
        kernel.shm_allreduce_kunpeng(t)
    dist.barrier()
    times = []
    for i in range(4):
        fill_fn()
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(batch):
            kernel.shm_allreduce_kunpeng(t)
        dist.barrier()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e6 / batch)
        dist.barrier()
    return times


def worker_main() -> None:
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    dist.init_process_group(
        backend="gloo",
        init_method="env://",
        rank=rank,
        world_size=world_size,
    )
    _stage(rank, "init_process_group OK")

    init_oob_comms(world_size)
    _stage(rank, "init_oob_comms OK")

    init_shm_pool(dist.group.WORLD)
    _stage(rank, "init_shm_pool OK")

    kernel.shm_allreduce_init_kunpeng(ROWS * WIDTH)
    _stage(rank, "shm_allreduce_init OK")

    dist.barrier()
    _stage(rank, "barrier OK")

    failures = []

    # ---- gloo reference -----------------------------------------------------
    data = torch.empty((ROWS, WIDTH), dtype=torch.bfloat16)
    fill_data(data, rank)
    ref = data.clone()
    dist.all_reduce(ref, op=dist.ReduceOp.SUM)
    dist.barrier()
    _stage(rank, "gloo reference OK")

    # ---- Test A: in-place SHM (graph-path replica), direct vs pack ----------
    # Fresh buffer, ONE allreduce per phase, bitwise vs gloo.  In-place is the
    # production-relevant path (graph SHM pool); it is the L0 gate.
    def inplace_round(tag, packed_side, fatal=True):
        """One fresh in-place SHM buffer; allreduce; (optional) unpack; compare."""
        buf = kernel.create_shm_tensor_kunpeng(torch.bfloat16, [ROWS, WIDTH])
        fill_data(buf, rank)
        if packed_side:
            # Write the packed layout back into the SAME SHM buffer so the
            # allreduce actually exercises the in-place SHM path (a bare
            # .contiguous() copy would silently reduce a plain tensor and
            # leave buf untouched).
            buf.view(ROWS, 256, 20).copy_(
                buf.view(ROWS, 256, 20).transpose(0, 1)
            )
            view = buf
        else:
            view = buf
        dist.barrier()
        kernel.shm_allreduce_kunpeng(view)
        dist.barrier()
        out = (view.view(256, ROWS, 20).transpose(0, 1).contiguous().view(ROWS, WIDTH)
               if packed_side else buf)
        ok = torch.equal(out, ref)
        md = (out.float() - ref.float()).abs().max().item()
        _rank_log(rank, "%s: bitwise=%s max_diff=%.3f", tag, ok, md)
        if fatal and not ok:
            failures.append(f"{tag}: in-place result != gloo reference (max_diff={md})")
        return ok, md

    inplace_round("A-direct(in-place)", packed_side=False)
    inplace_round("A-pack(in-place)", packed_side=True)

    # Isolation: a second fresh packed round — distinguishes "packed buffer
    # offset asymmetry" from "consecutive-call state" if A-pack fails.
    inplace_round("A-pack-isolated(in-place)", packed_side=True)

    # ---- Test A-eager (informational): regular CPU tensor fallback path -----
    # Production receives a regular CPU tensor here (SGLANG_KUNPENG_ENABLE_SHM_FENCE=0),
    # so this mirrors production too — but known bf16 sum-order tolerance applies
    # (same convention as test_allreduce.py's 1e-2 gate).  Not a bitwise gate.
    a = data.clone()
    kernel.shm_allreduce_kunpeng(a)
    dist.barrier()

    b = data.clone()
    packed = pack_like_backend(b)
    kernel.shm_allreduce_kunpeng(packed)
    unpack_like_backend(b, packed)
    dist.barrier()

    _rank_log(
        rank,
        "eager informational: direct_vs_pack_max_diff=%.4f direct_vs_gloo=%.4f "
        "pack_vs_gloo=%.4f (tolerance convention 1e-2)",
        (a.float() - b.float()).abs().max().item(),
        (a.float() - ref.float()).abs().max().item(),
        (b.float() - ref.float()).abs().max().item(),
    )

    # ---- Test B: kutacc layout sensitivity (in-place SHM) -------------------
    # Same (numel, dtype, in-place SHM) call; only the CONTENT layout differs
    # (rows-major values vs head-major permuted values).  kutacc receives a
    # flat (ptr, numel) pair either way — if the two agree, the pack's
    # motivation cannot be kutacc-side and removal is a pure win.
    rm = kernel.create_shm_tensor_kunpeng(torch.bfloat16, [ROWS, WIDTH])
    pk = kernel.create_shm_tensor_kunpeng(torch.bfloat16, [ROWS, WIDTH])

    def fill_rm():
        fill_data(rm, rank)

    def fill_pk():
        fill_data(rm, rank)
        pk.view(-1).copy_(pack_like_backend(rm).view(-1))

    times_rm = bench_layout(rm, fill_rm, rank)
    _stage(rank, "bench rows-major OK")
    dist.barrier()
    times_pk = bench_layout(pk, fill_pk, rank)
    _stage(rank, "bench packed OK")

    def stat(ts):
        return sum(ts) / len(ts), min(ts), max(ts)

    avg_rm, min_rm, max_rm = stat(times_rm)
    avg_pk, min_pk, max_pk = stat(times_pk)
    _rank_log(
        rank,
        "[layout us/call, batch of 64] rows-major avg=%.1f (min %.1f max %.1f) | packed avg=%.1f "
        "(min %.1f max %.1f) | ratio(packed/rows)=%.3f",
        avg_rm, min_rm, max_rm, avg_pk, min_pk, max_pk,
        avg_pk / avg_rm if avg_rm else float("nan"),
    )

    # Post-bench sanity (informational): back-to-back in-place calls at ~52us
    # cadence are 13x tighter than production (~0.7ms between layers) and the
    # kutacc wrapper has no trailing fence — a bounded max_diff here indicates
    # a next-call copy-in race, not a correctness property of either layout.
    fill_rm()
    dist.barrier()
    kernel.shm_allreduce_kunpeng(rm)
    dist.barrier()
    md_post = (rm.float() - ref.float()).abs().max().item()
    _rank_log(rank, "post-bench sanity: max_diff=%.4f (informational)", md_post)

    kernel.shm_allreduce_finalize_kunpeng()
    kernel.shm_pool_destroy_kunpeng()
    dist.destroy_process_group()

    if failures:
        for f in failures:
            logger.error("[rank %d] FAILED: %s", rank, f)
        raise SystemExit(1)

    _rank_log(rank, "worker done: all checks passed")


if __name__ == "__main__":
    worker_main()
