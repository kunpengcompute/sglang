#!/usr/bin/env bash
# Minimal TP1 x DP16 launcher for Kunpeng 920F (dense Qwen3 / Qwen3.6-style GQA).
#
# One HTTP service: sglang's DataParallelController spawns DP replicas, and
# --numa-node pins replica i to CPU node (NUMA_BASE + i). The HBM node is chosen
# from sched_getcpu() as cpu_node + 16, so each replica gets its own HBM node.
#
# Usage:
#   MODEL_PATH=/path/to/ckpt ./launch_qwen3_0.6b_tp1dp16.sh
#
# Do NOT add --enable-dp-attention (tp_size=1 makes attn_tp_size = 1 // 16 = 0)
# or --enable-dp-lm-head / --enable-dp-mlp (they are dp-attention companions).
set -euo pipefail

MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to the checkpoint directory}
PORT=${PORT:-30000}
DP=${DP:-16}
NUMA_BASE=${NUMA_BASE:-0}                    # replica i -> CPU node NUMA_BASE+i
POOL_MB=${POOL_MB:-3400}                     # per-rank HBW pool (2MiB pages: POOL_MB/2+2)
THREADS=${THREADS:-32}                       # 920F gives each rank slot 38 CPUs
CONTEXT=${CONTEXT:-32768}
MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-65536}  # per replica, keeps DDR predictable
MAX_RUNNING=${MAX_RUNNING:-64}
CHUNK=${CHUNK:-4096}                         # dense prefill kernel limit is 4096 tokens
LOG=${LOG:-/tmp/sglang-tp1dp${DP}.log}

export SGLANG_USE_CPU_920F=1
export SGLANG_KUNPENG_QWEN=1
export SGLANG_ENABLE_GRAPH_CAPTURE=1
export SGLANG_ENABLE_HBW_POOL=1
# Kunpeng async overlap: submit the decode graph to a kupl worker (no GIL)
# so forward overlaps with scheduling. Measured on Qwen3-0.6B tp1dp16
# dense decode: overlap works (C>B) but net gain ≈ 0 (C≈A) — the hidden
# prep time equals the submit/wait machinery overhead, because this
# workload's main-thread share is only a few ms of a ~10ms decode step.
# Keep OFF by default; enable for experiments (bigger batches / heavier
# scheduling / MoE comm in the loop have a higher ceiling).
# A/B modes: SGLANG_KUNPENG_OVERLAP_SYNC=1 keeps this loop but waits right
# after submit (diagnostic only — strictly slower than both).
export SGLANG_KUNPENG_OVERLAP=${SGLANG_KUNPENG_OVERLAP:-0}
# Verify the overlap with the per-stage timeline tracer (worker forward vs
# main-thread recv/scheduling/prep); dumps every N iterations to the log.
# Keep OFF for performance runs: the dump itself costs I/O every N iters.
export SGLANG_ENABLE_OVERLAP_TRACE=${SGLANG_ENABLE_OVERLAP_TRACE:-0}
export SGLANG_KUNPENG_EXTEND_POWER_2_PADDING=1
export SGLANG_KUNPENG_TORCH_NUM_THREADS=$THREADS
# A shared KuPL window only exists for the TP16 Kunpeng communicator, so ask for
# a private per-rank pool instead of the 4000MiB split budget.
export SGLANG_KUNPENG_SHARED_HBW_BACKING=0
export SGLANG_KUNPENG_WEIGHTS_HBW_POOL_SIZE_MB=$POOL_MB
# Dense Qwen3 KV lives in the same HBW pool: its k/v buffers are allocated
# there and --max-total-tokens is automatically capped to the bytes left after
# weights, the packed LM head and a decode-graph reserve. Raise POOL_MB for a
# larger KV capacity (0.6B costs ~112 KiB per token).
export SGLANG_KUNPENG_HBW_RESIDENT_KV=1
# kuccl_pg only ships inside the PyInstaller image (_internal/kuccl) or is found
# on PYTHONPATH via $KUCCL_PATH. tp1 has no model-parallel collectives, so gloo
# is enough; set SGLANG_ENABLE_KUCCL=1 plus PYTHONPATH=$KUCCL_PATH:$PYTHONPATH
# only when kuccl_pg.py is importable.
export SGLANG_ENABLE_KUCCL=0
# Forking 16 scheduler children from the multithreaded DP controller can leave a
# couple of them stuck right after "Launch DPx starting at GPU #y" (the child
# inherits a held logging/import lock). spawn gives each child a clean
# interpreter; tp16/dp1 deployments keep the 920F fork default.
export SGLANG_MP_START_METHOD=${SGLANG_MP_START_METHOD:-spawn}
# --numa-node is applied by the legacy in-scheduler numa_bind_to_node() path.
# SGLANG_NUMA_BIND_V2 defaults to 1, but it wraps every child in a numactl exec
# and asserts the "spawn" start method, while 920F forces "fork" (engine.py).
export SGLANG_NUMA_BIND_V2=0
# SGLANG_SET_CPU_AFFINITY pins by tp_rank, which is 0 on every DP replica here.
export SGLANG_SET_CPU_AFFINITY=0
unset SGLANG_ENABLE_BINARY_LAUNCH

if ! python -c 'import ctypes.util, sys; sys.exit(0 if ctypes.util.find_library("numa") else 1)'; then
  echo "WARN: libnuma not found; --numa-node is a no-op and replicas may" \
       "share one HBM node" >&2
fi

NUMA_NODES=()
need_pages=$(( POOL_MB / 2 + 2 ))
for ((i = 0; i < DP; i++)); do
  node=$((NUMA_BASE + i))
  NUMA_NODES+=("$node")
  # Preflight: each replica mmaps POOL_MB of 2MiB pages on its HBM node.
  free_file=/sys/devices/system/node/node$((node + 16))/hugepages/hugepages-2048kB/free_hugepages
  if [[ -r $free_file ]]; then
    free_pages=$(cat "$free_file")
    if (( free_pages < need_pages )); then
      echo "WARN: HBM node $((node + 16)) has $free_pages free 2MiB pages," \
           "need $need_pages for POOL_MB=$POOL_MB (see HBM_HUGEPAGE_* helpers)" >&2
    fi
  fi
done

echo "launching tp1dp${DP}: port=$PORT replicas->cpu nodes ${NUMA_NODES[*]} log=$LOG"

# A leftover run holding the HTTP port makes the frontend fail at startup.
port_busy() { (exec 3<>"/dev/tcp/127.0.0.1/$1") >/dev/null 2>&1; }
if port_busy "$PORT"; then
  echo "ERROR: port $PORT already in use; stop the previous run" \
       "(pkill -f 'sglang::scheduler') or override PORT" >&2
  exit 1
fi

# No --dist-init-addr on purpose: with tp1 every replica is its own size-1
# world (rank 0), so a shared rendezvous address would make them all bind the
# same TCPStore port (EADDRINUSE). Leaving it unset makes each replica use its
# own per-rank port_args.nccl_port.
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --device cpu \
  --dtype bfloat16 \
  --attention-backend kunpeng_cpu \
  --trust-remote-code \
  --tp-size 1 \
  --dp-size "$DP" \
  --numa-node "${NUMA_NODES[@]}" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --context-length "$CONTEXT" \
  --max-total-tokens "$MAX_TOTAL_TOKENS" \
  --max-running-requests "$MAX_RUNNING" \
  --max-prefill-tokens "$CHUNK" \
  --chunked-prefill-size "$CHUNK" \
  --mem-fraction-static 0.80 \
  --dist-timeout 600 \
  "$@" 2>&1 | tee "$LOG"
