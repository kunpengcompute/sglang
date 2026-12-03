#export PYTHONPATH=/path/to/sglang/python:${PYTHONPATH:-}

MODEL_PATH=/path/to/qwen3_0.6b_gptq_int8
KUPL_PATH=/path/to/kupl/install
KUTACC_PATH=/path/to/kutacc/install
OPENBLAS_PATH=/path/to/openblas
HPCKIT_PATH=/path/to/HPCKit_26.1.RC1_Linux-aarch64/HPCKit

export TORCH_USE_KUPL=1
export OMP_NUM_THREADS=1
export KUPL_EXECUTOR_COUNT=33
export KUPL_EXECUTOR_BACKEND=pthread
export KUPL_SHM_TYPE=posix
export KUTACC_ASYNC_LAUNCH=1
export LD_LIBRARY_PATH=/usr/lib64/libibverbs:${LD_LIBRARY_PATH:-}
export LD_LIBRARY_PATH=${KUPL_PATH}/lib:${LD_LIBRARY_PATH:-}
export LD_LIBRARY_PATH=${KUTACC_PATH}/lib:${LD_LIBRARY_PATH:-}
export LD_LIBRARY_PATH=${OPENBLAS_PATH}/lib:${LD_LIBRARY_PATH:-}
source ${HPCKIT_PATH}/latest/compiler/bisheng/env/setvars.sh

# kunpeng overlap (decrease tpot)
export SGLANG_KUNPENG_OVERLAP=1
export SGLANG_ENABLE_OVERLAP_TRACE=0
# kv use hbw
export SGLANG_KUNPENG_HBW_GRAPH_RESERVE_MB=1800
export SGLANG_KUNPENG_HBW_RESIDENT_KV=1
# gemm tiling
#export GEMM_TILING_PLAN_FILE=/path/to/tiling.csv
# opti bindings
export SGLANG_KUNPENG_FASTPATH_CACHE_GRAPH_BINDINGS=1
# fastpath skip mlp sync for tp1dp1
export SGLANG_KUNPENG_FASTPATH_SKIP_MLP_SYNC=1
# linear padding
export SGLANG_KUNPENG_EXTEND_PAD_REF_TOKENS=750
export SGLANG_KUNPENG_EXTEND_PAD_STEPS=10

export SGLANG_USE_CPU_920F=1
export SGLANG_USE_CPU_ENGINE=1
export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_ENABLE_HBW_POOL=1
export SGLANG_ENABLE_KUCCL=0
export SGLANG_ENABLE_GRAPH_CAPTURE=1
export SGLANG_KUNPENG_GRAPH_LOG_REPLAY=0
export SGLANG_KUNPENG_ENABLE_PREFILL_GRAPH=1
export SGLANG_KUNPENG_TORCH_NUM_THREADS=32
export SGLANG_KUNPENG_SHARED_HBW_BACKING=0
export SGLANG_KUNPENG_WEIGHTS_HBW_POOL_SIZE_MB=3600
export SGLANG_KUNPENG_MAX_SEQ_LEN=1024
export SGLANG_KUNPENG_QWEN=1
export SGLANG_KUNPENG_QWEN_PREFILL_WORKSPACE_HBM=1
export SGLANG_KUNPENG_QWEN_SHARED_PREFILL_KV=1
export SGLANG_KUNPENG_QWEN_PREFILL_BACKEND=kutacc

ARGS=(
  --model-path ${MODEL_PATH}
  --device cpu
  --dtype bfloat16
  --attention-backend kunpeng_cpu
  --trust-remote-code
  --tp-size 1 --dp-size 1
  --host 127.0.0.1 --port 30000
  --page-size 64
  --context-length 1024
  --max-total-tokens 2048
  --max-running-requests 2
  --max-prefill-tokens 800
  --chunked-prefill-size 1024
  --mem-fraction-static 0.80
  --disable-radix-cache
)

python -m sglang.launch_server "${ARGS[@]}" 2>&1 | tee /tmp/qwen3_tp1dp1.log
