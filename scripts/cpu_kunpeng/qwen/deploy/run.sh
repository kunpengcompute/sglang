#!/usr/bin/env bash
set -euo pipefail
export DEPLOY_TOOLS
DEPLOY_TOOLS=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
action=${1:-help}
if [[ "$action" == help ]]; then
  echo 'Usage: bash run.sh deploy|build|pack|update|plan|deps|verify|check|start|request|bench|status|stop|prune /path/to/config.sh [--from PARENT_DEPLOY_DIR | --full | --instance INSTANCE_ID]'
  echo 'Example: bash run.sh deploy config/model/config.qwen4_35a3b.single.sh'
  echo 'DEPLOY_MODE=single|pd in config selects node or PD cluster lifecycle; default: single.'
  exit 0
fi
export DEPLOY_CONFIG
DEPLOY_CONFIG="${2:-$DEPLOY_TOOLS/config.sh}"
while IFS= read -r key; do
  case "$key" in SGLANG_*|KUTACC_*|KUPL_*|QWEN_*) unset "$key" ;; esac
done < <(compgen -e)
unset PYTHONHOME PYTHONPATH LD_PRELOAD
unset DEPLOY_PAYLOAD_ROOT DEPLOY_RELEASE RELEASE_ID
# Ownership and topology must come from this invocation's configuration.
unset DEPLOY_MODE CLUSTER_STATE_FILE CLUSTER_TOKEN
unset DISAGGREGATION_MODE DISAGGREGATION_BOOTSTRAP_PORT DISAGGREGATION_IB_DEVICE
unset TP_SIZE PP_SIZE NNODES NODE_RANK DIST_INIT_ADDR SHM_MIB
if [[ ! -f "$DEPLOY_CONFIG" ]]; then
  echo '请指定模型配置，例如 config/model/config.qwen4_35a3b.single.sh' >&2
  exit 2
fi
DEPLOY_CONFIG=$(realpath "$DEPLOY_CONFIG")
source "$DEPLOY_CONFIG"
if [[ "${QWEN_PREFIX_CACHE:-0}" != 0 && "$action" != status && "$action" != stop ]]; then
  echo '本版保留 --disable-radix-cache。请在单机或 PD 公共配置中设置 QWEN_PREFIX_CACHE=0' >&2
  exit 2
fi
if [[ "${QWEN_DEPLOY_CONFIG:-0}" == 1 ]]; then
  source "$DEPLOY_TOOLS/tools/deployment_defaults.sh"
fi
mode=${DEPLOY_MODE:-single}
if [[ "$mode" != single && "$mode" != pd ]]; then
  echo 'DEPLOY_MODE must be single or pd' >&2
  exit 2
fi
if [[ "${SGLANG_KUNPENG_QWEN_SINGLE_DECODE_PRIORITY:-0}" == 1 ]]; then
  if [[ "$mode" != single || "${PP_SIZE:-1}" != 1 || "${NNODES:-1}" != 1 || "${IS_PREFILL:-1}" != 1 ]]; then
    echo 'Qwen single Decode-priority requires single mode, PP1, one node and IS_PREFILL=1' >&2
    exit 2
  fi
fi
if [[ "$mode" == single ]]; then
  : "${SHM_MIB:?Fill SHM_MIB for a single node; PD derives it from its role quota}"
  export SERVER_HOST="${SERVER_HOST:-0.0.0.0}"
  export SGLANG_KUNPENG_SHARED_HBW_BACKING=split
  export SGLANG_KUNPENG_SHARED_HBW_TOTAL_MIB="$SGLANG_KUNPENG_WEIGHTS_HBW_POOL_SIZE_MB"
  export SGLANG_KUNPENG_SHARED_HBW_SHM_PREFIX_MIB="$SHM_MIB"
  export SGLANG_KUNPENG_PREFILL_SHM_SIZE_MB="$SHM_MIB"
  export SGLANG_KUNPENG_DECODE_SHM_SIZE_MB="$SHM_MIB"
  export SGLANG_KUNPENG_MAX_SEQ_LEN="$CONTEXT_LENGTH"
  export SGLANG_KUNPENG_MAX_SEQ_NUM="${SGLANG_KUNPENG_MAX_SEQ_NUM:-$MAX_RUNNING_REQUESTS}"
fi
if [[ "${SGLANG_KUNPENG_QWEN4:-0}" == 1 ]]; then
  if [[ "$mode" != single || "$TP_SIZE" != 16 || "$EP_SIZE" != 16 || "$PP_SIZE" != 1 ||
        "$NNODES" != 1 || "$QWEN_KV_SWAP" != 0 || "$MAX_RUNNING_REQUESTS" -lt 1 || "$MAX_RUNNING_REQUESTS" -gt 8 ||
        "$SGLANG_KUNPENG_KV_SHARE_GROUP" != 4 || "$SGLANG_KUNPENG_INDEXER_SHARE_GROUP" != 8 ]]; then
    echo 'Qwen4 requires a single TP16/EP16 node, 1..8 requests, DDR groups 4/8 and KV swap off' >&2
    exit 2
  fi
fi
start_driver_log() {
  : "${DEPLOY_DIR:?Fill DEPLOY_DIR in config.sh}"
  mkdir -p "$DEPLOY_DIR/logs/driver"
  local driver_log="$DEPLOY_DIR/logs/driver/${action}_$(hostname)_$(date +%Y%m%d_%H%M%S)_$$.log"
  exec > >("$CLIENT_PYTHON" -B -S "$DEPLOY_TOOLS/tools/runtime_logging.py" "$driver_log") 2>&1
}
if [[ "$action" == prune ]]; then
  exec "$CLIENT_PYTHON" -B -S "$DEPLOY_TOOLS/tools/prune_logs.py" "${@:3}"
fi
: "${DEPLOY_DIR:?Fill DEPLOY_DIR in config.sh}"
export WORK_ROOT="$DEPLOY_DIR/instances"
export TILING_FILE="$DEPLOY_TOOLS/tools/gemm_tiling.plan"
export CHAT_TEMPLATE="$DEPLOY_TOOLS/tools/chat_template_no_think_default.jinja"
if [[ "$action" == build || "$action" == pack || "$action" == update || "$action" == deploy ]]; then
  if [[ -f "$DEPLOY_TOOLS/RUNTIME_LOCK.json" ]]; then
    echo '请在 SGLang 源码的 deploy 目录构建，已发布版本只供运行' >&2
    exit 1
  fi
  export KERNEL_BUILD_RECEIPT="${KERNEL_BUILD_RECEIPT:-$DEPLOY_DIR/KERNEL_BUILD.json}"
  export KERNEL_PACKAGE_ROOT="${BUILD_CACHE_DIR:-$DEPLOY_DIR/build}/kernel"
  if [[ "$action" == pack && -f "$KERNEL_BUILD_RECEIPT" ]]; then
    KERNEL_PACKAGE_ROOT=$("$CLIENT_PYTHON" -B -S -c 'import json,sys; print(json.load(open(sys.argv[1]))["kernel_root"])' "$KERNEL_BUILD_RECEIPT")
  fi
  if [[ "$action" == deploy ]]; then
    DEPLOY_RELEASE=$("$CLIENT_PYTHON" -u -B -S "$DEPLOY_TOOLS/tools/package.py" --deploy --update "${@:3}")
    action=start
    set -- start "$DEPLOY_CONFIG"
  fi
fi

# Instance state and stop requests stay at the stable root across publications.
case "$action" in
  start|check|verify|deps)
    if [[ -f "$DEPLOY_TOOLS/RUNTIME_LOCK.json" ]]; then
      DEPLOY_RELEASE="$(dirname "$DEPLOY_TOOLS")"
    elif [[ -n "${QWEN_MODEL_CONFIG:-}" && -z "${DEPLOY_RELEASE:-}" ]]; then
      DEPLOY_RELEASE=$("$CLIENT_PYTHON" -B -S "$DEPLOY_TOOLS/tools/releases.py")
    fi
    if [[ -n "${QWEN_MODEL_CONFIG:-}" && -n "${DEPLOY_RELEASE:-}" && ! -f "$DEPLOY_TOOLS/RUNTIME_LOCK.json" ]]; then
      # Launch with the selected tools and defaults, keeping the caller's editable config.
      if [[ ! -f "$DEPLOY_RELEASE/release/RUNTIME_LOCK.json" ]]; then
        echo "版本缺少 RUNTIME_LOCK.json，请检查 $DEPLOY_RELEASE" >&2
        exit 2
      fi
      exec bash "$DEPLOY_RELEASE/release/run.sh" "$action" "$DEPLOY_CONFIG" "${@:3}"
    fi
    if [[ "$action" == check ]]; then
      export DEPLOY_RELEASE
      "$CLIENT_PYTHON" -B -S "$DEPLOY_TOOLS/tools/runtime_contract.py"
      if [[ -z "${DEPLOY_RELEASE:-}" && ! -f "$DEPLOY_DIR/release/RUNTIME_LOCK.json" ]]; then
        echo '构建前路径检查通过。完成 pack 后再次 check 检查应用与节点资源。'
        exit 0
      fi
    fi
    if [[ -z "${DEPLOY_RELEASE:-}" && "$action" != deps && ! -f "$DEPLOY_DIR/release/RUNTIME_LOCK.json" ]]; then
      echo '未找到应用版本。请先在源码目录执行 bash run.sh update 并传入模型配置路径。' >&2
      exit 2
    fi
    export DEPLOY_RELEASE="${DEPLOY_RELEASE:-$DEPLOY_DIR}"
    export DEPLOY_PAYLOAD_ROOT="$DEPLOY_RELEASE/release"
    export SGLANG_SOURCE="$DEPLOY_PAYLOAD_ROOT/app/sglang"
    export KERNEL_PACKAGE_ROOT="$DEPLOY_PAYLOAD_ROOT/app/kernel"
    export TILING_FILE="$DEPLOY_PAYLOAD_ROOT/tools/gemm_tiling.plan"
    export CHAT_TEMPLATE="$DEPLOY_PAYLOAD_ROOT/tools/chat_template_no_think_default.jinja"
    ;;
esac
if [[ "$mode" == pd ]]; then
  case "$action" in
    plan|check|start|status|stop)
      if [[ $# -ne 2 ]]; then
        echo 'PD lifecycle expects: run.sh ACTION /path/to/config.sh' >&2
        exit 2
      fi
      export PD_BASE_CONFIG="$DEPLOY_CONFIG"
      if [[ "$action" == start ]]; then start_driver_log; fi
      exec "${PD_CONTROL_PYTHON:-${CLIENT_PYTHON:-/usr/bin/python3}}" -u -B -S \
        "$DEPLOY_TOOLS/tools/pd_cluster.py" "$action"
      ;;
    build|pack|update) ;;
    *) echo 'PD mode supports deploy|build|pack|update|plan|check|start|status|stop|prune; send requests to the router.' >&2; exit 2 ;;
  esac
elif [[ "$action" == plan ]]; then
  echo 'plan requires DEPLOY_MODE=pd in config' >&2
  exit 2
fi
start_driver_log
case "$action" in
  build) exec "$CLIENT_PYTHON" -u -B -S "$DEPLOY_TOOLS/tools/build_kernel.py" "${@:3}" ;;
  pack) exec "$CLIENT_PYTHON" -u -B -S "$DEPLOY_TOOLS/tools/package.py" "${@:3}" ;;
  update) exec "$CLIENT_PYTHON" -u -B -S "$DEPLOY_TOOLS/tools/package.py" --update "${@:3}" ;;
  deps|verify|check|start|request|bench|status|stop)
    exec "$CLIENT_PYTHON" -u -B -S "$DEPLOY_TOOLS/start.py" "$action" "${@:3}" ;;
  *) echo "Unknown action: $action" >&2; exit 2 ;;
esac
