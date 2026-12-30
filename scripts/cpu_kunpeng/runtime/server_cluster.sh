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

#!/bin/bash
# server_cluster.sh - Single node execution for SGLang (prefill/decode/native).
# Invoked remotely by runtime/launch_cluster.sh, one per cluster node.
# Router (gateway) is launched by runtime/server_router.sh instead.
# Tokenizer HTTP servers are launched by runtime/server_tokenizer.sh instead.
# Usage: bash runtime/server_cluster.sh <role> <dp_rank> <log_path> [instance]

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 <role> <dp_rank> <log_path> [instance]" >&2
    exit 1
fi

ROLE="$1"
# NOTE: $2 is the NODE index inside the role's NODE_IPS_LIST (0..WORLD_SIZE-1),
# NOT the data-parallel rank. The true dp/pp/tp identity of each launched
# process is derived below from (node index, rank-in-node).
NODE_RANK="$2"
LOG_PATH="$3"
INSTANCE="${4:-}"
IP="$(ifconfig enp26s0f0 2>/dev/null | grep -oP '(?<=inet\s)\d+(\.\d+){3}')"

# Source environment config (exports CONDA_ACTIVATE_CMD, PYTHON_SCRIPT, etc.)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/env.sh" "$ROLE" "$INSTANCE" || exit 1

# Log sub-dirs of this run's role dir: env dumps and server stdout/stderr are
# kept apart from the ssh transport logs written by the launching node.
LOG_ENV_PATH="$LOG_PATH/env"
LOG_RUNTIME_PATH="$LOG_PATH/runtime"
mkdir -p "$LOG_ENV_PATH" "$LOG_RUNTIME_PATH"

# --- /dev/shm hygiene -------------------------------------------------------
# Every run leaves POSIX shm behind: our sgkv* KV segments, psm_* Python
# shared-memory buffers (ShmBroadcast creates them anonymously) and
# shm_mmap_*. A crashed rank never unlinks them, and leftover segments keep
# whole NUMA nodes mapped, which trips the KV-share capacity pre-check on the
# next start. These boxes are dedicated, so wipe the directory before any rank
# of this node starts. SGLANG_KUNPENG_CLEAR_SHM=0 keeps the segments.
if [[ "${SGLANG_KUNPENG_CLEAR_SHM:-1}" != "0" ]]; then
    if pgrep -f "sglang[_.:]" >/dev/null 2>&1; then
        echo "WARNING: sglang is still running on $(hostname); clearing /dev/shm anyway"
    fi
    _shm_used=$(du -sh /dev/shm 2>/dev/null | cut -f1)
    echo "[$(date +%T)] clearing /dev/shm on $(hostname) (was ${_shm_used:-unknown})"
    clean_shm_dev
fi

# Non-root mode: all privileged setup goes through the site root proxy.
# sgl_hugepage_perm.sh opens /dev/zdax so kupl can use SLS instead of posix;
# SDMA needs insmod and /dev/mem register writes for the driver reload and
# threshold setup.
if [[ "${SGLANG_ENABLE_NOROOT_USER:-0}" == "1" ]]; then
    noroot_proxy_run sgl_reload_sdma.sh
    noroot_proxy_run sgl_reload_zcopy.sh
    noroot_proxy_run sgl_hugepage_perm.sh
    noroot_proxy_run sdma_threshold.sh
else
    rmmod sdma_dae 2>/dev/null || true
    insmod "$SDMA_KO_PATH" safe_mode=0 share_chns=160
fi

# Base arguments common to both roles
BASE_ARGS=(
    --model "$MODEL_PATH"
    --device cpu
    --trust-remote-code
    --attention-backend kunpeng_cpu
    --moe-a2a-backend kunpeng_cpu
    --host "$IP"
    --dist-init-addr "$MASTER_ADDR:$MASTER_PORT"
    --nnodes "$WORLD_SIZE"
    --node-rank "$NODE_RANK"
    --dist-timeout 600
    --dp-size "$DP_SIZE"
    --tp-size "$TP_SIZE"
    --ep-size "$EP_SIZE"
    --pp-size "$PP_SIZE"
    --page-size 64
    --mem-fraction-static 0.88
    --chunked-prefill-size $((CHUNKED_PREFILL_SIZE_PER_DP * DP_SIZE))
    --skip-server-warmup
    --disable-custom-all-reduce
    --enable-dp-attention
    --enable-dp-lm-head
    --enable-dp-mlp
    --enable-dp-attention-local-control-broadcast
    --quantization w8a8_int8
    ${LOAD_FORMAT:+--load-format "$LOAD_FORMAT"}
    ${CHAT_TEMPLATE:+--chat-template "$CHAT_TEMPLATE"}
    ${TOOL_CALL_PARSER:+--tool-call-parser "$TOOL_CALL_PARSER"}
    ${REASONING_PARSER:+--reasoning-parser "$REASONING_PARSER"}
    --stream-interval "$STREAM_INTERVAL"
    --log-level "${LOG_LEVEL:-info}"
)

# Prefill waits at every forward on the 256-rank MoE barrier for the slowest
# DP group; a multi-minute local tail in one group otherwise kills the whole
# cluster at the default 300s watchdog. Decode/native keep the default.
if [[ "$ROLE" == "prefill" ]]; then
    BASE_ARGS+=(--watchdog-timeout "${PREFILL_WATCHDOG_TIMEOUT:-300}")
fi

# Request logging (inputs/outputs of all requests), gated by LOG_REQUESTS
if [[ "${LOG_REQUESTS:-0}" == "1" ]]; then
    BASE_ARGS+=(
        --log-requests
        --log-requests-level "${LOG_REQUESTS_LEVEL:-3}"
        --log-requests-format "${LOG_REQUESTS_FORMAT:-json}"
        # LOG_REQUESTS_TARGET holds space-separated targets ("stdout" and/or
        # dirs); empty falls back to a request_log/ subdir of this run's log dir
        --log-requests-target ${LOG_REQUESTS_TARGET:-"$LOG_PATH/request_log"}
    )
fi

# Per-request time stats logging, gated by SGLANG_ENABLE_REQUEST_TIME_STATS_LOGGING
if [[ "${SGLANG_ENABLE_REQUEST_TIME_STATS_LOGGING:-0}" == "1" ]]; then
    BASE_ARGS+=(--enable-request-time-stats-logging)
fi

# Add redundant experts only when enabled (REDUNDANT_EXPERTS > 0)
if [[ "${REDUNDANT_EXPERTS:-0}" -gt 0 ]]; then
    BASE_ARGS+=(--ep-num-redundant-experts "$REDUNDANT_EXPERTS")
fi

# Redundant experts require a dispatch algorithm; default to static
# when EP_DISPATCH_ALGORITHM is not set.
if [[ -n "${EP_DISPATCH_ALGORITHM:-}" ]] || [[ "${REDUNDANT_EXPERTS:-0}" -gt 0 ]]; then
    BASE_ARGS+=(--ep-dispatch-algorithm "${EP_DISPATCH_ALGORITHM:-static}")
fi

# Pass expert-location mapping file (JSON/PT) to --init-expert-location when set
if [[ -n "${INIT_EXPERT_LOCATION:-}" ]]; then
    BASE_ARGS+=(--init-expert-location "$INIT_EXPERT_LOCATION")
fi

# Static EPLB heat recording and import options
if [[ -n "${EXPERT_DISTRIBUTION_RECORDER_MODE:-}" ]]; then
    BASE_ARGS+=(--expert-distribution-recorder-mode "$EXPERT_DISTRIBUTION_RECORDER_MODE")
fi
if [[ -n "${EXPERT_DISTRIBUTION_RECORDER_BUFFER_SIZE:-}" ]]; then
    BASE_ARGS+=(--expert-distribution-recorder-buffer-size "$EXPERT_DISTRIBUTION_RECORDER_BUFFER_SIZE")
fi
if [[ -n "${EPLB_REBALANCE_NUM_ITERATIONS:-}" ]]; then
    BASE_ARGS+=(--eplb-rebalance-num-iterations "$EPLB_REBALANCE_NUM_ITERATIONS")
fi
if [[ -n "${EPLB_ALGORITHM:-}" ]]; then
    BASE_ARGS+=(--eplb-algorithm "$EPLB_ALGORITHM")
fi

# Disable radix cache
if [[ "$SGLANG_DISABLE_RADIX_CACHE" == "1" ]]; then
    BASE_ARGS+=(--disable-radix-cache)
fi

# Enable Prometheus metrics
if [[ "${SGLANG_ENABLE_METRICS:-0}" == "1" ]]; then
    BASE_ARGS+=(--enable-metrics)
fi

# Disable overlap schedule
if [[ "$SGLANG_ENABLE_OVERLAP" == "0" ]]; then
    BASE_ARGS+=(
        --disable-overlap-schedule
    )
fi

if [[ "$SGLANG_ENABLE_MTP" == "1" ]]; then
    BASE_ARGS+=(
        --speculative-algorithm NEXTN
        --speculative-num-steps "${SGLANG_SPECULATIVE_NUM_STEPS:-2}"
        --speculative-eagle-topk 1
    )
    # Use explicit draft model path if set; otherwise omit the argument
    # (DeepSeek MTP falls back to MODEL_PATH automatically).
    if [[ -n "$SPECULATIVE_DRAFT_MODEL_PATH" ]]; then
        BASE_ARGS+=(--speculative-draft-model-path "$SPECULATIVE_DRAFT_MODEL_PATH")
    fi
fi

# Role-specific arguments
case "$ROLE" in
    prefill)
        SPECIFIC_ARGS=(
            --disaggregation-mode prefill
            --max-prefill-tokens $((SGLANG_KUNPENG_MAX_SEQ_NUM * SGLANG_KUNPENG_MAX_CUR_LEN))
            --max-total-tokens "${PREFILL_MAX_TOTAL_TOKENS:-131072}"
            --prefill-max-requests "$SGLANG_KUNPENG_MAX_SEQ_NUM"
            --max-running-requests $((8 * SGLANG_KUNPENG_MAX_SEQ_NUM * DP_SIZE))
            --load-balance-method "${PREFILL_LB_METHOD:-follow_bootstrap_room}"
            --enable-dynamic-batch-tokenizer
            --disaggregation-bootstrap-port "${PREFILL_BOOTSTRAP_PORT:-9001}"
        )
        ;;
    decode)
        SPECIFIC_ARGS=(
            --disaggregation-mode decode
            --max-total-tokens "${DECODE_MAX_TOTAL_TOKENS:-180000}"
            --load-balance-method round_robin
            --decode-log-interval 1
            --num-reserved-decode-tokens 1024
            --max-running-requests $((4 * SGLANG_KUNPENG_MAX_SEQ_NUM * DP_SIZE))
        )
        if [[ "${DECODE_FAKE_TRANSFER:-0}" == "1" ]]; then
            SPECIFIC_ARGS+=(--disaggregation-transfer-backend fake)
        fi
        ;;
    native)
        SPECIFIC_ARGS=(
            --disaggregation-bootstrap-port 9001
            --prefill-max-requests "$SGLANG_KUNPENG_MAX_SEQ_NUM"
            --max-prefill-tokens $((SGLANG_KUNPENG_MAX_SEQ_NUM * SGLANG_KUNPENG_MAX_CUR_LEN))   # long prompt -> 131072
            --max-total-tokens 18496    # long prompt -> 131072
            # --context-length 131072   # long prompt
            --load-balance-method round_robin
        )
        ;;
    tokenizer)
        # Tokenizer HTTP servers now live in runtime/server_tokenizer.sh,
        # invoked by runtime/launch_tokenizer.sh. server_cluster.sh no longer handles it.
        echo "Error: role 'tokenizer' is handled by runtime/server_tokenizer.sh" >&2
        exit 1
        ;;
    router)
        # Router (gateway) launch now lives in runtime/server_router.sh,
        # invoked by runtime/launch_router.sh. server_cluster.sh no longer handles it.
        echo "Error: role 'router' is handled by runtime/server_router.sh" >&2
        exit 1
        ;;
    *)
        echo "Error: unknown role '$ROLE'" >&2
        exit 1
        ;;
esac

# Kunpeng multi-level KV cache. Two layouts are supported:
#   (a) three tiers L1 DDR -> L2 DDR -> L3 storage (default)
#   (b) two tiers L1 DDR -> L3 storage, no L2 pool at all
#       (KUNPENG_HICACHE_L1L3=1): the L2 pool and all of its machinery are gone,
#       only a fixed flat I/O buffer is kept as the L3 bounce target.
# Only the prefill and native roles participate. KUNPENG_HICACHE_BACKEND picks
# the L3 store (default: file, which then requires KUNPENG_HICACHE_L3_DIR):
#   file     per-page files under KUNPENG_HICACHE_L3_DIR (a directory shared by
#            all prefill nodes). layer_first.
#   mooncake mooncake store master (launch.sh mooncake / launch.sh all); in the
#            three-tier layout the store is page_first-only, so the host pool
#            switches layout; the two-tier layout has no host pool to lay out.
# Disabled unless ENABLE_KUNPENG_HICACHE=1.
if [[ ( "$ROLE" == "prefill" || "$ROLE" == "native" ) && "${ENABLE_KUNPENG_HICACHE:-0}" == "1" ]]; then
    HICACHE_BACKEND="${KUNPENG_HICACHE_BACKEND:-file}"
    BASE_ARGS+=(
        --enable-hierarchical-cache
        --hicache-io-backend kunpeng
        --hicache-write-policy "${KUNPENG_HICACHE_WRITE_POLICY:-write_through}"
    )
    if [[ "${KUNPENG_HICACHE_L1L3:-1}" == "1" ]]; then
        # L2 pool removed: no --hicache-size / --hicache-ratio / --hicache-mem-layout
        # (there is no host pool to size or lay out), and no host DRAM beyond the
        # fixed flat I/O buffer.
        export SGLANG_KUNPENG_HICACHE_L1L3_ONLY=1
        if [[ -n "${KUNPENG_HICACHE_IO_BATCH_PAGES:-}" ]]; then
            export SGLANG_KUNPENG_HICACHE_IO_BATCH_PAGES="${KUNPENG_HICACHE_IO_BATCH_PAGES}"
        fi
    else
        if [[ "$HICACHE_BACKEND" == "mooncake" ]]; then
            HICACHE_MEM_LAYOUT="page_first"
        else
            HICACHE_MEM_LAYOUT="layer_first"
        fi
        BASE_ARGS+=(--hicache-mem-layout "$HICACHE_MEM_LAYOUT")
        if [[ -n "${KUNPENG_HICACHE_SIZE:-}" ]]; then
            BASE_ARGS+=(--hicache-size "$KUNPENG_HICACHE_SIZE")
        else
            BASE_ARGS+=(--hicache-ratio "${KUNPENG_HICACHE_RATIO:-1.0}")
        fi
    fi
    HICACHE_EXTRA_CONFIG_JSON=""
    if [[ -n "${KUNPENG_HICACHE_EXTRA_CONFIG:-}" ]]; then
        HICACHE_EXTRA_CONFIG_JSON="$KUNPENG_HICACHE_EXTRA_CONFIG"
    elif [[ "${KUNPENG_HICACHE_PREFETCH_POLICY:-timeout}" == "timeout" ]]; then
        t_base="${KUNPENG_HICACHE_PREFETCH_TIMEOUT_BASE:-2}"
        t_per_k="${KUNPENG_HICACHE_PREFETCH_TIMEOUT_PER_KI_TOKEN:-0.5}"
        for v in "$t_base" "$t_per_k"; do
            if [[ ! "$v" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
                echo "Error: prefetch timeout must be a number, got '$v'" >&2
                exit 1
            fi
        done
        HICACHE_EXTRA_CONFIG_JSON="{\"prefetch_timeout_base\": $t_base, \"prefetch_timeout_per_ki_token\": $t_per_k}"
    fi
    if [[ -n "$HICACHE_EXTRA_CONFIG_JSON" ]]; then
        BASE_ARGS+=(--hicache-storage-backend-extra-config "$HICACHE_EXTRA_CONFIG_JSON")
    fi
    case "$HICACHE_BACKEND" in
        mooncake)
            # MOONCAKE_MASTER* come from env_base.sh / .user_env.sh.
            BASE_ARGS+=(
                --hicache-storage-backend mooncake
                --hicache-storage-prefetch-policy "${KUNPENG_HICACHE_PREFETCH_POLICY:-timeout}"
            )
            ;;
        file)
            if [[ -z "${KUNPENG_HICACHE_L3_DIR:-}" ]]; then
                echo "Error: KUNPENG_HICACHE_L3_DIR must be set when" >&2
                echo "       ENABLE_KUNPENG_HICACHE=1 and KUNPENG_HICACHE_BACKEND=file" >&2
                exit 1
            fi
            mkdir -p "$KUNPENG_HICACHE_L3_DIR"
            export SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR="$KUNPENG_HICACHE_L3_DIR"
            BASE_ARGS+=(
                --hicache-storage-backend file
                --hicache-storage-prefetch-policy "${KUNPENG_HICACHE_PREFETCH_POLICY:-timeout}"
            )
            ;;
        *)
            echo "Error: unknown KUNPENG_HICACHE_BACKEND '$HICACHE_BACKEND' (expected file or mooncake)" >&2
            exit 1
            ;;
    esac
fi

# Build IB device args based on role.
IB_DEVICE_ALL="roceroh0,roceroh1,roceroh2,roceroh3,roceroh4,roceroh5,roceroh6,roceroh7"

# Record this node's invocation and full environment for debugging
# (written after env.sh sourcing so all role config is captured).
{
    echo "[$(date +%T)] invocation: $0 $*"
    echo "[$(date +%T)] role=$ROLE node_rank=$NODE_RANK instance=${INSTANCE:-} world_size=${WORLD_SIZE:-}"
    echo "---- environment ----"
    env | sort
} > "$LOG_ENV_PATH/env_node${NODE_RANK}_$IP.log"

# Optional LD_PRELOAD for the rank server processes only (e.g. kqmalloc).
# Anything already in LD_PRELOAD is kept after it.
# Enable by setting either SGLANG_KUNPENG_RANK_LD_PRELOAD (explicit .so path,
# takes precedence) or KQMALLOC_PATH (install prefix or .so file).  If neither
# is set, ranks start exactly as before with no LD_PRELOAD injection.
# Under NUMA duplication each rank prefers its own NUMA-local copy inside
# dist/sglang_server_tp<N>/_internal/ (the same convention update.sh uses for
# libkutacc/libkupl), falling back to the resolved shared library path.
_rank_preload_src=""
if [[ -n "${SGLANG_KUNPENG_RANK_LD_PRELOAD:-}" ]]; then
    if [[ -f "$SGLANG_KUNPENG_RANK_LD_PRELOAD" ]]; then
        _rank_preload_src="$SGLANG_KUNPENG_RANK_LD_PRELOAD"
    else
        echo "[$(date +%T)] WARNING: SGLANG_KUNPENG_RANK_LD_PRELOAD=$SGLANG_KUNPENG_RANK_LD_PRELOAD not found; rank LD_PRELOAD disabled" >&2
    fi
elif [[ -n "${KQMALLOC_PATH:-}" ]]; then
    if [[ -f "$KQMALLOC_PATH" ]]; then
        _rank_preload_src="$KQMALLOC_PATH"
    else
        for _cand in \
            "$KQMALLOC_PATH/lib/libkqmalloc.so" \
            "$KQMALLOC_PATH/libkqmalloc.so" \
            "$KQMALLOC_PATH/HIP11/lib/libkqmalloc.so"; do
            if [[ -f "$_cand" ]]; then
                _rank_preload_src="$_cand"
                break
            fi
        done
    fi
    if [[ -z "$_rank_preload_src" ]]; then
        echo "[$(date +%T)] WARNING: no libkqmalloc.so found under KQMALLOC_PATH=$KQMALLOC_PATH; rank LD_PRELOAD disabled" >&2
    fi
fi
RANK_PRELOAD_ENV=()
if [[ -n "$_rank_preload_src" ]]; then
    _rank_preload="$_rank_preload_src"
    if [[ -n "${LD_PRELOAD:-}" ]]; then
        _rank_preload="$_rank_preload:$LD_PRELOAD"
    fi
    RANK_PRELOAD_ENV=(env "LD_PRELOAD=$_rank_preload")
fi
BASE_RANK_PRELOAD_ENV=("${RANK_PRELOAD_ENV[@]}")

if [[ "$SGLANG_ENABLE_BINARY_LAUNCH" == "1" ]]; then
    # ── Log naming: translate (node index, rank-in-node) into the true
    # (dp, pp, attn-tp) identity so every log file is named after its real rank.
    # Global ranks are node-major: g = NODE_RANK * LOCAL_WORLD_SIZE + tp_rank_in_node.
    #
    # Two PP layouts:
    # - Legacy node-block (SGLANG_KUNPENG_PP_LAYOUT=0): PP stages are
    #   contiguous chunks of TP_SIZE ranks (pp = g / TP_SIZE); inside one pp stage
    #   each DP group owns ATTENTION_TP_SIZE consecutive ranks
    #   (dp = (g % TP_SIZE) / ATTENTION_TP_SIZE, tp = (g % TP_SIZE) % ATTENTION_TP_SIZE).
    #   E.g. TP=256 DP=32 PP=2 on 32 nodes: node 0..15 = pp0, node 16..31 = pp1.
    # - In-node interleave (SGLANG_KUNPENG_PP_LAYOUT=1): every node hosts
    #   all PP stages; rin 0..(LRPS-1) -> PP0, next LRPS ranks -> PP1
    #   (LRPS = LOCAL_WORLD_SIZE / PP_SIZE).  Stage-local tp =
    #   NODE_RANK*LRPS + (rin % LRPS); dp = stage_tp / ATTENTION_TP_SIZE,
    #   tp = stage_tp % ATTENTION_TP_SIZE.  E.g. TP=256 DP=32 PP=2 on 32 nodes:
    #   LOCAL_WORLD_SIZE=16, LRPS=8, ATTENTION_TP_SIZE=8 -> dp = NODE_RANK.
    LOCAL_WORLD_SIZE=$((TP_SIZE * PP_SIZE / WORLD_SIZE))
    ATTENTION_TP_SIZE=$((TP_SIZE / DP_SIZE))
    # In-node interleave flag: SGLANG_KUNPENG_PP_LAYOUT=1 (or "interleave").
    _PP_INTERLEAVE=0
    if [[ "${SGLANG_KUNPENG_PP_LAYOUT:-0}" == "1" || "${SGLANG_KUNPENG_PP_LAYOUT:-0}" == "interleave" ]]; then _PP_INTERLEAVE=1; fi
    for ((RANK_IN_NODE=0; RANK_IN_NODE < (TP_SIZE * PP_SIZE / WORLD_SIZE); RANK_IN_NODE++)); do
        # Per-rank NUMA-local copy of the rank LD_PRELOAD library (if present).
        RANK_PRELOAD_ENV=("${BASE_RANK_PRELOAD_ENV[@]}")
        if [[ "${SGLANG_ENABLE_NUMA_DUPLICATION:-0}" == "1" && -n "$_rank_preload_src" ]]; then
            _numa_preload="$PYINSTALL_PATH/dist/sglang_server_tp${RANK_IN_NODE}/_internal/$(basename "$_rank_preload_src")"
            if [[ -f "$_numa_preload" ]]; then
                _rank_preload="$_numa_preload"
                if [[ -n "${LD_PRELOAD:-}" ]]; then
                    _rank_preload="$_rank_preload:$LD_PRELOAD"
                fi
                RANK_PRELOAD_ENV=(env "LD_PRELOAD=$_rank_preload")
            fi
        fi
        if [[ "$SGLANG_ENABLE_NUMA_DUPLICATION" == "1" ]]; then
            SERVER_BIN="$PYINSTALL_PATH/dist/sglang_server_tp${RANK_IN_NODE}/sglang_server"
            # Point kuccl runtime plugin paths to this rank's NUMA-local copy.
            # kuccl_pg.py fallback: _internal/kuccl/install/{hucx,xucg}/
            if [[ "${SGLANG_ENABLE_KUCCL:-0}" == "1" ]]; then
                KUCCL_LOCAL_DIR="$PYINSTALL_PATH/dist/sglang_server_tp${RANK_IN_NODE}/_internal/kuccl"
                KUCCL_INSTALL="$KUCCL_LOCAL_DIR/install"

                export HUCX_DIR="$KUCCL_INSTALL/hucx"
                export XUCG_DIR="$KUCCL_INSTALL/xucg"

                export UCX_MODULE_DIR="${HUCX_DIR}/lib/ucx"

                export UCG_PLANC=ucx
                export UCG_PLANC_PATH="${XUCG_DIR}/lib/planc"
            
                export LD_LIBRARY_PATH="${HUCX_DIR}/lib:${XUCG_DIR}/lib:${XUCG_DIR}/lib/planc:${LD_LIBRARY_PATH:-}"
            fi
        else
            SERVER_BIN="python -m sglang.launch_server"
            if [[ "${SGLANG_ENABLE_KUCCL:-0}" == "1" ]]; then
                export PYTHONPATH="$KUCCL_PATH:${PYTHONPATH}"
            fi
        fi

        ON_PACKAGE_MEMORY_NODE=$((RANK_IN_NODE +16))
        # 2M hugepage setup needs root; under non-root deployment it goes
        # through the site root proxy.
        if [[ "${SGLANG_ENABLE_NOROOT_USER:-0}" == "1" ]]; then
            noroot_proxy_run hugepage_2m.sh 0 "${RANK_IN_NODE}"
            noroot_proxy_run hugepage_2m.sh 2020 "${ON_PACKAGE_MEMORY_NODE}"
        else
            echo 0 > /sys/devices/system/node/node${RANK_IN_NODE}/hugepages/hugepages-2048kB/nr_hugepages
            echo 2020 > /sys/devices/system/node/node${ON_PACKAGE_MEMORY_NODE}/hugepages/hugepages-2048kB/nr_hugepages
        fi

        # Per-rank IB device: map RANK_IN_NODE to an index in IB_DEVICE_ALL.
        if [[ "$ROLE" == "prefill" || "$ROLE" == "decode" ]]; then
            IFS=',' read -ra _IB_DEVS <<< "$IB_DEVICE_ALL"
            _IB_COUNT=${#_IB_DEVS[@]}
            _ATTN_TP_SIZE=$((TP_SIZE / DP_SIZE))
            if [[ "$_ATTN_TP_SIZE" == "8" ]]; then
                # attn_tp=8 (dp=32): 1 rank maps to 1 NIC, aligned with prefill attn_rank to avoid cross-subnet RDMA
                _IB_IDX=$((RANK_IN_NODE % _IB_COUNT))
            else
                # attn_tp=16 (dp=16): 2 ranks share 1 NIC (original formula)
                _IB_IDX=$((RANK_IN_NODE * _IB_COUNT / (TP_SIZE * PP_SIZE / WORLD_SIZE)))
            fi
            IB_ARGS=(--disaggregation-ib-device "${_IB_DEVS[$_IB_IDX]}")
        else
            IB_ARGS=()
        fi

        # True rank identity of this process (see the mapping above).
        if [[ ${_PP_INTERLEAVE} == 1 && ${PP_SIZE} -gt 1 ]]; then
            _RIN_PER_STAGE=$((LOCAL_WORLD_SIZE / PP_SIZE))
            PP_RANK=$((RANK_IN_NODE / _RIN_PER_STAGE))
            _RIN_IN_STAGE=$((RANK_IN_NODE % _RIN_PER_STAGE))
            _STAGE_TP=$((NODE_RANK * _RIN_PER_STAGE + _RIN_IN_STAGE))
            DP_RANK_ACTUAL=$((_STAGE_TP / ATTENTION_TP_SIZE))
            TP_RANK_ACTUAL=$((_STAGE_TP % ATTENTION_TP_SIZE))
        else
            GLOBAL_RANK=$((NODE_RANK * LOCAL_WORLD_SIZE + RANK_IN_NODE))
            PP_RANK=$((GLOBAL_RANK / TP_SIZE))
            _IN_PP=$((GLOBAL_RANK % TP_SIZE))
            DP_RANK_ACTUAL=$((_IN_PP / ATTENTION_TP_SIZE))
            TP_RANK_ACTUAL=$((_IN_PP % ATTENTION_TP_SIZE))
        fi

        _rank_log="${LOG_RUNTIME_PATH}/pp${PP_RANK}_dp${DP_RANK_ACTUAL}_tp${TP_RANK_ACTUAL}_$IP.log"
        export SGLANG_KUNPENG_HICACHE_CPU_OFFSET=$((RANK_IN_NODE * 38 + 17))
        echo "[$(date +%T)] command: ${RANK_PRELOAD_ENV[*]}${RANK_PRELOAD_ENV:+ }taskset -c $((RANK_IN_NODE * 38 + 20)) $SERVER_BIN ${BASE_ARGS[*]} ${SPECIFIC_ARGS[*]} ${IB_ARGS[*]} --tp-rank-in-node ${RANK_IN_NODE} --port $((30000 + RANK_IN_NODE))" > "$_rank_log"
        "${RANK_PRELOAD_ENV[@]}" \
        taskset -c $((RANK_IN_NODE * 38 + 20)) \
        $SERVER_BIN "${BASE_ARGS[@]}" "${SPECIFIC_ARGS[@]}" "${IB_ARGS[@]}" \
          --tp-rank-in-node ${RANK_IN_NODE} \
          --port $((30000 + RANK_IN_NODE)) \
          >> "$_rank_log" 2>&1 &
    done
else
    # Non-binary launch: sglang forks workers internally, so pass all devices
    # as comma-separated string (per-rank JSON not supported by _validate_ib_devices).
    if [[ "$ROLE" == "prefill" || "$ROLE" == "decode" ]]; then
        IB_ARGS=(--disaggregation-ib-device "$IB_DEVICE_ALL")
    else
        IB_ARGS=()
    fi

    if [[ "${SGLANG_ENABLE_KUCCL:-0}" == "1" ]]; then
        export PYTHONPATH="$KUCCL_PATH:${PYTHONPATH}"
    fi
    _node_log="$LOG_RUNTIME_PATH/${NODE_RANK}_$IP.log"
    echo "[$(date +%T)] command: ${RANK_PRELOAD_ENV[*]}${RANK_PRELOAD_ENV:+ }python -m sglang.launch_server ${BASE_ARGS[*]} ${SPECIFIC_ARGS[*]} ${IB_ARGS[*]} --port 30000" > "$_node_log"
    "${RANK_PRELOAD_ENV[@]}" \
    python -m sglang.launch_server "${BASE_ARGS[@]}" "${SPECIFIC_ARGS[@]}" "${IB_ARGS[@]}" \
      --port 30000 \
      >> "$_node_log" 2>&1 &
fi
