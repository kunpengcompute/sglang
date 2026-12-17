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
# server_tokenizer.sh - Single-node tokenizer HTTP server launcher.
# Runs ON the router node. Invoked by runtime/launch_tokenizer.sh via SSH.
# Starts the HTTP server for the given side (prefill: port 30001 / decode:
# port 30002), then polls until it is ready.
# Usage: bash runtime/server_tokenizer.sh <prefill|decode> <log_path> [instance]
#   instance (e.g. "128p") selects the per-instance env file so the
#   tokenizer points at that instance's cluster (master addr, DP size).

if [[ $# -lt 2 || $# -gt 3 || ( "$1" != "prefill" && "$1" != "decode" ) ]]; then
    echo "Usage: $0 <prefill|decode> <log_path> [instance]" >&2
    exit 1
fi

TOK_SIDE="$1"
LOG_PATH="$2"
TOK_INSTANCE="${3:-}"

# env.sh's 2nd arg for tokenizer is "<side>[_<instance>]": only that
# side's role env is loaded (with the instance file if given).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh" tokenizer "${TOK_SIDE}${TOK_INSTANCE:+_$TOK_INSTANCE}"

# ================= Router-node CPU / NUMA binding plan =================
# each NUMA = 38 cores, the last core is isolated, workers take
# 18-core halves). 16 NUMAs total (0-15). Each role (tokenizer-separate
# HTTP server) takes a contiguous 4-NUMA block:
#   base   : parent [0..17]      + bootstrap server [18..35]
#   base+1 : worker 0 [0..17]    + worker 1 [18..35]
#   base+2 : worker 2 [0..17]    + worker 3 [18..35]
#   base+3 : detokenizer (whole NUMA)
# i.e. prefill = NUMA 0-3, second prefill = NUMA 4-7, decode = NUMA 8-11;
# the decode role runs no bootstrap server (prefill-only), so its base
# upper half stays spare. NUMA 15 is left for the gateway.
# With multiple instances per side, each entry's NUMA base / HTTP port /
# bootstrap port are auto-derived from its position in INSTANCES (see
# env_prefill.sh / env_decode.sh); the values below are only fallbacks
# for when the side's role env was not sourced.
export PREFILL_NUMA_BASE="${PREFILL_NUMA_BASE:-0}"
export DECODE_NUMA_BASE="${DECODE_NUMA_BASE:-8}"
export PREFILL_BOOTSTRAP_CPU="${PREFILL_BOOTSTRAP_CPU:-$((PREFILL_NUMA_BASE * 38 + 18))}-$((PREFILL_NUMA_BASE * 38 + 35))"

# Side-specific endpoints (per-instance overridable via the side's env):
#   TOK_PORT            HTTP port on the router node (30001/30002 by default)
#   TOK_BOOTSTRAP_PORT  disaggregation bootstrap server port (9001 by default)
if [[ "$TOK_SIDE" == "prefill" ]]; then
    TOK_PORT="${PREFILL_TOK_PORT:-30001}"
    TOK_BOOTSTRAP_PORT="${PREFILL_BOOTSTRAP_PORT:-9001}"
    TOK_DP_SIZE="$PREFILL_DP_SIZE"
    TOK_DIST_ADDR="$PREFILL_MASTER_ADDR:$PREFILL_MASTER_PORT"
    TOK_NUMA_BASE="$PREFILL_NUMA_BASE"
    # Instance metadata exposed via /server_info for the gateway. The
    # tokenizer-only process runs no scheduler, so these come from the same
    # per-instance env the real prefill server uses (see server_cluster.sh).
    TOK_WORKER_PP_SIZE="${PREFILL_PP_SIZE:-1}"
    TOK_WORKER_MAX_TOTAL_NUM_TOKENS="${PREFILL_MAX_TOTAL_TOKENS:-131072}"
    export SGLANG_KUNPENG_BOOTSTRAP_SERVER_CPU="$PREFILL_BOOTSTRAP_CPU"
else
    TOK_PORT="${DECODE_TOK_PORT:-30002}"
    TOK_BOOTSTRAP_PORT="${DECODE_BOOTSTRAP_PORT:-9001}"
    TOK_DP_SIZE="$DECODE_DP_SIZE"
    TOK_DIST_ADDR="$DECODE_MASTER_ADDR:$DECODE_MASTER_PORT"
    TOK_NUMA_BASE="$DECODE_NUMA_BASE"
    TOK_WORKER_PP_SIZE="${DECODE_PP_SIZE:-1}"
    TOK_WORKER_MAX_TOTAL_NUM_TOKENS="${DECODE_MAX_TOTAL_TOKENS:-180000}"
fi

# Common args for tokenizer-side HTTP server
HTTP_COMMON_ARGS=(
    --model "$MODEL_PATH"
    --device cpu --trust-remote-code
    --host "$ROUTER_IP"
    --disaggregation-bootstrap-port "$TOK_BOOTSTRAP_PORT"
    --nnodes 1 --node-rank 0 --dist-timeout 600
    --tp-size 1
    --max-total-tokens 64
    --tokenizer-worker-num "$TOKENIZER_WORKER_NUM"
    --skip-server-warmup
    --enable-dynamic-batch-tokenizer
    --batch-notify-size "$SGLANG_KUNPENG_MAX_SEQ_NUM"
    --tokenizer-backend "${SGLANG_TOKENIZER_BACKEND:-huggingface}"
    ${CHAT_TEMPLATE:+--chat-template "$CHAT_TEMPLATE"}
    ${TOOL_CALL_PARSER:+--tool-call-parser "$TOOL_CALL_PARSER"}
    ${REASONING_PARSER:+--reasoning-parser "$REASONING_PARSER"}
)

# Enable Prometheus metrics (TTFT/time_to_first_token_seconds are observed
# here by the tokenizer manager, so this process needs --enable-metrics too).
if [[ "${SGLANG_ENABLE_METRICS:-0}" == "1" ]]; then
    HTTP_COMMON_ARGS+=(--enable-metrics)
fi

# Request logging (inputs/outputs of all requests), gated by LOG_REQUESTS.
# The HTTP server / tokenizer manager runs here in PD-separated mode, so the
# Receive/Finish request logs are emitted by this process.
if [[ "${LOG_REQUESTS:-0}" == "1" ]]; then
    # Default target: per-side (per-instance) subdir of this run's log dir, so
    # the prefill and decode tokenizer logs never share one file (both run on
    # the router node and would otherwise use the same <hostname>_0.log name).
    HTTP_COMMON_ARGS+=(
        --log-requests
        --log-requests-level "${LOG_REQUESTS_LEVEL:-3}"
        --log-requests-format "${LOG_REQUESTS_FORMAT:-json}"
        --log-requests-target ${LOG_REQUESTS_TARGET:-"$LOG_PATH/request_log/${TOK_SIDE}${TOK_INSTANCE:+_$TOK_INSTANCE}"}
    )
fi

echo "Launching $TOK_SIDE${TOK_INSTANCE:+ ($TOK_INSTANCE)} HTTP server on port $TOK_PORT..."
# Log sub-dirs of this run's role dir: env dumps and server stdout/stderr are
# kept apart from the ssh transport log written by the launching node.
LOG_ENV_PATH="$LOG_PATH/env"
LOG_RUNTIME_PATH="$LOG_PATH/runtime"
mkdir -p "$LOG_ENV_PATH" "$LOG_RUNTIME_PATH"
# Record this instance's invocation and full environment for debugging
{
    echo "[$(date +%T)] invocation: $0 $*"
    echo "[$(date +%T)] side=$TOK_SIDE instance=${TOK_INSTANCE:-} port=$TOK_PORT bootstrap_port=$TOK_BOOTSTRAP_PORT numa_base=$TOK_NUMA_BASE"
    echo "---- environment ----"
    env | sort
} > "$LOG_ENV_PATH/env_tokenizer_${TOK_SIDE}${TOK_INSTANCE:+_$TOK_INSTANCE}.log"
_tok_log="$LOG_RUNTIME_PATH/tokenizer_${TOK_SIDE}${TOK_INSTANCE:+_$TOK_INSTANCE}_http.log"
echo "[$(date +%T)] command: SGLANG_KUNPENG_TOKENIZER_BASE_NUMA=$TOK_NUMA_BASE LD_PRELOAD=$LIBPTHREAD_HOOK_PATH python -m sglang.launch_server ${HTTP_COMMON_ARGS[*]} --dp-size $TOK_DP_SIZE --port $TOK_PORT --dist-init-addr $TOK_DIST_ADDR --disaggregation-mode $TOK_SIDE" > "$_tok_log"
SGLANG_KUNPENG_TOKENIZER_BASE_NUMA="$TOK_NUMA_BASE" \
SGLANG_KUNPENG_WORKER_PP_SIZE="$TOK_WORKER_PP_SIZE" \
SGLANG_KUNPENG_WORKER_MAX_TOTAL_NUM_TOKENS="$TOK_WORKER_MAX_TOTAL_NUM_TOKENS" \
LD_PRELOAD="$LIBPTHREAD_HOOK_PATH" \
python -m sglang.launch_server \
    "${HTTP_COMMON_ARGS[@]}" \
    --dp-size "$TOK_DP_SIZE" \
    --port "$TOK_PORT" \
    --dist-init-addr "$TOK_DIST_ADDR" \
    --disaggregation-mode "$TOK_SIDE" \
>> "$_tok_log" 2>&1 &

# Poll until the HTTP server is ready (up to 30 minutes).
echo "Waiting for HTTP server on port $TOK_PORT to be ready..."
ready=0
probe_code=""
probe_interval=1
probe_deadline=$(( $(date +%s) + 1800 ))
while (( $(date +%s) < probe_deadline )); do
    probe_code="$(curl -s -o /dev/null -w '%{http_code}' --noproxy "*" --max-time 2 \
        "http://${ROUTER_IP}:${TOK_PORT}/v1/models" 2>/dev/null)"
    [[ "$probe_code" == "200" ]] && { ready=1; break; }
    sleep "$probe_interval"
    (( probe_interval = probe_interval < 10 ? probe_interval * 2 : 10 ))
done
[[ "$ready" -eq 1 ]] || {
    echo "ERROR: HTTP server on port $TOK_PORT not ready within 30 minutes (last probe: ${probe_code:-no-response} http://${ROUTER_IP}:${TOK_PORT}/v1/models)" >&2
    exit 1
}
echo "HTTP server on port $TOK_PORT ready"
