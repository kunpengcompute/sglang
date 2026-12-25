#!/bin/bash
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

# benchmark.sh - Launch GSM8K / MMLU benchmarks against the gateway.
#
# Usage:
#   bash benchmark.sh <suite> [-p|--profile] [extra python args...]
#   e.g. bash benchmark.sh sharegpt -p
#   Extra args override the defaults, e.g.:
#     bash benchmark.sh gsm8k --max-new-tokens 128 --num-questions 50
#     bash benchmark.sh mmlu  --nsub 60 --parallel 32
#   (note: use hyphens, e.g. --max-new-tokens, not --max_new_tokens)
#   -p/--profile POSTs /start_profile before the run and /stop_profile after
#   (also on failure); targets PROFILE_URLS (comma-separated, default decode
#   port -- the gateway does not proxy control endpoints).
#   --port PORT overrides the gateway port for all suites (overrides $PORT).

# SCRIPT_DIR keeps its baseline meaning: scripts/cpu_kunpeng, where env.sh and
# runtime/ live. AISBENCH_DIR is this script's own directory; all outputs are
# written below AISBENCH_DIR/logs/ so they never depend on the caller's CWD.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AISBENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ============================================================================
# Config - edit the defaults here. Env vars override them at runtime:
#   HOST, PORT, PARALLEL
#   (gsm8k) NUM_QUESTIONS, NUM_SHOTS, MAX_NEW_TOKENS, TEMPERATURE, DATA_PATH
#   (mmlu)  NTRAIN, NSUB, BACKEND, RESULT_FILE, RAW_RESULT_FILE, DATA_DIR
# ============================================================================
DEFAULT_PORT=30000                  # (both) gateway port
DEFAULT_PARALLEL=10                 # (both) client concurrency
DEFAULT_PROFILE_PORT=30002          # (profile) fallback decode tokenizer port
                                    #  (used when INSTANCES has no decode entry;
                                    #  otherwise 30001 + decode entry position)

# gsm8k
DEFAULT_NUM_QUESTIONS=100           # (gsm8k) number of questions
DEFAULT_NUM_SHOTS=5                 # (gsm8k) few-shot count
DEFAULT_MAX_NEW_TOKENS=256          # (gsm8k) max generated tokens
DEFAULT_TEMPERATURE=0               # (gsm8k) sampling temperature

# mmlu
DEFAULT_NTRAIN=2                    # (mmlu) few-shot count
DEFAULT_NSUB=3                      # (mmlu) number of subjects
DEFAULT_BACKEND=srt                 # (mmlu) backend (srt / gpt-*)
DEFAULT_RAW_RESULT_FILE=            # (mmlu) raw result output file (empty = off)

# aisbench (performance runs via ais_bench in a dedicated conda env)
DEFAULT_AIS_CONDA_ENV=ais_bench     # (aisbench) conda env that has ais_bench installed
DEFAULT_AIS_TYPE=string             # (aisbench) synthetic dataset type (string / tokenid)
DEFAULT_AIS_REQUESTS=1024           # (aisbench) total request count (RequestCount)
DEFAULT_AIS_IN_LEN=128              # (aisbench) input length min (string mode)
DEFAULT_AIS_IN_LEN_MAX=             # (aisbench) input length max (empty = fixed length)
DEFAULT_AIS_OUT_LEN=384             # (aisbench) output length min (string mode)
DEFAULT_AIS_OUT_LEN_MAX=            # (aisbench) output length max (empty = fixed length)
DEFAULT_AIS_MAX_OUT_LEN=384         # (aisbench) model-side max_out_len
DEFAULT_AIS_REQUEST_RATE=32         # (aisbench) request_rate (0 = burst, >0 = req/s)
DEFAULT_AIS_TASKSET_CPUS=266-302    # (aisbench) CPU range for taskset (empty = no binding)

# gpqa / aime26 (accuracy runs via ais_bench, same conda env as aisbench)
DEFAULT_AIS_GPQA_TASK=gpqa_gen_0_shot_cot_chat_prompt   # 198 questions (gpqa_diamond.csv)
DEFAULT_AIS_AIME26_TASK=aime2026_gen_0_shot_chat_prompt # 30 questions (aime2026.jsonl)
DEFAULT_AIS_ACC_BATCH=16            # (accuracy) client concurrency
DEFAULT_AIS_ACC_MAX_OUT_LEN=8192    # (accuracy) model-side max_out_len (upstream uses 131072)
DEFAULT_AIS_ACC_TEMPERATURE=0.0     # (accuracy) sampling temperature
DEFAULT_AIS_ACC_RETRY=0             # (accuracy) per-request retry
DEFAULT_AIS_ACC_MODEL=              # (accuracy) served model name (empty = keep config)
DEFAULT_AIS_ACC_MODEL_PATH=         # (accuracy) tokenizer dir (empty = $MODEL_PATH)
DEFAULT_AIS_ACC_IGNORE_EOS=0        # (accuracy) 0 = stop at EOS (perf uses 1)
DEFAULT_AIS_ACC_NUM_PROMPTS=        # (accuracy) first N questions (empty = all)
DEFAULT_AIS_ACC_TOP_P=1.0          # (accuracy) nucleus sampling (upstream uses 0.95)
DEFAULT_AIS_ACC_REPETITION_PENALTY=1.05  # (accuracy) 1.0 = off; >1 curbs loops

# sharegpt (perf run via the official sglang bench_serving, offline)
DEFAULT_SHAREGPT_PORT=30000         # (sharegpt) gateway port (not $DEFAULT_PORT:
                                    #  .user_env_base.sh overrides that to 30002
                                    #  for aisbench's decode-tokenizer target)
DEFAULT_SHAREGPT_BACKEND=sglang-oai # (sharegpt) bench_serving backend
DEFAULT_SHAREGPT_MODEL=glm-5.3      # (sharegpt) served model name
DEFAULT_SHAREGPT_NUM_PROMPTS=1000   # (sharegpt) number of requests
# (sharegpt) local ShareGPT JSON. Set SHAREGPT_DATASET_PATH in
# runtime/.user_env_base.sh to point at the pre-downloaded file; bench_serving
# downloads from HuggingFace only when this is empty, which offline nodes can't.
DEFAULT_SHAREGPT_DATASET_PATH=/data/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json
# (sharegpt) dataset mode: sharegpt (real conversations) or random (fixed-length
# prompts built from ShareGPT tokens). "random*" is passed through to
# bench_serving, so random-ids (pure integer tokens, no ShareGPT file) works too.
DEFAULT_SHAREGPT_DATASET_NAME=sharegpt
DEFAULT_SHAREGPT_RANDOM_INPUT_LEN=1024
DEFAULT_SHAREGPT_RANDOM_OUTPUT_LEN=1024
# 1 = strictly fixed in/out lengths; 0 = uniform in [1, full_len]
DEFAULT_SHAREGPT_RANDOM_RANGE_RATIO=1
DEFAULT_SHAREGPT_MAX_CONCURRENCY=256
# (sharegpt) per-request DP pinning for PD runs. 1 = pin every request to a
# DP rank: routed_dp_rank cycles the decode dp_size, repeated once per prefill
# instance, and the prefill hint wraps into the prefill dp_size. Sizes are
# auto-derived from the side envs; SHAREGPT_ROUTED_DP_RANK_MOD /
# SHAREGPT_PREFILL_DP_SIZE / SHAREGPT_PREFILL_INSTANCE_COUNT override them.
DEFAULT_SHAREGPT_DP_PIN=1
# (sharegpt) bench_serving built-in single-request warmup; default 0 because a
# max-length random prompt warmup is expensive when prefill is slow (just run
# the benchmark once more instead).  Set to >=1 only if you explicitly want
# the built-in warmup request.
DEFAULT_SHAREGPT_WARMUP_REQUESTS=0
# (sharegpt) client core binding. Default reuses the aisbench client range
# (DEFAULT_AIS_TASKSET_CPUS, tuned in runtime/.user_env_base.sh, e.g.
# 532-568 = NUMA 14) — a NUMA that is idle on the router node. Override with
# SHAREGPT_TASKSET_CPUS; empty = no taskset binding.

# Load environment: conda env + SGLANG_PATH / ROUTER_IP / MODEL_PATH / DATASET_PATH
source "$SCRIPT_DIR/env.sh" native
# MODEL_PATH is a plain shell var in env.sh; export it so the python subprocess sees it
export MODEL_PATH="${MODEL_PATH:-}"

# ais_bench overrides (DEFAULT_AIS_* such as the conda env name) live in their
# own snippet; load it here so the perf and accuracy suites share them.
if [[ -f "$SCRIPT_DIR/runtime/.user_env_aisbench.sh" ]]; then
    source "$SCRIPT_DIR/runtime/.user_env_aisbench.sh"
fi

SUITE="${1:-}"
shift || true

# All suites write under <script dir>/logs/, using the same date/time layout
# as benchmark/eval_router:
#   logs/<suite>/<YYYYMMDD>/<HHMMSS>/
# ais_bench-driven suites (gpqa / aime26 / aisbench) pass logs/<suite>/<YYYYMMDD>
# as --work-dir and let ais_bench append its own <YYYYMMDD>_<HHMMSS> level.
RESULTS_DIR="$AISBENCH_DIR/logs"
RUN_DATE="$(date +%Y%m%d)"
RUN_TIME="$(date +%H%M%S)"
SUITE_RESULTS="$RESULTS_DIR/$SUITE/$RUN_DATE/$RUN_TIME"

# Run a command while tee-ing its stdout/stderr into <log>; keeps the exit code
# of the command itself instead of tee's. The command runs inside the log's
# directory so tools that drop files into the CWD (bench_serving's
# sglang_<MMDD>_*.jsonl, gsm8k's tmp_output_gsm8k.txt) land in the logs tree.
run_logged() {
    local log="$1"
    shift
    local dir
    dir="$(dirname "$log")"
    mkdir -p "$dir"
    ( cd "$dir" && "$@" ) 2>&1 | tee "$log"
    return "${PIPESTATUS[0]}"
}

# ais_bench always creates its own <YYYYMMDD>_<HHMMSS> experiment dir under
# --work-dir. Hoist its contents up so the layout is
# logs/<suite>/<YYYYMMDD>/<HHMMSS>/{configs,results,summary,...}.
flatten_aisbench_workdir() {
    local wd="$1" inner items
    inner="$(ls -1dt "$wd"/[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9] 2>/dev/null | head -n1)"
    [ -n "$inner" ] || return 0
    shopt -s dotglob nullglob
    items=("$inner"/*)
    shopt -u dotglob nullglob
    if [ ${#items[@]} -gt 0 ]; then
        mv "${items[@]}" "$wd"/ 2>/dev/null || true
    fi
    rmdir "$inner" 2>/dev/null || true
}

# -p/--profile: start profiling before the suite and stop it afterwards;
# --port <PORT>: gateway port override. Remaining args go to the suite command.
PROFILE=0
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        -p|--profile)
            PROFILE=1
            shift
            ;;
        --port)
            [[ -n "${2:-}" ]] || { echo "benchmark.sh: $1 requires a port" >&2; exit 2; }
            PORT="$2"
            shift 2
            ;;
        --port=*)
            PORT="${1#*=}"
            shift
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done
set -- "${EXTRA_ARGS[@]}"

# Gateway host: $HOST > $ROUTER_IP (from env.sh) > 127.0.0.1
GATEWAY_HOST="${HOST:-${ROUTER_IP:-127.0.0.1}}"
GATEWAY_PORT="${PORT:-$DEFAULT_PORT}"
PARALLEL="${PARALLEL:-$DEFAULT_PARALLEL}"

# Profiling helpers: POST /start_profile before the run, /stop_profile after
# (including failures). PROFILE_URLS is a comma-separated base-URL list so a PD
# deployment can be profiled on both prefill and decode workers, e.g.:
#   PROFILE_URLS=http://10.36.174.1:30000,http://10.36.174.17:30000 \
#       bash benchmark.sh sharegpt -p
# Default target is the decode endpoint on the router node (the gateway does
# not proxy /start_profile). Its port is derived from the layout exactly like
# runtime/env_decode.sh: 30001 + the decode entry's global position in
# INSTANCES, so one prefill -> 30002, two prefills -> 30003.
resolve_profile_port() {
    local entry inst port
    for entry in ${INSTANCES//,/ }; do
        entry="${entry//[[:space:]]/}"
        [[ -z "$entry" ]] && continue
        [[ "${entry%%_*}" == "decode" ]] || continue
        [[ "$entry" == *_* ]] && inst="${entry#*_}" || inst=""
        port="$(SKIP_CONDA=1 bash -c "
            source '$SCRIPT_DIR/env.sh' decode '$inst' >/dev/null 2>&1
            echo \"\${DECODE_TOK_PORT:-}\"" 2>/dev/null)"
        [[ -n "$port" ]] && { echo "$port"; return; }
        break
    done
    echo "$DEFAULT_PROFILE_PORT"
}
PROFILE_PORT="${PROFILE_PORT:-$(resolve_profile_port)}"
PROFILE_URLS="${PROFILE_URLS// /}"
PROFILE_URLS="${PROFILE_URLS:-http://${GATEWAY_HOST}:${PROFILE_PORT}}"
PROFILE_STARTED=0

profile_send() {  # $1 = start|stop
    local mode="$1" path url rc=0 body='{}'
    local tmo="${PROFILE_TIMEOUT:-600}"
    path="/${mode}_profile"
    [[ "$mode" == "start" && -n "${PROFILE_OUTPUT_DIR:-}" ]] && \
        body="{\"output_dir\": \"${PROFILE_OUTPUT_DIR}\"}"
    local IFS=','
    for url in $PROFILE_URLS; do
        url="${url%/}"
        echo "[profile] $mode: $url$path (timeout ${tmo}s)" >&2
        if ! curl -fsS -m "$tmo" -X POST -H 'Content-Type: application/json' \
                -d "$body" "$url$path" >/dev/null; then
            echo "[profile] $mode failed: $url$path" >&2
            [[ "$mode" == "stop" ]] && \
                echo "[profile] stop may still be running server-side (profile dump); raise PROFILE_TIMEOUT if needed" >&2
            rc=1
        fi
    done
    return $rc
}

cleanup_profile() {
    if [[ "$PROFILE_STARTED" == "1" ]]; then
        PROFILE_STARTED=0
        profile_send stop || true
    fi
}

# First INSTANCES entry of a side ("prefill"/"decode"), echoing its instance
# suffix (empty for a bare entry). Prints nothing when the side is absent.
side_first_instance() {
    local side=$1 entry
    for entry in ${INSTANCES//,/ }; do
        entry="${entry//[[:space:]]/}"
        [[ -z "$entry" ]] && continue
        if [[ "${entry%%_*}" == "$side" ]]; then
            [[ "$entry" == *_* ]] && echo "${entry#*_}" || echo ""
            return
        fi
    done
}

# DECODE_DP_SIZE / PREFILL_DP_SIZE of a side, resolved through env.sh so
# instance files and .user_env_* overrides are honoured. Empty on failure.
side_dp_size() {
    local side=$1 inst=$2 var
    if [[ "$side" == "prefill" ]]; then var=PREFILL_DP_SIZE; else var=DECODE_DP_SIZE; fi
    SKIP_CONDA=1 bash -c "
        source '$SCRIPT_DIR/env.sh' '$side' '$inst' >/dev/null 2>&1
        echo \"\${$var:-}\"" 2>/dev/null
}

# Number of prefill entries in INSTANCES (the router round-robins over them).
prefill_instance_count() {
    local entry n=0
    for entry in ${INSTANCES//,/ }; do
        entry="${entry//[[:space:]]/}"
        [[ -z "$entry" ]] && continue
        [[ "${entry%%_*}" == "prefill" ]] && n=$((n + 1))
    done
    echo "$n"
}

show_help() {
    cat <<'EOF'
Usage: bash benchmark.sh <suite> [-p|--profile] [extra python args...]
  -p, --profile   POST /start_profile before the run, /stop_profile after
                  PROFILE_URLS: comma-separated base URLs (default decode port)
                  PROFILE_PORT: port used when PROFILE_URLS is unset (default:
                  decode tokenizer from INSTANCES, 30002 with one prefill /
                  30003 with two; --port does not affect it)
                  PROFILE_OUTPUT_DIR: optional, passed as start_profile output_dir
                  PROFILE_TIMEOUT: curl timeout in seconds (default 600;
                  /stop_profile synchronously dumps profiles and can be slow)
  --port PORT     gateway port (overrides $PORT; e.g. --port 30002)

Available test suites (6):
  gsm8k    Few-shot GSM8K evaluation
           defaults: --num-questions 100 --num-shots 5 --max-new-tokens 256
                     --temperature 0 --parallel 10
  mmlu     MMLU evaluation
           defaults: --ntrain 2 --nsub 3 --parallel 10 --backend srt
  gpqa     GPQA accuracy via ais_bench (gpqa_diamond, 198 questions).
           Needs gpqa_diamond.csv under $DATASET_PATH (see runtime/.user_env_aisbench.sh).
           defaults: batch 16, max_out_len 8192, temperature 0.0,
                     top_p 0.95, repetition_penalty 1.05
  aime26   AIME2026 accuracy via ais_bench (30 questions).
           Needs aime2026.jsonl (fields problem/answer) under $DATASET_PATH.
           defaults: same as gpqa
  sharegpt Perf run via the official sglang bench_serving on the local
           ShareGPT JSON (offline: never downloads from HuggingFace).
           Requires SHAREGPT_DATASET_PATH in runtime/.user_env_base.sh.
           SHAREGPT_DP_PIN=1 pins every request to a DP rank: routed_dp_rank
           cycles the decode dp_size, each rank repeats once per prefill
           instance, and the prefill hint wraps into the prefill dp_size
           (sizes auto-derived from the side envs).
           defaults: backend sglang-oai, model glm-5.3, dataset-name sharegpt,
           1000 prompts (SHAREGPT_DATASET_NAME=random switches to fixed-length
           random prompts built from ShareGPT tokens)
  aisbench Throughput/perf run via ais_bench (in a dedicated conda env).
           Patches the two ais_bench config files in place, switches to the
           ais_bench conda env, then runs "ais_bench --mode perf".
           defaults: string dataset, 1024 requests, in 128 / out 384

Env overrides (runtime): HOST PORT PARALLEL
  all:      outputs are always written next to this script:
            logs/<suite>/<YYYYMMDD>/<HHMMSS>/(run.log|result.jsonl)
            gpqa/aime26/aisbench let ais_bench add its own timestamp level
  gsm8k:    NUM_QUESTIONS NUM_SHOTS MAX_NEW_TOKENS TEMPERATURE DATA_PATH
  mmlu:     NTRAIN NSUB BACKEND RESULT_FILE RAW_RESULT_FILE DATA_DIR
  gpqa/aime26: AIS_CONDA_ENV AIS_BASE AIS_HOST AIS_PORT AIS_MODEL_CFG
            (work dir is fixed to logs/<suite>/<YYYYMMDD>)
            AIS_ACC_DATA_DIR (dataset dir; default
            $DATASET_PATH/aisbench/<gpqa|aime2026>)
            AIS_TASKSET_CPUS (default 266-302, empty = no binding)
            AIS_ACC_BATCH AIS_ACC_MAX_OUT_LEN AIS_ACC_TEMPERATURE
            AIS_ACC_TOP_P AIS_ACC_REPETITION_PENALTY (1.0 = off)
            AIS_ACC_RETRY AIS_ACC_IGNORE_EOS (0 = stop at EOS)
            AIS_ACC_MODEL AIS_ACC_MODEL_PATH
            AIS_ACC_NUM_PROMPTS (first N questions; injected as
            reader_cfg.test_range, empty = whole dataset)
            plus AIS_GPQA_TASK / AIS_AIME26_TASK to point at a different
            ais_bench dataset task name

  sharegpt: SHAREGPT_BACKEND SHAREGPT_MODEL SHAREGPT_NUM_PROMPTS
            SHAREGPT_DATASET_NAME (sharegpt / random / random-ids)
            SHAREGPT_RANDOM_INPUT_LEN SHAREGPT_RANDOM_OUTPUT_LEN
            SHAREGPT_RANDOM_RANGE_RATIO (1=fixed, 0=uniform 1..len)
            SHAREGPT_MAX_CONCURRENCY
            SHAREGPT_DATASET_PATH (dataset path default is in this script;
            tokenizer reuses ST_TOKENIZER, i.e. $MODEL_PATH; port defaults to
            the gateway's 30000 and is overridden by PORT)
            SHAREGPT_TASKSET_CPUS (default = aisbench's
            DEFAULT_AIS_TASKSET_CPUS, the router node's idle NUMA;
            empty = no taskset binding)
            SHAREGPT_DP_PIN (1 = per-request DP pinning; sizes auto-derived,
            override with SHAREGPT_ROUTED_DP_RANK_MOD /
            SHAREGPT_PREFILL_DP_SIZE / SHAREGPT_PREFILL_INSTANCE_COUNT)
            SHAREGPT_REQUEST_RATE (req/s; empty or inf = send all at once)
            SHAREGPT_START_INDEX (skip first N requests; keeps DP pin index)
            SHAREGPT_CACHE_HIT_RATE (0..1, random/random-ids only; token-level
            prefix hit: keep leading hit_rate tokens, mutate boundary suffix;
            1.0 = canonical prompts; requires them already cached)
            SHAREGPT_CACHE_MISS_NONCE (optional fixed nonce; default random)
            SHAREGPT_CACHE_MISS_STATE (default
            $TMPDIR/sglang_bench_prefix_cache_marker_state.json)
            SHAREGPT_WARMUP_REQUESTS (default 0 = no built-in warmup)
  aisbench: AIS_CONDA_ENV AIS_BASE (default: auto-detected from the conda env)
            AIS_TYPE AIS_REQUESTS AIS_IN_LEN AIS_IN_LEN_MAX
            AIS_OUT_LEN AIS_OUT_LEN_MAX AIS_MAX_OUT_LEN AIS_BATCH
            AIS_TEMPERATURE AIS_IGNORE_EOS(0/1) AIS_TRUST_REMOTE_CODE(0/1)
            AIS_REQUEST_RATE (0=burst, >0 = req/s)
            AIS_REQUEST_SIZE AIS_PREFIX_LEN (tokenid mode)
            AIS_MODEL_CFG AIS_DATASET_CFG AIS_WORK_DIR
            AIS_TASKSET_CPUS (default 266-302, empty = no taskset binding)
  aisbench extra args are forwarded to ais_bench, e.g.:
    bash benchmark.sh aisbench --num-prompts 512
    bash benchmark.sh aisbench --debug

Examples:
  bash benchmark.sh gsm8k --max-new-tokens 128 --num-questions 50
  bash benchmark.sh mmlu  --nsub 60 --parallel 32
  bash benchmark.sh mmlu -h    # show the mmlu python script's own args
  SHAREGPT_NUM_PROMPTS=2000 bash benchmark.sh sharegpt
  SHAREGPT_DP_PIN=1 bash benchmark.sh sharegpt     # pin rank per request
  SHAREGPT_DATASET_NAME=random bash benchmark.sh sharegpt \
      --output-file /tmp/collect.jsonl
  AIS_REQUESTS=512 AIS_IN_LEN=1024 AIS_OUT_LEN=256 bash benchmark.sh aisbench
  bash benchmark.sh gpqa                    # GPQA diamond, 198 questions
  bash benchmark.sh aime26                   # AIME2026, 30 questions
  AIS_ACC_MAX_OUT_LEN=131072 bash benchmark.sh gpqa
EOF
}

if [[ -z "$SUITE" ]]; then
    show_help >&2
    exit 1
fi

# Validate the suite before touching the profiler, then start profiling if
# -p/--profile was given; the EXIT trap stops it even when the suite fails.
case "$SUITE" in
    -h|--help|help)
        show_help
        exit 0
        ;;
    gsm8k|mmlu|gpqa|aime26|aisbench|sharegpt) ;;
    *)
        echo "Unknown suite: '$SUITE'" >&2
        show_help >&2
        exit 1
        ;;
esac

echo "[benchmark] logs: $SUITE_RESULTS" >&2

if [[ "$PROFILE" == "1" ]]; then
    command -v curl >/dev/null 2>&1 || {
        echo "benchmark.sh: -p/--profile requires curl" >&2
        exit 2
    }
    trap cleanup_profile EXIT
    profile_send start || exit 1
    PROFILE_STARTED=1
fi

case "$SUITE" in
    -h|--help|help)
        show_help
        exit 0
        ;;
    gsm8k)
        run_logged "$SUITE_RESULTS/run.log" \
            python "$SGLANG_PATH/python/sglang/test/few_shot_gsm8k.py" \
            --num-questions "${NUM_QUESTIONS:-$DEFAULT_NUM_QUESTIONS}" \
            --num-shots "${NUM_SHOTS:-$DEFAULT_NUM_SHOTS}" \
            --max-new-tokens "${MAX_NEW_TOKENS:-$DEFAULT_MAX_NEW_TOKENS}" \
            --temperature "${TEMPERATURE:-$DEFAULT_TEMPERATURE}" \
            --host "http://${GATEWAY_HOST}" \
            --port "$GATEWAY_PORT" \
            --data-path "${DATA_PATH:-$DATASET_PATH/gsm8k/test.jsonl}" \
            --parallel "$PARALLEL" \
            "$@"
        rc=$?
        # few_shot_gsm8k.py always dumps to tmp_output_gsm8k.txt (now inside
        # SUITE_RESULTS thanks to run_logged); give it a stable name.
        gsm8k_dump="$SUITE_RESULTS/tmp_output_gsm8k.txt"
        [ -f "$gsm8k_dump" ] && mv -f "$gsm8k_dump" "$SUITE_RESULTS/result.txt"
        exit "$rc"
        ;;
    mmlu)
        raw_result_args=()
        if [[ -n "${RAW_RESULT_FILE:-$DEFAULT_RAW_RESULT_FILE}" ]]; then
            raw_result_args=(--raw-result-file "${RAW_RESULT_FILE:-$DEFAULT_RAW_RESULT_FILE}")
        fi
        # Default result file lives under logs/mmlu/<date>/<time>/.
        MMLU_RESULT_FILE="${RESULT_FILE:-$SUITE_RESULTS/result.jsonl}"
        mkdir -p "$(dirname "$MMLU_RESULT_FILE")"
        run_logged "$SUITE_RESULTS/run.log" \
            python "$SGLANG_PATH/benchmark/mmlu/bench_sglang.py" \
            --parallel "$PARALLEL" \
            --data_dir "${DATA_DIR:-$DATASET_PATH/mmlu}" \
            --ntrain "${NTRAIN:-$DEFAULT_NTRAIN}" \
            --port "$GATEWAY_PORT" \
            --host "http://${GATEWAY_HOST}" \
            --nsub "${NSUB:-$DEFAULT_NSUB}" \
            --backend "${BACKEND:-$DEFAULT_BACKEND}" \
            --result-file "$MMLU_RESULT_FILE" \
            "${raw_result_args[@]}" \
            "$@"
        ;;
    aisbench)
        AIS_CONDA_ENV="${AIS_CONDA_ENV:-$DEFAULT_AIS_CONDA_ENV}"
        AIS_TYPE="${AIS_TYPE:-$DEFAULT_AIS_TYPE}"
        AIS_REQUESTS="${AIS_REQUESTS:-$DEFAULT_AIS_REQUESTS}"
        AIS_IN_LEN="${AIS_IN_LEN:-$DEFAULT_AIS_IN_LEN}"
        AIS_IN_LEN_MAX="${AIS_IN_LEN_MAX:-$DEFAULT_AIS_IN_LEN_MAX}"
        [[ -z "$AIS_IN_LEN_MAX" ]] && AIS_IN_LEN_MAX="$AIS_IN_LEN"
        AIS_OUT_LEN="${AIS_OUT_LEN:-$DEFAULT_AIS_OUT_LEN}"
        AIS_OUT_LEN_MAX="${AIS_OUT_LEN_MAX:-$DEFAULT_AIS_OUT_LEN_MAX}"
        [[ -z "$AIS_OUT_LEN_MAX" ]] && AIS_OUT_LEN_MAX="$AIS_OUT_LEN"
        AIS_MAX_OUT_LEN="${AIS_MAX_OUT_LEN:-$DEFAULT_AIS_MAX_OUT_LEN}"
        AIS_REQUEST_RATE="${AIS_REQUEST_RATE:-$DEFAULT_AIS_REQUEST_RATE}"
        AIS_BATCH="${AIS_BATCH:-$AIS_REQUESTS}"
        AIS_HOST="${AIS_HOST:-$GATEWAY_HOST}"
        AIS_PORT="${AIS_PORT:-$GATEWAY_PORT}"
        AIS_TASKSET_CPUS="${AIS_TASKSET_CPUS:-$DEFAULT_AIS_TASKSET_CPUS}"
        # Short names passed to ais_bench (resolved by its own config search)
        AIS_MODEL_CFG="${AIS_MODEL_CFG:-vllm_api_stream_chat}"
        AIS_DATASET_CFG="${AIS_DATASET_CFG:-synthetic_gen}"

        # Locate the ais_bench package inside the dedicated conda env
        if [[ -z "${AIS_BASE:-}" ]]; then
            AIS_BASE=$(ls -d "$CONDA_BASE_PATH/envs/$AIS_CONDA_ENV"/lib/python*/site-packages/ais_bench 2>/dev/null | head -n1)
        fi
        if [[ -z "${AIS_BASE:-}" || ! -d "$AIS_BASE" ]]; then
            echo "Error: cannot locate ais_bench under conda env '$AIS_CONDA_ENV' (tried \$AIS_BASE='$AIS_BASE'). Set AIS_BASE manually." >&2
            exit 1
        fi

        AIS_MODEL_CFG_PATH="$AIS_BASE/benchmark/configs/models/vllm_api/$AIS_MODEL_CFG.py"
        AIS_DATASET_CFG_PATH="$AIS_BASE/datasets/synthetic/synthetic_config.py"
        AIS_DATASET_GEN_PATH="$AIS_BASE/benchmark/configs/datasets/synthetic/$AIS_DATASET_CFG.py"
        for f in "$AIS_MODEL_CFG_PATH" "$AIS_DATASET_CFG_PATH" "$AIS_DATASET_GEN_PATH"; do
            if [[ ! -f "$f" ]]; then
                echo "Error: ais_bench config file not found: $f" >&2
                exit 1
            fi
        done

        echo "[aisbench] base:     $AIS_BASE"
        echo "[aisbench] target:   $AIS_HOST:$AIS_PORT"
        echo "[aisbench] dataset:  type=$AIS_TYPE requests=$AIS_REQUESTS in=$AIS_IN_LEN..$AIS_IN_LEN_MAX out=$AIS_OUT_LEN..$AIS_OUT_LEN_MAX"
        echo "[aisbench] model:    batch_size=$AIS_BATCH max_out_len=$AIS_MAX_OUT_LEN request_rate=$AIS_REQUEST_RATE"

        # --- Patch model-side config (rewrites the whole `key=...,` line) ---
        sed -i -E "s/(host_ip=).*/\1\"$AIS_HOST\",/" "$AIS_MODEL_CFG_PATH"
        sed -i -E "s/(host_port=).*/\1$AIS_PORT,/" "$AIS_MODEL_CFG_PATH"
        sed -i -E "s/(batch_size=).*/\1$AIS_BATCH,/" "$AIS_MODEL_CFG_PATH"
        sed -i -E "s/(max_out_len=).*/\1$AIS_MAX_OUT_LEN,/" "$AIS_MODEL_CFG_PATH"
        sed -i -E "s/(request_rate=).*/\1$AIS_REQUEST_RATE,/" "$AIS_MODEL_CFG_PATH"
        if [[ -n "${AIS_TEMPERATURE:-}" ]]; then
            sed -i -E "s/(temperature[[:space:]]*=[[:space:]]*)[0-9.]+/\1$AIS_TEMPERATURE/" "$AIS_MODEL_CFG_PATH"
        fi
        if [[ -n "${AIS_IGNORE_EOS:-}" ]]; then
            if [[ "$AIS_IGNORE_EOS" == "1" ]]; then t=True; else t=False; fi
            sed -i -E "s/(ignore_eos=).*/\1$t,/" "$AIS_MODEL_CFG_PATH"
        fi
        if [[ -n "${AIS_TRUST_REMOTE_CODE:-}" ]]; then
            if [[ "$AIS_TRUST_REMOTE_CODE" == "1" ]]; then t=True; else t=False; fi
            sed -i -E "s/(trust_remote_code=).*/\1$t,/" "$AIS_MODEL_CFG_PATH"
            sed -i -E "s/(\"TrustRemoteCode\":)[^,#]*/\1 $t/" "$AIS_DATASET_CFG_PATH"
        fi

        # --- Patch dataset-side config (value-level, keeps inline comments) ---
        sed -i -E "s/(\"Type\":)[^,]*/\1\"$AIS_TYPE\"/" "$AIS_DATASET_CFG_PATH"
        sed -i -E "s/(\"RequestCount\":)[^,]*/\1 $AIS_REQUESTS/" "$AIS_DATASET_CFG_PATH"
        # Rewrite Input/Output blocks to uniform with the given min/max
        sed -i -E "/\"Input\"/,/\"Output\"/ s/(\"Method\":)[^,]*/\1 \"uniform\"/" "$AIS_DATASET_CFG_PATH"
        sed -i -E "/\"Input\"/,/\"Output\"/ s/(\"Params\":).*/\1 {\"MinValue\": $AIS_IN_LEN, \"MaxValue\": $AIS_IN_LEN_MAX}/" "$AIS_DATASET_CFG_PATH"
        sed -i -E "/\"Output\"/,/\"TokenIdConfig\"/ s/(\"Method\":)[^,]*/\1 \"uniform\"/" "$AIS_DATASET_CFG_PATH"
        sed -i -E "/\"Output\"/,/\"TokenIdConfig\"/ s/(\"Params\":).*/\1 {\"MinValue\": $AIS_OUT_LEN, \"MaxValue\": $AIS_OUT_LEN_MAX}/" "$AIS_DATASET_CFG_PATH"
        if [[ -n "${AIS_REQUEST_SIZE:-}" ]]; then
            sed -i -E "s/(\"RequestSize\":) [0-9]+/\1 $AIS_REQUEST_SIZE/" "$AIS_DATASET_CFG_PATH"
        fi
        if [[ -n "${AIS_PREFIX_LEN:-}" ]]; then
            sed -i -E "s/(\"PrefixLen\":) [0-9]+/\1 $AIS_PREFIX_LEN/" "$AIS_DATASET_CFG_PATH"
        fi

        # --- Switch to the ais_bench conda env and run perf mode ---
        # shellcheck disable=SC1091
        conda activate "$AIS_CONDA_ENV"

        # Build the launcher prefix: LD_PRELOAD (libpthread hook) + optional taskset
        launch_prefix=(env "LD_PRELOAD=$LIBPTHREAD_HOOK_PATH")
        if [[ -n "$AIS_TASKSET_CPUS" ]]; then
            launch_prefix+=(taskset -c "$AIS_TASKSET_CPUS")
        fi

        AIS_WORK_DIR="$SUITE_RESULTS"
        mkdir -p "$AIS_WORK_DIR"

        echo "[aisbench] launching: LD_PRELOAD=$LIBPTHREAD_HOOK_PATH ${AIS_TASKSET_CPUS:+taskset -c $AIS_TASKSET_CPUS }ais_bench --models $AIS_MODEL_CFG --datasets $AIS_DATASET_CFG --mode perf --debug"
        run_logged "$AIS_WORK_DIR/run.log" \
            "${launch_prefix[@]}" \
            ais_bench --models "$AIS_MODEL_CFG" --datasets "$AIS_DATASET_CFG" \
            --mode perf --debug \
            --work-dir "$AIS_WORK_DIR" \
            "$@"
        flatten_aisbench_workdir "$AIS_WORK_DIR"
        ;;
    gpqa|aime26)
        # Accuracy run: only model + dataset configs are patched; this build
        # has no "--mode accuracy" (default "all" runs infer + eval).
        AIS_CONDA_ENV="${AIS_CONDA_ENV:-$DEFAULT_AIS_CONDA_ENV}"
        if [[ "$SUITE" == "gpqa" ]]; then
            AIS_TASK="${AIS_GPQA_TASK:-$DEFAULT_AIS_GPQA_TASK}"
        else
            AIS_TASK="${AIS_AIME26_TASK:-$DEFAULT_AIS_AIME26_TASK}"
        fi
        AIS_BATCH="${AIS_ACC_BATCH:-$DEFAULT_AIS_ACC_BATCH}"
        AIS_MAX_OUT_LEN="${AIS_ACC_MAX_OUT_LEN:-$DEFAULT_AIS_ACC_MAX_OUT_LEN}"
        AIS_TEMPERATURE="${AIS_ACC_TEMPERATURE:-$DEFAULT_AIS_ACC_TEMPERATURE}"
        AIS_RETRY="${AIS_ACC_RETRY:-$DEFAULT_AIS_ACC_RETRY}"
        AIS_ACC_MODEL="${AIS_ACC_MODEL:-${DEFAULT_AIS_ACC_MODEL:-}}"
        AIS_ACC_MODEL_PATH="${AIS_ACC_MODEL_PATH:-${DEFAULT_AIS_ACC_MODEL_PATH:-$MODEL_PATH}}"
        AIS_ACC_IGNORE_EOS="${AIS_ACC_IGNORE_EOS:-$DEFAULT_AIS_ACC_IGNORE_EOS}"
        AIS_TOP_P="${AIS_ACC_TOP_P:-$DEFAULT_AIS_ACC_TOP_P}"
        AIS_REP_PENALTY="${AIS_ACC_REPETITION_PENALTY:-$DEFAULT_AIS_ACC_REPETITION_PENALTY}"
        # Question cap: this build ignores --num-prompts for accuracy, so it is
        # injected as reader_cfg.test_range below.
        AIS_NUM_PROMPTS="${AIS_ACC_NUM_PROMPTS:-$DEFAULT_AIS_ACC_NUM_PROMPTS}"
        if [[ -n "$AIS_NUM_PROMPTS" && ! "$AIS_NUM_PROMPTS" =~ ^[0-9]+$ ]]; then
            echo "Error: AIS_ACC_NUM_PROMPTS must be an integer, got '$AIS_NUM_PROMPTS'" >&2
            exit 1
        fi
        AIS_HOST="${AIS_HOST:-$GATEWAY_HOST}"
        AIS_PORT="${AIS_PORT:-$GATEWAY_PORT}"
        AIS_MODEL_CFG="${AIS_MODEL_CFG:-vllm_api_stream_chat}"
        AIS_TASKSET_CPUS="${AIS_TASKSET_CPUS:-$DEFAULT_AIS_TASKSET_CPUS}"

        # Locate the ais_bench package inside the dedicated conda env
        if [[ -z "${AIS_BASE:-}" ]]; then
            AIS_BASE=$(ls -d "$CONDA_BASE_PATH/envs/$AIS_CONDA_ENV"/lib/python*/site-packages/ais_bench 2>/dev/null | head -n1)
        fi
        if [[ -z "${AIS_BASE:-}" || ! -d "$AIS_BASE" ]]; then
            echo "Error: cannot locate ais_bench under conda env '$AIS_CONDA_ENV' (tried \$AIS_BASE='$AIS_BASE'). Set AIS_BASE manually." >&2
            exit 1
        fi

        AIS_MODEL_CFG_PATH="$AIS_BASE/benchmark/configs/models/vllm_api/$AIS_MODEL_CFG.py"
        if [[ ! -f "$AIS_MODEL_CFG_PATH" ]]; then
            echo "Error: ais_bench model config not found: $AIS_MODEL_CFG_PATH" >&2
            exit 1
        fi

        # Dataset config dir is "<dataset>_gen..." -> strip from "_gen".
        AIS_CFG_DIR="${AIS_TASK%%_gen*}"
        AIS_DATASET_CFG_PATH="$AIS_BASE/benchmark/configs/datasets/$AIS_CFG_DIR/$AIS_TASK.py"
        if [[ ! -f "$AIS_DATASET_CFG_PATH" ]]; then
            echo "Error: ais_bench dataset config not found: $AIS_DATASET_CFG_PATH" >&2
            exit 1
        fi

        # Dataset dir; `path=` is rewritten to an absolute path below.
        if [[ "$SUITE" == "gpqa" ]]; then
            AIS_ACC_DATA_DIR="${AIS_ACC_DATA_DIR:-$DATASET_PATH/aisbench/gpqa}"
            AIS_DATA_PATH="$AIS_ACC_DATA_DIR"
            AIS_DATA_PROBE="$AIS_ACC_DATA_DIR/gpqa_diamond.csv"
        else
            AIS_ACC_DATA_DIR="${AIS_ACC_DATA_DIR:-$DATASET_PATH/aisbench/aime2026}"
            AIS_DATA_PATH="$AIS_ACC_DATA_DIR/aime2026.jsonl"
            AIS_DATA_PROBE="$AIS_DATA_PATH"
        fi
        if [[ ! -e "$AIS_DATA_PROBE" ]]; then
            echo "Error: dataset file not found: $AIS_DATA_PROBE" >&2
            echo "       Put the data there, or set AIS_ACC_DATA_DIR." >&2
            exit 1
        fi

        echo "[aisbench] base:     $AIS_BASE"
        echo "[aisbench] dataset:  $AIS_TASK ($AIS_DATA_PROBE)"
        echo "[aisbench] target:   $AIS_HOST:$AIS_PORT"
        echo "[aisbench] model:    batch_size=$AIS_BATCH max_out_len=$AIS_MAX_OUT_LEN temperature=$AIS_TEMPERATURE top_p=$AIS_TOP_P rep_penalty=$AIS_REP_PENALTY retry=$AIS_RETRY model=${AIS_ACC_MODEL:-<config>} ignore_eos=$AIS_ACC_IGNORE_EOS"

        # Patch model config (perf defaults are wrong for accuracy: ignore_eos
        # keeps generating past the answer, model/path may point elsewhere).
        sed -i -E "s/(host_ip=).*/\1\"$AIS_HOST\",/" "$AIS_MODEL_CFG_PATH"
        sed -i -E "s/(host_port=).*/\1$AIS_PORT,/" "$AIS_MODEL_CFG_PATH"
        sed -i -E "s/(batch_size=).*/\1$AIS_BATCH,/" "$AIS_MODEL_CFG_PATH"
        sed -i -E "s/(max_out_len=).*/\1$AIS_MAX_OUT_LEN,/" "$AIS_MODEL_CFG_PATH"
        sed -i -E "s/(retry=).*/\1$AIS_RETRY,/" "$AIS_MODEL_CFG_PATH"
        sed -i -E "s/(temperature[[:space:]]*=[[:space:]]*)[0-9.]+/\1$AIS_TEMPERATURE/" "$AIS_MODEL_CFG_PATH"
        if ! grep -qE "temperature[[:space:]]*=[[:space:]]*${AIS_TEMPERATURE}([,)]|$)" "$AIS_MODEL_CFG_PATH"; then
            echo "Error: failed to set temperature=$AIS_TEMPERATURE in $AIS_MODEL_CFG_PATH" >&2
            exit 1
        fi
        if [[ "$AIS_ACC_IGNORE_EOS" == "1" ]]; then AIS_EOS=True; else AIS_EOS=False; fi
        sed -i -E "s/ignore_eos[[:space:]]*=[[:space:]]*[^,)]*/ignore_eos=$AIS_EOS/" "$AIS_MODEL_CFG_PATH"
        if ! grep -qE "ignore_eos[[:space:]]*=[[:space:]]*$AIS_EOS" "$AIS_MODEL_CFG_PATH"; then
            echo "Error: failed to set ignore_eos=$AIS_EOS in $AIS_MODEL_CFG_PATH" >&2
            exit 1
        fi
        sed -i -E "s/(top_p|repetition_penalty)[[:space:]]*=[[:space:]]*[0-9.]+,?[[:space:]]*//g" "$AIS_MODEL_CFG_PATH"
        sed -i -E "s/(generation_kwargs[[:space:]]*=[[:space:]]*dict\()/\1top_p=$AIS_TOP_P, repetition_penalty=$AIS_REP_PENALTY, /" "$AIS_MODEL_CFG_PATH"
        if ! grep -qE "top_p=$AIS_TOP_P[,)]" "$AIS_MODEL_CFG_PATH" ||
           ! grep -qE "repetition_penalty=$AIS_REP_PENALTY[,)]" "$AIS_MODEL_CFG_PATH"; then
            echo "Error: failed to set top_p=$AIS_TOP_P / repetition_penalty=$AIS_REP_PENALTY in $AIS_MODEL_CFG_PATH" >&2
            exit 1
        fi
        if [[ -n "$AIS_ACC_MODEL" ]]; then
            sed -i -E "s|^([[:space:]]*model=).*|\1'$AIS_ACC_MODEL',|" "$AIS_MODEL_CFG_PATH"
        fi
        if [[ -n "$AIS_ACC_MODEL_PATH" ]]; then
            sed -i -E "s|^([[:space:]]*path=).*|\1'$AIS_ACC_MODEL_PATH',|" "$AIS_MODEL_CFG_PATH"
        fi

        # Absolute dataset path, then the question cap via reader_cfg.test_range
        # (drop any old value first so runs are idempotent).
        sed -i -E "s|(\\bpath=)['\"][^'\"]*['\"]|\\1'$AIS_DATA_PATH'|" "$AIS_DATASET_CFG_PATH"
        sed -i -E "s/test_range='[^']*',[[:space:]]*//g" "$AIS_DATASET_CFG_PATH"
        if [[ -n "$AIS_NUM_PROMPTS" ]]; then
            sed -i -E "s/(reader_cfg[[:space:]]*=[[:space:]]*dict\()/\1test_range='[:$AIS_NUM_PROMPTS]', /" "$AIS_DATASET_CFG_PATH"
            echo "[aisbench] limit:    first $AIS_NUM_PROMPTS question(s) via reader_cfg.test_range"
        fi

        # shellcheck disable=SC1091
        conda activate "$AIS_CONDA_ENV"

        launch_prefix=()
        if [[ -n "$AIS_TASKSET_CPUS" ]]; then
            launch_prefix=(taskset -c "$AIS_TASKSET_CPUS")
        fi

        # Explicit work dir: results never depend on where this script runs.
        # No intermediate ais_acc_outputs level: ais_bench appends its own
        # <YYYYMMDD>_<HHMMSS> directory below logs/<suite>/<date>/.
        AIS_ACC_WORK_DIR="$SUITE_RESULTS"
        mkdir -p "$AIS_ACC_WORK_DIR"

        echo "[aisbench] launching: ${AIS_TASKSET_CPUS:+taskset -c $AIS_TASKSET_CPUS }ais_bench --models $AIS_MODEL_CFG --datasets $AIS_TASK --work-dir $AIS_ACC_WORK_DIR --dump-eval-details"
        run_logged "$AIS_ACC_WORK_DIR/run.log" \
            "${launch_prefix[@]}" \
            ais_bench --models "$AIS_MODEL_CFG" --datasets "$AIS_TASK" \
            --work-dir "$AIS_ACC_WORK_DIR" \
            --dump-eval-details \
            "$@"
        rc=$?
        flatten_aisbench_workdir "$AIS_ACC_WORK_DIR"

        # Print the newest summary csv so the accuracy is visible at a glance.
        summary=$(ls -t "$AIS_ACC_WORK_DIR"/results/*/*/summary*.csv \
                       "$AIS_ACC_WORK_DIR"/outputs/default/*/results/*/*/summary*.csv \
                       "$AIS_ACC_WORK_DIR"/*/results/*/*/summary*.csv 2>/dev/null | head -n1)
        if [[ -n "$summary" ]]; then
            echo "[aisbench] result: $summary"
            cat "$summary"
        fi
        exit "$rc"
        ;;
    sharegpt)
        # Offline ShareGPT perf run via the official sglang bench_serving.
        # The host reuses GATEWAY_HOST (HOST/ROUTER_IP); the tokenizer reuses
        # ST_TOKENIZER (= $MODEL_PATH). The port defaults to the gateway's
        # 30000 (PORT overrides). The dataset path comes from
        # SHAREGPT_DATASET_PATH (set it in runtime/.user_env_base.sh); a local
        # file is mandatory — bench_serving only downloads from HuggingFace
        # when the path is empty, which offline nodes cannot do.
        #
        # Core binding (mirrors aisbench's AIS_TASKSET_CPUS): the default
        # reuses the aisbench client range (DEFAULT_AIS_TASKSET_CPUS, tuned in
        # .user_env_base.sh, e.g. 532-568 = NUMA 14) so this client runs on a
        # NUMA that is idle on the router node. Empty = no taskset binding.
        SHAREGPT_TASKSET_CPUS="${SHAREGPT_TASKSET_CPUS:-${AIS_TASKSET_CPUS:-$DEFAULT_AIS_TASKSET_CPUS}}"
        launch_prefix=()
        if [[ -n "$SHAREGPT_TASKSET_CPUS" ]]; then
            launch_prefix=(taskset -c "$SHAREGPT_TASKSET_CPUS")
            echo "taskset: $SHAREGPT_TASKSET_CPUS (router-node cores)" >&2
        fi
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
        SHAREGPT_DATASET_NAME="${SHAREGPT_DATASET_NAME:-$DEFAULT_SHAREGPT_DATASET_NAME}"
        random_args=()
        if [[ "$SHAREGPT_DATASET_NAME" == random* ]]; then
            random_args=(
                --random-input-len "${SHAREGPT_RANDOM_INPUT_LEN:-$DEFAULT_SHAREGPT_RANDOM_INPUT_LEN}"
                --random-output-len "${SHAREGPT_RANDOM_OUTPUT_LEN:-$DEFAULT_SHAREGPT_RANDOM_OUTPUT_LEN}"
                --random-range-ratio "${SHAREGPT_RANDOM_RANGE_RATIO:-$DEFAULT_SHAREGPT_RANDOM_RANGE_RATIO}"
                --max-concurrency "${SHAREGPT_MAX_CONCURRENCY:-$DEFAULT_SHAREGPT_MAX_CONCURRENCY}"
            )
        fi
        # Per-request DP pinning (SHAREGPT_DP_PIN=1). routed_dp_rank cycles the
        # decode dp_size and the prefill hint wraps into the prefill dp_size;
        # each rank repeats once per prefill instance so a strictly
        # round-robin prefill policy gives every instance the full rank sweep.
        # Explicit command-line args (forwarded via "$@") still win.
        dp_pin_args=()
        if [[ "${SHAREGPT_DP_PIN:-$DEFAULT_SHAREGPT_DP_PIN}" == "1" ]]; then
            routed_mod="${SHAREGPT_ROUTED_DP_RANK_MOD:-$(side_dp_size decode "$(side_first_instance decode)")}"
            prefill_dp="${SHAREGPT_PREFILL_DP_SIZE:-$(side_dp_size prefill "$(side_first_instance prefill)")}"
            pf_instances="${SHAREGPT_PREFILL_INSTANCE_COUNT:-$(prefill_instance_count)}"
            if ! [[ "$routed_mod" =~ ^[0-9]+$ ]] || (( routed_mod <= 0 )); then
                echo "benchmark.sh: SHAREGPT_DP_PIN=1 but the decode dp_size could not be resolved (set SHAREGPT_ROUTED_DP_RANK_MOD)" >&2
                exit 2
            fi
            if ! [[ "$prefill_dp" =~ ^[0-9]+$ ]] || (( prefill_dp <= 0 )); then
                echo "benchmark.sh: SHAREGPT_DP_PIN=1 but the prefill dp_size could not be resolved (set SHAREGPT_PREFILL_DP_SIZE)" >&2
                exit 2
            fi
            [[ "$pf_instances" =~ ^[0-9]+$ ]] && (( pf_instances > 0 )) || pf_instances=1
            dp_pin_args=(
                --routed-dp-rank-mod "$routed_mod"
                --prefill-dp-size "$prefill_dp"
                --prefill-instance-count "$pf_instances"
            )
            echo "[sharegpt] dp-pin: routed 0..$((routed_mod - 1)) x ${pf_instances} prefill instance(s), prefill hint mod ${prefill_dp}" >&2
        fi
        # Send rate in req/s (SHAREGPT_REQUEST_RATE); empty or inf = send every
        # request at once (bench_serving default). A finite rate spaces the
        # requests out so they reach the router in index order, which the DP
        # pin's "one sweep per prefill instance" assumes.
        rate_args=(--request-rate "${SHAREGPT_REQUEST_RATE:-inf}")
        # Optional token-level prefix cache-hit-rate mutation (random/random-ids
        # only): every request keeps the leading hit-rate fraction of tokens
        # from the canonical cached prompt and changes a few boundary tokens so
        # the suffix is recomputed. No state file is needed.
        cache_args=()
        if [[ -n "${SHAREGPT_CACHE_HIT_RATE:-}" ]]; then
            cache_args=(--cache-hit-rate "$SHAREGPT_CACHE_HIT_RATE")
            if [[ -n "${SHAREGPT_CACHE_MISS_NONCE:-}" ]]; then
                cache_args+=(--cache-miss-nonce "$SHAREGPT_CACHE_MISS_NONCE")
            fi
            echo "[sharegpt] cache-hit-rate=${SHAREGPT_CACHE_HIT_RATE} (token-level prefix, fresh run nonce)" >&2
        fi
        run_logged "$SUITE_RESULTS/run.log" \
            "${launch_prefix[@]}" python3 -m sglang.bench_serving \
            --backend "${SHAREGPT_BACKEND:-$DEFAULT_SHAREGPT_BACKEND}" \
            --host "$GATEWAY_HOST" \
            --port "${PORT:-$DEFAULT_SHAREGPT_PORT}" \
            --model "${SHAREGPT_MODEL:-$DEFAULT_SHAREGPT_MODEL}" \
            --tokenizer "${ST_TOKENIZER:-$MODEL_PATH}" \
            --dataset-name "$SHAREGPT_DATASET_NAME" \
            --dataset-path "${SHAREGPT_DATASET_PATH:-$DEFAULT_SHAREGPT_DATASET_PATH}" \
            --num-prompts "${SHAREGPT_NUM_PROMPTS:-$DEFAULT_SHAREGPT_NUM_PROMPTS}" \
            --start-index "${SHAREGPT_START_INDEX:-0}" \
            --warmup-requests "${SHAREGPT_WARMUP_REQUESTS:-$DEFAULT_SHAREGPT_WARMUP_REQUESTS}" \
            "${random_args[@]}" \
            "${dp_pin_args[@]}" \
            "${rate_args[@]}" \
            "${cache_args[@]}" \
            --output-file "$SUITE_RESULTS/result.jsonl" \
            "$@"
        ;;
    *)
        echo "Unknown suite: '$SUITE'" >&2
        show_help >&2
        exit 1
        ;;
esac
