#!/bin/bash
# ==============================================================================
# benchmark/eval_router/run_all.sh - one-click multi-suite stress/eval.
#
# All requests go to the ROUTER on this machine (http://<local-ip>:30000,
# OpenAI /v1/chat/completions). Set ROUTER_IP only if the router is elsewhere.
# Do NOT point this at prefill/decode instance ports: their
# DataParallelController asserts when bootstrap_room is missing.
#
# Suite settings (dataset / num_questions / max_tokens / workers / input cap)
# live in config/suites.json and can still be overridden on the command line.
#
# Usage (run it on the node that hosts the router):
#   bash run_all.sh                       # every suite in config/suites.json
#   bash run_all.sh --suites gsm8k,arc    # subset
#   bash run_all.sh --workers 8           # override per-suite workers
#   bash run_all.sh --limit 100           # quick smoke test
#   ROUTER_IP=10.36.173.2 bash run_all.sh # router on another node
#
# Background:
#   nohup bash run_all.sh > logs/nohup_$(date +%m%d_%H%M).out 2>&1 &
# ==============================================================================
set -u

usage() {
    cat <<'EOF'
用法: sh run_all.sh [选项]

  -h, --help          显示本帮助
  show                查看本次后台任务状态、进程号和最新进度
  stop                停掉后台正在跑的这次（按 latest/pid 发 SIGTERM）
  continue            续跑上一次（logs/latest）尚未完成的请求（复用原 run 目录）
  -f, --foreground    前台运行（默认后台，输出到 logs/<YYYYMMDD>/<HHMMSS>/console.log）
  --suites a,b,...    只跑指定套件（默认取 config/suites.json 里的全部）
  --workers N         覆盖所有套件的并发数
  --limit N           覆盖所有套件的题量（0 = 用 config 里的 num_questions）
  --input-max-tokens N  丢弃 prompt 超过 N token 的题目（0 = 不限）
  --snapshot-secs N   progress.tsv 快照 + 后台 console.log 进度表间隔秒数（默认 600）
  --refresh-secs N    前台终端进度表刷新间隔秒数（默认 5）

环境变量:
  ROUTER_IP           router 不在本机时指定其 IP（默认本机网卡 IP:30000）
  MODEL               模型名（默认 glm-5.3）
  CONFIG_FILE         套件配置（默认 config/suites.json）
  DATA_DIR            数据集目录（默认取 config 里的 data_dir）
  HEALTH_TRIES        启动前等待 router 的次数（默认 30，每次 10s）

示例:
  sh run_all.sh                                  # 全量（后台 + tail -f）
  sh run_all.sh --limit 100                      # 冒烟
  sh run_all.sh -f --suites gsm8k,arc            # 前台 + 实时进度表
  sh run_all.sh --input-max-tokens 32768         # 只跑 32k 以内的题
  sh run_all.sh stop                             # 停掉后台这次
  sh run_all.sh continue                         # 续跑上一次未完成的请求
  ROUTER_IP=10.36.173.2 sh run_all.sh
EOF
}

BACKGROUND=1
CONTINUE=0
PASS_ARGS=()

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
CONFIG_FILE="${CONFIG_FILE:-$SCRIPT_DIR/config/suites.json}"

CONDA_ENV_PATH="${CONDA_ENV_PATH:-/home/share/eapp_data/260107_ds/DS/miniconda3/envs/sgl-ljp-0.5.11}"
PY="${PY:-$CONDA_ENV_PATH/bin/python}"
# Router host resolution (same idea as curl.sh):
#   ROUTER_IP (from env.sh) > local NIC IP > default-route source IP > 127.0.0.1
# Default is this machine; set ROUTER_IP only when the router is elsewhere.
_CURL_IF="${CURL_IFNAME:-${GLOO_SOCKET_IFNAME:-enp26s0f0}}"
_CURL_LOCAL_IP="$(ifconfig "$_CURL_IF" 2>/dev/null |
  grep -oP '(?<=inet\s)\d+(\.\d+){3}')"
[ -n "$_CURL_LOCAL_IP" ] ||
  _CURL_LOCAL_IP="$(ip -4 route get 1.1.1.1 2>/dev/null |
    grep -oP '(?<=src )\d+(\.\d+){3}')"
ROUTER_HOST="${ROUTER_IP:-${_CURL_LOCAL_IP:-127.0.0.1}}"
BASE="http://$ROUTER_HOST:30000"
MODEL="${MODEL:-glm-5.3}"
# data_dir comes from config/suites.json unless DATA_DIR overrides it.
# Supports absolute paths and env vars such as "$DATASET_PATH/eval_router";
# plain relative paths resolve next to this script.
_CFG_DATA_DIR="$("$PY" - "$CONFIG_FILE" "$SCRIPT_DIR" <<'PYEOF' 2>/dev/null || true
import json, os, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
d = os.path.expandvars(os.path.expanduser(cfg.get("data_dir", "") or ""))
if d and not os.path.isabs(d):
    d = os.path.join(sys.argv[2], d)
print(d)
PYEOF
)"
DATA_DIR="${DATA_DIR:-${_CFG_DATA_DIR:-$SCRIPT_DIR/data}}"
LEGACY_DATA_DIR="$REPO_ROOT/eval_results/data"
LOGS_DIR="${LOGS_DIR:-$SCRIPT_DIR/logs}"

for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        show|--show)
            if [ ! -e "$LOGS_DIR/latest" ]; then
                echo "[eval_router] no run found under $LOGS_DIR"
                exit 0
            fi
            run_dir=$(readlink -f "$LOGS_DIR/latest")
            pid=""
            [ -f "$run_dir/pid" ] && pid=$(cat "$run_dir/pid")
            if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
                echo "[eval_router] status: running (pid=$pid)"
                ps -o pid=,etime=,%cpu=,%mem=,cmd= -p "$pid" 2>/dev/null |
                    sed 's/^/  /'
            else
                echo "[eval_router] status: not running${pid:+ (last pid=$pid)}"
            fi
            echo "  run dir : $run_dir"
            echo "  console : $run_dir/console.log"
            echo "  progress: $run_dir/progress.tsv"
            if [ -f "$run_dir/run.log" ]; then
                echo "  last events:"
                tail -n 5 "$run_dir/run.log" | sed 's/^/    /'
            fi
            if [ -f "$run_dir/progress.tsv" ] &&
                [ "$(wc -l < "$run_dir/progress.tsv")" -gt 1 ]; then
                echo "  latest snapshot (suite done/total pct acc err):"
                tail -n 9 "$run_dir/progress.tsv" |
                    awk -F'\t' '{printf "    %-10s %s/%s (%s%%) acc=%s%% err=%s\n",
                                 $2, $3, $4, $5, $6, $9}'
            fi
            exit 0
            ;;
        stop|--stop)
            PIDFILE="$LOGS_DIR/latest/pid"
            if [ ! -f "$PIDFILE" ]; then
                echo "[eval_router] no running job (missing $PIDFILE)"
                exit 0
            fi
            pid=$(cat "$PIDFILE")
            if kill -0 "$pid" 2>/dev/null; then
                kill "$pid" 2>/dev/null
                for _ in $(seq 1 10); do
                    kill -0 "$pid" 2>/dev/null || break
                    sleep 1
                done
                if kill -0 "$pid" 2>/dev/null; then
                    pkill -9 -P "$pid" 2>/dev/null
                    kill -9 "$pid" 2>/dev/null
                    echo "[eval_router] force-killed pid=$pid (SIGKILL)"
                else
                    echo "[eval_router] stopped pid=$pid (final snapshot written)"
                fi
            else
                echo "[eval_router] pid=$pid not running"
            fi
            rm -f "$PIDFILE"
            exit 0
            ;;
        -f|--foreground) BACKGROUND=0 ;;
        -b|--background) BACKGROUND=1 ;;
        continue|resume) CONTINUE=1 ;;
        *) PASS_ARGS+=("$arg") ;;
    esac
done

# Default: start a new timestamped run dir each invocation.
# `continue`/`resume` reuses the previous run dir (logs/latest) instead so the
# unfinished questions are resumed; results/ and run.log are appended to and the
# progress table continues from the point the interrupted run reached.  The
# original base/model/suites/data are recovered from that run so the resumed
# invocation matches it exactly.
CONTINUE_SUITES=""
if [ "$CONTINUE" = "1" ]; then
    if [ ! -e "$LOGS_DIR/latest" ]; then
        echo "[eval_router] ERROR: continue: no previous run under $LOGS_DIR" >&2
        exit 1
    fi
    RUN_DIR=$(readlink -f "$LOGS_DIR/latest")
    if [ -f "$RUN_DIR/args.txt" ]; then
        _base=$(awk 'p{print;exit} $0=="--base"{p=1}' "$RUN_DIR/args.txt")
        _model=$(awk 'p{print;exit} $0=="--model"{p=1}' "$RUN_DIR/args.txt")
        _data=$(awk 'p{print;exit} $0=="--data-dir"{p=1}' "$RUN_DIR/args.txt")
        _suites=$(awk 'p{print;exit} $0=="--suites"{p=1}' "$RUN_DIR/args.txt")
    else
        # Older run dir without args.txt: recover from run.log's `run start`
        # line (base=... model=... suites=... data=...).
        _log="$RUN_DIR/run.log"
        _base=$(sed -n 's/.*run start base=\([^ ]*\).*/\1/p' "$_log" 2>/dev/null | head -n1)
        _model=$(sed -n 's/.* model=\([^ ]*\).*/\1/p' "$_log" 2>/dev/null | head -n1)
        _suites=$(sed -n 's/.* suites=\([^ ]*\).*/\1/p' "$_log" 2>/dev/null | head -n1)
        _data=$(sed -n 's/.* data=\(.*\)$/\1/p' "$_log" 2>/dev/null | head -n1)
    fi
    [ -n "$_base" ] && BASE="$_base"
    [ -n "$_model" ] && MODEL="$_model"
    [ -n "$_data" ] && DATA_DIR="$_data"
    CONTINUE_SUITES="$_suites"
    echo "[eval_router] continue: run dir $RUN_DIR"
else
    RUN_DIR="$LOGS_DIR/$(date +%Y%m%d)/$(date +%H%M%S)"
fi

# Resume `elapsed` from where the interrupted run stopped (continues adding on
# top of e.g. 07:56:59), NOT from the run dir timestamp — that would also count
# the idle gap between the kill and the resume.  Priority:
#   run.log last "run end elapsed=HH:MM:SS"  ->  console.log last "elapsed HH:MM:SS"
#   -> fallback: wall-clock since the run dir name (.../YYYYMMDD/HHMMSS).
if [ "$CONTINUE" = "1" ]; then
    _prior=""
    if [ -f "$RUN_DIR/run.log" ]; then
        _prior=$(grep -o 'run end elapsed=[0-9][0-9:]*' "$RUN_DIR/run.log" \
                 | tail -n1 | cut -d= -f2)
    fi
    if [ -z "$_prior" ] && [ -f "$RUN_DIR/console.log" ]; then
        _prior=$(grep -o 'elapsed [0-9][0-9:]*' "$RUN_DIR/console.log" \
                 | tail -n1 | sed 's/elapsed //')
    fi
    PRIOR_ELAPSED=0
    if [ -n "$_prior" ]; then
        IFS=: read -r _h _m _s <<< "$_prior"
        PRIOR_ELAPSED=$(( 10#${_h:-0} * 3600 + 10#${_m:-0} * 60 + 10#${_s:-0} ))
    fi
    if [ "$PRIOR_ELAPSED" -gt 0 ]; then
        START_EPOCH=$(( $(date +%s) - PRIOR_ELAPSED ))
        echo "[eval_router] continue: elapsed resumes at $(printf '%02d:%02d:%02d' \
            $((PRIOR_ELAPSED / 3600)) $((PRIOR_ELAPSED % 3600 / 60)) $((PRIOR_ELAPSED % 60)))"
    else
        _rd="$(basename "$(dirname "$RUN_DIR")")"
        _rt="$(basename "$RUN_DIR")"
        START_EPOCH=$(date -d "${_rd:0:4}-${_rd:4:2}-${_rd:6:2} ${_rt:0:2}:${_rt:2:2}:${_rt:4:2}" +%s 2>/dev/null)
        [ -n "$START_EPOCH" ] || START_EPOCH=0
    fi
else
    START_EPOCH=0
fi

# ---- python with pandas/pyarrow/requests -------------------------------------
if [ ! -x "$PY" ]; then
    PY="$(command -v python3)"
fi
if ! "$PY" -c 'import pandas, pyarrow, requests' >/dev/null 2>&1; then
    echo "[eval_router] ERROR: $PY cannot import pandas/pyarrow/requests." >&2
    echo "[eval_router] set PY=/path/to/conda/env/bin/python or CONDA_ENV_PATH." >&2
    exit 1
fi

# ---- datasets (reuse eval_results/data; copy over if missing) ----------------
need_files=()
while IFS= read -r f; do
    [ -n "$f" ] && need_files+=("$f")
done < <("$PY" - "$CONFIG_FILE" <<'PYEOF' 2>/dev/null
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
for sc in (cfg.get("suites") or {}).values():
    ds = (sc or {}).get("dataset")
    if ds:
        print(ds)
PYEOF
)
if [ ${#need_files[@]} -eq 0 ]; then
    need_files=(
        gsm8k_test.parquet arc_challenge_test.parquet aime_2024.parquet
        mmlu_test.parquet mmlu_pro_test.parquet hellaswag_val.parquet
        lcb_test.jsonl longbench_v2.json bbh_*.parquet gpqa_diamond.csv
    )
fi
mkdir -p "$DATA_DIR"
missing=0
if [ ${#need_files[@]} -gt 0 ]; then
for f in "${need_files[@]}"; do
    case "$f" in
        *"*"*)
            if [ -z "$(ls "$DATA_DIR"/$f 2>/dev/null)" ] &&
               [ -z "$(ls "$LEGACY_DATA_DIR"/$f 2>/dev/null)" ]; then
                echo "[eval_router] MISSING dataset: $DATA_DIR/$f" >&2
                missing=1
            fi
            ;;
        *)
            if [ ! -f "$DATA_DIR/$f" ]; then
                alt="$LEGACY_DATA_DIR/$f"
                if [ -f "$alt" ]; then
                    cp -n "$alt" "$DATA_DIR/$f" &&
                        echo "[eval_router] copied $f from $LEGACY_DATA_DIR"
                else
                    echo "[eval_router] MISSING dataset: $DATA_DIR/$f" >&2
                    missing=1
                fi
            fi
            ;;
    esac
done
fi
# GPQA: the repo copy may be a failed HF download (a one-line error), so prefer
# the ais_bench gpqa_diamond.csv under DATASET_PATH when the local one is
# missing or obviously truncated.
GPQA_SRC="${DATASET_PATH:-/home/share/eapp_sysu/lijingpeng/dataset}/aisbench/gpqa/gpqa_diamond.csv"
GPQA_DST="$DATA_DIR/gpqa_diamond.csv"
if [ -f "$GPQA_SRC" ] &&
    { [ ! -f "$GPQA_DST" ] || [ "$(wc -c < "$GPQA_DST")" -lt 100000 ]; }; then
    cp -f "$GPQA_SRC" "$GPQA_DST" &&
        echo "[eval_router] copied gpqa_diamond.csv from $GPQA_SRC"
fi
if [ ! -f "$GPQA_DST" ] || [ "$(wc -c < "$GPQA_DST")" -lt 100000 ]; then
    echo "[eval_router] MISSING dataset: $GPQA_DST (set DATASET_PATH)" >&2
    missing=1
fi
if [ "$missing" != "0" ]; then
    echo "[eval_router] put the missing files under $DATA_DIR (or set DATA_DIR)" >&2
    echo "[eval_router] a legacy copy usually exists at $LEGACY_DATA_DIR" >&2
    exit 1
fi

# ---- router health check -----------------------------------------------------
HEALTH_TRIES="${HEALTH_TRIES:-30}"
for i in $(seq 1 "$HEALTH_TRIES"); do
    code=$(curl -s -m 6 -o /dev/null -w '%{http_code}' "$BASE/v1/models" < /dev/null || true)
    if [ "$code" = "200" ]; then
        break
    fi
    if [ "$i" = "1" ]; then
        echo "[eval_router] waiting for router $BASE ..."
    fi
    sleep 10
done
if [ "$code" != "200" ]; then
    echo "[eval_router] ERROR: router $BASE/v1/models is not reachable (last=$code)" >&2
    echo "[eval_router] check the service, or set ROUTER_IP=<router ip>" >&2
    exit 1
fi
echo "[eval_router] router ok: $BASE   model=$MODEL   python=$PY"

# ---- run ---------------------------------------------------------------------
mkdir -p "$RUN_DIR"
ln -sfn "$RUN_DIR" "$LOGS_DIR/latest"

if [ "$CONTINUE" = "1" ]; then
    if [ -f "$RUN_DIR/args.txt" ]; then
        # Replay the exact original flags (suites/limit/workers/...).
        mapfile -t PY_ARGS < "$RUN_DIR/args.txt"
    else
        PY_ARGS=(--config "$CONFIG_FILE" --base "$BASE" --model "$MODEL"
                 --data-dir "$DATA_DIR" --run-dir "$RUN_DIR")
        [ -n "$CONTINUE_SUITES" ] && PY_ARGS+=(--suites "$CONTINUE_SUITES")
        if [ ${#PASS_ARGS[@]} -gt 0 ]; then
            PY_ARGS+=("${PASS_ARGS[@]}")
        fi
    fi
    PY_ARGS+=(--start-epoch "$START_EPOCH")
else
    PY_ARGS=(--config "$CONFIG_FILE" --base "$BASE" --model "$MODEL"
             --data-dir "$DATA_DIR" --run-dir "$RUN_DIR")
    if [ ${#PASS_ARGS[@]} -gt 0 ]; then
        PY_ARGS+=("${PASS_ARGS[@]}")
    fi
    # Persist the exact flags so `run_all.sh continue` can replay this run.
    printf '%s\n' "${PY_ARGS[@]}" > "$RUN_DIR/args.txt"
fi

# Default: run in background (survives terminal close), output -> console.log.
if [ "$BACKGROUND" = "1" ]; then
    CONSOLE_LOG="$RUN_DIR/console.log"
    # In an interactive terminal we follow console.log, so ask eval_router.py
    # to redraw the progress table in place (ANSI) even without a tty.
    if [ -t 1 ]; then
        export STRESS_LIVE_TABLE=1
    fi
    nohup "$PY" "$SCRIPT_DIR/eval_router.py" "${PY_ARGS[@]}" \
        > "$CONSOLE_LOG" 2>&1 &
    pid=$!
    echo "$pid" > "$RUN_DIR/pid"
    echo "[eval_router] running in background: pid=$pid"
    echo "  run dir : $RUN_DIR"
    echo "  console : tail -n 20 -f $CONSOLE_LOG   (实时进度表)"
    echo "  progress: tail -f $RUN_DIR/progress.tsv   (每 10 分钟快照)"
    echo "  stop    : kill $pid"
    if [ -t 1 ]; then
        echo "[eval_router] following console.log; Ctrl-C detaches (job keeps running)"
        echo
        exec tail -n +1 --pid="$pid" -f "$CONSOLE_LOG"
    fi
    exit 0
fi

echo "[eval_router] run dir: $RUN_DIR"
echo "[eval_router]   run.log       events (start/finish/errors)"
echo "[eval_router]   progress.tsv  progress snapshot every 10 min"
echo "[eval_router]   results/      per-suite jsonl (this run only)"
echo "[eval_router]   err/          per-suite error rows"
if [ -t 1 ]; then
    export FORCE_TTY=1
fi
exec "$PY" "$SCRIPT_DIR/eval_router.py" "${PY_ARGS[@]}"
