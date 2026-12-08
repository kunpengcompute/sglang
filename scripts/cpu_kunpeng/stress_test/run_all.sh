#!/bin/bash
# ==============================================================================
# stress_test/run_all.sh - one-click 9-suite stress/eval against the router.
#
# All requests go to the ROUTER on this machine (http://<local-ip>:30000,
# OpenAI /v1/chat/completions). Set ROUTER_IP only if the router is elsewhere.
# Do NOT point this at prefill/decode instance ports: their
# DataParallelController asserts when bootstrap_room is missing.
#
# Usage (run it on the node that hosts the router):
#   bash run_all.sh                       # all 9 suites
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
  --suites a,b,...    只跑指定套件（默认全部 10 个）
  --workers N         覆盖所有套件的并发数
  --limit N           每个套件只取前 N 题（0 = 全量）
  --snapshot-secs N   progress.tsv 快照 + 后台 console.log 进度表间隔秒数（默认 600）
  --refresh-secs N    前台终端进度表刷新间隔秒数（默认 5）

环境变量:
  ROUTER_IP           router 不在本机时指定其 IP（默认本机网卡 IP:30000）
  MODEL               模型名（默认 glm-5.3）
  DATA_DIR            数据集目录（默认 eval_results/data）
  HEALTH_TRIES        启动前等待 router 的次数（默认 30，每次 10s）

示例:
  sh run_all.sh                                  # 全量 10 套件（后台 + tail -f）
  sh run_all.sh --limit 100                      # 冒烟
  sh run_all.sh -f --suites gsm8k,arc            # 前台 + 实时进度表
  sh run_all.sh stop                             # 停掉后台这次
  sh run_all.sh continue                         # 续跑上一次未完成的请求
  ROUTER_IP=10.36.173.2 sh run_all.sh
EOF
}

BACKGROUND=1
CONTINUE=0
PASS_ARGS=()

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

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
DATA_DIR="${DATA_DIR:-$REPO_ROOT/eval_results/data}"
LOGS_DIR="${LOGS_DIR:-$SCRIPT_DIR/logs}"

for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        show|--show)
            if [ ! -e "$LOGS_DIR/latest" ]; then
                echo "[stress_test] no run found under $LOGS_DIR"
                exit 0
            fi
            run_dir=$(readlink -f "$LOGS_DIR/latest")
            pid=""
            [ -f "$run_dir/pid" ] && pid=$(cat "$run_dir/pid")
            if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
                echo "[stress_test] status: running (pid=$pid)"
                ps -o pid=,etime=,%cpu=,%mem=,cmd= -p "$pid" 2>/dev/null |
                    sed 's/^/  /'
            else
                echo "[stress_test] status: not running${pid:+ (last pid=$pid)}"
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
                echo "[stress_test] no running job (missing $PIDFILE)"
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
                    echo "[stress_test] force-killed pid=$pid (SIGKILL)"
                else
                    echo "[stress_test] stopped pid=$pid (final snapshot written)"
                fi
            else
                echo "[stress_test] pid=$pid not running"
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
        echo "[stress_test] ERROR: continue: no previous run under $LOGS_DIR" >&2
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
    echo "[stress_test] continue: run dir $RUN_DIR"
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
        echo "[stress_test] continue: elapsed resumes at $(printf '%02d:%02d:%02d' \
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
    echo "[stress_test] ERROR: $PY cannot import pandas/pyarrow/requests." >&2
    echo "[stress_test] set PY=/path/to/conda/env/bin/python or CONDA_ENV_PATH." >&2
    exit 1
fi

# ---- datasets (reuse eval_results/data; copy over if missing) ----------------
need_files=(
    gsm8k_test.parquet arc_challenge_test.parquet aime_2024.parquet
    mmlu_test.parquet mmlu_pro_test.parquet hellaswag_val.parquet
    lcb_test.jsonl longbench_v2.json
)
mkdir -p "$DATA_DIR"
missing=0
for f in "${need_files[@]}"; do
    if [ ! -f "$DATA_DIR/$f" ]; then
        alt="$REPO_ROOT/eval_results/data/$f"
        if [ -f "$alt" ]; then
            cp -n "$alt" "$DATA_DIR/$f" && echo "[stress_test] copied $f from eval_results/data"
        else
            echo "[stress_test] MISSING dataset: $DATA_DIR/$f" >&2
            missing=1
        fi
    fi
done
if [ -z "$(ls "$DATA_DIR"/bbh_*.parquet 2>/dev/null)" ]; then
    echo "[stress_test] MISSING dataset: $DATA_DIR/bbh_*.parquet" >&2
    missing=1
fi
# GPQA: the repo copy may be a failed HF download (a one-line error), so prefer
# the ais_bench gpqa_diamond.csv under DATASET_PATH when the local one is
# missing or obviously truncated.
GPQA_SRC="${DATASET_PATH:-/home/share/eapp_sysu/lijingpeng/dataset}/aisbench/gpqa/gpqa_diamond.csv"
GPQA_DST="$DATA_DIR/gpqa_diamond.csv"
if [ -f "$GPQA_SRC" ] &&
    { [ ! -f "$GPQA_DST" ] || [ "$(wc -c < "$GPQA_DST")" -lt 100000 ]; }; then
    cp -f "$GPQA_SRC" "$GPQA_DST" &&
        echo "[stress_test] copied gpqa_diamond.csv from $GPQA_SRC"
fi
if [ ! -f "$GPQA_DST" ] || [ "$(wc -c < "$GPQA_DST")" -lt 100000 ]; then
    echo "[stress_test] MISSING dataset: $GPQA_DST (set DATASET_PATH)" >&2
    missing=1
fi
if [ "$missing" != "0" ]; then
    echo "[stress_test] put the missing files under $DATA_DIR (or set DATA_DIR)" >&2
    echo "[stress_test] they usually already exist at $REPO_ROOT/eval_results/data" >&2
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
        echo "[stress_test] waiting for router $BASE ..."
    fi
    sleep 10
done
if [ "$code" != "200" ]; then
    echo "[stress_test] ERROR: router $BASE/v1/models is not reachable (last=$code)" >&2
    echo "[stress_test] check the service, or set ROUTER_IP=<router ip>" >&2
    exit 1
fi
echo "[stress_test] router ok: $BASE   model=$MODEL   python=$PY"

# ---- run ---------------------------------------------------------------------
mkdir -p "$RUN_DIR"
ln -sfn "$RUN_DIR" "$LOGS_DIR/latest"

if [ "$CONTINUE" = "1" ]; then
    if [ -f "$RUN_DIR/args.txt" ]; then
        # Replay the exact original flags (suites/limit/workers/...).
        mapfile -t PY_ARGS < "$RUN_DIR/args.txt"
    else
        PY_ARGS=(--base "$BASE" --model "$MODEL" --data-dir "$DATA_DIR" --run-dir "$RUN_DIR")
        [ -n "$CONTINUE_SUITES" ] && PY_ARGS+=(--suites "$CONTINUE_SUITES")
        if [ ${#PASS_ARGS[@]} -gt 0 ]; then
            PY_ARGS+=("${PASS_ARGS[@]}")
        fi
    fi
    PY_ARGS+=(--start-epoch "$START_EPOCH")
else
    PY_ARGS=(--base "$BASE" --model "$MODEL" --data-dir "$DATA_DIR" --run-dir "$RUN_DIR")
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
    echo "[stress_test] running in background: pid=$pid"
    echo "  run dir : $RUN_DIR"
    echo "  console : tail -n 20 -f $CONSOLE_LOG   (实时进度表)"
    echo "  progress: tail -f $RUN_DIR/progress.tsv   (每 10 分钟快照)"
    echo "  stop    : kill $pid"
    if [ -t 1 ]; then
        echo "[stress_test] following console.log; Ctrl-C detaches (job keeps running)"
        echo
        exec tail -n +1 --pid="$pid" -f "$CONSOLE_LOG"
    fi
    exit 0
fi

echo "[stress_test] run dir: $RUN_DIR"
echo "[stress_test]   run.log       events (start/finish/errors)"
echo "[stress_test]   progress.tsv  progress snapshot every 10 min"
echo "[stress_test]   results/      per-suite jsonl (this run only)"
echo "[stress_test]   err/          per-suite error rows"
if [ -t 1 ]; then
    export FORCE_TTY=1
fi
exec "$PY" "$SCRIPT_DIR/eval_router.py" "${PY_ARGS[@]}"
