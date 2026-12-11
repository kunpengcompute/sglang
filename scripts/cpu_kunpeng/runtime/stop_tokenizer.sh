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
# stop_tokenizer.sh - Kill the tokenizer HTTP server parent(s)
# (python -m sglang.launch_server ...) and all their child workers
# (sglang::detokenizer / sglang::tokenizer_worker) on the router node, so
# no orphan children survive a kill -9 fallback.
# Matched by the target instance's HTTP port (--port, 30001 + global entry
# index) or its master port (--dist-init-addr <master>:<side>_MASTER_PORT =
# 5000/5010 + 100 * same-role index, which keys the internal port block).
# The master-port arm catches a leftover whose HTTP port moved after an
# INSTANCES change but which still holds the block the new launch needs.
# Invoked by: ./stop.sh tokenizer [prefill|decode|all]
# Usage: bash runtime/stop_tokenizer.sh [prefill|decode|all]
#   Each argument may carry an instance suffix (e.g. decode_128p); "all"
#   resolves one port per INSTANCES entry (same parsing as launch.sh all).

TOK_ENTRY="${1:-all}"
# Accept "<side>[_<instance>]" (e.g. "decode_128p"): the instance selects
# the side's instance env when sourcing; the kill pattern matches the side's
# per-instance HTTP port (<side>_TOK_PORT) or master port (<side>_MASTER_PORT).
if [[ "$TOK_ENTRY" == *_* ]]; then
    TOK_SIDE="${TOK_ENTRY%%_*}"
else
    TOK_SIDE="$TOK_ENTRY"
fi
if [[ "$TOK_SIDE" != "prefill" && "$TOK_SIDE" != "decode" && "$TOK_SIDE" != "all" ]]; then
    echo "Usage: $0 [prefill|decode|all] (side may carry an instance suffix, e.g. decode_128p)" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

# Source config to get ROUTER_IP. Sides load only their own role env
# (env.sh tokenizer "<side>[_<instance>]"); "all" iterates the INSTANCES
# entries so every instance's ports are covered.
ports=()
masters=()
if [[ "$TOK_SIDE" == "all" ]]; then
    SKIP_CONDA=1 source ./env.sh none || exit 1
    IFS=',' read -ra _INST_LIST <<< "$INSTANCES"
    for _entry in "${_INST_LIST[@]}"; do
        _entry="${_entry//[[:space:]]/}"
        [[ -z "$_entry" ]] && continue
        _side="${_entry%%_*}"
        [[ "$_side" == "prefill" || "$_side" == "decode" ]] || continue
        # Unset the derived vars so each entry re-derives its own values
        # (sequential sourcing in this shell would otherwise keep the
        # first entry's ports).
        unset PREFILL_TOK_PORT PREFILL_BOOTSTRAP_PORT PREFILL_NUMA_BASE PREFILL_MASTER_PORT
        unset DECODE_TOK_PORT DECODE_BOOTSTRAP_PORT DECODE_NUMA_BASE DECODE_MASTER_PORT
        SKIP_CONDA=1 source ./env.sh tokenizer "$_entry" >/dev/null || exit 1
        if [[ "$_side" == "prefill" ]]; then
            ports+=("${PREFILL_TOK_PORT:-30001}")
            masters+=("${PREFILL_MASTER_PORT:-5000}")
        else
            ports+=("${DECODE_TOK_PORT:-30002}")
            masters+=("${DECODE_MASTER_PORT:-5010}")
        fi
    done
    # Fallback: INSTANCES empty/unparsed -> both default ports.
    if [[ ${#ports[@]} -eq 0 ]]; then
        ports=(30001 30002)
        masters=(5000 5010)
    fi
else
    SKIP_CONDA=1 source ./env.sh tokenizer "$TOK_ENTRY" || exit 1
    if [[ "$TOK_SIDE" == "prefill" ]]; then
        ports+=("${PREFILL_TOK_PORT:-30001}")
        masters+=("${PREFILL_MASTER_PORT:-5000}")
    else
        ports+=("${DECODE_TOK_PORT:-30002}")
        masters+=("${DECODE_MASTER_PORT:-5010}")
    fi
fi
# Dedupe (default + instance entries may resolve to the same port)
ports=($(printf '%s\n' "${ports[@]}" | sort -u))
masters=($(printf '%s\n' "${masters[@]}" | sort -u))

# Deterministic port block per instance: HTTP port + MASTER_PORT..+6
# (dist_init/tokenizer/detokenizer/rpc/metrics/tokenizer_worker/
# scheduler_input). Swept after the cmdline-based kill so a leftover whose
# argv moved after an INSTANCES change cannot hold the block.
block_ports="${ports[*]}"
for m in "${masters[@]}"; do
    for ((o = 0; o <= 6; o++)); do
        block_ports+=" $((m + o))"
    done
done

# --port <p>/--dist-init-addr <host>:<p> with p in ports|masters, followed by
# a space or end of line (so a port is never matched as a prefix of a longer
# number). `\$` keeps the end anchor literal once embedded in the ssh command.
_pat_ports="$(IFS='|'; echo "${ports[*]}")"
_pat_masters="$(IFS='|'; echo "${masters[*]}")"
TOK_PAT="sglang[.]launch_server.*(--port |--dist-init-addr [^[:space:]]*:)(${_pat_ports}|${_pat_masters})([[:space:]]|\$)"

echo "Killing tokenizer ($TOK_SIDE) on $ROUTER_IP (HTTP port(s): ${ports[*]}; master port(s): ${masters[*]})"

# Fail fast instead of hanging when the node is unreachable (connect timeout,
# dead session, or an interactive password prompt).
SSH_OPTS=(
    -o BatchMode=yes
    -o ConnectTimeout=10
    -o ServerAliveInterval=5
    -o ServerAliveCountMax=3
)

ssh "${SSH_OPTS[@]}" "$(ssh_target "$ROUTER_IP")" "
    MAIN_PIDS=\$(ps aux | grep -E '$TOK_PAT' | grep -v grep | awk '{print \$2}')
    echo \"Main tokenizer PID(s): \$MAIN_PIDS\"
    if [ -n \"\$MAIN_PIDS\" ]; then
        # Gather each parent PID together with all of its child workers
        ALL_PIDS=''
        for pid in \$MAIN_PIDS; do
            ALL_PIDS=\"\$ALL_PIDS \$pid \$(ps -o pid= --ppid \$pid 2>/dev/null)\"
        done
        echo \"Killing process(es):\$ALL_PIDS\"
        kill -15 \$ALL_PIDS 2>/dev/null
        sleep 5
        REMAINING=''
        for pid in \$ALL_PIDS; do
            kill -0 \$pid 2>/dev/null && REMAINING=\"\$REMAINING \$pid\"
        done
        if [ -n \"\$REMAINING\" ]; then
            echo \"Force killing:\$REMAINING\"
            kill -9 \$REMAINING 2>/dev/null
        fi
    else
        echo 'No tokenizer process found.'
    fi

    # Port-block sweep: terminate (then force-kill) whatever still LISTENs
    # on this instance's port block, regardless of its cmdline.
    BLOCK_HELD=''
    for p in $block_ports; do
        HPIDS=\$(ss -lntp sport = :\$p 2>/dev/null | grep -oP 'pid=\K[0-9]+' | sort -u)
        if [ -n \"\$HPIDS\" ]; then
            echo \"Port \$p still held by pid(s):\$HPIDS; terminating\"
            kill -15 \$HPIDS 2>/dev/null
            BLOCK_HELD=\"\$BLOCK_HELD \$HPIDS\"
        fi
    done
    if [ -n \"\$BLOCK_HELD\" ]; then
        sleep 5
        for p in $block_ports; do
            HPIDS=\$(ss -lntp sport = :\$p 2>/dev/null | grep -oP 'pid=\K[0-9]+' | sort -u)
            if [ -n \"\$HPIDS\" ]; then
                echo \"Force killing holder(s) of port \$p:\$HPIDS\"
                kill -9 \$HPIDS 2>/dev/null
            fi
        done
        sleep 1
    fi
    LEFT=''
    for p in $block_ports; do
        HPIDS=\$(ss -lntp sport = :\$p 2>/dev/null | grep -oP 'pid=\K[0-9]+' | sort -u)
        [ -n \"\$HPIDS\" ] && LEFT=\"\$LEFT \$p\"
    done
    if [ -n \"\$LEFT\" ]; then
        echo \"WARNING: port(s)\$LEFT still held after stop\"
    else
        echo 'Port block clear.'
    fi
    echo 'Tokenizer stopped.'
"
rc=$?
# 255 = ssh itself failed (connect timeout, keepalive timeout, auth).
if [[ $rc -eq 255 ]]; then
    echo "ERROR: SSH connection failed or timed out on router node $ROUTER_IP" >&2
    exit 1
fi
