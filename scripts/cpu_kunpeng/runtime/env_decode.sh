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
# Decode role config: cluster topology, parallel sizes and role defaults.
# Sourced by env.sh (after env_base.sh, so .user_env.sh overrides set there
# are respected via the ${VAR:-default} fallbacks below).
# Per-server overrides: runtime/.user_env_decode.sh (sourced last).

# ------------------------------------------------------------
# Decode cluster topology
# ------------------------------------------------------------
# IP_FILE: file with one IP per line (e.g. "192.168.1.1" per line)
# IP_SPEC: alternative range notation, e.g. "192.168.1. | 1-3,5" (used only when IP_FILE is empty)
DECODE_IP_SPEC="${DECODE_IP_SPEC:-}"
DECODE_IP_FILE="${DECODE_IP_FILE:-}"
DECODE_MASTER_ADDR="${DECODE_MASTER_ADDR:-xxx.xxx.xxx.17}"
# DECODE_MASTER_PORT is derived per instance below (5010 + 100 * index).

# NOTE: the prefixed DECODE_* overrides (model paths, parallel sizes,
# HBW pool, swap flags) are resolved AFTER the user env file at the
# bottom of this file. They must NOT be resolved here: this file is
# sourced before .user_env_decode.sh, so a global override like
# PP_SIZE=2 there would be silently reverted by _export_pd_vars
# (decode_config in env_helper.sh) reading the stale prefixed value.

# ------------------------------------------------------------
# Decode tokenizer-separate endpoints (router node), auto-derived from
# the entry's position in INSTANCES so same-role instances never collide:
#   DECODE_TOK_PORT   30001 + global entry index (30002 for the classic
#                     "prefill,decode" list)
#   DECODE_NUMA_BASE  8 + 4 * decode entry index (NUMA blocks 8,12,...)
#   DECODE_MASTER_PORT 5010 + 100 * decode entry index — the tokenizer's
#                     ZMQ port block is port_base..+37 (port_base =
#                     master_port + 1, see server_args PortArgs), so
#                     instances need disjoint blocks.
# A no-instance call (plain "decode", e.g. the launch_router.sh fallback)
# falls back to the single-instance defaults (30002 / 8 / 5010); an EXPLICIT
# instance that is not listed in INSTANCES is refused instead: its derived
# ports would silently collapse onto side 0's block and collide with the real
# side-0 instance (see runtime/README.md section 1). Instance env files may
# still override any of these.
# ------------------------------------------------------------
# Drop inherited values first: these vars are exported, so a stale copy from
# the calling shell would beat the derivation below (making two entries claim
# the same router-node port). Instance env files, sourced below, still win.
unset DECODE_TOK_PORT DECODE_BOOTSTRAP_PORT DECODE_NUMA_BASE DECODE_MASTER_PORT
read -r _de_g _de_s <<< "$(_instance_indexes "decode${INSTANCE:+_$INSTANCE}")"
if [[ "$_de_s" -lt 0 && -n "${INSTANCE:-}" ]]; then
    echo "ERROR: decode instance '$INSTANCE' (entry 'decode_$INSTANCE') is not in INSTANCES='$INSTANCES'" >&2
    return 1 2>/dev/null || exit 1
fi
[[ "$_de_s" -lt 0 ]] && _de_s=0
[[ "$_de_g" -lt 0 ]] && _de_g=1
export DECODE_TOK_PORT="${DECODE_TOK_PORT:-$((30001 + _de_g))}"
export DECODE_BOOTSTRAP_PORT="${DECODE_BOOTSTRAP_PORT:-9001}"
export DECODE_NUMA_BASE="${DECODE_NUMA_BASE:-$((8 + 4 * _de_s))}"
DECODE_MASTER_PORT="${DECODE_MASTER_PORT:-$((5010 + 100 * _de_s))}"
unset _de_g _de_s

# ------------------------------------------------------------
# Decode SHM / HBW pool
# ------------------------------------------------------------
export SGLANG_KUNPENG_DECODE_SHM_SIZE_MB="${SGLANG_KUNPENG_DECODE_SHM_SIZE_MB:-100}"
# Decode keeps expert weights HBW-resident by default (expert swap-in has not
# been needed on decode); prefill keeps the env_base global default 0.
# Instance files may still override (sourced below).
export SGLANG_KUNPENG_HBW_RESIDENT_EXPERT_WEIGHTS=1

# ------------------------------------------------------------
# DSA index-K storage: decode defaults to the private 1/8 NUMA-local
# shards (each rank scans only its own shard; the distributed radix
# selection merges the global top-k) with the index-K swap-in on. The
# cross-rank CP path stays opt-in (INDEX_K_CP=1 plus a shared
# SGLANG_KUNPENG_INDEXER_SHARE_GROUP segment). Hard overrides over
# env_base's 0s (same style as HBW_RESIDENT_EXPERT_WEIGHTS above);
# the user env files sourced below may still override these.
# Requires an 8-rank intra-node attention-TP group; prefill must NOT
# enable slice (its scoring needs the global slot space).
# ------------------------------------------------------------
export SGLANG_KUNPENG_SWAP_INDEX_K_IN=1
export SGLANG_KUNPENG_INDEXER_SLICE_GROUP=8
export SGLANG_KUNPENG_INDEX_K_CP=0

# ------------------------------------------------------------
# Decode role defaults
# ------------------------------------------------------------
# Equivalent to MAX_SEQ_NUM / PP_SIZE in DeepSeek-V3-Sample (max_seq_num_per_mb):
export SGLANG_KUNPENG_MAX_SEQ_NUM="${SGLANG_KUNPENG_MAX_SEQ_NUM:-64}"

# Per-server overrides (sourced after role defaults so they take priority).
# With an instance (env.sh decode 128p -> INSTANCE=128p), ONLY the instance
# file .user_env_decode_<instance>.sh is loaded; the default file
# .user_env_decode.sh is loaded only when no instance is given.
if [[ -n "${INSTANCE:-}" ]]; then
    if [[ -f "$SCRIPT_DIR/runtime/.user_env_decode_${INSTANCE}.sh" ]]; then
        source "$SCRIPT_DIR/runtime/.user_env_decode_${INSTANCE}.sh"
    else
        echo "ERROR: instance file runtime/.user_env_decode_${INSTANCE}.sh not found (required when an instance is specified)" >&2
        return 1 2>/dev/null || exit 1
    fi
elif [[ -f "$SCRIPT_DIR/runtime/.user_env_decode.sh" ]]; then
    source "$SCRIPT_DIR/runtime/.user_env_decode.sh"
else
    echo "WARNING: runtime/.user_env_decode.sh not found, using role defaults only" >&2
fi

# Decode MTP: a verify micro-batch holds (root + speculative_num_steps
# draft) tokens per sequence, so the per-sequence in-flight width is
# speculative_num_steps + 1.  Derived AFTER the instance file so an
# instance-level SGLANG_SPECULATIVE_NUM_STEPS override is respected; an
# explicit SGLANG_KUNPENG_MAX_CUR_LEN (here or in the instance file) wins.
if [[ -z "${SGLANG_KUNPENG_MAX_CUR_LEN:-}" ]]; then
    if [[ "$SGLANG_ENABLE_MTP" == "1" ]]; then
        export SGLANG_KUNPENG_MAX_CUR_LEN=$(( ${SGLANG_SPECULATIVE_NUM_STEPS:-2} + 1 ))
    else
        export SGLANG_KUNPENG_MAX_CUR_LEN=1
    fi
fi

# ---- kutacc fused-MoE switches --------------------------------------------
# Defaults match a non-ETP decode (1 local expert per rank, ~55 rows/rank at
# bs16): small scratch. ETP instances (8 local experts, ~8x the rows) must
# override TILEBUF to 1024.
export KUTACC_FUSEDMOE_TILEBUF="${KUTACC_FUSEDMOE_TILEBUF:-256}"      # single-wave capacity
export KUTACC_FUSEDMOE_MULTI_OPERAND_GEMM="${KUTACC_FUSEDMOE_MULTI_OPERAND_GEMM:-1}"  # 1 = all experts in one kernel call (ETP only), 0 = per-expert loop

# ------------------------------------------------------------
# Resolve the prefixed DECODE_* overrides against the globals. This MUST
# run after the user env file above so both config styles take effect:
#   - globals set there (e.g. PP_SIZE=2) become the DECODE_* defaults;
#   - explicit DECODE_* entries (e.g. DECODE_PP_SIZE=2 in instance
#     files) still win over the globals.
# _export_pd_vars (decode_config) and the direct consumers (python code
# reading DECODE_PP_SIZE, server_tokenizer.sh reading DECODE_DP_SIZE)
# all read the values resolved here.
# ------------------------------------------------------------
export MODEL_PATH_DECODE="${MODEL_PATH_DECODE:-$MODEL_PATH}"
export SPECULATIVE_DRAFT_MODEL_PATH_DECODE="${SPECULATIVE_DRAFT_MODEL_PATH_DECODE:-$SPECULATIVE_DRAFT_MODEL_PATH}"
export DECODE_TP_SIZE="${DECODE_TP_SIZE:-${TP_SIZE}}"
export DECODE_DP_SIZE="${DECODE_DP_SIZE:-${DP_SIZE}}"
export DECODE_EP_SIZE="${DECODE_EP_SIZE:-${DECODE_TP_SIZE}}"
export DECODE_PP_SIZE="${DECODE_PP_SIZE:-${PP_SIZE}}"
export DECODE_REDUNDANT_EXPERTS="${DECODE_REDUNDANT_EXPERTS:-${REDUNDANT_EXPERTS:-0}}"
export DECODE_INIT_EXPERT_LOCATION="${DECODE_INIT_EXPERT_LOCATION:-${INIT_EXPERT_LOCATION:-}}"
export DECODE_EP_DISPATCH_ALGORITHM="${DECODE_EP_DISPATCH_ALGORITHM:-${EP_DISPATCH_ALGORITHM:-}}"
export DECODE_SGLANG_KUNPENG_MOE_SHUFFLE_MODE="${DECODE_SGLANG_KUNPENG_MOE_SHUFFLE_MODE:-${SGLANG_KUNPENG_MOE_SHUFFLE_MODE:-0}}"
export DECODE_WEIGHTS_HBW_POOL_SIZE_MB="${DECODE_WEIGHTS_HBW_POOL_SIZE_MB:-3900}"
export DECODE_SWAP_KV_IN="${DECODE_SWAP_KV_IN:-${SGLANG_KUNPENG_SWAP_KV_IN:-0}}"
export DECODE_SWAP_KV_OUT="${DECODE_SWAP_KV_OUT:-${SGLANG_KUNPENG_SWAP_KV_OUT:-0}}"
export DECODE_SWAP_KV_BLOCKWISE="${DECODE_SWAP_KV_BLOCKWISE:-${SGLANG_KUNPENG_SWAP_KV_BLOCKWISE:-0}}"
