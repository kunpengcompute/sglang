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
# Prefill role config: cluster topology, parallel sizes and role defaults.
# Sourced by env.sh (after env_base.sh, so .user_env.sh overrides set there
# are respected via the ${VAR:-default} fallbacks below).
# Per-server overrides: runtime/.user_env_prefill.sh (sourced last).

# ------------------------------------------------------------
# Prefill cluster topology
# ------------------------------------------------------------
# IP_FILE: file with one IP per line (e.g. "192.168.1.1" per line)
# IP_SPEC: alternative range notation, e.g. "192.168.1. | 1-3,5" (used only when IP_FILE is empty)
PREFILL_IP_SPEC="${PREFILL_IP_SPEC:-}"
PREFILL_IP_FILE="${PREFILL_IP_FILE:-}"
PREFILL_MASTER_ADDR="${PREFILL_MASTER_ADDR:-xxx.xxx.xxx.1}"
# PREFILL_MASTER_PORT is derived per instance below (5000 + 100 * index).

# NOTE: the prefixed PREFILL_* overrides (model paths, parallel sizes,
# HBW pool, swap flags) are resolved AFTER the user env file at the
# bottom of this file, for the same reason as in env_decode.sh: resolving
# them before .user_env_prefill.sh is sourced lets _export_pd_vars
# (prefill_config in env_helper.sh) silently revert user globals like
# PP_SIZE=2 to the stale env_base defaults.


# Per-DP-rank chunked prefill size; runtime/server_cluster.sh multiplies it by DP_SIZE
# for the global --chunked-prefill-size.
export CHUNKED_PREFILL_SIZE_PER_DP=4096

export LONG_PROMPT_PREFILL_INSTANCE="${LONG_PROMPT_PREFILL_INSTANCE:-1}"
if [[ $LONG_PROMPT_PREFILL_INSTANCE == "1" ]]; then
    # pp1 (default): single PP stage, uses the global default topology (TP=256/DP=16/EP=256/PP=1).
    export PREFILL_TP_SIZE=256
    export PREFILL_DP_SIZE=16
    export PREFILL_EP_SIZE=256
    export PREFILL_PP_SIZE=1
    export CHUNKED_PREFILL_SIZE_PER_DP=2048
elif [[ $LONG_PROMPT_PREFILL_INSTANCE == "4" ]]; then
    # pp4: 4 PP stages, layers are split evenly at runtime.
    export PREFILL_TP_SIZE=64
    export PREFILL_DP_SIZE=4
    export PREFILL_EP_SIZE=64
    export PREFILL_PP_SIZE=4
    export CHUNKED_PREFILL_SIZE_PER_DP=2048
elif [[ $LONG_PROMPT_PREFILL_INSTANCE == "16" ]]; then
    # pp16: explicit 16-stage layer partition + force DDR.
    export PREFILL_TP_SIZE=16
    export PREFILL_DP_SIZE=1
    export PREFILL_EP_SIZE="${PREFILL_TP_SIZE}"
    export PREFILL_PP_SIZE=16
    export CHUNKED_PREFILL_SIZE_PER_DP=2048
    export SGLANG_PP_LAYER_PARTITION="7,5,5,5,5,4,5,4,6,4,4,5,4,5,6,4"
    export SGLANG_KUNPENG_MOE_PREFILL_FORCE_DDR=1
fi

# ------------------------------------------------------------
# Prefill tokenizer-separate endpoints (router node), auto-derived from
# the entry's position in INSTANCES so same-role instances never collide:
#   PREFILL_TOK_PORT        30001 + global entry index
#   PREFILL_BOOTSTRAP_PORT  9001  + prefill entry index
#   PREFILL_NUMA_BASE       4 * prefill entry index (NUMA blocks 0,4,...)
#   PREFILL_MASTER_PORT     5000 + 100 * prefill entry index — the
#                          tokenizer's ZMQ port block is port_base..+37
#                          (port_base = master_port + 1, see server_args
#                          PortArgs), so instances need disjoint blocks.
# A no-instance call (plain "prefill", e.g. the launch_router.sh fallback)
# falls back to the single-instance defaults (30001 / 9001 / 0 / 5000); an
# EXPLICIT instance that is not listed in INSTANCES is refused instead: its
# derived ports would silently collapse onto side 0's block and collide with
# the real side-0 instance (see runtime/README.md section 1). Instance env
# files may still override any of these.
# ------------------------------------------------------------
# Drop inherited values first: these vars are exported, so a stale copy from
# the calling shell would beat the derivation below (making two entries claim
# the same router-node port). Instance env files, sourced below, still win.
unset PREFILL_TOK_PORT PREFILL_BOOTSTRAP_PORT PREFILL_NUMA_BASE PREFILL_MASTER_PORT
read -r _pf_g _pf_s <<< "$(_instance_indexes "prefill${INSTANCE:+_$INSTANCE}")"
if [[ "$_pf_s" -lt 0 && -n "${INSTANCE:-}" ]]; then
    echo "ERROR: prefill instance '$INSTANCE' (entry 'prefill_$INSTANCE') is not in INSTANCES='$INSTANCES'" >&2
    return 1 2>/dev/null || exit 1
fi
[[ "$_pf_s" -lt 0 ]] && _pf_s=0
[[ "$_pf_g" -lt 0 ]] && _pf_g=0
export PREFILL_TOK_PORT="${PREFILL_TOK_PORT:-$((30001 + _pf_g))}"
export PREFILL_BOOTSTRAP_PORT="${PREFILL_BOOTSTRAP_PORT:-$((9001 + _pf_s))}"
export PREFILL_NUMA_BASE="${PREFILL_NUMA_BASE:-$((4 * _pf_s))}"
PREFILL_MASTER_PORT="${PREFILL_MASTER_PORT:-$((5000 + 100 * _pf_s))}"
unset _pf_g _pf_s

# ------------------------------------------------------------
# Prefill SHM / HBW pool
# ------------------------------------------------------------
export SGLANG_KUNPENG_PREFILL_SHM_SIZE_MB="${SGLANG_KUNPENG_PREFILL_SHM_SIZE_MB:-476}"

# ------------------------------------------------------------
# Prefill hierarchical cache. L1 = main DDR KV pool; L2 = extra DDR pool sized by
# RATIO/SIZE (per rank; SIZE in GB wins over RATIO; node DDR cost = ranks/node x
# size_per_token x max_total_tokens x RATIO, and the host pool refuses to start
# if that leaves <10 GB free); L3 = the storage backend selected by BACKEND:
#   file     per-page file store in L3_DIR, shared by all prefill nodes
#            (empty L3_DIR = L3 off, L1<->L2 only); layer_first host layout.
#   mooncake mooncake store master (runtime/env_mooncake.sh), needs
#            MOONCAKE_MASTER* and the RDMA settings in .user_env.sh; the store
#            is page_first-only, so runtime/server_cluster.sh selects that layout.
# PREFETCH_POLICY (default timeout): wait_complete blocks the request until the
# whole L3->L2 load is done (so no recompute); timeout/best_effort give up early.
# The timeout budget is base + pages x per_ki_token (code defaults 1s / 0.25s);
# EXTRA_CONFIG passes the whole --hicache-storage-backend-extra-config JSON
# through and wins over the two timeout knobs. DEBUG = verbose per-transfer
# "[hicache]" logs. Off by default; runtime/server_cluster.sh wires it for prefill.
# ------------------------------------------------------------
export ENABLE_KUNPENG_HICACHE="${ENABLE_KUNPENG_HICACHE:-0}"
export KUNPENG_HICACHE_BACKEND="${KUNPENG_HICACHE_BACKEND:-file}"
export KUNPENG_HICACHE_L1L3="${KUNPENG_HICACHE_L1L3:-1}"
export KUNPENG_HICACHE_L3_DIR="${KUNPENG_HICACHE_L3_DIR:-}"
export KUNPENG_HICACHE_RATIO="${KUNPENG_HICACHE_RATIO:-1.0}"
export KUNPENG_HICACHE_SIZE="${KUNPENG_HICACHE_SIZE:-}"
export KUNPENG_HICACHE_WRITE_POLICY="${KUNPENG_HICACHE_WRITE_POLICY:-write_through}"
export KUNPENG_HICACHE_PREFETCH_POLICY="${KUNPENG_HICACHE_PREFETCH_POLICY:-timeout}"
export KUNPENG_HICACHE_PREFETCH_TIMEOUT_BASE="${KUNPENG_HICACHE_PREFETCH_TIMEOUT_BASE:-}"
export KUNPENG_HICACHE_PREFETCH_TIMEOUT_PER_KI_TOKEN="${KUNPENG_HICACHE_PREFETCH_TIMEOUT_PER_KI_TOKEN:-}"
export KUNPENG_HICACHE_EXTRA_CONFIG="${KUNPENG_HICACHE_EXTRA_CONFIG:-}"
export SGLANG_HICACHE_DEBUG="${SGLANG_HICACHE_DEBUG:-0}"
export MOONCAKE_PROTOCOL="${MOONCAKE_PROTOCOL:-rdma}"
export MOONCAKE_TE_META_DATA_SERVER="${MOONCAKE_TE_META_DATA_SERVER:-P2PHANDSHAKE}"
export MOONCAKE_GLOBAL_SEGMENT_SIZE="${MOONCAKE_GLOBAL_SEGMENT_SIZE:-0}"

# ------------------------------------------------------------
# Prefill role defaults
# ------------------------------------------------------------
export SGLANG_KUNPENG_SWAP_EXPERT="${SGLANG_KUNPENG_SWAP_EXPERT:-1}"
export SGLANG_KUNPENG_MAX_SEQ_NUM="${SGLANG_KUNPENG_MAX_SEQ_NUM:-8}"
export SGLANG_KUNPENG_MAX_CUR_LEN="${SGLANG_KUNPENG_MAX_CUR_LEN:-576}"
export SGLANG_KUNPENG_MAX_SEQ_LEN="${SGLANG_KUNPENG_MAX_SEQ_LEN:-65536}"
# flash-comm: prefill SP MoE + shared-expert EPLB co-location (=1 to enable;
# also needs INIT_EXPERT_LOCATION / REDUNDANT_EXPERTS, see README section 3.2-4).
export SGLANG_KUNPENG_FLASH_COMM="${SGLANG_KUNPENG_FLASH_COMM:-0}"

# ---- external DP pinning with --load-balance-method follow_bootstrap_room ----
# The gateway assigns a random bootstrap_room per request, so a client-side
# routed_dp_rank would otherwise trip the "follow_bootstrap_room conflict"
# check (room % dp_size != dispatched rank). Allowing mixed routing here lets
# routed_dp_rank win and registers the actual rank for decode to look up.
# Prefill only: enabling it on decode would send EVERY request through the
# /query_dp_ranks slow path.
#
# IMPORTANT: with this enabled, any request that pins a prefill rank MUST
# carry BOTH fields with the same value:
#   routed_dp_rank            -> prefill dispatch target
#   disagg_prefill_dp_rank    -> decode-side hint; decode then never queries
# routed_dp_rank alone is not enough: decode has no hint and falls back to
# room % dp_size, so it connects to the wrong prefill rank whenever the pinned
# rank differs from the room. curl.sh -d already sends both fields.
export SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK="${SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK:-1}"

# ---- kutacc fused-MoE switches --------------------------------------------
# Fused MoE GEMM inner tile (rows); 2048 = prefill reference, one chunk per
# rank in the per-expert loop. ETP instances (8 local experts, ~8x the rows)
# must raise TILEBUF. Sync with ep_moe/layer.py.
export KUTACC_FUSEDMOE_TILEBUF="${KUTACC_FUSEDMOE_TILEBUF:-2048}"      # single-wave capacity
export KUTACC_FUSEDMOE_MULTI_OPERAND_GEMM="${KUTACC_FUSEDMOE_MULTI_OPERAND_GEMM:-0}"  # 1 = all experts in one kernel call (ETP only), 0 = per-expert loop

# Per-server overrides (sourced after role defaults so they take priority).
# With an instance (env.sh prefill 128p -> INSTANCE=128p), ONLY the instance
# file .user_env_prefill_<instance>.sh is loaded; the default file
# .user_env_prefill.sh is loaded only when no instance is given.
if [[ -n "${INSTANCE:-}" ]]; then
    if [[ -f "$SCRIPT_DIR/runtime/.user_env_prefill_${INSTANCE}.sh" ]]; then
        source "$SCRIPT_DIR/runtime/.user_env_prefill_${INSTANCE}.sh"
    else
        echo "ERROR: instance file runtime/.user_env_prefill_${INSTANCE}.sh not found (required when an instance is specified)" >&2
        return 1 2>/dev/null || exit 1
    fi
elif [[ -f "$SCRIPT_DIR/runtime/.user_env_prefill.sh" ]]; then
    source "$SCRIPT_DIR/runtime/.user_env_prefill.sh"
else
    echo "WARNING: runtime/.user_env_prefill.sh not found, using role defaults only" >&2
fi

# ------------------------------------------------------------
# Resolve the prefixed PREFILL_* overrides against the globals — AFTER
# the user env file above (see the NOTE at the top of this file). Both
# config styles take effect: globals set in the user env file become
# the PREFILL_* defaults; explicit PREFILL_* entries (e.g. the
# LONG_PROMPT_PREFILL_INSTANCE block or instance files) still win.
# ------------------------------------------------------------
export MODEL_PATH_PREFILL="${MODEL_PATH_PREFILL:-$MODEL_PATH}"
export SPECULATIVE_DRAFT_MODEL_PATH_PREFILL="${SPECULATIVE_DRAFT_MODEL_PATH_PREFILL:-$SPECULATIVE_DRAFT_MODEL_PATH}"
export PREFILL_TP_SIZE="${PREFILL_TP_SIZE:-${TP_SIZE}}"
export PREFILL_DP_SIZE="${PREFILL_DP_SIZE:-${DP_SIZE}}"
export PREFILL_EP_SIZE="${PREFILL_EP_SIZE:-${PREFILL_TP_SIZE}}"
export PREFILL_PP_SIZE="${PREFILL_PP_SIZE:-${PP_SIZE}}"
export PREFILL_REDUNDANT_EXPERTS="${PREFILL_REDUNDANT_EXPERTS:-${REDUNDANT_EXPERTS:-0}}"
export PREFILL_INIT_EXPERT_LOCATION="${PREFILL_INIT_EXPERT_LOCATION:-${INIT_EXPERT_LOCATION:-}}"
export PREFILL_EP_DISPATCH_ALGORITHM="${PREFILL_EP_DISPATCH_ALGORITHM:-${EP_DISPATCH_ALGORITHM:-}}"
export PREFILL_SGLANG_KUNPENG_MOE_SHUFFLE_MODE="${PREFILL_SGLANG_KUNPENG_MOE_SHUFFLE_MODE:-${SGLANG_KUNPENG_MOE_SHUFFLE_MODE:-0}}"
export PREFILL_WEIGHTS_HBW_POOL_SIZE_MB="${PREFILL_WEIGHTS_HBW_POOL_SIZE_MB:-${SGLANG_KUNPENG_WEIGHTS_HBW_POOL_SIZE_MB:-3400}}"
export PREFILL_SWAP_KV_IN="${PREFILL_SWAP_KV_IN:-${SGLANG_KUNPENG_SWAP_KV_IN:-0}}"
export PREFILL_SWAP_KV_OUT="${PREFILL_SWAP_KV_OUT:-${SGLANG_KUNPENG_SWAP_KV_OUT:-0}}"
export PREFILL_SWAP_KV_BLOCKWISE="${PREFILL_SWAP_KV_BLOCKWISE:-${SGLANG_KUNPENG_SWAP_KV_BLOCKWISE:-0}}"
