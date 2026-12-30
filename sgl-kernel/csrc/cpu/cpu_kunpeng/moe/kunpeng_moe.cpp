/*
 * Copyright 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================
 */

#include <torch/extension.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <functional>
#include <limits>
#include <vector>
#include <optional>
#include <unordered_map>

#include <sgl_kernel_ops.h>
#include <arm_bf16.h>
#include <arm_fp16.h>
#include <arm_sve.h>

#include "../matmul/tiling.h"
#include "../utils/math.h"
#include "../utils/kunpeng_oob.h"
#include "../memory/kunpeng_shm.h"
#include "moe_comm.h"

#define PREFILL_FUSEDMOE_TILEBUF 2048
#define DECODE_FUSEDMOE_TILEBUF 256

moe_comm_t g_moe_comm = {nullptr, nullptr, 0};
moe_comm_h g_moe_comm_h = &g_moe_comm;

kutacc::kurmcl_conn_info_h g_ds_conn_info = nullptr;         // = g_moe_comm.local_ds_conn_info
kutacc::kurmcl_conn_info_h g_global_ds_conn_info = nullptr;  // = g_moe_comm.global_ds_conn_info
// Dedicated ctrl-plane domain for the scheduler sync allgather; created
// lazily by ensure_ctrl_domain_kunpeng() on first use.
kutacc::kurmcl_conn_info_h g_ctrl_ds_conn_info = nullptr;
bool g_comm_initialized = false;                             // MoE sub-domain initialized
bool g_global_comm_initialized = false;                      // Global domain initialized
int g_comm_size = 0;
int g_comm_rank = 0;
c10d::ProcessGroup *g_process_group = nullptr;

static bool _read_is_prefill_default_true()
{
    const char *env = std::getenv("IS_PREFILL");
    return env == nullptr ? true : (std::atol(env) != 0);
}
static bool g_is_prefill = _read_is_prefill_default_true();

// Fused MoE GEMM inner tile (rows), overridable via KUTACC_FUSEDMOE_TILEBUF;
// must match fusedmoe_fixed_size in python/sglang/srt/layers/moe/ep_moe/layer.py.
static int64_t get_fusedmoe_tilebuf_size()
{
    static const int64_t size = []() {
        int64_t fallback = g_is_prefill ? PREFILL_FUSEDMOE_TILEBUF : DECODE_FUSEDMOE_TILEBUF;
        int64_t v = fallback;
        const char *env = std::getenv("KUTACC_FUSEDMOE_TILEBUF");
        if (env != nullptr && env[0] != '\0') {
            int64_t parsed = std::atoll(env);
            if (parsed > 0) v = parsed;
        }
        return v;
    }();
    return size;
}

#ifdef SGLANG_KUNPENG_DEBUG_EXPERT_LOAD
namespace {

// Records the per-local-expert activation distribution of every
// igemm_fusedmoe_gateup call as one flat row.  The Python side pulls the
// whole snapshot list through get_expert_load_stats_kunpeng() (fetch-and-
// reset semantics) and derives aggregates (totals, call counts, averages).
struct ExpertLoadStats {
    std::vector<int32_t> data;  // flattened [num_calls, num_experts] rows
    int64_t num_experts = 0;
    int64_t num_calls = 0;
};

ExpertLoadStats g_expert_load_stats;

}  // namespace

at::Tensor get_expert_load_stats_kunpeng()
{
    int64_t rows = g_expert_load_stats.num_calls;
    int64_t cols = g_expert_load_stats.num_experts;
    auto out = torch::zeros({rows, cols}, at::TensorOptions().dtype(at::kInt));
    if (rows > 0) {
        std::memcpy(out.data_ptr<int32_t>(), g_expert_load_stats.data.data(),
                    g_expert_load_stats.data.size() * sizeof(int32_t));
    }
    // fetch-and-reset: return accumulated stats, then clear internal state
    g_expert_load_stats = ExpertLoadStats();
    return out;
}
#else
at::Tensor get_expert_load_stats_kunpeng()
{
    return at::empty({0});
}
#endif

template <typename T, int64_t N>
struct SmallVector {
    T array[N];
    std::unique_ptr<T[]> ptr;

    SmallVector(int64_t n)
    {
        if (n > N) {
            ptr.reset(new T[n]);
        }
    }

    T *data()
    {
        return ptr ? ptr.get() : array;
    }
};

void moe_comm_create_all_kunpeng(int64_t global_pg_ptr, int64_t sub_pg_ptr)
{
    if (g_global_comm_initialized && g_comm_initialized) return;

    kutacc::kurmcl_oob_cb_t oob_cbs;
    kutacc::kurmcl_oob_cb_h oob_cbs_h = &oob_cbs;
    oob_cbs_h->oob_allgather = kunpeng_oob::kurmcl_oob_allgather;
    oob_cbs_h->oob_barrier = kunpeng_oob::kurmcl_oob_barrier;
    oob_cbs_h->oob_alltoall = kunpeng_oob::kurmcl_oob_alltoall;

    if (!g_global_comm_initialized) {
        c10d::ProcessGroup *global_pg = reinterpret_cast<c10d::ProcessGroup *>(global_pg_ptr);
        TORCH_CHECK(global_pg != nullptr, "Global ProcessGroup pointer is null");

        int global_size = global_pg->getSize();
        int global_rank = global_pg->getRank();

        int ret = kutacc::kurmcl_comm_create(global_size, global_rank, oob_cbs_h, (void *)global_pg,
                                             &g_moe_comm.global_ds_conn_info);
        TORCH_CHECK(ret == KUTACC_OK, "kurmcl_comm_create (global) failed with code ", ret);
        g_global_ds_conn_info = g_moe_comm.global_ds_conn_info;  // sync legacy alias
        g_global_comm_initialized = true;
    }

    if (!g_comm_initialized) {
        c10d::ProcessGroup *sub_pg = reinterpret_cast<c10d::ProcessGroup *>(sub_pg_ptr);
        TORCH_CHECK(sub_pg != nullptr, "Sub ProcessGroup pointer is null");

        g_process_group = sub_pg;
        g_comm_size = sub_pg->getSize();
        g_comm_rank = sub_pg->getRank();

        int ret = kutacc::kurmcl_comm_create(g_comm_size, g_comm_rank, oob_cbs_h, (void *)sub_pg,
                                             &g_moe_comm.local_ds_conn_info);
        TORCH_CHECK(ret == KUTACC_OK, "kurmcl_comm_create (sub) failed with code ", ret);
        g_ds_conn_info = g_moe_comm.local_ds_conn_info;  // sync legacy alias
        g_comm_initialized = true;
    }
}

void moe_comm_create_kunpeng(int64_t process_group_ptr)
{
    if (g_comm_initialized) return;

    g_process_group = reinterpret_cast<c10d::ProcessGroup *>(process_group_ptr);
    TORCH_CHECK(g_process_group != nullptr, "ProcessGroup pointer is null");

    g_comm_size = g_process_group->getSize();
    g_comm_rank = g_process_group->getRank();

    kutacc::kurmcl_oob_cb_t oob_cbs;
    kutacc::kurmcl_oob_cb_h oob_cbs_h = &oob_cbs;
    oob_cbs_h->oob_allgather = kunpeng_oob::kurmcl_oob_allgather;
    oob_cbs_h->oob_barrier = kunpeng_oob::kurmcl_oob_barrier;
    oob_cbs_h->oob_alltoall = kunpeng_oob::kurmcl_oob_alltoall;

    int ret = kutacc::kurmcl_comm_create(g_comm_size, g_comm_rank, oob_cbs_h, (void *)g_process_group,
                                         &g_moe_comm.local_ds_conn_info);
    g_ds_conn_info = g_moe_comm.local_ds_conn_info;  // sync legacy alias

    TORCH_CHECK(ret == KUTACC_OK, "kurmcl_comm_create failed with code ", ret);
    std::cout << "[KuTACC] Init RDMA communication domain, comm_size= " << g_comm_size << ", comm_rank= " << g_comm_rank
              << std::endl;

    g_comm_initialized = true;
}

void ensure_ctrl_domain_kunpeng()
{
#if SGLANG_KUTACC_HAS_CTRL_DOMAIN
    if (g_ctrl_ds_conn_info != nullptr) return;

    // Lazy ctrl-plane domain for the scheduler sync allgather: same PG as the
    // MoE sub-domain, own QPs/CQs/PDs so its CQEs never interleave with MoE
    // data-plane traffic.  Collective; all ranks reach it at the same
    // scheduler sync.  Never called when the RDMA allgather path is unused.
    TORCH_CHECK(g_comm_initialized, "MoE communication domain not initialized (call moe_comm_create first)");
    kutacc::kurmcl_oob_cb_t oob_cbs;
    kutacc::kurmcl_oob_cb_h oob_cbs_h = &oob_cbs;
    oob_cbs_h->oob_allgather = kunpeng_oob::kurmcl_oob_allgather;
    oob_cbs_h->oob_barrier = kunpeng_oob::kurmcl_oob_barrier;
    oob_cbs_h->oob_alltoall = kunpeng_oob::kurmcl_oob_alltoall;

    int ret = kutacc::kurmcl_comm_create_independent(g_comm_size, g_comm_rank, oob_cbs_h,
                                                     (void *)g_process_group, &g_ctrl_ds_conn_info);
    TORCH_CHECK(ret == KUTACC_OK, "kurmcl_comm_create_independent (ctrl) failed with code ", ret);
    std::cout << "[KuTACC] Init ctrl RDMA communication domain, comm_size= " << g_comm_size
              << ", comm_rank= " << g_comm_rank << std::endl;

#else
    TORCH_CHECK(false, "This KuTACC build does not provide SGLANG_KUTACC_HAS_CTRL_DOMAIN; install a matching KuTACC release to use ensure_ctrl_domain_kunpeng");
#endif
}

void moe_comm_barrier_kunpeng()
{
    if (g_moe_comm_h->local_ds_conn_info != nullptr && g_comm_initialized) {
        kutacc::kurmcl_barrier(g_moe_comm_h->local_ds_conn_info);
    }
}

void moe_comm_finalize_kunpeng()
{
    if (g_moe_comm.local_ds_conn_info != nullptr) {
        free(g_moe_comm.local_ds_conn_info);
        g_moe_comm.local_ds_conn_info = nullptr;
        g_ds_conn_info = nullptr;
    }
    if (g_moe_comm.global_ds_conn_info != nullptr) {
        free(g_moe_comm.global_ds_conn_info);
        g_moe_comm.global_ds_conn_info = nullptr;
        g_global_ds_conn_info = nullptr;
    }
    if (g_ctrl_ds_conn_info != nullptr) {
        free(g_ctrl_ds_conn_info);
        g_ctrl_ds_conn_info = nullptr;
    }
    g_comm_initialized = false;
    g_global_comm_initialized = false;
    g_process_group = nullptr;
}

void moe_dispatch_init_kunpeng(at::Tensor dispatch_send_buf, at::Tensor recv_src_info, at::Tensor recv_src_info_bak,
                               int64_t num_experts, int64_t num_max_dispatch_tokens_per_rank, int64_t hidden,
                               int64_t num_tokens, int64_t recv_src_info_count, int64_t dtp, int64_t multiple,
                               at::Tensor dispatch_recv_buf)
{
    TORCH_CHECK(g_comm_initialized, "RDMA communication domain not initialized");

    uint8_t *x_data = reinterpret_cast<uint8_t *>(dispatch_send_buf.data_ptr());
    int16_t *recv_src_info_data = reinterpret_cast<int16_t *>(recv_src_info.data_ptr());
    int16_t *recv_src_info_data_bak = reinterpret_cast<int16_t *>(recv_src_info_bak.data_ptr());
    int16_t *src_info_data = recv_src_info_data_bak + recv_src_info_count;
    void *dispatch_recv_buf_data = reinterpret_cast<void *>(dispatch_recv_buf.data_ptr());

    // per-expert capacity multiplier `multiple` is the RUNTIME value
    kutacc::moe_dispatch_init(x_data, recv_src_info_data, recv_src_info_data_bak, num_experts, multiple,
                              num_max_dispatch_tokens_per_rank, hidden, num_tokens, dtp, src_info_data,
                              dispatch_recv_buf_data, g_moe_comm_h->local_ds_conn_info);
}

void moe_dispatch_send_kunpeng(at::Tensor x, at::Tensor topk_idx, int64_t num_experts,
                               int64_t num_max_dispatch_tokens_per_rank, at::Tensor parallel_policy, int64_t num_tokens,
                               int64_t batch_id)
{
    uint8_t *x_data = reinterpret_cast<uint8_t *>(x.data_ptr());
    int16_t *topk_idx_data = reinterpret_cast<int16_t *>(topk_idx.data_ptr());
    int16_t *parallel_policy_data = reinterpret_cast<int16_t *>(parallel_policy.data_ptr());

    int64_t hidden = static_cast<int64_t>(x.size(1));
    int64_t num_topk = static_cast<int64_t>(topk_idx.size(1)) / 2;

    kutacc::moe_dispatch_send(x_data, topk_idx_data, num_tokens, num_topk, num_max_dispatch_tokens_per_rank, hidden,
                              parallel_policy_data, batch_id, g_moe_comm_h->local_ds_conn_info);
}

void moe_dispatch_recv_kunpeng(int64_t batch_id)
{
    kutacc::moe_dispatch_recv(batch_id, g_moe_comm_h->local_ds_conn_info);
}

void moe_dispatch_finalize_kunpeng()
{
    kutacc::moe_dispatch_finalize();
}

void moe_combine_init_kunpeng(at::Tensor combine_send_buf, at::Tensor combined_x, int64_t num_tokens,
                              int64_t num_experts, int64_t num_max_dispatch_tokens_per_rank, int64_t num_topk,
                              int64_t hidden, int64_t local_rank, int64_t local_size, at::Tensor combine_recv_buf,
                              bool use_static_route, int64_t combine_reg_size)
{
#if SGLANG_KUTACC_HAS_MOE_COMBINE_REG_SIZE
    bfloat16_t *combine_send_buf_data = reinterpret_cast<bfloat16_t *>(combine_send_buf.data_ptr());
    bfloat16_t *combined_x_data = reinterpret_cast<bfloat16_t *>(combined_x.data_ptr());
    bfloat16_t *tmpx_for_sum = reinterpret_cast<bfloat16_t *>(combine_recv_buf.data_ptr());

    std::vector<bfloat16_t *> group_ptr(local_size, nullptr);
    std::vector<bfloat16_t *> recv_group(local_size, nullptr);

    for (int64_t i = 0; i < local_size; ++i) {
        if (i != local_rank) {
            get_peer_shm_baseptr(i, combined_x_data, (void **)&group_ptr[i]);
        } else {
            group_ptr[i] = combined_x_data;
        }
    }

    if (use_static_route) {
        for (int64_t i = 0; i < local_size; ++i) {
            if (i != local_rank) {
                get_peer_shm_baseptr(i, tmpx_for_sum, (void **)&recv_group[i]);
            } else {
                recv_group[i] = tmpx_for_sum;
            }
        }
    } else {
        recv_group[local_rank] = tmpx_for_sum;
    }

    kutacc::moe_combine_init(combine_send_buf_data, num_tokens, num_experts, num_max_dispatch_tokens_per_rank, num_topk,
                             hidden, std::move(group_ptr), static_cast<int>(local_rank), std::move(recv_group),
                             g_moe_comm_h->local_ds_conn_info, combine_reg_size);

#else
    TORCH_CHECK(false, "Installed KuTACC lacks the MoE combine registration-size API; use a matching KuTACC release");
#endif
}

void moe_combine_send_kunpeng(at::Tensor x, at::Tensor count, at::Tensor src_info, at::Tensor src_info_bak,
                              int64_t num_max_dispatch_tokens_per_rank, int64_t num_experts, int64_t hidden,
                              at::Tensor parallel_sizes, int64_t batch_id, at::Tensor combined_x, at::Tensor topk_idx,
                              at::Tensor topk_weights, int64_t num_tokens, int64_t num_topk, bool enable_allgather)
{
    bfloat16_t *x_data = reinterpret_cast<bfloat16_t *>(x.data_ptr());
    const int64_t *count_data = count.data_ptr<int64_t>();
    int16_t *src_info_data = (count_data[0] & 1) ? src_info.data_ptr<int16_t>() : src_info_bak.data_ptr<int16_t>();
    int16_t *parallel_sizes_data = reinterpret_cast<int16_t *>(parallel_sizes.data_ptr());
    bfloat16_t *combined_x_data = reinterpret_cast<bfloat16_t *>(combined_x.data_ptr());
    int16_t *topk_idx_data = reinterpret_cast<int16_t *>(topk_idx.data_ptr());
    float *topk_weights_data = reinterpret_cast<float *>(topk_weights.data_ptr());

    kutacc::moe_combine_send(x_data, src_info_data, num_max_dispatch_tokens_per_rank, num_experts, hidden,
                             parallel_sizes_data, batch_id, g_moe_comm_h->local_ds_conn_info, combined_x_data,
                             topk_idx_data, topk_weights_data, num_tokens, num_topk, enable_allgather);
}

void moe_combine_recv_kunpeng(at::Tensor combined_x, at::Tensor topk_idx, at::Tensor topk_weights, int64_t num_tokens,
                              int64_t num_max_dispatch_tokens_per_rank, int64_t num_topk, int64_t hidden,
                              int64_t batch_id)
{
    bfloat16_t *combined_x_data = reinterpret_cast<bfloat16_t *>(combined_x.data_ptr());
    int16_t *topk_idx_data = reinterpret_cast<int16_t *>(topk_idx.data_ptr());
    float *topk_weights_data = reinterpret_cast<float *>(topk_weights.data_ptr());

    TORCH_CHECK(kupl_win_intra_node != nullptr, "kupl_win_intra_node not initialized");
    TORCH_CHECK(g_moe_comm_h->local_ds_conn_info != nullptr, "local_ds_conn_info not initialized");

    kutacc::moe_combine_recv(combined_x_data, topk_idx_data, topk_weights_data, num_tokens,
                             num_max_dispatch_tokens_per_rank, num_topk, hidden, batch_id, kupl_win_intra_node,
                             g_moe_comm_h->local_ds_conn_info);
}

void moe_combine_finalize_kunpeng()
{
    kutacc::moe_combine_finalize();
}

void grouped_topk_kunpeng(at::Tensor router_logits, at::Tensor token_weights, at::Tensor token_ids, int64_t topk,
                          int64_t num_expert_group, int64_t topk_group, const c10::optional<at::Tensor> bias,
                          const c10::optional<at::Tensor> experts_offset, bool renormalize, bool scoring_func_sigmoid,
                          bool moe_balance, int64_t v2, int64_t num_fused_shared_experts,
                          double routed_scaling_factor)
{
    TORCH_CHECK(router_logits.scalar_type() == at::kBFloat16 || router_logits.scalar_type() == at::kFloat,
                "router_logits must be BF16 or Float");
    TORCH_CHECK(token_weights.scalar_type() == at::kFloat, "token_weights must be Float");
    TORCH_CHECK(token_ids.scalar_type() == at::kShort, "token_ids must be Int16");
    TORCH_CHECK(router_logits.dim() == 2, "router_logits must be 2D");
    TORCH_CHECK(token_weights.dim() == 2, "token_weights must be 2D");
    TORCH_CHECK(token_ids.dim() == 2, "token_ids must be 2D");

    bool logits_is_f32 = router_logits.scalar_type() == at::kFloat;
    const float *logits_f32_data = logits_is_f32 ? router_logits.data_ptr<float>() : nullptr;
    const __bf16 *logits_bf16_data = logits_is_f32 ? nullptr : (const __bf16 *)router_logits.data_ptr();
    int64_t router_logits_stride = router_logits.stride(0);
    bool sort_by_experts = experts_offset.has_value() && experts_offset->defined();
    TORCH_CHECK(num_fused_shared_experts == 0 || !sort_by_experts,
                "fused shared experts (ids >= num_expert) are not supported on the "
                "sort-by-experts (experts_offset) path");
    // The fused-shared path unconditionally normalizes the routed weights
    // ((score / sum) * rsf, shared fixed at 1.0), which is only equivalent
    // to the reference semantics with norm_topk_prob (renormalize=true).
    TORCH_CHECK(num_fused_shared_experts == 0 || renormalize,
                "fused shared experts require renormalize (norm_topk_prob=true)");
    int64_t num_token = router_logits.size(0);
    int64_t num_expert = router_logits.size(1);
    int64_t group_size = num_expert / num_expert_group;
    auto bias_data = (bias.has_value() && bias->defined()) ? bias->data_ptr<float>() : nullptr;
    int64_t token_weights_stride = token_weights.stride(0);
    int64_t token_ids_stride = token_ids.stride(0);
    int64_t token_weights_stride1 = token_weights.stride(1);
    int64_t token_ids_stride1 = token_ids.stride(1);
    float *token_weights_data = token_weights.data_ptr<float>();
    int16_t *token_ids_data = token_ids.data_ptr<int16_t>();
    struct Active {
        int index;
        float origin_score;
    };

    auto run = [&](auto sort_ctv) {
        constexpr bool SORT_BY_EXPERTS = decltype(sort_ctv)::value;
        SmallVector<Active, 128 * 8> active_expert_(SORT_BY_EXPERTS ? num_token * topk : 0);
        auto active_expert = active_expert_.data();
        kutacc::parallel_for(0, num_token, 1, [&](int64_t start, int64_t end) {
            SmallVector<float, 256> origin_score_(num_expert);
            auto origin_score = origin_score_.data();
            SmallVector<float, 256> score_(num_expert);
            auto score = score_.data();
            SmallVector<int, 256> sorted_expert_(num_expert);
            auto sorted_expert = sorted_expert_.data();
            struct Group {
                int index;
                float score;
            };
            SmallVector<Group, 8> sorted_group_(num_expert_group);
            auto sorted_group = sorted_group_.data();
            for (int64_t bi = start; bi < end; bi++) {
                const int64_t vl = svcntw();
                // copy to origin_score, apply scoring_func
                for (int64_t i = 0; i < num_expert; i += vl) {
                    svbool_t pg32 = svwhilelt_b32(i, num_expert);
                    svfloat32_t f32;
                    if (logits_is_f32) {
                        f32 = svld1(pg32, logits_f32_data + bi * router_logits_stride + i);
                    } else {
                        svbool_t pg16_half = svuzp1_b16(pg32, svpfalse());
                        auto bf16 = svld1(pg16_half, logits_bf16_data + bi * router_logits_stride + i);
                        f32 = svreinterpret_f32(svzip1(svdup_bf16(0), bf16));
                    }
                    if (scoring_func_sigmoid) {
                        f32 = kmath::sigmoid(pg32, f32);
                    }
                    svst1(pg32, origin_score + i, f32);
                }
                if (!scoring_func_sigmoid) {
                    kmath::softmax_fusion_kernel(num_expert, origin_score, 1, std::nullopt);
                }
                // copy to score, add bias
                for (int64_t i = 0; i < num_expert; i += vl) {
                    svbool_t pg32 = svwhilelt_b32(i, num_expert);
                    auto value = svld1(pg32, origin_score + i);
                    if (bias_data) {
                        auto bias_f32 = svld1(pg32, bias_data + i);
                        value = svadd_x(pg32, value, bias_f32);
                    }
                    svst1(pg32, score + i, value);
                }
                // sort experts
                auto cmp_expert = [score](int x, int y) { return score[x] > score[y]; };
                for (int gi = 0; gi < num_expert_group; gi++) {
                    int *sorted_expert_data = sorted_expert + gi * group_size;
                    for (int i = 0; i < group_size; ++i) {
                        sorted_expert_data[i] = gi * group_size + i;
                    }
                    std::partial_sort(sorted_expert_data, sorted_expert_data + topk, sorted_expert_data + group_size,
                                      cmp_expert);
                    sorted_group[gi].index = gi;
                    sorted_group[gi].score = score[sorted_expert_data[0]] + (bias_data ? score[sorted_expert_data[1]] : 0);
                }
                std::nth_element(sorted_group, sorted_group + topk_group, sorted_group + num_expert_group,
                                 [](Group x, Group y) { return x.score > y.score; });
                std::sort(sorted_group, sorted_group + topk_group, [](Group x, Group y) { return x.index < y.index; });
                for (int i = 0; i < topk_group; ++i) {
                    int *src = sorted_expert + sorted_group[i].index * group_size;
                    int *dst = sorted_expert + i * topk;
                    memmove(dst, src, topk * sizeof(int));
                }
                // Fused shared experts (Kunpeng flash-comm): select only
                // (topk - num_fused_shared_experts) routed experts BY SCORE
                // (matching grouped_topk_gpu, which drops the lowest-scored
                // selected expert when the shared column replaces it). Final
                // weights apply the routed scaling factor "on output" (GPU
                // semantics with apply_routed_scaling_factor_on_output=True):
                //   routed_i = (score_i / sum_scores) * rsf   (sum over selected)
                //   shared_f = 1.0
                // so the model forward SKIPS the python
                // `final_hidden_states *= routed_scaling_factor` — that plain
                // tensor op would not be recorded into / replayed by the
                // Kunpeng compute graph. Net effect after combine:
                //   rsf * sum(w_i E_i) + 1.0 * shared(x)  == reference semantics.
                // Requires norm_topk_prob (renormalize=true), which holds for
                // the DeepSeek V3/R1/GLM configs that fuse shared experts.
                const int64_t num_routed_select = topk - num_fused_shared_experts;
                std::nth_element(sorted_expert, sorted_expert + num_routed_select,
                                 sorted_expert + topk_group * topk, cmp_expert);
                if constexpr (!SORT_BY_EXPERTS) {
                    std::sort(sorted_expert, sorted_expert + num_routed_select);
                }

                float sum = 0;
                for (int64_t i = 0; i < num_routed_select; i++) {
                    sum += origin_score[sorted_expert[i]];
                }
                if (num_fused_shared_experts > 0) {
                    const float scale =
                        static_cast<float>(routed_scaling_factor != 0.0 ? routed_scaling_factor : 1.0);
                    const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
                    if constexpr (SORT_BY_EXPERTS) {
                        for (int64_t i = 0; i < num_routed_select; i++) {
                            active_expert[bi * topk + i].index = sorted_expert[i];
                            active_expert[bi * topk + i].origin_score =
                                origin_score[sorted_expert[i]] * inv_sum * scale;
                        }
                    } else {
                        for (int64_t i = 0; i < num_routed_select; i++) {
                            token_weights_data[bi * token_weights_stride + i * token_weights_stride1] =
                                origin_score[sorted_expert[i]] * inv_sum * scale;
                            token_ids_data[bi * token_ids_stride + i * token_ids_stride1] =
                                static_cast<int16_t>(sorted_expert[i]);
                        }
                    }
                    for (int64_t f = 0; f < num_fused_shared_experts; f++) {
                        const int64_t slot = bi * topk + num_routed_select + f;
                        if constexpr (SORT_BY_EXPERTS) {
                            active_expert[slot].index = static_cast<int>(num_expert + f);
                            active_expert[slot].origin_score = 1.0f;
                        } else {
                            token_weights_data[bi * token_weights_stride +
                                               (num_routed_select + f) * token_weights_stride1] = 1.0f;
                            token_ids_data[bi * token_ids_stride +
                                           (num_routed_select + f) * token_ids_stride1] =
                                static_cast<int16_t>(num_expert + f);
                        }
                    }
                } else if constexpr (SORT_BY_EXPERTS) {
                    for (int64_t i = 0; i < topk; i++) {
                        active_expert[bi * topk + i].index = sorted_expert[i];
                        active_expert[bi * topk + i].origin_score =
                            renormalize ? origin_score[sorted_expert[i]] / sum : origin_score[sorted_expert[i]];
                    }
                } else {
                    for (int64_t i = 0; i < topk; i++) {
                        float w = renormalize ? origin_score[sorted_expert[i]] / sum : origin_score[sorted_expert[i]];
                        token_weights_data[bi * token_weights_stride + i * token_weights_stride1] = w;
                        token_ids_data[bi * token_ids_stride + i * token_ids_stride1] =
                            static_cast<int16_t>(sorted_expert[i]);
                    }
                }
            }
        });
        if constexpr (SORT_BY_EXPERTS) {
            int *experts_offset_data = experts_offset->data_ptr<int>();
            memset(experts_offset_data, 0, (num_expert + 1) * sizeof(int));
            for (int i = 0; i < num_token * topk; ++i) {
                experts_offset_data[active_expert[i].index]++;
            }
            for (int i = 1; i <= num_expert; ++i) {
                experts_offset_data[i] += experts_offset_data[i - 1];
            }
            for (int i = num_token - 1; i >= 0; --i) {
                Active *active_expert_data = active_expert + i * topk;
                for (int j = 0; j < topk; ++j) {
                    int k = active_expert_data[j].index;
                    int &idx = experts_offset_data[k];
                    idx--;
                    token_weights_data[idx] = active_expert_data[j].origin_score;
                    token_ids_data[idx] = active_expert_data[j].index;
                }
            }
        }
    };
    if (sort_by_experts) {
        run(std::true_type{});
    } else {
        run(std::false_type{});
    }
}

void load_balance_padded_tokens_kunpeng(at::Tensor topk_ids, at::Tensor topk_weights, at::Tensor num_token_non_padded,
                                        int64_t num_experts, int64_t topk, bool force_balance, int64_t expert_offset,
                                        int64_t slice_offset)
{
    TORCH_CHECK(topk_ids.scalar_type() == at::kShort, "topk_ids must be int16");
    TORCH_CHECK(topk_ids.dim() == 2, "topk_ids must be 2D");
    TORCH_CHECK(topk_ids.size(1) == topk, "topk_ids.size(1) must equal topk");
    TORCH_CHECK(num_experts > 0, "num_experts must be positive");

    int16_t *topk_ids_data = topk_ids.data_ptr<int16_t>();
    float *topk_weights_data = topk_weights.data_ptr<float>();
    int64_t ids_stride = topk_ids.stride(0);
    int64_t ids_stride1 = topk_ids.stride(1);
    int64_t weights_stride = topk_weights.stride(0);
    int64_t weights_stride1 = topk_weights.stride(1);
    int64_t num_total = topk_ids.size(0);
    int64_t pad_start = num_token_non_padded.data_ptr<int32_t>()[0];
    // SP mode: topk_ids holds only this rank's token slice (rows
    // [slice_offset, slice_offset + num_total) of the global table) while
    // num_token_non_padded is the GLOBAL real-token count.  Translate it
    // into the slice-local boundary; non-SP passes slice_offset == 0, so
    // the clamps are no-ops there.  Clamping unconditionally (including
    // slice_offset == 0, i.e. SP rank 0 whose global real-token count may
    // exceed the slice size) keeps the histogram loop below inside the
    // slice instead of over-reading peer rows in forced mode.
    pad_start -= slice_offset;
    if (pad_start < 0) pad_start = 0;
    if (pad_start > num_total) pad_start = num_total;
    int64_t num_pad = num_total - pad_start;

    if (num_pad <= 0 && !force_balance) return;

    SmallVector<float, 512> load_(num_experts);
    float *load = load_.data();
    memset(load, 0, num_experts * sizeof(float));

    // Per-expert histogram from real tokens (skip non-routed slots, e.g. shared experts)
    for (int64_t i = 0; i < pad_start; i++) {
        for (int64_t j = 0; j < topk; j++) {
            int16_t expert_id = topk_ids_data[i * ids_stride + j * ids_stride1];
            if (expert_id >= 0 && expert_id < num_experts) {
                load[expert_id] += 1.0f;
            }
        }
    }

    // Target load pattern: every expert should carry target[e] slots, with
    // the t_high window [offset, offset + r) rotated per DP rank so that
    // aggregated loads stay uniform across DP ranks.  Deterministic integer
    // arithmetic and a fixed scan order keep the result bit-identical on all
    // attention-TP ranks that share topk_ids.
    int64_t total_slots = num_total * topk;
    int64_t t_high = (total_slots + num_experts - 1) / num_experts;
    int64_t t_low = total_slots / num_experts;
    int64_t r = total_slots % num_experts;
    int64_t off = expert_offset % num_experts;
    if (off < 0) off += num_experts;

    auto target = [&](int64_t e) {
        int64_t rotated = (e - off) % num_experts;
        if (rotated < 0) rotated += num_experts;
        return t_low + (rotated < r ? 1 : 0);
    };
    auto under_target = [&](int64_t e) { return (int64_t)load[e] < target(e); };

    // One two-pointer fill: `def` always advances to the next expert below
    // its target and receives the next slot.  force_balance only changes
    // where the scan starts: forced mode also scans the real-token region
    // (moving overloaded slots, weights zeroed, correctness not preserved),
    // soft mode fills padding slots only.  The total deficit is exactly
    // consumed by the moved + padding slots, so the scan never runs dry.
    int64_t def = off;
    auto next_deficit = [&]() {
        while (!under_target(def)) {
            def = (def + 1) % num_experts;
        }
    };

    int64_t start = force_balance ? 0 : pad_start;
    for (int64_t i = start; i < num_total; i++) {
        for (int64_t j = 0; j < topk; j++) {
            int64_t e = topk_ids_data[i * ids_stride + j * ids_stride1];
            if (i < pad_start) {
                // Real slot: rebalanced only in forced mode and only when
                // its expert is still overloaded; otherwise it stays put.
                if (e < 0 || e >= num_experts || (int64_t)load[e] <= target(e)) {
                    continue;
                }
                load[e] -= 1.0f;
            }
            next_deficit();
            topk_ids_data[i * ids_stride + j * ids_stride1] = (int16_t)def;
            topk_weights_data[i * weights_stride + j * weights_stride1] = 0;
            load[def] += 1.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// n_slice lookup for the 2-local-expert fusedmoe dualexst path. Ported from
// DeepSeek-V3-Sample csrc/adapter/kernel/fusedmoe_tiling.cpp: SME igemm
// efficiency of (M,N,K) is ~equal to M rounded up to a multiple of 16, so
// keys are 16-aligned (bigger, smaller) per-local-expert token counts.
// kutacc only consumes n_slice when bs <= tilebuf && ne == 2 (routing to
// fusedmoe_*_dualexpt_parallel); on every other path it is ignored.
// ---------------------------------------------------------------------------
static uint64_t fusedmoe_encode_pair(int x, int y)
{
    return (static_cast<uint64_t>(x) << 32) | static_cast<uint32_t>(y);
}

// n_slice splits N so the two experts' tile_n work is balanced across the
// 16+16 thread halves; *_default = full N (no split).
static const std::unordered_map<uint64_t, int> g_fusedmoe_nslice_gateup = {
    {fusedmoe_encode_pair(64, 64), 4096}, {fusedmoe_encode_pair(64, 48), 4096}, {fusedmoe_encode_pair(64, 32), 2816},
    {fusedmoe_encode_pair(48, 48), 4096}, {fusedmoe_encode_pair(48, 32), 2944}, {fusedmoe_encode_pair(48, 16), 2560},
    {fusedmoe_encode_pair(32, 32), 4096}, {fusedmoe_encode_pair(16, 16), 4096},
};
static const std::unordered_map<uint64_t, int> g_fusedmoe_nslice_down = {
    {fusedmoe_encode_pair(64, 64), 7168}, {fusedmoe_encode_pair(64, 48), 7168}, {fusedmoe_encode_pair(64, 32), 5120},
    {fusedmoe_encode_pair(64, 16), 5120}, {fusedmoe_encode_pair(48, 48), 7168}, {fusedmoe_encode_pair(48, 32), 6144},
    {fusedmoe_encode_pair(48, 16), 5120}, {fusedmoe_encode_pair(32, 32), 7168}, {fusedmoe_encode_pair(32, 16), 7168},
    {fusedmoe_encode_pair(16, 16), 7168},
};

// ne == 2 only: look up n_slice by the 16-aligned (bigger, smaller) local
// expert token counts. nullopt when the pair is not in the table (kutacc
// then takes the regular expansion path).
static std::optional<int64_t> fusedmoe_lookup_nslice(const int *experts_offset_data,
                                                     const std::unordered_map<uint64_t, int> &table)
{
    int64_t m0 = experts_offset_data[1] - experts_offset_data[0];
    int64_t m1 = experts_offset_data[2] - experts_offset_data[1];
    int m0_aligned = static_cast<int>((m0 + 15) / 16 * 16);
    int m1_aligned = static_cast<int>((m1 + 15) / 16 * 16);
    uint64_t key = m0_aligned >= m1_aligned ? fusedmoe_encode_pair(m0_aligned, m1_aligned)
                                            : fusedmoe_encode_pair(m1_aligned, m0_aligned);
    auto it = table.find(key);
    if (it == table.end()) return std::nullopt;
    return static_cast<int64_t>(it->second);
}

// ---------------------------------------------------------------------------
// ETP pull-A dense redirect: peers consume the group leader's compacted
// dense rows directly (inside igemm_fusedmoe_gateup_kunpeng) instead of
// receiving a broadcast copy.  moe_etp_dispatch_share_kunpeng refreshes this
// mapping on every call, always ahead of the gateup that consumes the rows.
// ---------------------------------------------------------------------------
static uint8_t *g_etp_own_dense_base = nullptr;     // this rank's etp_dense_buf
static uint8_t *g_etp_leader_dense_base = nullptr;  // leader's equivalent address
static int64_t g_etp_dense_capacity = 0;            // bytes

// Map a pointer inside this rank's etp_dense_buf to the same offset in the
// leader's buffer.  Returns false when ETP is off or the pointer is outside
// the dense buffer (non-ETP callers keep their own pointer).
static inline bool etp_redirect_dense(const void *ptr, void **out)
{
    if (g_etp_own_dense_base == nullptr) return false;
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    if (p < g_etp_own_dense_base || p >= g_etp_own_dense_base + g_etp_dense_capacity) return false;
    *out = g_etp_leader_dense_base + (p - g_etp_own_dense_base);
    return true;
}

// ---------------------------------------------------------------------------
// igemm_fusedmoe_gateup_kunpeng
//
// Calls kutacc::fusedmoe_gateup to compute the gate/up projection for all
// routed experts in one shot, using token_ids + experts_offset for indexing.
// ---------------------------------------------------------------------------
void igemm_fusedmoe_gateup_kunpeng(at::Tensor act,                // [recv_size, hidden] int8
                                   at::Tensor scale,              // [recv_size, 1] float32
                                   at::Tensor experts_w13,        // [num_local_experts, 2*inter, hidden] int8
                                   at::Tensor experts_w13_scale,  // [num_local_experts, 2*inter] float
                                   at::Tensor token_ids,          // [bs] int32
                                   at::Tensor experts_offset,     // [num_local_experts + 1] int32
                                   at::Tensor moe_gateup,         // [bs, 2*inter] bfloat16 (output)
                                   at::Tensor tmpx,               // int8 workspace
                                   at::Tensor tmpy,               // float workspace
                                   at::Tensor tmp_scales)         // float workspace
{
    TORCH_CHECK(act.scalar_type() == at::kChar, "act must be int8");
    TORCH_CHECK(act.dim() == 2, "act must be 2D");
    TORCH_CHECK(scale.scalar_type() == at::kFloat, "scale must be float32");
    TORCH_CHECK(experts_w13.scalar_type() == at::kChar, "experts_w13 must be int8");
    TORCH_CHECK(experts_w13.dim() == 3, "experts_w13 must be 3D");
    TORCH_CHECK(experts_w13_scale.scalar_type() == at::kFloat, "experts_w13_scale must be float32");
    TORCH_CHECK(moe_gateup.scalar_type() == at::kBFloat16, "moe_gateup must be bfloat16");
    TORCH_CHECK(token_ids.size(0) <= moe_gateup.size(0), "fusedmoe_gateup token_ids size larger than output size");

    int64_t ne = experts_w13.size(0);  // num_local_experts
    int *experts_offset_data = experts_offset.data_ptr<int>();

    // bs = actual received tokens (ti), like DeepSeek-V3-Sample which slices
    // token_ids to ti in topk_convert before calling the kernel. The whole
    // recv_token_ids_buf (num_experts * max_dispatch_tokens rows) cannot be
    // used as bs: it always exceeds the tilebuf, permanently routing decode
    // to buffer_limited and making the dualexst path unreachable. Graph
    // replay is safe: experts_offset is a fixed tensor refreshed by
    // topk_convert before every call.
    int64_t bs = experts_offset_data[ne] - experts_offset_data[0];
    TORCH_CHECK(bs >= 0 && bs <= token_ids.size(0), "fusedmoe_gateup: experts_offset token count (", bs,
                ") is outside [0, token_ids.size(0)=", token_ids.size(0), "]");
    int64_t K = act.size(1);          // hidden
    int64_t N = experts_w13.size(1);  // 2 * inter_dim

    int8_t *acts_data = act.data_ptr<int8_t>();
    int *token_ids_data = token_ids.data_ptr<int>();
    float *weights_scale_data = experts_w13_scale.data_ptr<float>();
    float *acts_scale_data = scale.data_ptr<float>();
    int8_t *weights_data = experts_w13.data_ptr<int8_t>();
    bfloat16_t *output_data = reinterpret_cast<bfloat16_t *>(moe_gateup.data_ptr());
    int8_t *pbx_data = tmpx.data_ptr<int8_t>();
    float *pby_data = tmpy.data_ptr<float>();
    float *pbsc_data = tmp_scales.data_ptr<float>();

    int64_t acts_stride = act.stride(0);
    int64_t acts_scale_stride = scale.stride(0);

    // ETP pull-A: on non-leader ranks the dense rows live in the group
    // leader's buffer; the Python-side act/scale views still point at this
    // rank's (never-written) copy.  Redirect by offset — strides are layout
    // properties and stay valid.
    {
        void *red_act = nullptr;
        void *red_scale = nullptr;
        if (etp_redirect_dense(acts_data, &red_act) &&
            etp_redirect_dense(acts_scale_data, &red_scale)) {
            acts_data = static_cast<int8_t *>(red_act);
            acts_scale_data = static_cast<float *>(red_scale);
        }
    }

#ifdef SGLANG_KUNPENG_DEBUG_EXPERT_LOAD
    // Record the per-expert activation distribution of this call.  Also
    // record empty (idle, bs == 0) calls as all-zero rows so that every
    // rank records the same number of calls per step.
    if (g_expert_load_stats.num_experts == 0) {
        g_expert_load_stats.num_experts = ne;
    }
    g_expert_load_stats.num_calls++;
    for (int64_t e = 0; e < ne; e++) {
        g_expert_load_stats.data.push_back((int32_t)(experts_offset_data[e + 1] - experts_offset_data[e]));
    }
#endif

    if (bs == 0) return;

    auto t = igemm_find_optimal_tiling_plan(bs, N, K);
    int64_t fusedmoe_tilebuf_size = get_fusedmoe_tilebuf_size();

    // 2-local-expert case: n_slice from the (m0, m1) table, same as
    // DeepSeek-V3-Sample; consumed by kutacc only on the bs <= tilebuf
    // dualexst path, ignored otherwise.
    std::optional<int64_t> n_slice =
        (ne == 2) ? fusedmoe_lookup_nslice(experts_offset_data, g_fusedmoe_nslice_gateup) : std::nullopt;

    kutacc::fusedmoe_gateup(bs, K, N, ne, acts_stride, acts_scale_stride, acts_data, weights_data, acts_scale_data,
                            weights_scale_data, token_ids_data, experts_offset_data, output_data, pbx_data, pby_data,
                            pbsc_data, t, fusedmoe_tilebuf_size, n_slice);
}

// ---------------------------------------------------------------------------
// igemm_fusedmoe_down_kunpeng
//
// Calls kutacc::fusedmoe_down to compute the down projection for all routed
// experts in one shot, using experts_offset for indexing.
// ---------------------------------------------------------------------------
void igemm_fusedmoe_down_kunpeng(at::Tensor moe_silu_int8,     // [silu_total, inter] int8
                                 at::Tensor experts_w2,        // [num_local_experts, hidden, inter] int8
                                 at::Tensor moe_silu_scale,    // [silu_total, 1] float
                                 at::Tensor experts_w2_scale,  // [num_local_experts, hidden] float
                                 at::Tensor token_ids,         // [bs] int32
                                 at::Tensor experts_offset,    // [num_local_experts + 1] int32
                                 at::Tensor moe_down,          // [bs, hidden] bfloat16 (output)
                                 at::Tensor tmpx,              // int8 workspace
                                 at::Tensor tmpy,              // float workspace
                                 at::Tensor tmp_scales)        // float workspace (unused)
{
    TORCH_CHECK(moe_silu_int8.scalar_type() == at::kChar, "moe_silu_int8 must be int8");
    TORCH_CHECK(moe_silu_int8.dim() == 2, "moe_silu_int8 must be 2D");
    TORCH_CHECK(experts_w2.scalar_type() == at::kChar, "experts_w2 must be int8");
    TORCH_CHECK(experts_w2.dim() == 3, "experts_w2 must be 3D");
    TORCH_CHECK(experts_w2_scale.scalar_type() == at::kFloat, "experts_w2_scale must be float32");
    TORCH_CHECK(moe_down.scalar_type() == at::kBFloat16, "moe_down must be bfloat16");

    int64_t K = moe_silu_int8.size(1);  // inter_dim
    int64_t N = experts_w2.size(1);     // hidden
    int64_t ne = experts_w2.size(0);    // num_local_experts
    int *experts_offset_data = experts_offset.data_ptr<int>();

    // bs = actual received tokens (ti), same as gateup (see the comment
    // there for why the whole recv_token_ids_buf cannot be used as bs).
    int64_t bs = experts_offset_data[ne] - experts_offset_data[0];
    TORCH_CHECK(bs >= 0 && bs <= token_ids.size(0), "fusedmoe_down: experts_offset token count (", bs,
                ") is outside [0, token_ids.size(0)=", token_ids.size(0), "]");

    if (bs == 0) return;

    int8_t *acts_data = moe_silu_int8.data_ptr<int8_t>();
    int8_t *weights_data = experts_w2.data_ptr<int8_t>();
    float *acts_scale_data = moe_silu_scale.data_ptr<float>();
    float *weights_scale_data = experts_w2_scale.data_ptr<float>();
    bfloat16_t *output_data = reinterpret_cast<bfloat16_t *>(moe_down.data_ptr());
    int8_t *pbx_data = tmpx.data_ptr<int8_t>();
    float *pby_data = tmpy.data_ptr<float>();

    auto t = igemm_find_optimal_tiling_plan(bs, N, K);
    int64_t fusedmoe_tilebuf_size = get_fusedmoe_tilebuf_size();

    // 2-local-expert case: n_slice from the (m0, m1) table, same as
    // DeepSeek-V3-Sample; consumed by kutacc only on the bs <= tilebuf
    // dualexst path, ignored otherwise.
    std::optional<int64_t> n_slice =
        (ne == 2) ? fusedmoe_lookup_nslice(experts_offset_data, g_fusedmoe_nslice_down) : std::nullopt;

    kutacc::fusedmoe_down(bs, K, N, ne, acts_data, weights_data, acts_scale_data, weights_scale_data,
                          experts_offset_data, output_data, pbx_data, pby_data, t, fusedmoe_tilebuf_size, n_slice);
}

// ---------------------------------------------------------------------------
// record_expert_activation_kunpeng
//
// Graph-replay-safe helper for expert-activation counters (the EPLB recorder
// and the DeepSeek redundant-expert at_trace dump). In graph mode the Python
// activation-counting code in layer.py executes only once during capture, so
// the per-step expert token counts must instead be accumulated by a C++ op
// that runs on every replay. It adds the running per-slot totals into
// ``counter`` (int64, laid out as [num_layers, num_local_experts]); the Python
// side reads/diffs ``counter`` after each forward batch.
// ---------------------------------------------------------------------------
void record_expert_activation_kunpeng(at::Tensor experts_offset,  // [num_local_experts + 1] int32
                                      at::Tensor counter,         // [num_layers * num_local_experts] int64
                                      int64_t layer_id, int64_t num_local_experts)
{
    TORCH_CHECK(experts_offset.scalar_type() == at::kInt, "experts_offset must be int32");
    TORCH_CHECK(experts_offset.size(0) == num_local_experts + 1, "experts_offset size must be num_local_experts + 1");
    TORCH_CHECK(counter.scalar_type() == at::kLong, "counter must be int64");
    TORCH_CHECK((layer_id + 1) * num_local_experts <= counter.size(0), "counter capacity overflow");

    const int32_t *off = experts_offset.data_ptr<int32_t>();
    int64_t *cnt = counter.data_ptr<int64_t>() + layer_id * num_local_experts;
    for (int64_t i = 0; i < num_local_experts; ++i) {
        cnt[i] += (int64_t)(off[i + 1] - off[i]);
    }
}

// Graph-replay-safe histogram of padding-token expert assignments. Padding
// rows get artificial load-balanced ids, so the offline merge subtracts this
// ([num_layers, num_logical_experts] counter) from the recorded heat.
void record_padded_expert_activation_kunpeng(at::Tensor topk_ids,   // [num_tokens, topk] int16
                                             at::Tensor num_token_non_padded,  // int32 scalar
                                             at::Tensor counter,    // [num_layers, num_logical_experts] int64
                                             int64_t layer_id, int64_t num_experts,
                                             int64_t slice_offset)
{
    TORCH_CHECK(topk_ids.scalar_type() == at::kShort, "topk_ids must be int16");
    TORCH_CHECK(topk_ids.dim() == 2, "topk_ids must be 2D");
    TORCH_CHECK(num_token_non_padded.scalar_type() == at::kInt,
                "num_token_non_padded must be int32");
    TORCH_CHECK(counter.scalar_type() == at::kLong, "counter must be int64");
    TORCH_CHECK(counter.dim() == 2, "counter must be 2D");
    TORCH_CHECK(layer_id >= 0 && layer_id < counter.size(0), "layer_id out of range");
    TORCH_CHECK(counter.size(1) >= num_experts, "counter width smaller than num_experts");

    const int64_t num_total = topk_ids.size(0);
    int64_t pad_start = num_token_non_padded.data_ptr<int32_t>()[0];
    // SP mode: topk_ids holds only this rank's slice of the global table while
    // num_token_non_padded is the global real-token count (same convention as
    // load_balance_padded_tokens_kunpeng).
    pad_start -= slice_offset;
    if (pad_start < 0) pad_start = 0;
    if (pad_start > num_total) pad_start = num_total;
    if (pad_start >= num_total) return;

    const int64_t topk = topk_ids.size(1);
    const int64_t stride0 = topk_ids.stride(0);
    const int64_t stride1 = topk_ids.stride(1);
    const int16_t *ids = topk_ids.data_ptr<int16_t>();
    int64_t *cnt = counter.data_ptr<int64_t>() + layer_id * counter.stride(0);

    for (int64_t i = pad_start; i < num_total; ++i) {
        for (int64_t j = 0; j < topk; ++j) {
            const int16_t e = ids[i * stride0 + j * stride1];
            if (e >= 0 && e < num_experts) {
                cnt[e] += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// topk_convert_kunpeng
//
// Converts recv_src_info (per-expert, per-rank token counts) into a flat
// token_ids array and an experts_offset array for indexed access.
// ---------------------------------------------------------------------------
int64_t topk_convert_kunpeng(at::Tensor count, at::Tensor src_info,
                             at::Tensor src_info_bak,    // [num_local_experts, num_ranks*(max_tokens*2+1)] int16
                             at::Tensor token_ids,       // [recv_dense_size] int32 (output)
                             at::Tensor experts_offset,  // [num_local_experts + 1] int32 (output)
                             int64_t num_ranks, int64_t num_local_experts, int64_t num_max_dispatch_tokens_per_rank,
                             int64_t max_tokens, int64_t multiple, bool is_prefill)
{
    TORCH_CHECK(experts_offset.size(0) == num_local_experts + 1, "experts_offset size must be num_local_experts + 1");

    int64_t *count_data = count.data_ptr<int64_t>();
    count_data[0]++;
    const int16_t *src_info_data =
        (count_data[0] & 1) ? src_info.data_ptr<int16_t>() : src_info_bak.data_ptr<int16_t>();
    int32_t *token_ids_data = token_ids.data_ptr<int32_t>();
    int32_t *experts_offset_data = experts_offset.data_ptr<int32_t>();

    int64_t ti = 0;
    // Prefill and decode share the same per-(expert, rank) slot layout, so
    // one enumeration covers both: token_ids[i] is the row index of the i-th
    // token from rank ri inside expert ei's slot region in packed_recv_x.
    // (`multiple` / `max_tokens` / `is_prefill` are kept in the signature for
    // compatibility with the legacy tight-packing prefill layout and are no
    // longer used.)
    (void)max_tokens;
    (void)multiple;
    (void)is_prefill;
    for (int64_t ei = 0; ei < num_local_experts; ei++) {
        experts_offset_data[ei] = ti;
        for (int64_t ri = 0; ri < num_ranks; ri++) {
            // size: the num of tokens received from this rank
            int64_t size = src_info_data[(ei * num_ranks + ri) * (num_max_dispatch_tokens_per_rank * 2 + 1)];
            for (int64_t i = 0; i < size; i++) {
                // index of token received in packed_recv_x
                token_ids_data[ti] = (ei * num_ranks + ri) * num_max_dispatch_tokens_per_rank + i;
                ti++;
            }
        }
    }
    experts_offset_data[num_local_experts] = ti;
    TORCH_CHECK(ti <= token_ids.size(0), "token_ids overflow: ti=", ti, " capacity=", token_ids.size(0));
    return ti;
}

// Computes out = out + alpha * input, in-place on out.
// Mirrors kutacc::mul_scalar_add with load_output=true, matching the semantics
// of torch Tensor.add_(other, alpha=...) used in the MoE combine step.
void mul_scalar_add_kunpeng(at::Tensor input, at::Tensor out, double alpha)
{
    TORCH_CHECK(input.scalar_type() == at::kBFloat16, "input must be bfloat16");
    TORCH_CHECK(out.scalar_type() == at::kBFloat16, "out must be bfloat16");
    TORCH_CHECK(input.sizes() == out.sizes(), "input and out must have the same shape");

    int64_t num = input.numel();
    if (num == 0) return;

    bfloat16_t *i_ptr = reinterpret_cast<bfloat16_t *>(input.data_ptr());
    bfloat16_t *o_ptr = reinterpret_cast<bfloat16_t *>(out.data_ptr());

    kutacc::mul_scalar_add(i_ptr, o_ptr, num, static_cast<float>(alpha), /*load_output=*/true);
}

// ---------------------------------------------------------------------------
// Local (intra-node SHM) dispatch/combine — no RDMA, used when ep_size==tp_size.
// Mirrors DeepSeek-V3-Sample's mpi::local_dispatch / mpi::local_combine.
// ---------------------------------------------------------------------------

static std::vector<uint8_t *> g_local_disp_send_ptrs;    // peer dispatch_send_buf base ptrs
static std::vector<bfloat16_t *> g_local_combined_ptrs;  // peer combined_x base ptrs
static bool g_local_dispatch_initialized = false;

void moe_local_dispatch_init_kunpeng(at::Tensor dispatch_send_buf, at::Tensor combined_x, int64_t local_rank,
                                     int64_t local_size)
{
    TORCH_CHECK(is_shm(dispatch_send_buf.data_ptr()), "dispatch_send_buf must be SHM tensor");
    TORCH_CHECK(is_shm(combined_x.data_ptr()), "combined_x must be SHM tensor");

    g_local_disp_send_ptrs.resize(local_size, nullptr);
    g_local_combined_ptrs.resize(local_size, nullptr);

    uint8_t *send_base = reinterpret_cast<uint8_t *>(dispatch_send_buf.data_ptr());
    bfloat16_t *comb_base = reinterpret_cast<bfloat16_t *>(combined_x.data_ptr());

    for (int64_t i = 0; i < local_size; ++i) {
        if (i != local_rank) {
            get_peer_shm_baseptr(i, send_base, reinterpret_cast<void **>(&g_local_disp_send_ptrs[i]));
            get_peer_shm_baseptr(i, comb_base, reinterpret_cast<void **>(&g_local_combined_ptrs[i]));
        } else {
            g_local_disp_send_ptrs[i] = send_base;
            g_local_combined_ptrs[i] = comb_base;
        }
    }
    g_local_dispatch_initialized = true;
}

void moe_local_dispatch_kunpeng(at::Tensor topk_idx, at::Tensor token_ids, at::Tensor experts_offset,
                                at::Tensor token_src, at::Tensor packed_recv_x, at::Tensor dispatch_send_buf,
                                int64_t num_experts, int64_t num_local_experts, int64_t num_tokens, int64_t batch_size,
                                int64_t hidden)
{
    TORCH_CHECK(g_local_dispatch_initialized, "local dispatch not initialized");

    int16_t *topk_idx_data = topk_idx.data_ptr<int16_t>();
    int32_t *token_ids_data = token_ids.data_ptr<int32_t>();
    int32_t *experts_offset_data = experts_offset.data_ptr<int32_t>();
    int32_t *token_src_data = token_src.data_ptr<int32_t>();

    int64_t num_topk = topk_idx.size(1) / 2;
    int local_rank = get_intra_node_rank();
    int local_size = get_intra_node_size();
    int64_t n_local_tokens = batch_size / local_size;

    // dispatch_send_buf row size = hidden + 4 (scale)
    int64_t row_size = hidden + 4;

    // Build token_ids and experts_offset from topk_idx (Sample local_dispatch).
    // token_ids[ti] stores the FULL token id (row index into the allgathered
    // packed_recv_x), NOT the per-expert packed row index.  This is the key
    // difference from the previous token-routing layout: packed_recv_x now
    // holds all tokens [batch_size, hidden+4] (see the allgather below), so
    // gateup/down gather act[token] directly by this full id.
    //
    // Enumeration order is strictly outer-local-expert then inner-token
    // (ascending), identical to token_convert in moe_local_sum_kunpeng and to
    // Sample's local_dispatch — this is what keeps moe_down row order aligned
    // with the reduce pass.
    int64_t ti = 0;
    for (int64_t expert_id_off = 0; expert_id_off < num_local_experts; expert_id_off++) {
        experts_offset_data[expert_id_off] = ti;
        for (int64_t token = 0; token < batch_size; token++) {
            for (int64_t j = 0; j < num_topk; ++j) {
                // Interleaved (peer rank, local expert slot) pairs — the one
                // canonical encoding of topk_ids_index_buf written by
                // remap_topk_ids_to_rank_slot[_dynamic]_kunpeng (EPLB), the
                // ETP remap, and the identity publish path (non-EPLB).
                int64_t peer_rank = topk_idx_data[token * num_topk * 2 + j * 2];
                int64_t local_exp = topk_idx_data[token * num_topk * 2 + j * 2 + 1];
                if (peer_rank == local_rank && local_exp == expert_id_off) {
                    // Full token id (matching Sample's local_dispatch zero-copy fill).
                    token_ids_data[ti] = static_cast<int32_t>(token);
                    // Packed global token + topk slot (kept for completeness).
                    token_src_data[ti] = static_cast<int32_t>(token * num_topk + j);
                    ti++;
                    break;
                }
            }
        }
    }
    experts_offset_data[num_local_experts] = ti;
    TORCH_CHECK(ti <= token_ids.size(0), "token_ids overflow: ti=", ti, " capacity=", token_ids.size(0));

    // Allgather: copy each rank's whole dispatch_send_buf slice into the
    // matching token range of packed_recv_x.  packed_recv_x now holds the FULL
    // token set ([batch_size, hidden+4], row = global token id), mirroring
    // DeepSeek-V3-Sample's allgather_dtp + local_dispatch (zero-copy index
    // fill, no per-token scatter copy).
    uint8_t *packed_data = reinterpret_cast<uint8_t *>(packed_recv_x.data_ptr());
    int64_t packed_row_size = hidden + 4;

    // Barrier before reading peers' dispatch_send_buf: each rank quantizes its
    // own slice of the SHM buffer in `quant_inplace_kunpeng`, so a fast rank
    // must not start reading a slow rank's slice before the slow rank finished
    // writing it (otherwise it reads stale/zero data).
    kupl_shm_fence(kupl_win_intra_node);

    // Rank r owns global tokens [r*n_local_tokens, (r+1)*n_local_tokens); its
    // dispatch_send_buf holds them at the same row offset.  Copy each peer's
    // whole slice in one burst instead of the previous per-token scatter copy.
    for (int64_t r = 0; r < local_size; ++r) {
        uint8_t *src = g_local_disp_send_ptrs[r] + r * n_local_tokens * row_size;
        uint8_t *dst = packed_data + r * n_local_tokens * packed_row_size;
        memcpy(dst, src, n_local_tokens * row_size);
    }
}

void moe_local_combine_send_kunpeng(at::Tensor moe_down, at::Tensor token_ids, at::Tensor experts_offset,
                                    at::Tensor token_src, at::Tensor combined_x, at::Tensor topk_idx,
                                    int64_t num_local_experts, int64_t hidden, int64_t batch_size)
{
    TORCH_CHECK(g_local_dispatch_initialized, "local dispatch not initialized");

    bfloat16_t *moe_down_data = reinterpret_cast<bfloat16_t *>(moe_down.data_ptr());
    int32_t *token_ids_data = token_ids.data_ptr<int32_t>();
    int32_t *experts_offset_data = experts_offset.data_ptr<int32_t>();
    int32_t *token_src_data = token_src.data_ptr<int32_t>();
    int local_rank = get_intra_node_rank();
    int local_size = get_intra_node_size();
    int64_t n_local_tokens = batch_size / local_size;
    int64_t num_topk = topk_idx.size(1) / 2;

    int64_t per_rank_buf = num_topk * n_local_tokens * hidden;

    // Zero our combined_x region. Each token owns `num_topk` slots, and slot j
    // holds the contribution of that token's j-th routed expert. Using the
    // (local_token, j) pair as the index makes every (token, expert) write go
    // to a unique slot, unlike the previous [num_local_experts, ...] layout
    // where experts with the same `global_expert % num_local_experts` from
    // different EP ranks collided with each other.
    bfloat16_t *my_combined = g_local_combined_ptrs[local_rank];
    kutacc::parallel_for(0, per_rank_buf, 1, [&](int64_t start, int64_t end) {
        memset(my_combined + start, 0, static_cast<size_t>(end - start) * sizeof(bfloat16_t));
    });

    // Barrier: every rank must finish zeroing its own region before any rank
    // starts writing expert outputs into its peers.  Without this barrier a
    // slow rank's memset could run after a fast rank's memcpy into the same
    // region and clobber the already-written expert output.
    kupl_shm_fence(kupl_win_intra_node);

    // Write expert outputs to peers' combined_x buffers via SHM in O(ti).
    // token_src packs (global token, topk slot); dst slot is fully determined
    // by (token, j), so no expert re-mapping is needed.
    int64_t ti = experts_offset_data[num_local_experts];
    kutacc::parallel_for(0, ti, 1, [&](int64_t start, int64_t end) {
        for (int64_t t = start; t < end; ++t) {
            int64_t val = token_src_data[t];
            int64_t token = val / num_topk;
            int64_t j = val % num_topk;
            int64_t owner_rank = token / n_local_tokens;
            int64_t local_token = token % n_local_tokens;
            bfloat16_t *dst = g_local_combined_ptrs[owner_rank] + (local_token * num_topk + j) * hidden;
            bfloat16_t *src = moe_down_data + t * hidden;
            memcpy(dst, src, hidden * sizeof(bfloat16_t));
        }
    });

    // SHM barrier — ensure all ranks have written
    kupl_shm_fence(kupl_win_intra_node);
}

void moe_local_combine_recv_kunpeng(at::Tensor combined_x, at::Tensor topk_idx, at::Tensor topk_weights,
                                    int64_t num_local_experts, int64_t hidden, int64_t batch_size)
{
    TORCH_CHECK(g_local_dispatch_initialized, "local dispatch not initialized");

    bfloat16_t *combined_x_data = reinterpret_cast<bfloat16_t *>(combined_x.data_ptr());
    int16_t *topk_idx_data = topk_idx.data_ptr<int16_t>();
    float *topk_weights_data = topk_weights.data_ptr<float>();

    int64_t num_topk = topk_idx.size(1) / 2;
    int local_rank = get_intra_node_rank();
    int local_size = get_intra_node_size();
    int64_t n_local_tokens = batch_size / local_size;

    // Wait for all ranks to finish writing expert outputs
    kupl_shm_fence(kupl_win_intra_node);

    // Local reduce: for each token owned by this rank,
    //   combined_x[token] = sum_j(w[token,j] * peer_buf[local_token][j])
    //
    // Our combined_x region holds [n_local_tokens, num_topk, hidden]: slot j of
    // local token lt stores the output of that token's j-th routed expert.
    // (See moe_local_combine_send_kunpeng for the matching write side.)
    //
    // IMPORTANT: We must read ALL intermediate data BEFORE writing ANY reduced
    // results, because the result overwrites the intermediate data (same buffer).
    // If rank A writes its result before rank B reads A's intermediate data, B
    // gets corrupt data.
    //
    // Solution: Phase 1 — read & reduce all tokens into a temp buffer.
    //            Phase 2 — barrier, then write temp buffer to combined_x.

    int64_t my_start = local_rank * n_local_tokens;
    // Temp buffer for reduced results: [n_local_tokens, hidden]
    std::vector<bfloat16_t> reduced(n_local_tokens * hidden);

    // SVE-vectorized weighted reduce, mirroring DeepSeek-V3-Sample's moe_sum
    // kernel: for each owned token, reduced[d] = sum_j w[j] * slot[j][d].
    // Uses separated scalar-multiply + fp32 accumulate (svmul_n_f32_x +
    // svadd_x) with a predicated bf16 load/store, exactly as Sample does.
    const int64_t vec_bf16 = svcnth();
    const svbfloat16_t sve_zero = svdup_bf16(0.0f);
    const svbool_t ptrue_b32 = svptrue_b32();
    for (int64_t lt = 0; lt < n_local_tokens; lt++) {
        int64_t token = my_start + lt;
        bfloat16_t *out = reduced.data() + lt * hidden;

        for (int64_t d = 0; d < hidden; d += vec_bf16) {
            const svbool_t pred = svwhilelt_b16((uint64_t)d, (uint64_t)hidden);
            svfloat32_t acc0 = svdup_f32(0.0f);
            svfloat32_t acc1 = svdup_f32(0.0f);
            for (int64_t j = 0; j < num_topk; ++j) {
                const float weight = topk_weights_data[token * num_topk + j];
                const bfloat16_t *src = g_local_combined_ptrs[local_rank] + (lt * num_topk + j) * hidden + d;
                const svbfloat16_t v = svld1(pred, src);
                const svfloat32_t a0 = svreinterpret_f32(svzip1(sve_zero, v));
                const svfloat32_t a1 = svreinterpret_f32(svzip2(sve_zero, v));
                acc0 = svadd_x(ptrue_b32, acc0, svmul_n_f32_x(ptrue_b32, a0, weight));
                acc1 = svadd_x(ptrue_b32, acc1, svmul_n_f32_x(ptrue_b32, a1, weight));
            }
            const svbfloat16_t out_v = svuzp1(svcvt_bf16_x(ptrue_b32, acc0), svcvt_bf16_x(ptrue_b32, acc1));
            svst1(pred, out + d, out_v);
        }
    }

    // SHM barrier — ensure all ranks have finished reading intermediate data
    kupl_shm_fence(kupl_win_intra_node);

    // Phase 2: write reduced results to combined_x
    memcpy(combined_x_data + my_start * hidden, reduced.data(), n_local_tokens * hidden * sizeof(bfloat16_t));

    // SHM barrier — ensure all ranks have finished writing results
    kupl_shm_fence(kupl_win_intra_node);

    // Allgather: copy results from peers' combined_x regions into our combined_x.
    for (int64_t r = 0; r < local_size; ++r) {
        if (r == local_rank) continue;
        bfloat16_t *src = g_local_combined_ptrs[r] + r * n_local_tokens * hidden;
        bfloat16_t *dst = combined_x_data + r * n_local_tokens * hidden;
        memcpy(dst, src, n_local_tokens * hidden * sizeof(bfloat16_t));
    }

    // SHM barrier — ensure allgather is complete
    kupl_shm_fence(kupl_win_intra_node);
}

// ---------------------------------------------------------------------------
// moe_local_sum_kunpeng
//
// Folds the previous combine_send + combine_recv into a single local
// reduction, mirroring DeepSeek-V3-Sample's local-path moe_sum:
//
//   1. token_convert: enumerate routed (token, local-expert) hits in
//      outer-local-expert / inner-token order — IDENTICAL to the enumeration
//      in moe_local_dispatch_kunpeng, so token_ids[ret] equals the dispatch
//      token_ids[ti] sequence and moe_down is row-aligned with this pass.
//      Produces token_ids[ret] = full token id and token_weights[ret] = the
//      topk weight.
//   2. moe_sum_kernel: SVE weighted reduce of the moe_down rows belonging to
//      each token, overwriting output[token] with the per-rank PARTIAL routed
//      sum.  The cross-rank sum is then performed by shm_allreduce_kunpeng in
//      the Python dispatcher.
//
// No per-rank memset / scatter memcpy / allgather of expert outputs anymore.
// ---------------------------------------------------------------------------
void moe_local_sum_kunpeng(at::Tensor moe_down,          // [ntoken, hidden] bf16
                           at::Tensor topk_ids_index,    // [batch_size, num_topk*2] int16
                           at::Tensor topk_weights,      // [batch_size, num_topk] float32
                           at::Tensor token_weights,     // [capacity] float32 (workspace)
                           at::Tensor token_ids,         // [capacity] int32 (workspace)
                           at::Tensor output,            // [batch_size, hidden] bf16
                           int64_t num_local_experts, int64_t hidden, int64_t batch_size)
{
    bfloat16_t *moe_down_data = reinterpret_cast<bfloat16_t *>(moe_down.data_ptr());
    int16_t *topk_idx_data = topk_ids_index.data_ptr<int16_t>();
    float *topk_weights_data = topk_weights.data_ptr<float>();
    float *token_weights_data = token_weights.data_ptr<float>();
    int32_t *token_ids_data = token_ids.data_ptr<int32_t>();
    bfloat16_t *output_data = reinterpret_cast<bfloat16_t *>(output.data_ptr());

    int64_t num_topk = topk_ids_index.size(1) / 2;
    int local_rank = get_intra_node_rank();

    // Step 1: token_convert (Sample fusedmoe.cpp token_convert).  `ret` (==
    // ntoken) must equal moe_down's valid row count and match the dispatch
    // enumeration order.
    // topk_ids_index holds interleaved (peer rank, local expert slot) pairs —
    // the same canonical encoding moe_local_dispatch_kunpeng consumes — so
    // the hit test reads the pair columns directly.  This keeps the
    // enumeration order and the produced token_ids sequence identical to the
    // dispatch pass (which is what keeps moe_down row order aligned with this
    // reduce).
    int64_t ret = 0;
    for (int64_t expert_id_off = 0; expert_id_off < num_local_experts; expert_id_off++) {
        for (int64_t token = 0; token < batch_size; token++) {
            int64_t k = -1;
            for (int64_t j = 0; j < num_topk; ++j) {
                int64_t peer_rank = topk_idx_data[token * num_topk * 2 + j * 2];
                int64_t local_exp = topk_idx_data[token * num_topk * 2 + j * 2 + 1];
                if (peer_rank == local_rank && local_exp == expert_id_off) {
                    k = j;
                }
            }
            if (k >= 0) {
                token_weights_data[ret] = topk_weights_data[token * num_topk + k];
                token_ids_data[ret] = static_cast<int32_t>(token);
                ret++;
            }
        }
    }
    int64_t ntoken = ret;

    // Step 2: moe_sum_kernel (Sample fusedmoe.cpp moe_sum_kernel).  For each
    // target token k, find the moe_down rows j with token_ids[j] == k and
    // accumulate w[j] * moe_down[j] over hidden into output[k] (overwrite).
    const int64_t vec_bf16 = svcnth();
    const svbfloat16_t sve_zero = svdup_bf16(0.0f);
    const svbool_t ptrue_b32 = svptrue_b32();

    kutacc::parallel_for(0, batch_size, 1, [&](int64_t start, int64_t end) {
        std::vector<int64_t> pos(ntoken);
        for (int64_t k = start; k < end; ++k) {
            int64_t now = 0;
            for (int64_t j = 0; j < ntoken; ++j) {
                if (token_ids_data[j] == static_cast<int32_t>(k)) {
                    pos[now++] = j;
                }
            }
            bfloat16_t *out = output_data + k * hidden;
            for (int64_t d = 0; d < hidden; d += vec_bf16) {
                const svbool_t pred = svwhilelt_b16((uint64_t)d, (uint64_t)hidden);
                svfloat32_t acc0 = svdup_f32(0.0f);
                svfloat32_t acc1 = svdup_f32(0.0f);
                for (int64_t j = 0; j < now; ++j) {
                    const float weight = token_weights_data[pos[j]];
                    const bfloat16_t *src = moe_down_data + pos[j] * hidden + d;
                    const svbfloat16_t v = svld1(pred, src);
                    const svfloat32_t a0 = svreinterpret_f32(svzip1(sve_zero, v));
                    const svfloat32_t a1 = svreinterpret_f32(svzip2(sve_zero, v));
                    acc0 = svadd_x(ptrue_b32, acc0, svmul_n_f32_x(ptrue_b32, a0, weight));
                    acc1 = svadd_x(ptrue_b32, acc1, svmul_n_f32_x(ptrue_b32, a1, weight));
                }
                const svbfloat16_t out_v = svuzp1(svcvt_bf16_x(ptrue_b32, acc0), svcvt_bf16_x(ptrue_b32, acc1));
                svst1(pred, out + d, out_v);
            }
        }
    });
}

// ---------------------------------------------------------------------------
// ETP (expert tensor parallel) node-local broadcast / reduction.
//
// Under ETP the MOE_TP group is a set of moe_tp_size consecutive ranks that
// fits inside one node.  Only the group leader (intra-node rank %
// moe_tp_size == 0) is the RDMA dispatch destination; these two ops move data
// between the leader and its peers over the node SHM window:
//
//   moe_etp_dispatch_share_kunpeng: after the leader's dispatch_recv +
//   topk_convert, compact the received slot rows into the leader's dense
//   buffer (the single data copy) and push only the segment metadata to
//   every peer.  Peers spin on the leader's broadcast sequence counter and
//   then read the leader's rows directly inside gateup (pull-A: no
//   per-peer data copy; see the redirect block above igemm_fusedmoe_gateup).
//
//   moe_etp_reduce_kunpeng: after every rank's down-proj GEMM wrote its
//   partial output into its own shared moe_down rows, every rank publishes
//   a completion counter, waits for the whole group, then sums one disjoint
//   row segment over all moe_tp_size partials (fp32 accumulate, bf16
//   write-back) into the leader's buffer, which is the only one consumed by
//   combine_send.  Row ownership spreads the reduction's read bandwidth
//   across the group instead of saturating the leader's node.
// ---------------------------------------------------------------------------

// Monotonic per-op call counters (lockstep across ranks; graph-replay safe
// because every replay re-executes the op body).
static int64_t g_etp_bcast_calls = 0;
static int64_t g_etp_reduce_calls = 0;

static inline void etp_spin_until(volatile int64_t *addr, int64_t expected)
{
    while (__atomic_load_n(addr, __ATOMIC_ACQUIRE) < expected) {
        // spin; the acquire load orders the subsequent data reads
    }
}

// ---------------------------------------------------------------------------
// ETP routing-table remap: logical expert id -> (group leader rank, local
// slot), written into the interleaved columns of topk_ids_index_buf that the
// kutacc dispatch kernel consumes.  Implemented as ONE graph op because the
// Python-side equivalent ((ids // n_local) * etp etc.) creates unregistered
// intermediate tensors that graph capture rejects.
// ---------------------------------------------------------------------------
void etp_remap_topk_ids_kunpeng(at::Tensor topk_ids, at::Tensor topk_ids_index_buf,
                                int64_t num_tokens, int64_t topk, int64_t num_local_experts,
                                int64_t moe_tp_size)
{
    TORCH_CHECK(topk_ids.scalar_type() == at::kShort, "topk_ids must be int16");
    TORCH_CHECK(topk_ids_index_buf.scalar_type() == at::kShort, "topk_ids_index_buf must be int16");
    TORCH_CHECK(topk_ids_index_buf.size(1) == topk * 2,
                "topk_ids_index_buf second dim must be 2*topk");

    const int16_t *ids = topk_ids.data_ptr<int16_t>();
    int16_t *idx = topk_ids_index_buf.data_ptr<int16_t>();
    const int64_t total = num_tokens * topk;
    // num_local_experts is a power of two in every real ETP topology (8/16);
    // the 64-bit div/mod pair dominates this loop, so use shift/mask there.
    // Not kutacc::parallel_for: total is only mb*topk (<=768) elements, the
    // fork-join dispatch costs more than the ~1us serial loop.
    if ((num_local_experts & (num_local_experts - 1)) == 0) {
        const int shift = __builtin_ctzll(num_local_experts);
        const int16_t mask = static_cast<int16_t>(num_local_experts - 1);
        for (int64_t i = 0; i < total; ++i) {
            const int16_t e = ids[i];
            idx[2 * i] = static_cast<int16_t>((e >> shift) * moe_tp_size);
            idx[2 * i + 1] = static_cast<int16_t>(e & mask);
        }
    } else {
        for (int64_t i = 0; i < total; ++i) {
            const int16_t e = ids[i];
            idx[2 * i] = static_cast<int16_t>((e / num_local_experts) * moe_tp_size);
            idx[2 * i + 1] = static_cast<int16_t>(e % num_local_experts);
        }
    }
}

void moe_etp_dispatch_share_kunpeng(at::Tensor packed_recv_x, at::Tensor token_ids,
                                    at::Tensor experts_offset, at::Tensor dense_buf,
                                    at::Tensor etp_experts_offset, at::Tensor etp_total,
                                    at::Tensor etp_seq, int64_t row_bytes, int64_t moe_tp_size)
{
    TORCH_CHECK(moe_tp_size > 1, "moe_etp_dispatch_share_kunpeng requires moe_tp_size > 1");
    TORCH_CHECK(dense_buf.is_contiguous() && etp_seq.is_contiguous(),
                "ETP shared buffers must be contiguous");

    const int intra_rank = get_intra_node_rank();
    const int group_base = intra_rank - (intra_rank % moe_tp_size);
    const bool is_leader = (intra_rank % moe_tp_size) == 0;
    const int64_t seq = ++g_etp_bcast_calls;

    // Refresh the pull-A redirect mapping (pure address translation, no data
    // dependency — safe before the seq spin).
    uint8_t *dense = reinterpret_cast<uint8_t *>(dense_buf.data_ptr());
    g_etp_own_dense_base = dense;
    g_etp_dense_capacity = dense_buf.numel();
    if (is_leader) {
        g_etp_leader_dense_base = dense;
    } else {
        get_peer_shm_baseptr(group_base, dense, (void **)&g_etp_leader_dense_base);
    }

    if (is_leader) {
        const int32_t *offsets = experts_offset.data_ptr<int32_t>();
        const int num_local = static_cast<int>(experts_offset.size(0)) - 1;
        const int64_t total = offsets[num_local];
        TORCH_CHECK(total <= dense_buf.size(0),
                    "ETP dense buffer overflow: total=", total,
                    " capacity=", dense_buf.size(0),
                    " (increase SGLANG_KUNPENG_ETP_DENSE_MAX or the decode SHM pool)");
        const uint8_t *slots = reinterpret_cast<const uint8_t *>(packed_recv_x.data_ptr());
        const int32_t *ids = token_ids.data_ptr<int32_t>();
        int32_t *dst_offsets = etp_experts_offset.data_ptr<int32_t>();
        int32_t *dst_total = etp_total.data_ptr<int32_t>();

        // Compact the used slot rows into the leader's dense buffer — the
        // single data copy of pull-A (peers gather from it inside gateup).
        // Pool-parallel over rows like the etp reduce (see there).
        kutacc::parallel_for(0, total, 1, [&](int64_t row_begin, int64_t row_end) {
            for (int64_t i = row_begin; i < row_end; ++i) {
                memcpy(dense + i * row_bytes, slots + static_cast<int64_t>(ids[i]) * row_bytes,
                       row_bytes);
            }
        });
        memcpy(dst_offsets, offsets, (num_local + 1) * sizeof(int32_t));
        *dst_total = static_cast<int32_t>(total);

        // Push only the segment metadata (tens of bytes) to every peer.
        for (int g = 1; g < moe_tp_size; ++g) {
            int32_t *peer_offsets = nullptr;
            int32_t *peer_total = nullptr;
            get_peer_shm_baseptr(group_base + g, dst_offsets, (void **)&peer_offsets);
            get_peer_shm_baseptr(group_base + g, dst_total, (void **)&peer_total);
            memcpy(peer_offsets, dst_offsets, (num_local + 1) * sizeof(int32_t));
            *peer_total = static_cast<int32_t>(total);
        }

        // Publish with release ordering.  IMPORTANT: no kupl_shm_fence here —
        // it is a collective node-wide barrier, while the peers spin on this
        // counter without fencing first, so a leader-side fence would
        // deadlock (leader waits inside the barrier for peers that are
        // waiting for the leader's counter).
        __atomic_store_n(etp_seq.data_ptr<int64_t>(), seq, __ATOMIC_RELEASE);
    } else {
        int64_t *leader_seq = nullptr;
        get_peer_shm_baseptr(group_base, etp_seq.data_ptr<int64_t>(), (void **)&leader_seq);
        etp_spin_until(reinterpret_cast<volatile int64_t *>(leader_seq), seq);
    }
}

void moe_etp_reduce_kunpeng(at::Tensor moe_down, at::Tensor etp_total, at::Tensor etp_seq,
                            int64_t hidden, int64_t moe_tp_size)
{
    TORCH_CHECK(moe_tp_size > 1, "moe_etp_reduce_kunpeng requires moe_tp_size > 1");
    TORCH_CHECK(moe_down.is_contiguous() && etp_seq.is_contiguous(),
                "ETP shared buffers must be contiguous");
    TORCH_CHECK(moe_down.scalar_type() == at::kBFloat16, "moe_down must be bfloat16");
    TORCH_CHECK(etp_seq.numel() >= 4,
                "etp_seq needs 4 counters (bcast / gemm-done / segment-done / "
                "reduce-done); update the token_dispatcher allocation");

    const int intra_rank = get_intra_node_rank();
    const int group_base = intra_rank - (intra_rank % moe_tp_size);
    const int gid = intra_rank % moe_tp_size;  // rank inside the group (0 = leader)
    const bool is_leader = (gid == 0);
    const int64_t seq = ++g_etp_reduce_calls;
    const int64_t total = etp_total.data_ptr<int32_t>()[0];

    // Publish my down-proj partial FIRST, then wait for the whole group: with
    // row ownership every rank sums a segment and needs all partials.  No
    // kupl_shm_fence: it is a collective node-wide barrier and ranks that
    // already published would block forever inside it.
    __atomic_store_n(etp_seq.data_ptr<int64_t>() + 1, seq, __ATOMIC_RELEASE);

    // srcs[p] = group rank p's partial; dst = the leader's moe_down, the only
    // buffer combine_send reads.
    bfloat16_t *mine = reinterpret_cast<bfloat16_t *>(moe_down.data_ptr());
    bfloat16_t *dst = nullptr;
    if (is_leader) {
        dst = mine;
    } else {
        get_peer_shm_baseptr(group_base, mine, (void **)&dst);
    }
    std::vector<bfloat16_t *> srcs(moe_tp_size, nullptr);
    srcs[0] = dst;
    for (int p = 1; p < moe_tp_size; ++p) {
        if (group_base + p == intra_rank) {
            srcs[p] = mine;  // self
        } else {
            get_peer_shm_baseptr(group_base + p, mine, (void **)&srcs[p]);
        }
    }

    // Wait until every rank's partial is published.
    for (int p = 1; p < moe_tp_size; ++p) {
        int64_t *peer_seq = nullptr;
        get_peer_shm_baseptr(group_base + p, etp_seq.data_ptr<int64_t>(), (void **)&peer_seq);
        etp_spin_until(reinterpret_cast<volatile int64_t *>(peer_seq + 1), seq);
    }

    // Row-ownership reduce: rank gid sums the disjoint row segment
    // [gid*chunk, (gid+1)*chunk) over all partials into the leader's moe_down
    // (in-place for the leader).  Every partial row is read exactly once, by
    // its segment owner, before that owner overwrites the leader's copy;
    // peers' own partials are only re-touched by the next layer's down GEMM,
    // which is ordered behind the leader's next bcast, i.e. behind this
    // reduce completing on all ranks.  SVE pattern mirrors kutacc's combine
    // reduction; pool-parallel over rows, summation order (p ascending) is
    // fixed, so the result is reproducible run to run.
    const int64_t chunk = (total + moe_tp_size - 1) / moe_tp_size;
    int64_t seg_begin = gid * chunk;
    int64_t seg_end = seg_begin + chunk;
    if (seg_begin > total) seg_begin = total;
    if (seg_end > total) seg_end = total;

    kutacc::parallel_for(seg_begin, seg_end, 1, [&](int64_t row_begin, int64_t row_end) {
        const int64_t vec_bf16 = svcnth();  // bf16 elements, not svcntb() bytes
        const svbool_t ptrue32 = svptrue_b16();
        const svbfloat16_t sve_zero = svdup_bf16(0.0f);
        for (int64_t i = row_begin; i < row_end; ++i) {
            bfloat16_t *row = dst + i * hidden;
            for (int64_t d = 0; d < hidden; d += vec_bf16) {
                const svbool_t pred = svwhilelt_b16((uint64_t)d, (uint64_t)hidden);
                svfloat32_t acc0 = svdup_f32(0.0f);
                svfloat32_t acc1 = svdup_f32(0.0f);
                for (int p = 0; p < moe_tp_size; ++p) {
                    const bfloat16_t *src = srcs[p] + i * hidden + d;
                    const svbfloat16_t v = svldnt1(pred, src);
                    acc0 = svadd_m(pred, acc0, svreinterpret_f32(svzip1(sve_zero, v)));
                    acc1 = svadd_m(pred, acc1, svreinterpret_f32(svzip2(sve_zero, v)));
                }
                const svbfloat16_t out = svuzp1(svcvt_bf16_x(ptrue32, acc0),
                                                svcvt_bf16_x(ptrue32, acc1));
                svstnt1(pred, row + d, out);
            }
        }
    });

    // Segment done.  Every rank's combine_send consumes the LEADER's shared
    // moe_down (the only fully summed copy), so a peer must not return before
    // the leader has observed all segments -- otherwise it can read a segment
    // another rank has not written yet (rare decode divergence).  Leader
    // publishes "reduce done" on slot 3 and peers wait for it, which gives a
    // release/acquire chain: peer write -> peer slot2 -> leader slot3 -> peer read.
    __atomic_store_n(etp_seq.data_ptr<int64_t>() + 2, seq, __ATOMIC_RELEASE);
    if (is_leader) {
        for (int p = 1; p < moe_tp_size; ++p) {
            int64_t *peer_seq = nullptr;
            get_peer_shm_baseptr(group_base + p, etp_seq.data_ptr<int64_t>(), (void **)&peer_seq);
            etp_spin_until(reinterpret_cast<volatile int64_t *>(peer_seq + 2), seq);
        }
        __atomic_store_n(etp_seq.data_ptr<int64_t>() + 3, seq, __ATOMIC_RELEASE);
    } else {
        int64_t *leader_seq = nullptr;
        get_peer_shm_baseptr(group_base, etp_seq.data_ptr<int64_t>(), (void **)&leader_seq);
        etp_spin_until(reinterpret_cast<volatile int64_t *>(leader_seq + 3), seq);
    }
}

// ---------------------------------------------------------------------------
// Shared helpers for the ETP down hybrid split.
// ---------------------------------------------------------------------------

static int64_t g_etp_publish_calls = 0;

// Phase 1 of kutacc::silu_mul_scales: computes silu(gate)*up in fp32, keeps
// the bf16-rounded product in the up half (the value kutacc quantizes from)
// and returns the row absmax measured on the fp32 products.
static inline float etp_silu_mul_row_peak(bfloat16_t *gateup_row, int64_t inter_shard)
{
    const int64_t step = svcnth();
    const int64_t half_step = svcntw();
    const svbfloat16_t zero_b = svdup_bf16(0);
    bfloat16_t *gate = gateup_row;
    bfloat16_t *up = gateup_row + inter_shard;
    svfloat32_t absmax = svdup_f32(0.0f);
    for (int64_t i = 0; i < inter_shard; i += step) {
        const svbool_t pg = svwhilelt_b16(i, inter_shard);
        const svbfloat16_t g = svld1(pg, &gate[i]);
        const svbfloat16_t u = svld1(pg, &up[i]);
        const svbool_t p0 = svwhilelt_b32(i, inter_shard);
        const svbool_t p1 = svwhilelt_b32(i + half_step, inter_shard);
        svfloat32_t g0 = svreinterpret_f32(svzip1(zero_b, g));
        svfloat32_t g1 = svreinterpret_f32(svzip2(zero_b, g));
        const svfloat32_t e0 = kmath::fast_exp(p0, svneg_x(p0, g0));
        const svfloat32_t e1 = kmath::fast_exp(p1, svneg_x(p1, g1));
        g0 = svdiv_x(p0, g0, svadd_x(p0, e0, 1));
        g1 = svdiv_x(p1, g1, svadd_x(p1, e1, 1));
        const svfloat32_t u0 = svreinterpret_f32(svzip1(zero_b, u));
        const svfloat32_t u1 = svreinterpret_f32(svzip2(zero_b, u));
        g0 = svmul_x(p0, g0, u0);
        g1 = svmul_x(p1, g1, u1);
        absmax = svmax_m(p0, absmax, svabs_x(p0, g0));
        absmax = svmax_m(p1, absmax, svabs_x(p1, g1));
        svst1(pg, &up[i], svuzp1(svcvt_bf16_x(p0, g0), svcvt_bf16_x(p1, g1)));
    }
    float max = svmaxv(svptrue_b32(), absmax);
    // kutacc's row-level fallback: a non-finite row peak quantizes to zeros.
    if (!std::isfinite(max)) max = 0.0f;
    return max;
}

// Phase 2 of kutacc::silu_mul_quant_kernel: quantize the bf16 products left
// by phase 1 with an externally chosen (group-wide) scale.
static inline void etp_quant_bf16_row(const bfloat16_t *prod, int8_t *out, int64_t width, float quant_scale)
{
    const int64_t step = svcnth();
    const svbfloat16_t zero_b = svdup_bf16(0);
    for (int64_t i = 0; i < width; i += step) {
        const svbool_t pg = svwhilelt_b16(i, width);
        const svbfloat16_t u = svld1(pg, &prod[i]);
        svfloat32_t u0 = svreinterpret_f32(svzip1(zero_b, u));
        svfloat32_t u1 = svreinterpret_f32(svzip2(zero_b, u));
        u0 = svmul_x(svptrue_b32(), u0, quant_scale);
        u0 = svrintn_x(svptrue_b32(), u0);
        u1 = svmul_x(svptrue_b32(), u1, quant_scale);
        u1 = svrintn_x(svptrue_b32(), u1);
        const svint32_t r0 = svcvt_s32_x(svptrue_b32(), u0);
        const svint32_t r1 = svcvt_s32_x(svptrue_b32(), u1);
        svint16_t results = svuzp1(svreinterpret_s16(r0), svreinterpret_s16(r1));
        results = svmax_x(pg, results, INT8_MIN);
        results = svmin_x(pg, results, INT8_MAX);
        svst1b(pg, &out[i], results);
    }
}

// ---------------------------------------------------------------------------
// ETP down 4K x 2N hybrid split (SGLANG_KUNPENG_ETP_DOWN_HYBRID_SPLIT, default on)
//
// Group rank r = (kgroup = r / 2, ngroup = r % 2) owns:
//   * gateup intermediate shard r (inter / moe_tp_size columns, unchanged)
//   * down output columns [ngroup * hidden/2, ... + hidden/2)
//   * down input columns  [kgroup * 2*inter_shard, ... + 2*inter_shard)
// The interleaved (rank 2k, rank 2k+1) pair exchanges row peaks and quantized
// shards so both see the pair's 2*inter_shard intermediate columns with ONE
// shared row scale; only a pairwise etp_seq round (1 peer) is needed.
// ---------------------------------------------------------------------------

void moe_etp_silu_quant_publish_pair_kunpeng(at::Tensor gateup,          // [dense_max, 2*inter_shard] bf16
                                             at::Tensor experts_offset,  // [num_local + 1] int32
                                             at::Tensor silu_buf,        // [dense_max, 2*inter_shard] int8 (SHM)
                                             at::Tensor peak_buf,        // [dense_max] float (SHM)
                                             at::Tensor scale_buf,       // [dense_max] float (local)
                                             at::Tensor etp_seq,         // int64[>=4]
                                             int64_t moe_tp_size)
{
    TORCH_CHECK(moe_tp_size > 1 && (moe_tp_size % 2) == 0,
                "moe_etp_silu_quant_publish_pair_kunpeng requires an even moe_tp_size > 1");
    TORCH_CHECK(gateup.scalar_type() == at::kBFloat16, "gateup must be bfloat16");
    TORCH_CHECK(silu_buf.scalar_type() == at::kChar, "silu_buf must be int8");
    TORCH_CHECK(peak_buf.scalar_type() == at::kFloat, "peak_buf must be float32");
    TORCH_CHECK(scale_buf.scalar_type() == at::kFloat, "scale_buf must be float32");
    TORCH_CHECK(silu_buf.is_contiguous() && peak_buf.is_contiguous() && scale_buf.is_contiguous() &&
                    etp_seq.is_contiguous(),
                "ETP shared buffers must be contiguous");
    TORCH_CHECK(etp_seq.numel() >= 4, "etp_seq needs 4 counters; update the token_dispatcher allocation");

    const int intra_rank = get_intra_node_rank();
    const int group_base = intra_rank - (intra_rank % moe_tp_size);
    const int gid = intra_rank % moe_tp_size;
    const int partner = gid ^ 1;  // same kgroup, other ngroup
    const int64_t seq = ++g_etp_publish_calls;

    const int num_local = static_cast<int>(experts_offset.size(0)) - 1;
    const int64_t total = experts_offset.data_ptr<int32_t>()[num_local];
    const int64_t inter_shard = gateup.size(1) / 2;
    const int64_t pair_k = silu_buf.size(1);
    TORCH_CHECK(pair_k == inter_shard * 2, "ETP pair silu publish: silu_buf width ", pair_k,
                " != 2 * inter_shard ", inter_shard);
    TORCH_CHECK(total <= silu_buf.size(0) && total <= peak_buf.size(0) && total <= scale_buf.size(0),
                "ETP pair silu publish: total rows ", total, " exceed buffer capacity");

    bfloat16_t *gateup_data = reinterpret_cast<bfloat16_t *>(gateup.data_ptr());
    float *own_peak = peak_buf.data_ptr<float>();
    int8_t *own_silu = silu_buf.data_ptr<int8_t>();
    float *scales = scale_buf.data_ptr<float>();

    // Phase 1: own-shard SwiGLU products (bf16-rounded in-place in the up
    // half, kutacc's contract) + row absmax over this rank's columns.
    kutacc::parallel_for(0, total, 1, [&](int64_t row_begin, int64_t row_end) {
        for (int64_t i = row_begin; i < row_end; ++i) {
            own_peak[i] = etp_silu_mul_row_peak(gateup_data + i * 2 * inter_shard, inter_shard);
        }
    });

    float *partner_peak = nullptr;
    int8_t *partner_silu = nullptr;
    int64_t *partner_seq = nullptr;
    get_peer_shm_baseptr(group_base + partner, own_peak, (void **)&partner_peak);
    get_peer_shm_baseptr(group_base + partner, own_silu, (void **)&partner_silu);
    get_peer_shm_baseptr(group_base + partner, etp_seq.data_ptr<int64_t>(), (void **)&partner_seq);

    // Publish own peak and wait for the partner's: both derive ONE shared row
    // scale so the pair's two shards share a single activation scale.
    __atomic_store_n(etp_seq.data_ptr<int64_t>() + 1, seq, __ATOMIC_RELEASE);
    etp_spin_until(reinterpret_cast<volatile int64_t *>(partner_seq + 1), seq);

    // Phase 2: pair-wide row scale, quantize the own shard and write it into
    // both buffers at this rank's shard column slot (gid % 2).
    const int64_t col_off = static_cast<int64_t>(gid & 1) * inter_shard;
    kutacc::parallel_for(0, total, 1, [&](int64_t row_begin, int64_t row_end) {
        for (int64_t i = row_begin; i < row_end; ++i) {
            const float own = own_peak[i];
            const float other = partner_peak[i];
            const float pmax = other > own ? other : own;
            float quant_scale = 0.0f;
            float online_scale = 1.0f;
            if (pmax != 0.0f) {
                quant_scale = 127.0f / pmax;
                online_scale = pmax / 127.0f;
                if (online_scale == 0.0f) online_scale = std::numeric_limits<float>::denorm_min();
            }
            scales[i] = online_scale;
            int8_t *own_dst = own_silu + i * pair_k + col_off;
            if (quant_scale == 0.0f) {
                std::fill_n(own_dst, inter_shard, int8_t{0});
            } else {
                etp_quant_bf16_row(gateup_data + i * 2 * inter_shard + inter_shard, own_dst, inter_shard,
                                   quant_scale);
            }
            memcpy(partner_silu + i * pair_k + col_off, own_dst, inter_shard);
        }
    });

    // Publish the quantized shard and wait for the partner's write into this
    // rank's buffer before the down GEMM reads the pair's 2*inter_shard row.
    __atomic_store_n(etp_seq.data_ptr<int64_t>() + 2, seq, __ATOMIC_RELEASE);
    etp_spin_until(reinterpret_cast<volatile int64_t *>(partner_seq + 2), seq);
}

static int64_t g_etp_hybrid_reduce_calls = 0;

// 4-way K reduce of the 4K x 2N hybrid partials with a fused scatter into the
// leader's rows: group rank r = (kgroup = r / 2, ngroup = r % 2) owns row
// segment kgroup and sums the k_groups = moe_tp_size / 2 partials of its
// ngroup half (ranks ngroup + 2*pk) directly into the leader's moe_down at
// column ngroup * hidden/2 with row stride hidden.
void moe_etp_down_reduce_scatter_kunpeng(at::Tensor partial,  // [dense_max, hidden/2] bf16 (SHM)
                                         at::Tensor moe_down,  // [dense_max, hidden] bf16 (leader's is target)
                                         at::Tensor etp_total, at::Tensor etp_seq, int64_t hidden,
                                         int64_t moe_tp_size)
{
    TORCH_CHECK(moe_tp_size > 1 && (moe_tp_size % 2) == 0,
                "moe_etp_down_reduce_scatter_kunpeng requires an even moe_tp_size > 1");
    TORCH_CHECK(partial.scalar_type() == at::kBFloat16, "partial must be bfloat16");
    TORCH_CHECK(moe_down.scalar_type() == at::kBFloat16, "moe_down must be bfloat16");
    TORCH_CHECK(partial.is_contiguous() && moe_down.is_contiguous() && etp_seq.is_contiguous(),
                "ETP shared buffers must be contiguous");
    TORCH_CHECK(etp_seq.numel() >= 8,
                "etp_seq needs 8 counters for the hybrid reduce; update the token_dispatcher allocation");

    const int intra_rank = get_intra_node_rank();
    const int group_base = intra_rank - (intra_rank % moe_tp_size);
    const int gid = intra_rank % moe_tp_size;
    const int ngroup = gid & 1;   // output hidden half
    const int kgroup = gid >> 1;  // K partial index inside the half
    const int k_groups = static_cast<int>(moe_tp_size / 2);
    const bool is_leader = (gid == 0);
    const int64_t seq = ++g_etp_hybrid_reduce_calls;
    const int64_t total = etp_total.data_ptr<int32_t>()[0];
    const int64_t n_cols = partial.size(1);
    TORCH_CHECK(n_cols * 2 == hidden, "ETP hybrid reduce: partial width ", n_cols, " x 2 != hidden ", hidden);

    // Publish my partial (slot 4), then wait for the K peers of my half.
    __atomic_store_n(etp_seq.data_ptr<int64_t>() + 4, seq, __ATOMIC_RELEASE);

    bfloat16_t *mine = reinterpret_cast<bfloat16_t *>(partial.data_ptr());
    bfloat16_t *dst = nullptr;
    if (is_leader) {
        dst = reinterpret_cast<bfloat16_t *>(moe_down.data_ptr());
    } else {
        get_peer_shm_baseptr(group_base, moe_down.data_ptr(), (void **)&dst);
    }
    std::vector<bfloat16_t *> srcs(k_groups, nullptr);
    for (int pk = 0; pk < k_groups; ++pk) {
        const int rank_p = ngroup + 2 * pk;
        if (rank_p == gid) {
            srcs[pk] = mine;
        } else {
            get_peer_shm_baseptr(group_base + rank_p, partial.data_ptr(), (void **)&srcs[pk]);
        }
    }
    for (int pk = 0; pk < k_groups; ++pk) {
        const int rank_p = ngroup + 2 * pk;
        if (rank_p == gid) continue;
        int64_t *peer_seq = nullptr;
        get_peer_shm_baseptr(group_base + rank_p, etp_seq.data_ptr<int64_t>(), (void **)&peer_seq);
        etp_spin_until(reinterpret_cast<volatile int64_t *>(peer_seq + 4), seq);
    }

    const int64_t chunk = (total + k_groups - 1) / k_groups;
    int64_t seg_begin = static_cast<int64_t>(kgroup) * chunk;
    int64_t seg_end = seg_begin + chunk;
    if (seg_begin > total) seg_begin = total;
    if (seg_end > total) seg_end = total;

    kutacc::parallel_for(seg_begin, seg_end, 1, [&](int64_t row_begin, int64_t row_end) {
        const int64_t vec_bf16 = svcnth();
        const svbool_t ptrue32 = svptrue_b16();
        const svbfloat16_t sve_zero = svdup_bf16(0.0f);
        for (int64_t i = row_begin; i < row_end; ++i) {
            bfloat16_t *row = dst + i * hidden + ngroup * n_cols;
            for (int64_t d = 0; d < n_cols; d += vec_bf16) {
                const svbool_t pred = svwhilelt_b16((uint64_t)d, (uint64_t)n_cols);
                svfloat32_t acc0 = svdup_f32(0.0f);
                svfloat32_t acc1 = svdup_f32(0.0f);
                for (int pk = 0; pk < k_groups; ++pk) {
                    const bfloat16_t *src = srcs[pk] + i * n_cols + d;
                    const svbfloat16_t v = svldnt1(pred, src);
                    acc0 = svadd_m(pred, acc0, svreinterpret_f32(svzip1(sve_zero, v)));
                    acc1 = svadd_m(pred, acc1, svreinterpret_f32(svzip2(sve_zero, v)));
                }
                const svbfloat16_t out = svuzp1(svcvt_bf16_x(ptrue32, acc0), svcvt_bf16_x(ptrue32, acc1));
                svstnt1(pred, row + d, out);
            }
        }
    });

    // Segment done (slot 5) -> leader collects all -> all-done (slot 6); the
    // chain keeps every rank from returning before its partial buffer is dead.
    __atomic_store_n(etp_seq.data_ptr<int64_t>() + 5, seq, __ATOMIC_RELEASE);
    if (is_leader) {
        for (int p = 1; p < moe_tp_size; ++p) {
            int64_t *peer_seq = nullptr;
            get_peer_shm_baseptr(group_base + p, etp_seq.data_ptr<int64_t>(), (void **)&peer_seq);
            etp_spin_until(reinterpret_cast<volatile int64_t *>(peer_seq + 5), seq);
        }
        __atomic_store_n(etp_seq.data_ptr<int64_t>() + 6, seq, __ATOMIC_RELEASE);
    } else {
        int64_t *leader_seq = nullptr;
        get_peer_shm_baseptr(group_base, etp_seq.data_ptr<int64_t>(), (void **)&leader_seq);
        etp_spin_until(reinterpret_cast<volatile int64_t *>(leader_seq + 6), seq);
    }
}
