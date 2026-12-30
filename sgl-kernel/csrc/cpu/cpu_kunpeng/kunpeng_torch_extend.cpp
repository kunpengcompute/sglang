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
 * ======================================================================= */

#include <ATen/ATen.h>
#include <torch/all.h>
#include <torch/library.h>
#include <torch/extension.h>

#include <tuple>
#include <string>
#include <vector>

#include "sgl_kernel_ops.h"

#include "cpu_kunpeng/graph/init_graph_cpp.h"

void quant_kunpeng(at::Tensor input, at::Tensor out, at::Tensor scale);

void rmsnorm_kunpeng(at::Tensor acts, at::Tensor weights, double eps, at::Tensor outs);

void layernorm_kunpeng(at::Tensor acts, at::Tensor weights, at::Tensor bias, double eps, at::Tensor outs);

void fused_add_rmsnorm_kunpeng(at::Tensor acts, at::Tensor residual, at::Tensor weights, double eps, at::Tensor outs);

void rmsnorm_quant_kunpeng(at::Tensor acts, at::Tensor weights, double eps, at::Tensor outs, at::Tensor scales);

void fused_add_rmsnorm_quant_kunpeng(at::Tensor acts, at::Tensor residual, at::Tensor weights, double eps,
                                     at::Tensor outs, at::Tensor scales);

void silu_mul_quant_kunpeng(at::Tensor gateup, at::Tensor outs, at::Tensor scales);

void mul_scalar_add_kunpeng(at::Tensor input, at::Tensor out, double alpha);

void set_kv_buffer_kunpeng(at::Tensor kv_buffer, at::Tensor loc, at::Tensor cache_k);

void set_kv_buffer_2_kunpeng(at::Tensor kv_buffer, at::Tensor loc, at::Tensor k_nope, at::Tensor k_pe);

void hicache_page_copy_kunpeng(at::Tensor dst, at::Tensor src, at::Tensor dst_indices, at::Tensor src_indices);

void hicache_page_flatten_kunpeng(at::Tensor kv_buffer, at::Tensor out, int64_t index, int64_t page_size,
                                 bool page_first);

void hicache_page_unflatten_kunpeng(at::Tensor kv_buffer, at::Tensor flat, int64_t index, int64_t page_size,
                                   bool page_first);

std::tuple<at::Tensor, at::Tensor> hicache_page_load_coalesced_batch_kunpeng(
    at::Tensor target_kv_buffer, at::Tensor target_indices, int64_t target_page_size,
    c10::optional<at::Tensor> draft_kv_buffer, c10::optional<at::Tensor> draft_indices,
    int64_t draft_page_size, std::vector<std::string> paths);

// Two-tier HiCache (L1 device pool + L3 storage, no L2 host pool): batch page
// (de)serialization between the per-layer L1 tensors and the flat L3 blob.
void hicache_page_flatten_batch_kunpeng(at::TensorList layers, at::Tensor out,
                                        at::Tensor page_starts, int64_t page_size);

void hicache_page_unflatten_batch_kunpeng(at::TensorList layers, at::Tensor flat,
                                          at::Tensor page_starts, int64_t page_size);

void kupl_sdma_set_kv_buffer_2(at::Tensor kv_buffer, at::Tensor loc, at::Tensor k_nope, at::Tensor k_pe,
                               at::Tensor event_tensor, at::Tensor event_num_tensor);

void copy_kunpeng(at::Tensor dst, at::Tensor src);

void s8_gemm_pack_kunpeng(at::Tensor input, at::Tensor out, int64_t split_r, int64_t split_c, int64_t ldc,
                          bool with_idx, std::optional<at::Tensor> idx);

void batched_gemm_pack_allthreads_kunpeng(at::Tensor input, at::Tensor out);

void batched_gemm_woqs8_allthreads_kunpeng(at::Tensor act, at::Tensor weight, at::Tensor rscale, at::Tensor cscale,
                                           at::Tensor out);

void rope_kunpeng(at::Tensor position_ids, at::Tensor q, at::Tensor k, at::Tensor q_out, at::Tensor k_out,
                  at::Tensor cos_sin_cache);

void s8_s8_packed_gemm_bf16_dq_kunpeng(at::Tensor input, at::Tensor weight, at::Tensor weight_scale, at::Tensor scale,
                                       at::Tensor output, at::Tensor workspace, int64_t tile_m, int64_t tile_n,
                                       int64_t tile_k);

void s8_s8_gemm_bf16_dq_kunpeng(at::Tensor act, at::Tensor input_ptr, at::Tensor weight, at::Tensor act_scale,
                                at::Tensor weight_scale, at::Tensor output, at::Tensor workspace, int64_t tile_m,
                                int64_t tile_n, int64_t tile_k);

int64_t s8_s8_gemm_bf16_dq_tmpc_size_kunpeng(int64_t m, int64_t n, int64_t k, int64_t tile_m, int64_t tile_n,
                                             int64_t tile_k);

void bf16_gemm_pack_kunpeng(at::Tensor input, at::Tensor out, int64_t split_r, int64_t split_c);

void bf16_packed_gemm_kunpeng(at::Tensor input, at::Tensor weight, at::Tensor output, at::Tensor workspace,
                              int64_t num_threads);

// Explicit-tiling entry used by the decode tiling autotuner; not a runtime op.
void bf16_packed_gemm_tiled_kunpeng(at::Tensor input, at::Tensor weight, at::Tensor output, at::Tensor workspace,
                                    int64_t tile_m, int64_t tile_n, int64_t tile_k);

// KuPL-pool cache flush used by the same autotuner; not a runtime op.
void cache_flush_kunpeng(at::Tensor buffer);

void bf16_packed_gemm_f32_kunpeng(at::Tensor input, at::Tensor weight, at::Tensor output, at::Tensor workspace,
                                  int64_t num_threads);

at::Tensor bf16_bmm_prepack_kunpeng(const at::Tensor &weight, int64_t batch_size);

void bmm_kunpeng(at::Tensor input, at::Tensor weight, at::Tensor out);

void init_tiling();

std::tuple<int64_t, int64_t, int64_t> igemm_find_optimal_tiling_plan(int64_t M, int64_t N, int64_t K);

std::tuple<int64_t, int64_t, int64_t> bgemm_find_optimal_tiling_plan(int64_t M, int64_t N, int64_t K);

// === Attention operator definition ===
at::Tensor flash_mla_meta_create_kunpeng();
at::Tensor flash_mla_meta_destroy_kunpeng(at::Tensor meta_tensor);

void flash_mla_dense_decode_kunpeng(at::Tensor q, at::Tensor kcache, c10::optional<at::Tensor> vcache,
                                    at::Tensor block_table, at::Tensor seqlens_kv, at::Tensor o, at::Tensor softmax_lse,
                                    double softmax_scale, bool is_causal, at::Tensor extra_buffer,
                                    c10::optional<at::Tensor> meta);

int64_t flash_mla_dense_decode_sched_kunpeng(const at::Tensor &seqlens_kv, int64_t seqlen_q, int64_t num_heads_q,
                                             int64_t head_dim, int64_t head_dim_v, int64_t page_block_size,
                                             bool is_kv_packed, c10::optional<at::Tensor> meta);

at::Tensor build_block_table_kunpeng(const at::Tensor &req_to_token, const at::Tensor &req_pool_indices,
                                     const at::Tensor &seq_lens, int64_t page_size);

int64_t flash_mla_sparse_decode_sched_kunpeng(const at::Tensor &topk_length, int64_t seqlen_q, int64_t num_heads_q,
                                              int64_t head_dim, int64_t head_dim_v, c10::optional<at::Tensor> meta,
                                              int64_t topk = 1, int64_t extra_topk = 0,
                                              c10::optional<at::Tensor> extra_topk_length = std::nullopt);

void flash_mla_sparse_decode_kunpeng(at::Tensor q, at::Tensor kcache, at::Tensor indices, at::Tensor topk_length,
                                     c10::optional<at::Tensor> extra_kvcache, c10::optional<at::Tensor> extra_indices,
                                     c10::optional<at::Tensor> extra_topk_length, c10::optional<at::Tensor> attn_sink,
                                     at::Tensor o, at::Tensor softmax_lse, double softmax_scale,
                                     at::Tensor extra_buffer, c10::optional<at::Tensor> meta);

void dsa_topk_slots_kunpeng(const at::Tensor &req_to_token, const at::Tensor &req_pool_indices,
                            const c10::optional<at::Tensor> &remapped_block_table,
                            const at::Tensor &topk_indices, const at::Tensor &seq_lens,
                            int64_t page_size, int64_t row_start,
                            at::Tensor slots, at::Tensor topk_length);

void dsa_prefill_slots_kunpeng(const at::Tensor &req_to_token, const at::Tensor &req_pool_indices,
                               const c10::optional<at::Tensor> &remapped_block_table,
                               const at::Tensor &seq_lens, const at::Tensor &extend_seq_lens,
                               int64_t num_rows, int64_t page_size, int64_t topk,
                               at::Tensor slots, at::Tensor topk_length);

// Owner filter of the sharded index-K store: see memory/index_k_shard_locs.cpp.
void index_k_shard_write_locs_kunpeng(const at::Tensor &loc, int64_t group_size, int64_t page_size, int64_t rank,
                                      at::Tensor out);

// Local block table + global page table of the private index-K shard: see
// memory/index_k_shard_tables.cpp. Metadata-time op (outside the capture).
std::tuple<at::Tensor, at::Tensor> index_k_shard_tables_kunpeng(const at::Tensor &block_table,
                                                                const at::Tensor &seq_lens, int64_t group_size,
                                                                int64_t page_size, int64_t rank,
                                                                int64_t max_local_pages);

// DSA indexer scoring kernel (kutacc adapter, bf16): see attention/indexer.cpp.
void paged_mqa_logits_topk_kunpeng(at::Tensor q, at::Tensor cur_kv_cache,
                                   at::Tensor weight, at::Tensor block_tables,
                                   at::Tensor seq_lens, at::Tensor cur_lens,
                                   at::Tensor output, at::Tensor workspace,
                                   int64_t topk, int64_t output_coord,
                                   int64_t mode, int64_t row_start,
                                   int64_t row_rows);
int64_t get_paged_mqa_logits_topk_workspace_size(int64_t max_k_end, int64_t row_rows);

// DSA indexer scoring kernel (kutacc adapter, fp8 e4m3 index-K cache) and
// the store-side bf16 -> e4m3 + per-slot scale quantization: see
// attention/indexer.cpp.
void paged_mqa_logits_topk_fp8_kunpeng(at::Tensor q, at::Tensor cur_kv_cache,
                                       at::Tensor k_scale, at::Tensor weight,
                                       at::Tensor block_tables, at::Tensor seq_lens,
                                       at::Tensor cur_lens, at::Tensor output,
                                       at::Tensor workspace, int64_t topk,
                                       int64_t output_coord, int64_t mode,
                                       int64_t row_start, int64_t row_rows);
void set_index_k_fp8_buffer_kunpeng(at::Tensor kv_buffer, at::Tensor k_scale_buffer,
                                    at::Tensor loc, at::Tensor cache_k);

// Distributed radix selection of the sharded index-K scoring (see
// attention/indexer_radix_select.cpp).
// Scores-only scoring writes the dense local score vector; the selection ops
// below consume it. All direct-write.
void paged_mqa_logits_scores_kunpeng(at::Tensor q, at::Tensor cur_kv_cache,
                                     at::Tensor weight, at::Tensor block_tables,
                                     at::Tensor seq_lens, at::Tensor cur_lens,
                                     at::Tensor all_scores, at::Tensor slot_counts,
                                     at::Tensor round0_hist, at::Tensor workspace,
                                     int64_t mode, int64_t row_start, int64_t row_rows,
                                     at::Tensor page_shard_pos_pages);
void paged_mqa_logits_scores_fp8_kunpeng(at::Tensor q, at::Tensor cur_kv_cache,
                                         at::Tensor k_scale, at::Tensor weight,
                                         at::Tensor block_tables, at::Tensor seq_lens,
                                         at::Tensor cur_lens, at::Tensor all_scores,
                                         at::Tensor slot_counts, at::Tensor round0_hist,
                                         at::Tensor workspace, int64_t mode, int64_t row_start,
                                         int64_t row_rows, at::Tensor page_shard_pos_pages);
void indexer_radix_init_kunpeng(int64_t topk, at::Tensor scoring_seq_lens, int64_t rows_per_seq,
                                at::Tensor state, at::Tensor real_rows);
void indexer_radix_hist_kunpeng(at::Tensor scores, at::Tensor slot_counts, at::Tensor state,
                                int64_t digit, at::Tensor hist);
void indexer_radix_select_kunpeng(at::Tensor hist_gathered, int64_t num_ranks, int64_t topk,
                                  int64_t tie_cap, int64_t digit, at::Tensor gathered_rows, at::Tensor state,
                                  at::Tensor counts, at::Tensor flag);
void indexer_radix_emit_kunpeng(at::Tensor scores, at::Tensor slot_counts, at::Tensor pos_pages,
                                int64_t block_size, int64_t rows_per_seq, at::Tensor state, at::Tensor ids,
                                at::Tensor ids_n, at::Tensor ties, at::Tensor ties_n);
void indexer_radix_finish_kunpeng(at::Tensor counts, at::Tensor state, int64_t topk, at::Tensor output,
                                  at::Tensor tie_buf);
void shm_scatter_topk_kunpeng(at::Tensor ids, at::Tensor ids_n, at::Tensor ties, at::Tensor ties_n,
                              at::Tensor counts, at::Tensor state, int64_t topk, int64_t num_ranks,
                              at::Tensor output, at::Tensor tie_buf);
void shm_allgather_rows_kunpeng(at::Tensor input, at::Tensor output, at::Tensor rows);
void shm_allgather_if_kunpeng(at::Tensor input, at::Tensor output, at::Tensor flag, at::Tensor rows);

void fake_indexer_topk_kunpeng(const at::Tensor &seq_lens, int64_t topk, at::Tensor indices);
void fake_indexer_topk_mtp_kunpeng(const at::Tensor &seq_lens, const c10::optional<at::Tensor> &extend_seq_lens,
                                   int64_t num_rows, int64_t topk, at::Tensor indices);

void batched_bgemm_kunpeng(at::Tensor input, at::Tensor weight, at::Tensor output, at::Tensor workspace);

at::Tensor batched_bgemm_prepack_kunpeng(const at::Tensor &weight);

std::tuple<int64_t, int64_t> get_flash_attention_block_kunpeng();
int64_t get_flash_attention_thread_num();

void flash_attention_k_block_pack_kunpeng(int64_t kv_len, int64_t num_heads, int64_t qk_head_dim, int64_t output_len,
                                          int64_t input_stride0, int64_t input_stride1, at::Tensor input,
                                          at::Tensor output);

void flash_attention_v_block_pack_kunpeng(int64_t kv_len, int64_t num_heads, int64_t vo_head_dim, int64_t output_len,
                                          int64_t input_stride0, int64_t input_stride1, at::Tensor input,
                                          at::Tensor output);

void flash_attention_kunpeng(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor out, at::Tensor pack_attn_q,
                             at::Tensor pack_attn_k, at::Tensor pack_attn_v, at::Tensor attn_s,
                             at::Tensor attn_out_block_old, at::Tensor attn_out_block_new,
                             at::Tensor attn_max_block_old, at::Tensor attn_max_block_new,
                             at::Tensor attn_base_block_old, at::Tensor attn_base_block_new, bool causal,
                             double softmax_scale, at::Tensor query_start_loc, at::Tensor key_start_loc,
                             int64_t chunked_prefill_size, std::vector<int64_t> seq_lens, std::vector<int64_t> cur_lens,
                             bool is_kv_packed);

void varlen_attention_kunpeng(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor out, bool causal,
                              double softmax_scale, at::Tensor query_start_loc, at::Tensor key_start_loc);

void flash_attention_with_workspace(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor out, at::Tensor workspace,
                                    bool causal, double softmax_scale, at::Tensor query_start_loc,
                                    at::Tensor key_start_loc, int64_t chunked_prefill_size,
                                    std::vector<int64_t> seq_lens, std::vector<int64_t> cur_lens);

void vision_rope_pad_kunpeng(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor cos, at::Tensor sin,
                             at::Tensor padded_q, at::Tensor padded_k, at::Tensor padded_v);

void gather_split_latent_paged_kunpeng(
    at::Tensor latent_cache, at::Tensor block_table, at::Tensor extend_seq_lens,
    at::Tensor prefix_lens,
    at::Tensor kv_a, at::Tensor k_pe,
    int64_t page_size, int64_t kv_lora_rank, int64_t qk_rope_head_dim,
    int64_t total_kv);

void gather_split_latent_paged_quant_kunpeng(
    at::Tensor latent_cache, at::Tensor block_table, at::Tensor extend_seq_lens,
    at::Tensor prefix_lens,
    at::Tensor kv_a_int8, at::Tensor kv_a_scale, at::Tensor k_pe,
    int64_t page_size, int64_t kv_lora_rank, int64_t qk_rope_head_dim,
    int64_t total_kv);

void quant_rows_kunpeng(
    at::Tensor input, at::Tensor extend_seq_lens, at::Tensor prefix_lens,
    at::Tensor out, at::Tensor scale);

void s8_gemm_pack_rows_kunpeng(
    at::Tensor input, at::Tensor extend_seq_lens, at::Tensor prefix_lens,
    at::Tensor out, int64_t split_r, int64_t split_c);

void s8_s8_packed_gemm_bf16_dq_rows_kunpeng(
    at::Tensor input, at::Tensor weight, at::Tensor weight_scale,
    at::Tensor scale, at::Tensor workspace,
    at::Tensor extend_seq_lens, at::Tensor prefix_lens,
    at::Tensor output, int64_t tile_m, int64_t tile_n, int64_t tile_k);

void cat_rows_kunpeng(
    at::Tensor a, at::Tensor b, at::Tensor extend_seq_lens,
    at::Tensor prefix_lens, at::Tensor out, int64_t dim);

void contiguous_rows_kunpeng(
    at::Tensor x, at::Tensor extend_seq_lens, at::Tensor prefix_lens,
    at::Tensor out);

void bf16_gemm_pack_rows_kunpeng(
    at::Tensor input, at::Tensor extend_seq_lens, at::Tensor prefix_lens,
    at::Tensor out, int64_t split_c);

void bf16_packed_gemm_rows_kunpeng(
    at::Tensor input, at::Tensor weight, at::Tensor workspace,
    at::Tensor extend_seq_lens, at::Tensor prefix_lens,
    at::Tensor output);

// === Memory operator definition ===
at::Tensor hbw_allocator_kunpeng(int64_t size, int64_t numa_node);

void hbw_destroy_kunpeng(at::Tensor ptr_tensor);

// === MOE operator definition ===
at::Tensor bf16_linear_kunpeng(const at::Tensor &input, const at::Tensor &weight, const at::Tensor &bias);

void bf16_gemm_prepack_kunpeng(at::Tensor &weight, int64_t batch_size);

void grouped_topk_kunpeng(at::Tensor router_logits, at::Tensor token_weights, at::Tensor token_ids, int64_t topk,
                          int64_t num_expert_group, int64_t topk_group, const c10::optional<at::Tensor> bias,
                          const c10::optional<at::Tensor> experts_offset, bool renormalize, bool scoring_func_sigmoid,
                          bool moe_balance, int64_t v2, int64_t num_fused_shared_experts,
                          double routed_scaling_factor);

void moe_comm_create_kunpeng(int64_t process_group_ptr);

void moe_comm_create_all_kunpeng(int64_t global_pg_ptr, int64_t sub_pg_ptr);

void moe_comm_finalize_kunpeng();

void moe_comm_barrier_kunpeng();

void shm_fence_kunpeng(int64_t attn_tp_size);

// PP P2P communication (implemented in comm/pp_comm.cpp)
void pp_comm_init_kunpeng(at::Tensor buffer, int64_t process_group_ptr, at::Tensor pp_ranks);

void pp_comm_finalize_kunpeng();

// Batch mode PP communication
void pp_copy_to_buffer_kunpeng(at::Tensor tensor, int64_t offset);

void pp_copy_from_buffer_kunpeng(at::Tensor tensor, int64_t offset);

void pp_send_batch_kunpeng(int64_t dest_rank, int64_t send_offset, int64_t total_size);

void pp_recv_batch_kunpeng(int64_t src_rank, int64_t recv_offset);

int64_t pp_get_output_send_offset_kunpeng(int64_t dest_rank);

int64_t pp_get_output_recv_offset_kunpeng(int64_t src_rank);

// Unified PP message channel (pyobj / tensor metadata / ack), see comm/pp_comm.cpp
void pp_send_msg_kunpeng(at::Tensor payload, int64_t kind, int64_t dest_rank);

std::vector<at::Tensor> pp_recv_msg_kunpeng(int64_t src_rank);

int64_t pp_try_peek_msg_kunpeng(int64_t src_rank);

// Fused PP batch + flow-control ops, see comm/pp_comm.cpp
int64_t pp_inflight_kunpeng(int64_t dst_rank);

void pp_send_tensor_batch_kunpeng(int64_t dest_rank, at::TensorList tensors);

void pp_recv_batch_copy_kunpeng(int64_t src_rank, at::Tensor offsets, at::TensorList out_tensors);

// Fused pyobj bundle send (coalesce multiple consensus lists into one slot);
// sub_kind rides in the frame header so receivers demux without unpickling.
// Bundles are received through pp_recv_msg_kunpeng like any other frame.
void pp_send_pyobjs_bundle_kunpeng(int64_t dest_rank, at::TensorList payloads, int64_t sub_kind);

void broadcast_kunpeng_create(int64_t pg_ptr, int64_t max_buf_bytes);

at::Tensor broadcast_kunpeng_pyobj(at::Tensor payload, int64_t rank, int64_t root, int64_t pg_ptr);

void broadcast_kunpeng_finalize();

void rdma_allgather_full_init_kunpeng(at::Tensor send_buf, int64_t send_size, at::Tensor recv_buf, int64_t recv_size);

void rdma_allgather_full_kunpeng(at::Tensor send_buf, int64_t send_size, at::Tensor recv_buf, int64_t recv_size);

void rdma_allgather_full_finalize_kunpeng();

void moe_dispatch_init_kunpeng(at::Tensor dispatch_send_buf, at::Tensor recv_src_info, at::Tensor recv_src_info_bak,
                               int64_t num_experts, int64_t num_max_dispatch_tokens_per_rank, int64_t hidden,
                               int64_t num_tokens, int64_t recv_src_info_count, int64_t dtp, int64_t multiple,
                               at::Tensor dispatch_recv_buf);

void moe_combine_init_kunpeng(at::Tensor combine_send_buf, at::Tensor combined_x, int64_t num_tokens,
                              int64_t num_experts, int64_t num_max_dispatch_tokens_per_rank, int64_t num_topk,
                              int64_t hidden, int64_t local_rank, int64_t local_size, at::Tensor combine_recv_buf,
                              bool use_static_route, int64_t combine_reg_size);

void moe_dispatch_send_kunpeng(at::Tensor x, at::Tensor topk_idx, int64_t num_experts,
                               int64_t num_max_dispatch_tokens_per_rank, at::Tensor parallel_policy, int64_t num_tokens,
                               int64_t batch_id);

void moe_dispatch_recv_kunpeng(int64_t batch_id);

void moe_dispatch_finalize_kunpeng();

void moe_combine_send_kunpeng(at::Tensor x, at::Tensor count, at::Tensor src_info, at::Tensor src_info_bak,
                              int64_t num_max_dispatch_tokens_per_rank, int64_t num_experts, int64_t hidden,
                              at::Tensor parallel_sizes, int64_t batch_id, at::Tensor combined_x, at::Tensor topk_idx,
                              at::Tensor topk_weights, int64_t num_tokens, int64_t num_topk, bool enable_allgather);

void moe_combine_recv_kunpeng(at::Tensor combined_x, at::Tensor topk_idx, at::Tensor topk_weights, int64_t num_tokens,
                              int64_t num_max_dispatch_tokens_per_rank, int64_t num_topk, int64_t hidden,
                              int64_t batch_id);

void moe_combine_finalize_kunpeng();

void igemm_fusedmoe_gateup_kunpeng(at::Tensor act, at::Tensor scale, at::Tensor experts_w13,
                                   at::Tensor experts_w13_scale, at::Tensor token_ids, at::Tensor experts_offset,
                                   at::Tensor moe_gateup, at::Tensor tmpx, at::Tensor tmpy, at::Tensor tmp_scales);

void igemm_fusedmoe_down_kunpeng(at::Tensor moe_silu_int8, at::Tensor experts_w2, at::Tensor moe_silu_scale,
                                 at::Tensor experts_w2_scale, at::Tensor token_ids, at::Tensor experts_offset,
                                 at::Tensor moe_down, at::Tensor tmpx, at::Tensor tmpy, at::Tensor tmp_scales);

int64_t topk_convert_kunpeng(at::Tensor count, at::Tensor src_info, at::Tensor src_info_bak, at::Tensor token_ids,
                             at::Tensor experts_offset, int64_t num_ranks, int64_t num_local_experts,
                             int64_t num_max_dispatch_tokens_per_rank, int64_t max_tokens, int64_t multiple,
                             bool is_prefill);

void record_expert_activation_kunpeng(at::Tensor experts_offset, at::Tensor counter,
                                      int64_t layer_id, int64_t num_local_experts);

void record_padded_expert_activation_kunpeng(at::Tensor topk_ids, at::Tensor num_token_non_padded,
                                             at::Tensor counter, int64_t layer_id,
                                             int64_t num_experts, int64_t slice_offset);

void moe_etp_dispatch_share_kunpeng(at::Tensor packed_recv_x, at::Tensor token_ids,
                                    at::Tensor experts_offset, at::Tensor dense_buf,
                                    at::Tensor etp_experts_offset, at::Tensor etp_total,
                                    at::Tensor etp_seq, int64_t row_bytes, int64_t moe_tp_size);

void moe_etp_reduce_kunpeng(at::Tensor moe_down, at::Tensor etp_total, at::Tensor etp_seq,
                            int64_t hidden, int64_t moe_tp_size);

void moe_etp_silu_quant_publish_pair_kunpeng(at::Tensor gateup, at::Tensor experts_offset, at::Tensor silu_buf,
                                             at::Tensor peak_buf, at::Tensor scale_buf, at::Tensor etp_seq,
                                             int64_t moe_tp_size);

void moe_etp_down_reduce_scatter_kunpeng(at::Tensor partial, at::Tensor moe_down, at::Tensor etp_total,
                                         at::Tensor etp_seq, int64_t hidden, int64_t moe_tp_size);

void etp_remap_topk_ids_kunpeng(at::Tensor topk_ids, at::Tensor topk_ids_index_buf,
                                int64_t num_tokens, int64_t topk, int64_t num_local_experts,
                                int64_t moe_tp_size);

void load_balance_padded_tokens_kunpeng(at::Tensor topk_ids, at::Tensor topk_weights, at::Tensor num_token_non_padded,
                                        int64_t num_experts, int64_t topk, bool force_balance,
                                        int64_t expert_offset, int64_t slice_offset);

at::Tensor get_expert_load_stats_kunpeng();

void multinomial_kunpeng(const at::Tensor &probs, at::Tensor out, int64_t num_samples, bool replacement);

void argmax_kunpeng(const at::Tensor prob_distribution, at::Tensor token_ids, at::Tensor token_probs, int64_t height,
                    int64_t width);

void softmax_kunpeng(const at::Tensor logits, const at::Tensor temperatures, at::Tensor probs);
 
void top_k_top_p_sampling_from_probs_kunpeng(
    const at::Tensor probs, const at::Tensor top_ks, const at::Tensor top_ps,
    const at::Tensor min_ps, bool need_min_p_sampling,
    at::Tensor token_ids, at::Tensor token_probs);

// === Local dispatch/combine (intra-node SHM, no RDMA) ===
void moe_local_dispatch_init_kunpeng(at::Tensor dispatch_send_buf, at::Tensor combined_x,
                                     int64_t local_rank, int64_t local_size);
void moe_local_dispatch_kunpeng(at::Tensor topk_idx, at::Tensor token_ids, at::Tensor experts_offset,
                                at::Tensor token_src, at::Tensor packed_recv_x, at::Tensor dispatch_send_buf,
                                int64_t num_experts, int64_t num_local_experts, int64_t num_tokens,
                                int64_t batch_size, int64_t hidden);
void moe_local_combine_send_kunpeng(at::Tensor moe_down, at::Tensor token_ids, at::Tensor experts_offset,
                                    at::Tensor token_src, at::Tensor combined_x, at::Tensor topk_idx,
                                    int64_t num_local_experts, int64_t hidden,
                                    int64_t batch_size);
void moe_local_combine_recv_kunpeng(at::Tensor combined_x, at::Tensor topk_idx, at::Tensor topk_weights,
                                   int64_t num_local_experts, int64_t hidden, int64_t batch_size);
void moe_local_sum_kunpeng(at::Tensor moe_down, at::Tensor topk_ids_index, at::Tensor topk_weights,
                           at::Tensor token_weights, at::Tensor token_ids, at::Tensor output,
                           int64_t num_local_experts, int64_t hidden, int64_t batch_size);

// === SHM operator declarations ===
void shm_pool_create_kunpeng(int64_t intra_node_pg, int64_t intra_socket_pg, int64_t intra_die_pg, int64_t shm_size_mb);

void shm_pool_destroy_kunpeng();
std::vector<int64_t> shared_hbw_info_kunpeng();
std::vector<int64_t> shared_hbw_lease_info_kunpeng();
at::Tensor shared_hbw_backing_kunpeng(int64_t expected_bytes);
at::Tensor shared_hbw_slice_kunpeng(int64_t offset, int64_t bytes);

bool is_shm_tensor(at::Tensor tensor);

int64_t shm_remaining_bytes_kunpeng();

at::Tensor create_shm_tensor_kunpeng(at::ScalarType dtype, c10::ArrayRef<int64_t> shape);

at::Tensor get_or_create_shm_tensor(int64_t dim, int64_t bs);

void shm_reduce_scatter_init_kunpeng();

void shm_reduce_scatter_kunpeng(at::Tensor input);

void shm_reduce_scatter_finalize_kunpeng();

void shm_allgather_init_kunpeng();

void shm_batched_allgather_init_kunpeng(int64_t dim);

void shm_dual_allgather_kunpeng(at::Tensor src0_tensor, at::Tensor dst0_tensor, at::Tensor src1_tensor,
                                at::Tensor dst1_tensor);

void shm_allgather_kunpeng(at::Tensor input, at::Tensor output);

void shm_batched_allgather_kunpeng(at::Tensor input, at::Tensor output, int64_t comm_size);

void shm_allgather_finalize_kunpeng();

void shm_allreduce_init_kunpeng(int64_t max_num_elements);

void shm_allreduce_kunpeng(at::Tensor input);

void shm_rdma_allreduce_kunpeng(at::Tensor input);

void shm_allreduce_min_int8_kunpeng(at::Tensor input, at::Tensor group_ranks);

void shm_allreduce_min_int8_init_kunpeng(int64_t max_elements);

void shm_allreduce_min_int8_finalize_kunpeng();

void shm_allreduce_finalize_kunpeng();

// SHM MLA Alltoall operators
void shm_mla_alltoall_init_kunpeng(int64_t group_size, int64_t max_tokens, int64_t qk_head_dim, int64_t kv_lora_rank,
                                   int64_t num_local_heads, int64_t num_heads);

void shm_mla_q_alltoall_kunpeng(at::Tensor q_tensor, at::Tensor out_tensor);

void shm_mla_o_alltoall_kunpeng(at::Tensor o_tensor, at::Tensor out_tensor);

void shm_mla_alltoall_finalize_kunpeng();

// SHM MLA long-context alltoall operators (decode context parallelism, comm8)
void shm_mla_alltoall_long_context_init_kunpeng(int64_t group_size, int64_t max_batch, int64_t kv_lora_rank,
                                                int64_t num_local_heads, int64_t num_heads);

// Persistent SHM region views for the direct-write flash MLA (call once
// eagerly; returns (o_base, lse_base) from_blob tensors).
std::tuple<at::Tensor, at::Tensor> lc_stage_base_buffers_kunpeng();

// Mark empty local shards (real_topk_length == 0) with LSE = +INFINITY.
void lc_mark_empty_lse_kunpeng(at::Tensor lse_tensor, at::Tensor real_topk_length_tensor);

// Zero-copy pure-read exchange over the persistent SHM regions.
void shm_mla_o_alltoall_long_context_kunpeng(at::Tensor o_out_tensor, at::Tensor lse_out_tensor);

void shm_mla_alltoall_long_context_finalize_kunpeng();

// SHM MLA long-context partial-output reduce (online-softmax merge over cp)
void flash_mla_reduce_kunpeng(at::Tensor input_tensor, at::Tensor softmax_lse_tensor, at::Tensor out_tensor);

// === Embedding operator definition ===
at::Tensor embedding_kunpeng(at::Tensor indices, at::Tensor weight, at::Tensor output, int64_t org_vocab_start,
                             int64_t org_vocab_end, int64_t num_org_vocab_padding, int64_t added_vocab_start,
                             int64_t added_vocab_end);

void build_tree_kernel_kunpeng(at::Tensor parent_list, at::Tensor top_scores_index, at::Tensor seq_lens,
                               at::Tensor tree_mask, at::Tensor positions, at::Tensor retrieve_index,
                               at::Tensor retrieve_next_token, at::Tensor retrieve_next_sibling, int64_t topk,
                               int64_t spec_steps, int64_t num_verify_tokens, int64_t tree_mask_mode,
                               int64_t seq_lens_sum);

void verify_tree_greedy_kunpeng(at::Tensor predicts, at::Tensor accept_index, at::Tensor accept_token_num,
                                at::Tensor candidates, at::Tensor retrieve_index, at::Tensor retrieve_next_token,
                                at::Tensor retrieve_next_sibling, at::Tensor target_predict);


void pad_q_left_mtp_kunpeng(at::Tensor q_heads, at::Tensor ext_lens, at::Tensor q_padded,
                            int64_t fill_value);

void unpad_o_right_mtp_kunpeng(at::Tensor o_padded, at::Tensor ext_lens, at::Tensor o_flat);

void fill_mtp_pad_prefix_kunpeng(at::Tensor dst, at::Tensor ext_lens, int64_t fill_value);

void repeat_interleave_kunpeng(at::Tensor x, at::Tensor out, int64_t repeats);

// MTP performance kernels (kutacc::parallel_for, not graph ops)
void draft_ids_kunpeng(at::Tensor logits, at::Tensor topk_index);
void softmax_topk_kunpeng(at::Tensor logits, at::Tensor topk_p, at::Tensor topk_index,
                          int64_t prf_vecs);

void alloc_extend_kernel_kunpeng(at::Tensor prefix_lens, at::Tensor seq_lens, at::Tensor last_loc,
                                 at::Tensor free_pages, at::Tensor out_indices, int64_t page_size);

void assign_req_to_token_pool_native_kunpeng(at::Tensor req_pool_indices, at::Tensor req_to_token,
                                             at::Tensor start_offset, at::Tensor end_offset,
                                             at::Tensor out_cache_loc, int64_t batch_size);

void get_last_loc_kunpeng(at::Tensor req_to_token, at::Tensor req_pool_indices,
                          at::Tensor prefix_lens, at::Tensor out);

void assign_draft_cache_locs_kunpeng(at::Tensor req_pool_indices, at::Tensor req_to_token,
                                     at::Tensor seq_lens, at::Tensor out_cache_loc,
                                     int64_t speculative_num_steps);

void create_extend_after_decode_kunpeng(at::Tensor verified_id, at::Tensor seq_lens,
                                        at::Tensor accept_lens, at::Tensor positions,
                                        at::Tensor new_verified_id);

void compute_position_kunpeng(at::Tensor extend_prefix_lens, at::Tensor extend_seq_lens,
                              at::Tensor positions, at::Tensor extend_start_loc);

// verify_mtp_kunpeng: single fused 920F topk==1 verify kernel (argmax +
// greedy accept + finish + evict page-align + compact + scatter + seq_lens).
// Standard (target-only) sampling support: greedy callers pass empty
// temperatures/top_ks/top_ps/coins/coins_final tensors.
std::vector<at::Tensor> verify_mtp_kunpeng(
    at::Tensor logits, at::Tensor hidden, at::Tensor candidates,
    at::Tensor retrieve_index, at::Tensor seq_lens, at::Tensor out_cache_loc,
    at::Tensor output_ids_len, at::Tensor max_new_tokens, at::Tensor vocab_size,
    at::Tensor stop_ids_flat, at::Tensor stop_ids_off,
    at::Tensor eos_ids_flat, at::Tensor eos_ids_off,
    at::Tensor ignore_eos, int64_t nv, int64_t page_size,
    at::Tensor req_pool_indices, at::Tensor req_to_token, at::Tensor seq_lens_cpu,
    at::Tensor temperatures, at::Tensor top_ks, at::Tensor top_ps,
    double threshold_single, double threshold_acc,
    at::Tensor coins, at::Tensor coins_final);
std::vector<at::Tensor> verify_mtp_compact_kunpeng(
    at::Tensor logits, at::Tensor hidden, at::Tensor candidates,
    at::Tensor retrieve_index, at::Tensor seq_lens, at::Tensor out_cache_loc,
    at::Tensor output_ids_len, at::Tensor max_new_tokens, at::Tensor vocab_size,
    at::Tensor stop_ids_flat, at::Tensor stop_ids_off,
    at::Tensor eos_ids_flat, at::Tensor eos_ids_off,
    at::Tensor ignore_eos, int64_t nv, int64_t page_size,
    at::Tensor req_pool_indices, at::Tensor req_to_token, at::Tensor seq_lens_cpu,
    at::Tensor temperatures, at::Tensor top_ks, at::Tensor top_ps,
    double threshold_single, double threshold_acc,
    at::Tensor coins, at::Tensor coins_final, bool tokens_only, int64_t shard);

// gather_index_kunpeng: parallel row gather replacing the two aten::index ops.
void gather_index_kunpeng(at::Tensor src_logits, at::Tensor src_hidden,
                          at::Tensor indices, at::Tensor out_logits,
                          at::Tensor out_hidden);

// pp_mtp_check_finish_kunpeng: non-last PP rank replica of the last rank's
// in-kernel finish detection (shared check_finish_token predicate, one
// parallel_for; verdict tensors only, inputs never mutated).
std::vector<at::Tensor> pp_mtp_check_finish_kunpeng(
    at::Tensor accepted_tokens, at::Tensor num_accepted, at::Tensor out_ids_len,
    at::Tensor max_new_tokens, at::Tensor vocab_size,
    at::Tensor stop_ids_flat, at::Tensor stop_ids_off,
    at::Tensor eos_ids_flat, at::Tensor eos_ids_off, at::Tensor ignore_eos);

// evict_rejected_drafts_kunpeng: non-last PP rank replica of the last
// rank's rejected-slot eviction (evict mask + page alignment + free-slot
// compact in one parallel kernel).
at::Tensor evict_rejected_drafts_kunpeng(at::Tensor num_accepted, at::Tensor out_cache_loc,
                                         at::Tensor seq_lens, int64_t draft_token_num,
                                         int64_t page_size);

void register_graph_kernels();

TORCH_LIBRARY_FRAGMENT(sgl_kernel, m)
{
    // quant
    m.def("quant_kunpeng(Tensor input, Tensor(a!) out, Tensor(b!) scale) -> ()");
    m.impl("quant_kunpeng", quant_kunpeng);

    // rmsnorm
    m.def(
        "rmsnorm_kunpeng(Tensor acts, Tensor weights, float eps, "
        "Tensor outs) -> ()");
    m.impl("rmsnorm_kunpeng", rmsnorm_kunpeng);

    // layernorm (SVE; DSA indexer k_norm -- LayerNorm WITH bias, unlike
    // the RMSNorm family above)
    m.def(
        "layernorm_kunpeng(Tensor acts, Tensor weights, Tensor bias, float eps, "
        "Tensor(a!) outs) -> ()");
    m.impl("layernorm_kunpeng", layernorm_kunpeng);

    m.def(
        "fused_add_rmsnorm_kunpeng(Tensor acts, Tensor residual, Tensor weights, float eps, "
        "Tensor outs) -> ()");
    m.impl("fused_add_rmsnorm_kunpeng", fused_add_rmsnorm_kunpeng);

    m.def(
        "rmsnorm_quant_kunpeng(Tensor acts, Tensor weights, float eps, "
        "Tensor outs, Tensor scales) -> ()");
    m.impl("rmsnorm_quant_kunpeng", rmsnorm_quant_kunpeng);

    m.def(
        "fused_add_rmsnorm_quant_kunpeng(Tensor acts, Tensor residual, "
        "Tensor weights, float eps, Tensor outs, Tensor scales) -> ()");
    m.impl("fused_add_rmsnorm_quant_kunpeng", fused_add_rmsnorm_quant_kunpeng);

    m.def("silu_mul_quant_kunpeng(Tensor gateup, Tensor(a!) outs, Tensor(b!) scales) -> ()");
    m.impl("silu_mul_quant_kunpeng", silu_mul_quant_kunpeng);

    m.def("mul_scalar_add_kunpeng(Tensor input, Tensor(a!) out, float alpha) -> ()");
    m.impl("mul_scalar_add_kunpeng", mul_scalar_add_kunpeng);

    // s8_gemm_pack
    m.def(
        "s8_gemm_pack_kunpeng(Tensor input, Tensor(a!) out, int split_r, int split_c, int ldc=0, bool with_idx=False, "
        "Tensor? idx=None) -> ()");
    m.impl("s8_gemm_pack_kunpeng", s8_gemm_pack_kunpeng);

    // igemm tiling plan
    m.def("init_tiling() -> ()");
    m.impl("init_tiling", init_tiling);

    m.def("igemm_find_optimal_tiling_plan(int M, int N, int K) -> (int, int, int)");
    m.impl("igemm_find_optimal_tiling_plan", igemm_find_optimal_tiling_plan);

    // bgemm tiling plan
    m.def("bgemm_find_optimal_tiling_plan(int M, int N, int K) -> (int, int, int)");
    m.impl("bgemm_find_optimal_tiling_plan", bgemm_find_optimal_tiling_plan);

    // s8_s8_packed_gemm_bf16_dq
    m.def(
        "s8_s8_packed_gemm_bf16_dq_kunpeng(Tensor input, Tensor weight, Tensor weight_scale, Tensor scale, "
        "Tensor(a!) output, Tensor workspace, int tile_m, int tile_n, int tile_k) -> ()");
    m.impl("s8_s8_packed_gemm_bf16_dq_kunpeng", s8_s8_packed_gemm_bf16_dq_kunpeng);

    // s8_s8_gemm_bf16_dq (left matrix packed on-the-fly)
    m.def(
        "s8_s8_gemm_bf16_dq_kunpeng(Tensor act, Tensor(a!) input_ptr, Tensor weight, Tensor act_scale, "
        "Tensor weight_scale, Tensor(a!) output, Tensor workspace, int tile_m, int tile_n, int tile_k) -> ()");
    m.impl("s8_s8_gemm_bf16_dq_kunpeng", s8_s8_gemm_bf16_dq_kunpeng);

    m.def("s8_s8_gemm_bf16_dq_tmpc_size_kunpeng(int M, int N, int K, int tile_m, int tile_n, int tile_k) -> int");
    m.impl("s8_s8_gemm_bf16_dq_tmpc_size_kunpeng", s8_s8_gemm_bf16_dq_tmpc_size_kunpeng);

    // bf16 gemm pack
    m.def("bf16_gemm_pack_kunpeng(Tensor input, Tensor(a!) out, int split_r, int split_c) -> ()");
    m.impl("bf16_gemm_pack_kunpeng", bf16_gemm_pack_kunpeng);

    // bgemm
    m.def(
        "bf16_packed_gemm_kunpeng(Tensor input, Tensor weight, Tensor(a!) output, Tensor workspace, int num_threads) "
        "-> ()");
    m.impl("bf16_packed_gemm_kunpeng", bf16_packed_gemm_kunpeng);

    // bgemm with caller-provided tiling (decode tiling autotuner only)
    m.def(
        "bf16_packed_gemm_tiled_kunpeng(Tensor input, Tensor weight, Tensor(a!) output, Tensor workspace, "
        "int tile_m, int tile_n, int tile_k) -> ()");
    m.impl("bf16_packed_gemm_tiled_kunpeng", bf16_packed_gemm_tiled_kunpeng);

    // KuPL-pool L2/L3 flush for the decode tiling autotuner
    m.def("cache_flush_kunpeng(Tensor buffer) -> ()");
    m.impl("cache_flush_kunpeng", cache_flush_kunpeng);

    // bgemm, fp32 output (fp32 K-split partials + fp32 store)
    m.def(
        "bf16_packed_gemm_f32_kunpeng(Tensor input, Tensor weight, Tensor(a!) output, Tensor workspace, int "
        "num_threads) -> ()");
    m.impl("bf16_packed_gemm_f32_kunpeng", bf16_packed_gemm_f32_kunpeng);

    // bmm prepack
    m.def("bf16_bmm_prepack_kunpeng(Tensor weight, int batch_size) -> Tensor");
    m.impl("bf16_bmm_prepack_kunpeng", bf16_bmm_prepack_kunpeng);

    // bmm compute
    m.def("bmm_kunpeng(Tensor input, Tensor weight, Tensor(a!) out) -> ()");
    m.impl("bmm_kunpeng", bmm_kunpeng);

    // batched gemm pack
    m.def("batched_gemm_pack_allthreads_kunpeng(Tensor input, Tensor(a!) out) -> ()");
    m.impl("batched_gemm_pack_allthreads_kunpeng", batched_gemm_pack_allthreads_kunpeng);

    // batched gemm woq s8
    m.def(
        "batched_gemm_woqs8_allthreads_kunpeng(Tensor act, Tensor weight, Tensor rscale, Tensor cscale, Tensor(a!) "
        "out) "
        "-> ()");
    m.impl("batched_gemm_woqs8_allthreads_kunpeng", batched_gemm_woqs8_allthreads_kunpeng);

    // rope
    m.def(
        "rope_kunpeng(Tensor position_ids, Tensor q, Tensor k, Tensor(a!) q_out, Tensor(b!) k_out, Tensor "
        "cos_sin_cache) "
        "-> ()");
    m.impl("rope_kunpeng", rope_kunpeng);

    // Flash MLA metadata lifecycle management
    m.def("flash_mla_meta_create_kunpeng() -> Tensor");
    m.impl("flash_mla_meta_create_kunpeng", flash_mla_meta_create_kunpeng);

    // Flash MLA (decode attention kernel)
    m.def("flash_mla_meta_destroy_kunpeng(Tensor meta_tensor) -> Tensor");
    m.impl("flash_mla_meta_destroy_kunpeng", flash_mla_meta_destroy_kunpeng);

    m.def(
        "flash_mla_dense_decode_kunpeng(Tensor q, Tensor kcache, Tensor? vcache, "
        "Tensor block_table, Tensor seqlens_kv, "
        "Tensor o, Tensor softmax_lse, "
        "float softmax_scale, bool is_causal, "
        "Tensor extra_buffer=None, Tensor? meta=None) -> ()");
    m.impl("flash_mla_dense_decode_kunpeng", flash_mla_dense_decode_kunpeng);

    m.def(
        "flash_mla_dense_decode_sched_kunpeng(Tensor seqlens_kv, int seqlen_q, int num_heads_q, "
        "int head_dim, int head_dim_v, int page_block_size, bool is_kv_packed,"
        "Tensor? meta=None) -> int");
    m.impl("flash_mla_dense_decode_sched_kunpeng", flash_mla_dense_decode_sched_kunpeng);

    // Dense-mode block_table build (replaces the Python per-page loop).
    m.def(
        "build_block_table_kunpeng(Tensor req_to_token, Tensor req_pool_indices, "
        "Tensor seq_lens, int page_size) -> Tensor");
    m.impl("build_block_table_kunpeng", build_block_table_kunpeng);

    // Sparse (long-context) MLA decode: local-shard attention with top-k indices.
    m.def(
        "flash_mla_sparse_decode_sched_kunpeng(Tensor topk_length, int seqlen_q, int num_heads_q, "
        "int head_dim, int head_dim_v, Tensor? meta=None, int topk=1, int extra_topk=0, "
        "Tensor? extra_topk_length=None) -> int");
    m.impl("flash_mla_sparse_decode_sched_kunpeng", flash_mla_sparse_decode_sched_kunpeng);

    m.def(
        "flash_mla_sparse_decode_kunpeng(Tensor q, Tensor kcache, "
        "Tensor indices, Tensor topk_length, "
        "Tensor? extra_kvcache, Tensor? extra_indices, "
        "Tensor? extra_topk_length, Tensor? attn_sink, "
        "Tensor o, Tensor softmax_lse, "
        "float softmax_scale, "
        "Tensor extra_buffer=None, Tensor? meta=None) -> ()");
    m.impl("flash_mla_sparse_decode_kunpeng", flash_mla_sparse_decode_kunpeng);

    // DSA (NSA) decode: indexer top-k token positions -> flat KV-cache slots
    // (+ per-sequence valid counts) for the sparse flash MLA kernel. Slots
    // are read straight from the req_to_token pool; remapped_block_table
    // carries the HBM page table under block-wise KV swap (undefined
    // otherwise). Direct-write outputs (graph replay discards return
    // values).
    m.def(
        "dsa_topk_slots_kunpeng(Tensor req_to_token, Tensor req_pool_indices, "
        "Tensor? remapped_block_table, Tensor topk_indices, Tensor seq_lens, "
        "int page_size, int row_start, "
        "Tensor(a!) slots, Tensor(b!) topk_length) -> ()");
    m.impl("dsa_topk_slots_kunpeng", dsa_topk_slots_kunpeng);

    // Flat absorbed prefill: merged fake-indexer + position->slot mapping
    // (per-row KV slots for the decode-shaped (rows, 1, H, D) sparse call).
    // Runs at metadata time, outside the graph capture; direct-write outputs.
    m.def(
        "dsa_prefill_slots_kunpeng(Tensor req_to_token, Tensor req_pool_indices, "
        "Tensor? remapped_block_table, Tensor seq_lens, Tensor extend_seq_lens, "
        "int num_rows, int page_size, int topk, "
        "Tensor(a!) slots, Tensor(b!) topk_length) -> ()");
    m.impl("dsa_prefill_slots_kunpeng", dsa_prefill_slots_kunpeng);

    // DSA indexer scoring kernel (kutacc adapter, bf16). mode: 0 =
    // kTokenBalance (prefill), 1 = kSplitKV (decode/verify/draft-extend).
    // row_start/row_rows: TP-sharded scoring window into the effective row
    // stream (row_rows < 0 = to the end; 0/-1 = full stream, legacy).
    m.def(
        "paged_mqa_logits_topk_kunpeng(Tensor q, Tensor cur_kv_cache, "
        "Tensor weight, Tensor block_tables, Tensor seq_lens, Tensor cur_lens, "
        "Tensor(a!) output, Tensor workspace, int topk, int output_coord, "
        "int mode, int row_start, int row_rows) -> ()");
    m.impl("paged_mqa_logits_topk_kunpeng", paged_mqa_logits_topk_kunpeng);
    // Workspace bytes for paged_mqa_logits_topk_kunpeng (kutacc sizes it):
    // per-thread score pairs plus the staged split-KV top-k selection
    // metadata for the largest scored row window the buffer will serve
    // (row_rows, clamped to n_threads; kTokenBalance calls ignore the
    // metadata part -- pass the worker-pool size for a max-size buffer).
    m.def("get_paged_mqa_logits_topk_workspace_size(int max_k_end, int row_rows) -> int");
    m.impl("get_paged_mqa_logits_topk_workspace_size", get_paged_mqa_logits_topk_workspace_size);

    // DSA indexer scoring kernel (kutacc adapter, fp8 e4m3 index-K cache).
    // Same scheduling/window scalars as the bf16 op; cur_kv_cache is uint8
    // e4m3 codes [num_blocks, block_size, D] and k_scale is the uint8
    // ue8m0 per-slot scale [num_slots] (2^(b-127), byte 0 -> 0.0f), folded
    // after the head sum.
    m.def(
        "paged_mqa_logits_topk_fp8_kunpeng(Tensor q, Tensor cur_kv_cache, "
        "Tensor k_scale, Tensor weight, Tensor block_tables, Tensor seq_lens, "
        "Tensor cur_lens, Tensor(a!) output, Tensor workspace, int topk, "
        "int output_coord, int mode, int row_start, int row_rows) -> ()");
    m.impl("paged_mqa_logits_topk_fp8_kunpeng", paged_mqa_logits_topk_fp8_kunpeng);

    // Distributed radix selection of the sharded index-K scoring: scores-only
    // scoring plus the threshold rounds / local filter / scatter / merge. See
    // attention/indexer_radix_select.cpp and comm/scatter.cpp. All direct-write.
    m.def(
        "paged_mqa_logits_scores_kunpeng(Tensor q, Tensor cur_kv_cache, Tensor weight, "
        "Tensor block_tables, Tensor seq_lens, Tensor cur_lens, Tensor(a!) all_scores, "
        "Tensor(b!) slot_counts, Tensor(c!) round0_hist, Tensor workspace, int mode, int row_start, "
        "int row_rows, Tensor page_shard_pos_pages) -> ()");
    m.impl("paged_mqa_logits_scores_kunpeng", paged_mqa_logits_scores_kunpeng);
    m.def(
        "paged_mqa_logits_scores_fp8_kunpeng(Tensor q, Tensor cur_kv_cache, Tensor k_scale, "
        "Tensor weight, Tensor block_tables, Tensor seq_lens, Tensor cur_lens, "
        "Tensor(a!) all_scores, Tensor(b!) slot_counts, Tensor(c!) round0_hist, Tensor workspace, "
        "int mode, int row_start, int row_rows, Tensor page_shard_pos_pages) -> ()");
    m.impl("paged_mqa_logits_scores_fp8_kunpeng", paged_mqa_logits_scores_fp8_kunpeng);
    m.def(
        "indexer_radix_init_kunpeng(int topk, Tensor scoring_seq_lens, int rows_per_seq, "
        "Tensor(a!) state, Tensor(b!) real_rows) -> ()");
    m.impl("indexer_radix_init_kunpeng", indexer_radix_init_kunpeng);
    m.def(
        "indexer_radix_hist_kunpeng(Tensor scores, Tensor slot_counts, Tensor state, int digit, "
        "Tensor(a!) hist) -> ()");
    m.impl("indexer_radix_hist_kunpeng", indexer_radix_hist_kunpeng);
    m.def(
        "indexer_radix_select_kunpeng(Tensor hist_gathered, int num_ranks, int topk, int tie_cap, "
        "int digit, Tensor gathered_rows, Tensor(a!) state, Tensor(b!) counts, Tensor(c!) flag) -> ()");
    m.impl("indexer_radix_select_kunpeng", indexer_radix_select_kunpeng);
    m.def(
        "indexer_radix_emit_kunpeng(Tensor scores, Tensor slot_counts, Tensor pos_pages, int block_size, "
        "int rows_per_seq, Tensor state, Tensor(a!) ids, Tensor(b!) ids_n, Tensor(c!) ties, "
        "Tensor(d!) ties_n) -> ()");
    m.impl("indexer_radix_emit_kunpeng", indexer_radix_emit_kunpeng);
    m.def(
        "indexer_radix_finish_kunpeng(Tensor counts, Tensor state, int topk, Tensor(a!) output, "
        "Tensor tie_buf) -> ()");
    m.impl("indexer_radix_finish_kunpeng", indexer_radix_finish_kunpeng);
    m.def(
        "shm_scatter_topk_kunpeng(Tensor ids, Tensor ids_n, Tensor ties, Tensor ties_n, Tensor counts, "
        "Tensor state, int topk, int num_ranks, Tensor(a!) output, Tensor(b!) tie_buf) -> ()");
    m.impl("shm_scatter_topk_kunpeng", shm_scatter_topk_kunpeng);
    m.def("shm_allgather_rows_kunpeng(Tensor input, Tensor output, Tensor rows) -> ()");
    m.impl("shm_allgather_rows_kunpeng", shm_allgather_rows_kunpeng);
    m.def("shm_allgather_if_kunpeng(Tensor input, Tensor output, Tensor flag, Tensor rows) -> ()");
    m.impl("shm_allgather_if_kunpeng", shm_allgather_if_kunpeng);

    // Owner filter of the sharded index-K store: local row of the slots this
    // rank owns, -1 for every other slot; shape and dtype preserved (compaction
    // would break graph capture). One shape_infer output, like layernorm.
    m.def(
        "index_k_shard_write_locs_kunpeng(Tensor loc, int group_size, int page_size, "
        "int rank, Tensor(a!) out) -> ()");
    m.impl("index_k_shard_write_locs_kunpeng", index_k_shard_write_locs_kunpeng);

    // Local block table + global page table of the private index-K shard.
    // Runs at metadata time, OUTSIDE the graph capture (like
    // build_block_table_kunpeng); the two outputs are graph inputs.
    m.def(
        "index_k_shard_tables_kunpeng(Tensor block_table, Tensor seq_lens, int group_size, "
        "int page_size, int rank, int max_local_pages) -> (Tensor, Tensor)");
    m.impl("index_k_shard_tables_kunpeng", index_k_shard_tables_kunpeng);

    // DSA indexer store-side fp8 quantization: bf16 rows [T, D] -> e4m3
    // codes scattered into the uint8 pool buffer at slots `loc` plus one
    // ue8m0 scale byte per row at the same slot (2^ceil(log2(amax/448)) as
    // 2^(b-127); byte 0 -> 0.0f). Direct-write (graph-replay safe; loc < 0
    // rows are skipped).
    m.def(
        "set_index_k_fp8_buffer_kunpeng(Tensor(a!) kv_buffer, "
        "Tensor(b!) k_scale_buffer, Tensor loc, Tensor cache_k) -> ()");
    m.impl("set_index_k_fp8_buffer_kunpeng", set_index_k_fp8_buffer_kunpeng);

    // Fake indexer (920F DSA bring-up): all-ids selection, exact when
    // seq_len <= index_topk (guarded on the Python side).
    m.def(
        "fake_indexer_topk_kunpeng(Tensor seq_lens, int topk, "
        "Tensor(a!) indices) -> ()");
    m.impl("fake_indexer_topk_kunpeng", fake_indexer_topk_kunpeng);

    // Fake indexer, MTP (TARGET_VERIFY / DRAFT_EXTEND) variant: fixed n
    // query rows per sequence in the [B, n, topk] layout.
    // extend_seq_lens is optional (verify: undefined = all rows live).
    // Direct-write output.
    m.def(
        "fake_indexer_topk_mtp_kunpeng(Tensor seq_lens, Tensor? extend_seq_lens, "
        "int num_rows, int topk, Tensor(a!) indices) -> ()");
    m.impl("fake_indexer_topk_mtp_kunpeng", fake_indexer_topk_mtp_kunpeng);

    // SME bf16 batched GEMM for the bf16 kv_b_proj MLA absorb path
    // (e.g. GLM-5): weight prepacked by batched_bgemm_prepack_kunpeng,
    // caller-provided workspace receives the per-call act pack, compute via
    // batch_bf16_bf16_packed_gemm_bf16.
    m.def(
        "batched_bgemm_kunpeng(Tensor input, Tensor weight, Tensor(a!) output, "
        "Tensor workspace) -> ()");
    m.impl("batched_bgemm_kunpeng", batched_bgemm_kunpeng);

    m.def("batched_bgemm_prepack_kunpeng(Tensor weight) -> Tensor");
    m.impl("batched_bgemm_prepack_kunpeng", batched_bgemm_prepack_kunpeng);

    // Flash attn (prefill attention kernel)
    m.def("get_flash_attention_block_kunpeng() -> (int, int)");
    m.impl("get_flash_attention_block_kunpeng", get_flash_attention_block_kunpeng);

    m.def("get_flash_attention_thread_num() -> int");
    m.impl("get_flash_attention_thread_num", get_flash_attention_thread_num);

    m.def(
        "flash_attention_v_block_pack_kunpeng("
        "int kv_len, int num_heads, int vo_head_dim, "
        "int output_len, int input_stride0, int input_stride1, "
        "Tensor input, Tensor output) -> ()");
    m.impl("flash_attention_v_block_pack_kunpeng", flash_attention_v_block_pack_kunpeng);

    m.def(
        "flash_attention_k_block_pack_kunpeng("
        "int kv_len, int num_heads, int qk_head_dim, "
        "int output_len, int input_stride0, int input_stride1, "
        "Tensor input, Tensor output) -> ()");
    m.impl("flash_attention_k_block_pack_kunpeng", flash_attention_k_block_pack_kunpeng);

    m.def(
        "flash_attention_kunpeng("
        "Tensor q, Tensor k, Tensor v, Tensor out, "
        "Tensor pack_attn_q, Tensor pack_attn_k, Tensor pack_attn_v, "
        "Tensor attn_s, Tensor attn_out_block_old, Tensor attn_out_block_new, "
        "Tensor attn_max_block_old, Tensor attn_max_block_new, "
        "Tensor attn_base_block_old, Tensor attn_base_block_new, "
        "bool causal, float softmax_scale, "
        "Tensor query_start_loc, Tensor key_start_loc, "
        "int chunked_prefill_size, "
        "int[] seq_lens, int[] cur_lens, bool is_kv_packed) -> ()");
    m.impl("flash_attention_kunpeng", flash_attention_kunpeng);

    m.def(
        "varlen_attention_kunpeng("
        "Tensor q, Tensor k, Tensor v, Tensor out, "
        "bool causal, float softmax_scale, "
        "Tensor query_start_loc, Tensor key_start_loc) -> ()");
    m.impl("varlen_attention_kunpeng", varlen_attention_kunpeng);

    m.def(
        "flash_attention_with_workspace("
        "Tensor q, Tensor k, Tensor v, Tensor out, Tensor workspace, "
        "bool causal, float softmax_scale, "
        "Tensor query_start_loc, Tensor key_start_loc, "
        "int chunked_prefill_size, "
        "int[] seq_lens, int[] cur_lens) -> ()");
    m.impl("flash_attention_with_workspace", flash_attention_with_workspace);

    m.def(
        "vision_rope_pad_kunpeng("
        "Tensor q, Tensor k, Tensor v, "
        "Tensor cos, Tensor sin, "
        "Tensor padded_q, Tensor padded_k, Tensor padded_v) -> ()");
    m.impl("vision_rope_pad_kunpeng", vision_rope_pad_kunpeng);

    m.def(
        "gather_split_latent_paged_kunpeng("
        "Tensor latent_cache, Tensor block_table, "
        "Tensor extend_seq_lens, Tensor prefix_lens, "
        "Tensor kv_a, Tensor k_pe, "
        "int page_size, int kv_lora_rank, int qk_rope_head_dim, "
        "int total_kv) -> ()");
    m.impl("gather_split_latent_paged_kunpeng", gather_split_latent_paged_kunpeng);

    m.def(
        "gather_split_latent_paged_quant_kunpeng("
        "Tensor latent_cache, Tensor block_table, "
        "Tensor extend_seq_lens, Tensor prefix_lens, "
        "Tensor kv_a_int8, Tensor kv_a_scale, Tensor k_pe, "
        "int page_size, int kv_lora_rank, int qk_rope_head_dim, "
        "int total_kv) -> ()");
    m.impl("gather_split_latent_paged_quant_kunpeng",
           gather_split_latent_paged_quant_kunpeng);

    m.def(
        "quant_rows_kunpeng("
        "Tensor input, Tensor extend_seq_lens, Tensor prefix_lens, "
        "Tensor out, Tensor scale) -> ()");
    m.impl("quant_rows_kunpeng", quant_rows_kunpeng);

    m.def(
        "s8_gemm_pack_rows_kunpeng("
        "Tensor input, Tensor extend_seq_lens, Tensor prefix_lens, "
        "Tensor out, int split_r, int split_c) -> ()");
    m.impl("s8_gemm_pack_rows_kunpeng", s8_gemm_pack_rows_kunpeng);

    m.def(
        "s8_s8_packed_gemm_bf16_dq_rows_kunpeng("
        "Tensor input, Tensor weight, Tensor weight_scale, Tensor scale, "
        "Tensor workspace, Tensor extend_seq_lens, Tensor prefix_lens, "
        "Tensor output, int tile_m, int tile_n, int tile_k) -> ()");
    m.impl("s8_s8_packed_gemm_bf16_dq_rows_kunpeng",
           s8_s8_packed_gemm_bf16_dq_rows_kunpeng);

    m.def(
        "cat_rows_kunpeng("
        "Tensor a, Tensor b, Tensor extend_seq_lens, Tensor prefix_lens, "
        "Tensor out, int dim) -> ()");
    m.impl("cat_rows_kunpeng", cat_rows_kunpeng);

    m.def(
        "contiguous_rows_kunpeng("
        "Tensor x, Tensor extend_seq_lens, Tensor prefix_lens, "
        "Tensor out) -> ()");
    m.impl("contiguous_rows_kunpeng", contiguous_rows_kunpeng);

    m.def(
        "bf16_gemm_pack_rows_kunpeng("
        "Tensor input, Tensor extend_seq_lens, Tensor prefix_lens, "
        "Tensor out, int split_c) -> ()");
    m.impl("bf16_gemm_pack_rows_kunpeng", bf16_gemm_pack_rows_kunpeng);

    m.def(
        "bf16_packed_gemm_rows_kunpeng("
        "Tensor input, Tensor weight, Tensor workspace, "
        "Tensor extend_seq_lens, Tensor prefix_lens, "
        "Tensor output) -> ()");
    m.impl("bf16_packed_gemm_rows_kunpeng", bf16_packed_gemm_rows_kunpeng);

    // hbw_allocator
    m.def("hbw_allocator_kunpeng(int size, int numa_node) -> Tensor");
    m.impl("hbw_allocator_kunpeng", hbw_allocator_kunpeng);

    m.def("hbw_destroy_kunpeng(Tensor ptr_tensor) -> ()");
    m.impl("hbw_destroy_kunpeng", hbw_destroy_kunpeng);

    // === MOE operator definition ===
    m.def("bf16_linear_kunpeng(Tensor input, Tensor weight, Tensor bias) -> Tensor");
    m.impl("bf16_linear_kunpeng", bf16_linear_kunpeng);

    m.def("bf16_gemm_prepack_kunpeng(Tensor(a!) weight, int batch_size) -> ()");
    m.impl("bf16_gemm_prepack_kunpeng", bf16_gemm_prepack_kunpeng);

    m.def(
        "grouped_topk_kunpeng("
        "Tensor router_logits, Tensor(a!) token_weights, Tensor(b!) token_ids, "
        "int topk, int num_expert_group, int topk_group, "
        "Tensor? bias=None, Tensor? experts_offset=None, "
        "bool renormalize=False, bool scoring_func_sigmoid=False, "
        "bool moe_balance=False, int v2=0, "
        "int num_fused_shared_experts=0, float routed_scaling_factor=0.0) -> ()");
    m.impl("grouped_topk_kunpeng", grouped_topk_kunpeng);

    m.def(
        "load_balance_padded_tokens_kunpeng("
        "Tensor(a!) topk_ids, Tensor(b!) topk_weights, Tensor num_token_non_padded, "
        "int num_experts, int topk, bool force_balance, int expert_offset, "
        "int slice_offset) -> ()");
    m.impl("load_balance_padded_tokens_kunpeng", load_balance_padded_tokens_kunpeng);

    m.def("get_expert_load_stats_kunpeng() -> Tensor");
    m.impl("get_expert_load_stats_kunpeng", get_expert_load_stats_kunpeng);

    m.def("moe_comm_create_kunpeng(int process_group_ptr) -> ()");
    m.impl("moe_comm_create_kunpeng", moe_comm_create_kunpeng);

    m.def("moe_comm_create_all_kunpeng(int global_pg_ptr, int sub_pg_ptr) -> ()");
    m.impl("moe_comm_create_all_kunpeng", moe_comm_create_all_kunpeng);

    m.def("moe_comm_finalize_kunpeng() -> ()");
    m.impl("moe_comm_finalize_kunpeng", moe_comm_finalize_kunpeng);

    m.def("moe_comm_barrier_kunpeng() -> ()");
    m.impl("moe_comm_barrier_kunpeng", moe_comm_barrier_kunpeng);

    m.def("shm_fence_kunpeng(int attn_tp_size) -> ()");
    m.impl("shm_fence_kunpeng", shm_fence_kunpeng);

    // PP P2P communication operators
    m.def("pp_comm_init_kunpeng(Tensor buffer, int process_group_ptr, Tensor pp_ranks) -> ()");
    m.impl("pp_comm_init_kunpeng", pp_comm_init_kunpeng);

    m.def("pp_comm_finalize_kunpeng() -> ()");
    m.impl("pp_comm_finalize_kunpeng", pp_comm_finalize_kunpeng);

    // Batch mode PP communication (tensor batch region)
    m.def("pp_copy_to_buffer_kunpeng(Tensor tensor, int offset) -> ()");
    m.impl("pp_copy_to_buffer_kunpeng", pp_copy_to_buffer_kunpeng);

    m.def("pp_copy_from_buffer_kunpeng(Tensor tensor, int offset) -> ()");
    m.impl("pp_copy_from_buffer_kunpeng", pp_copy_from_buffer_kunpeng);

    m.def("pp_send_batch_kunpeng(int dest_rank, int send_offset, int total_size) -> ()");
    m.impl("pp_send_batch_kunpeng", pp_send_batch_kunpeng);

    m.def("pp_recv_batch_kunpeng(int src_rank, int recv_offset) -> ()");
    m.impl("pp_recv_batch_kunpeng", pp_recv_batch_kunpeng);

    m.def("pp_get_output_send_offset_kunpeng(int dest_rank) -> int");
    m.impl("pp_get_output_send_offset_kunpeng", pp_get_output_send_offset_kunpeng);

    m.def("pp_get_output_recv_offset_kunpeng(int src_rank) -> int");
    m.impl("pp_get_output_recv_offset_kunpeng", pp_get_output_recv_offset_kunpeng);

    // Unified PP message channel (pyobj / tensor metadata / ack)
    m.def("pp_send_msg_kunpeng(Tensor payload, int kind, int dest_rank) -> ()");
    m.impl("pp_send_msg_kunpeng", pp_send_msg_kunpeng);

    m.def("pp_recv_msg_kunpeng(int src_rank) -> Tensor[]");
    m.impl("pp_recv_msg_kunpeng", pp_recv_msg_kunpeng);

    m.def("pp_try_peek_msg_kunpeng(int src_rank) -> int");
    m.impl("pp_try_peek_msg_kunpeng", pp_try_peek_msg_kunpeng);

    // Fused PP batch send/recv + flow control
    m.def("pp_inflight_kunpeng(int dest_rank) -> int");
    m.impl("pp_inflight_kunpeng", pp_inflight_kunpeng);

    m.def("pp_send_tensor_batch_kunpeng(int dest_rank, Tensor[] tensors) -> ()");
    m.impl("pp_send_tensor_batch_kunpeng", pp_send_tensor_batch_kunpeng);

    m.def("pp_recv_batch_copy_kunpeng(int src_rank, Tensor offsets, Tensor[] out_tensors) -> ()");
    m.impl("pp_recv_batch_copy_kunpeng", pp_recv_batch_copy_kunpeng);

    // Fused pyobj bundle send (sub_kind in header; recv goes through pp_recv_msg_kunpeng)
    m.def("pp_send_pyobjs_bundle_kunpeng(int dest_rank, Tensor[] payloads, int sub_kind) -> ()");
    m.impl("pp_send_pyobjs_bundle_kunpeng", pp_send_pyobjs_bundle_kunpeng);

    // kunpeng broadcast (fixed-cap persistent buffer owned by the comm layer)
    m.def("broadcast_kunpeng_create(int pg_ptr, int max_buf_bytes) -> ()");
    m.impl("broadcast_kunpeng_create", broadcast_kunpeng_create);

    m.def("broadcast_kunpeng_pyobj(Tensor payload, int rank, int root, int pg_ptr) -> Tensor");
    m.impl("broadcast_kunpeng_pyobj", broadcast_kunpeng_pyobj);

    m.def("broadcast_kunpeng_finalize() -> ()");
    m.impl("broadcast_kunpeng_finalize", broadcast_kunpeng_finalize);

    // RDMA full-mesh allgather (reuses the comm created by moe_comm_create_kunpeng)
    m.def("rdma_allgather_full_init_kunpeng(Tensor send_buf, int send_size, Tensor recv_buf, int recv_size) -> ()");
    m.impl("rdma_allgather_full_init_kunpeng", rdma_allgather_full_init_kunpeng);

    m.def("rdma_allgather_full_kunpeng(Tensor send_buf, int send_size, Tensor recv_buf, int recv_size) -> ()");
    m.impl("rdma_allgather_full_kunpeng", rdma_allgather_full_kunpeng);

    m.def("rdma_allgather_full_finalize_kunpeng() -> ()");
    m.impl("rdma_allgather_full_finalize_kunpeng", rdma_allgather_full_finalize_kunpeng);

    m.def(
        "moe_dispatch_init_kunpeng(Tensor dispatch_send_buf, Tensor recv_src_info, Tensor recv_src_info_bak, "
        "int num_experts, int num_max_dispatch_tokens_per_rank, int hidden, int num_tokens, "
        "int recv_src_info_count, int dtp, int multiple, Tensor dispatch_recv_buf) -> ()");
    m.impl("moe_dispatch_init_kunpeng", moe_dispatch_init_kunpeng);

    m.def(
        "moe_combine_init_kunpeng(Tensor combine_send_buf, Tensor combined_x, "
        "int num_tokens, int num_experts, int num_max_dispatch_tokens_per_rank, int num_topk, int hidden, "
        "int local_rank, int local_size, Tensor combine_recv_buf, bool use_static_route, "
        "int combine_reg_size) -> ()");
    m.impl("moe_combine_init_kunpeng", moe_combine_init_kunpeng);

    m.def(
        "moe_dispatch_send_kunpeng(Tensor x, Tensor topk_idx, int num_experts, int num_max_dispatch_tokens_per_rank, "
        "Tensor parallel_policy, int num_tokens, int batch_id) -> ()");
    m.impl("moe_dispatch_send_kunpeng", moe_dispatch_send_kunpeng);

    m.def("moe_dispatch_recv_kunpeng(int batch_id) -> ()");
    m.impl("moe_dispatch_recv_kunpeng", moe_dispatch_recv_kunpeng);

    m.def("moe_dispatch_finalize_kunpeng() -> ()");
    m.impl("moe_dispatch_finalize_kunpeng", moe_dispatch_finalize_kunpeng);

    m.def(
        "moe_combine_send_kunpeng(Tensor x, Tensor count, Tensor src_info, Tensor src_info_bak, "
        "int num_max_dispatch_tokens_per_rank, int num_experts, int hidden, "
        "Tensor parallel_sizes, int batch_id, "
        "Tensor combined_x, Tensor topk_idx, Tensor topk_weights, "
        "int num_tokens, int num_topk, bool enable_allgather) -> ()");
    m.impl("moe_combine_send_kunpeng", moe_combine_send_kunpeng);

    m.def(
        "moe_combine_recv_kunpeng(Tensor combined_x, Tensor topk_idx, Tensor topk_weights, "
        "int num_tokens, int num_max_dispatch_tokens_per_rank, int num_topk, "
        "int hidden, int batch_id) -> ()");
    m.impl("moe_combine_recv_kunpeng", moe_combine_recv_kunpeng);

    m.def("moe_combine_finalize_kunpeng() -> ()");
    m.impl("moe_combine_finalize_kunpeng", moe_combine_finalize_kunpeng);

    m.def(
        "igemm_fusedmoe_gateup_kunpeng("
        "Tensor act, Tensor scale, Tensor experts_w13, Tensor experts_w13_scale, "
        "Tensor token_ids, Tensor experts_offset, "
        "Tensor(a!) moe_gateup, "
        "Tensor tmpx, Tensor tmpy, Tensor tmp_scales) -> ()");
    m.impl("igemm_fusedmoe_gateup_kunpeng", igemm_fusedmoe_gateup_kunpeng);

    m.def(
        "igemm_fusedmoe_down_kunpeng("
        "Tensor moe_silu_int8, Tensor experts_w2, Tensor moe_silu_scale, "
        "Tensor experts_w2_scale, Tensor token_ids, Tensor experts_offset, "
        "Tensor(a!) moe_down, "
        "Tensor tmpx, Tensor tmpy, Tensor tmp_scales) -> ()");
    m.impl("igemm_fusedmoe_down_kunpeng", igemm_fusedmoe_down_kunpeng);

    m.def(
        "topk_convert_kunpeng("
        "Tensor(a!) count, Tensor src_info, Tensor src_info_bak, Tensor(b!) token_ids, Tensor(c!) experts_offset, "
        "int num_ranks, int num_local_experts, int num_max_dispatch_tokens_per_rank, int max_tokens, "
        "int multiple, bool is_prefill) -> int");
    m.impl("topk_convert_kunpeng", topk_convert_kunpeng);

    m.def(
        "record_expert_activation_kunpeng("
        "Tensor experts_offset, Tensor(a!) counter, int layer_id, int num_local_experts) -> ()");
    m.impl("record_expert_activation_kunpeng", record_expert_activation_kunpeng);

    m.def(
        "record_padded_expert_activation_kunpeng("
        "Tensor topk_ids, Tensor num_token_non_padded, Tensor(a!) counter, "
        "int layer_id, int num_experts, int slice_offset) -> ()");
    m.impl("record_padded_expert_activation_kunpeng", record_padded_expert_activation_kunpeng);

    m.def(
        "moe_etp_dispatch_share_kunpeng("
        "Tensor packed_recv_x, Tensor token_ids, Tensor experts_offset, "
        "Tensor(a!) dense_buf, Tensor(b!) etp_experts_offset, Tensor(c!) etp_total, "
        "Tensor(d!) etp_seq, int row_bytes, int moe_tp_size) -> ()");
    m.impl("moe_etp_dispatch_share_kunpeng", moe_etp_dispatch_share_kunpeng);

    m.def(
        "moe_etp_reduce_kunpeng("
        "Tensor(a!) moe_down, Tensor etp_total, Tensor(b!) etp_seq, "
        "int hidden, int moe_tp_size) -> ()");
    m.impl("moe_etp_reduce_kunpeng", moe_etp_reduce_kunpeng);

    m.def(
        "moe_etp_silu_quant_publish_pair_kunpeng("
        "Tensor(a!) gateup, Tensor experts_offset, Tensor(b!) silu_buf, "
        "Tensor(c!) peak_buf, Tensor(d!) scale_buf, Tensor(e!) etp_seq, "
        "int moe_tp_size) -> ()");
    m.impl("moe_etp_silu_quant_publish_pair_kunpeng", moe_etp_silu_quant_publish_pair_kunpeng);

    m.def(
        "moe_etp_down_reduce_scatter_kunpeng("
        "Tensor partial, Tensor(a!) moe_down, Tensor etp_total, "
        "Tensor(b!) etp_seq, int hidden, int moe_tp_size) -> ()");
    m.impl("moe_etp_down_reduce_scatter_kunpeng", moe_etp_down_reduce_scatter_kunpeng);

    m.def(
        "etp_remap_topk_ids_kunpeng("
        "Tensor topk_ids, Tensor(a!) topk_ids_index_buf, "
        "int num_tokens, int topk, int num_local_experts, int moe_tp_size) -> ()");
    m.impl("etp_remap_topk_ids_kunpeng", etp_remap_topk_ids_kunpeng);

    // multinomial sampling
    m.def("multinomial_kunpeng(Tensor probs, Tensor(a!) out, int num_samples, bool replacement) -> ()");
    m.impl("multinomial_kunpeng", multinomial_kunpeng);

    // argmax
    m.def(
        "argmax_kunpeng(Tensor prob_distribution, Tensor(a!) token_ids, Tensor(b!) token_probs, "
        "int height, int width) -> ()");
    m.impl("argmax_kunpeng", argmax_kunpeng);

    // softmax with temperature
    m.def(
        "softmax_kunpeng(Tensor logits, Tensor temperatures, Tensor(a!) probs) -> ()");
    m.impl("softmax_kunpeng", softmax_kunpeng);

    // top-k + top-p + min-p sampling from probs (fused kernel)
    m.def(
        "top_k_top_p_sampling_from_probs_kunpeng("
        "Tensor probs, Tensor top_ks, Tensor top_ps, Tensor min_ps, "
        "bool need_min_p_sampling, "
        "Tensor(a!) token_ids, Tensor(b!) token_probs) -> ()");
    m.impl("top_k_top_p_sampling_from_probs_kunpeng", top_k_top_p_sampling_from_probs_kunpeng);

    // Local dispatch/combine (intra-node SHM, no RDMA)
    m.def(
        "moe_local_dispatch_init_kunpeng(Tensor dispatch_send_buf, Tensor combined_x, "
        "int local_rank, int local_size) -> ()");
    m.impl("moe_local_dispatch_init_kunpeng", moe_local_dispatch_init_kunpeng);

    m.def(
        "moe_local_dispatch_kunpeng(Tensor topk_idx, Tensor(a!) token_ids, Tensor(b!) experts_offset, "
        "Tensor token_src, Tensor packed_recv_x, Tensor dispatch_send_buf, "
        "int num_experts, int num_local_experts, int num_tokens, int batch_size, int hidden) -> ()");
    m.impl("moe_local_dispatch_kunpeng", moe_local_dispatch_kunpeng);

    m.def(
        "moe_local_combine_send_kunpeng(Tensor moe_down, Tensor token_ids, Tensor experts_offset, "
        "Tensor token_src, Tensor combined_x, Tensor topk_idx, int num_local_experts, int hidden, int batch_size) -> ()");
    m.impl("moe_local_combine_send_kunpeng", moe_local_combine_send_kunpeng);

    m.def(
        "moe_local_combine_recv_kunpeng(Tensor combined_x, Tensor topk_idx, Tensor topk_weights, "
        "int num_local_experts, int hidden, int batch_size) -> ()");
    m.impl("moe_local_combine_recv_kunpeng", moe_local_combine_recv_kunpeng);

    m.def(
        "moe_local_sum_kunpeng(Tensor moe_down, Tensor topk_ids_index, Tensor topk_weights, "
        "Tensor token_weights, Tensor token_ids, Tensor output, "
        "int num_local_experts, int hidden, int batch_size) -> ()");
    m.impl("moe_local_sum_kunpeng", moe_local_sum_kunpeng);

    // SHM operators
    m.def("shm_pool_create_kunpeng(int intra_node_pg, int intra_socket_pg, int intra_die_pg, int shm_size_mb) -> ()");
    m.impl("shm_pool_create_kunpeng", shm_pool_create_kunpeng);

    m.def("shm_pool_destroy_kunpeng() -> ()");
    m.impl("shm_pool_destroy_kunpeng", shm_pool_destroy_kunpeng);
    m.def("shared_hbw_info_kunpeng() -> int[]");
    m.impl("shared_hbw_info_kunpeng", shared_hbw_info_kunpeng);
    m.def("shared_hbw_lease_info_kunpeng() -> int[]");
    m.impl("shared_hbw_lease_info_kunpeng", shared_hbw_lease_info_kunpeng);
    m.def("shared_hbw_backing_kunpeng(int expected_bytes) -> Tensor");
    m.impl("shared_hbw_backing_kunpeng", shared_hbw_backing_kunpeng);
    m.def("shared_hbw_slice_kunpeng(int offset, int bytes) -> Tensor");
    m.impl("shared_hbw_slice_kunpeng", shared_hbw_slice_kunpeng);

    m.def("is_shm_tensor(Tensor tensor) -> bool");
    m.impl("is_shm_tensor", is_shm_tensor);

    m.def("shm_remaining_bytes_kunpeng() -> int");
    m.impl("shm_remaining_bytes_kunpeng", shm_remaining_bytes_kunpeng);

    m.def("create_shm_tensor_kunpeng(ScalarType dtype, int[] shape) -> Tensor");
    m.impl("create_shm_tensor_kunpeng", create_shm_tensor_kunpeng);

    m.def("get_or_create_shm_tensor_kunpeng(int dim, int bs) -> Tensor");
    m.impl("get_or_create_shm_tensor_kunpeng", get_or_create_shm_tensor);

    // SHM Reduce Scatter operators
    m.def("shm_reduce_scatter_init_kunpeng() -> ()");
    m.impl("shm_reduce_scatter_init_kunpeng", shm_reduce_scatter_init_kunpeng);

    m.def("shm_reduce_scatter_kunpeng(Tensor(a!) input) -> ()");
    m.impl("shm_reduce_scatter_kunpeng", shm_reduce_scatter_kunpeng);

    m.def("shm_reduce_scatter_finalize_kunpeng() -> ()");
    m.impl("shm_reduce_scatter_finalize_kunpeng", shm_reduce_scatter_finalize_kunpeng);

    // SHM Allgather operators
    m.def("shm_allgather_init_kunpeng() -> ()");
    m.impl("shm_allgather_init_kunpeng", shm_allgather_init_kunpeng);

    m.def("shm_batched_allgather_init_kunpeng(int dim) -> ()");
    m.impl("shm_batched_allgather_init_kunpeng", shm_batched_allgather_init_kunpeng);

    m.def(
        "shm_dual_allgather_kunpeng(Tensor src0_tensor, Tensor dst0_tensor, Tensor src1_tensor, Tensor dst1_tensor) -> "
        "()");
    m.impl("shm_dual_allgather_kunpeng", shm_dual_allgather_kunpeng);

    m.def("shm_allgather_kunpeng(Tensor input, Tensor output) -> ()");
    m.impl("shm_allgather_kunpeng", shm_allgather_kunpeng);

    m.def("shm_batched_allgather_kunpeng(Tensor(a!) input, Tensor(b!) output, int comm_size) -> ()");
    m.impl("shm_batched_allgather_kunpeng", shm_batched_allgather_kunpeng);

    m.def("shm_allgather_finalize_kunpeng() -> ()");
    m.impl("shm_allgather_finalize_kunpeng", shm_allgather_finalize_kunpeng);

    // SHM Allreduce operators
    m.def("shm_allreduce_init_kunpeng(int max_num_elements) -> ()");
    m.impl("shm_allreduce_init_kunpeng", shm_allreduce_init_kunpeng);

    m.def("shm_allreduce_kunpeng(Tensor(a!) input) -> ()");
    m.impl("shm_allreduce_kunpeng", shm_allreduce_kunpeng);

    m.def("shm_rdma_allreduce_kunpeng(Tensor(a!) input) -> ()");
    m.impl("shm_rdma_allreduce_kunpeng", shm_rdma_allreduce_kunpeng);

    m.def("shm_allreduce_finalize_kunpeng() -> ()");
    m.impl("shm_allreduce_finalize_kunpeng", shm_allreduce_finalize_kunpeng);

    // SHM Allreduce MIN_INT8 operator (explicit init/finalize: SHM must be
    // pre-allocated before graph capture claims the remaining pool bytes)
    m.def("shm_allreduce_min_int8_kunpeng(Tensor(a!) input, Tensor group_ranks) -> ()");
    m.impl("shm_allreduce_min_int8_kunpeng", shm_allreduce_min_int8_kunpeng);

    m.def("shm_allreduce_min_int8_init_kunpeng(int max_elements) -> ()");
    m.impl("shm_allreduce_min_int8_init_kunpeng", shm_allreduce_min_int8_init_kunpeng);

    m.def("shm_allreduce_min_int8_finalize_kunpeng() -> ()");
    m.impl("shm_allreduce_min_int8_finalize_kunpeng", shm_allreduce_min_int8_finalize_kunpeng);

    // SHM MLA Alltoall operators
    m.def(
        "shm_mla_alltoall_init_kunpeng(int group_size, int max_tokens, "
        "int qk_head_dim, int kv_lora_rank, int num_local_heads, int num_heads) -> ()");
    m.impl("shm_mla_alltoall_init_kunpeng", shm_mla_alltoall_init_kunpeng);

    m.def("shm_mla_q_alltoall_kunpeng(Tensor q, Tensor(a!) out) -> ()");
    m.impl("shm_mla_q_alltoall_kunpeng", shm_mla_q_alltoall_kunpeng);

    m.def("shm_mla_o_alltoall_kunpeng(Tensor o, Tensor(a!) out) -> ()");
    m.impl("shm_mla_o_alltoall_kunpeng", shm_mla_o_alltoall_kunpeng);

    m.def("shm_mla_alltoall_finalize_kunpeng() -> ()");
    m.impl("shm_mla_alltoall_finalize_kunpeng", shm_mla_alltoall_finalize_kunpeng);

    // SHM MLA long-context alltoall operators (decode CP, comm8)
    m.def(
        "shm_mla_alltoall_long_context_init_kunpeng(int group_size, int max_batch, "
        "int kv_lora_rank, int num_local_heads, int num_heads) -> ()");
    m.impl("shm_mla_alltoall_long_context_init_kunpeng", shm_mla_alltoall_long_context_init_kunpeng);

    m.def("lc_stage_base_buffers_kunpeng() -> (Tensor, Tensor)");
    m.impl("lc_stage_base_buffers_kunpeng", lc_stage_base_buffers_kunpeng);

    m.def("lc_mark_empty_lse_kunpeng(Tensor(a!) lse, Tensor real_topk_length) -> ()");
    m.impl("lc_mark_empty_lse_kunpeng", lc_mark_empty_lse_kunpeng);

    m.def("shm_mla_o_alltoall_long_context_kunpeng(Tensor(a!) o_out, Tensor(a!) lse_out) -> ()");
    m.impl("shm_mla_o_alltoall_long_context_kunpeng", shm_mla_o_alltoall_long_context_kunpeng);

    m.def("shm_mla_alltoall_long_context_finalize_kunpeng() -> ()");
    m.impl("shm_mla_alltoall_long_context_finalize_kunpeng", shm_mla_alltoall_long_context_finalize_kunpeng);

    m.def("flash_mla_reduce_kunpeng(Tensor input, Tensor softmax_lse, Tensor(a!) out) -> ()");
    m.impl("flash_mla_reduce_kunpeng", flash_mla_reduce_kunpeng);

    // embedding
    m.def(
        "embedding_kunpeng("
        "Tensor indices, Tensor weight, Tensor output, "
        "int org_vocab_start, int org_vocab_end, "
        "int num_org_vocab_padding, "
        "int added_vocab_start, int added_vocab_end"
        ") -> Tensor");
    m.impl("embedding_kunpeng", embedding_kunpeng);

    // Speculative decoding
    m.def(
        "build_tree_kernel_kunpeng("
        "Tensor parent_list, Tensor top_scores_index, Tensor seq_lens, "
        "Tensor tree_mask, Tensor positions, Tensor retrieve_index, "
        "Tensor retrieve_next_token, Tensor retrieve_next_sibling, "
        "int topk, int spec_steps, int num_verify_tokens, int tree_mask_mode, "
        "int seq_lens_sum) -> ()");
    m.impl("build_tree_kernel_kunpeng", build_tree_kernel_kunpeng);

    m.def(
        "verify_tree_greedy_kunpeng("
        "Tensor predicts, Tensor! accept_index, Tensor! accept_token_num, "
        "Tensor candidates, Tensor retrieve_index, Tensor retrieve_next_token, "
        "Tensor retrieve_next_sibling, Tensor target_predict) -> ()");
    m.impl("verify_tree_greedy_kunpeng", verify_tree_greedy_kunpeng);

    m.def("pad_q_left_mtp_kunpeng(Tensor q_heads, Tensor ext_lens, Tensor(a!) q_padded, "
          "int fill_value) -> ()");
    m.impl("pad_q_left_mtp_kunpeng", pad_q_left_mtp_kunpeng);

    m.def("fill_mtp_pad_prefix_kunpeng(Tensor dst, Tensor ext_lens, int fill_value) -> ()");
    m.impl("fill_mtp_pad_prefix_kunpeng", fill_mtp_pad_prefix_kunpeng);

    m.def("unpad_o_right_mtp_kunpeng(Tensor o_padded, Tensor ext_lens, Tensor o_flat) -> ()");
    m.impl("unpad_o_right_mtp_kunpeng", unpad_o_right_mtp_kunpeng);

    m.def("repeat_interleave_kunpeng(Tensor x, Tensor(a!) out, int repeats) -> ()");
    m.impl("repeat_interleave_kunpeng", repeat_interleave_kunpeng);

    // MTP performance kernels (kutacc::parallel_for based; not graph ops)
    m.def(
        "softmax_topk_kunpeng(Tensor logits, Tensor(a!) topk_p, Tensor(b!) topk_index, "
        "int prf_vecs) -> ()");
    m.impl("softmax_topk_kunpeng", softmax_topk_kunpeng);
    m.def("draft_ids_kunpeng(Tensor logits, Tensor(a!) topk_index) -> ()");
    m.impl("draft_ids_kunpeng", draft_ids_kunpeng);

    m.def(
        "alloc_extend_kernel_kunpeng(Tensor prefix_lens, Tensor seq_lens, Tensor last_loc, "
        "Tensor free_pages, Tensor(a!) out_indices, int page_size) -> ()");
    m.impl("alloc_extend_kernel_kunpeng", alloc_extend_kernel_kunpeng);

    m.def(
        "assign_req_to_token_pool_native_kunpeng(Tensor req_pool_indices, Tensor(a!) req_to_token, "
        "Tensor start_offset, Tensor end_offset, Tensor out_cache_loc, int batch_size) -> ()");
    m.impl("assign_req_to_token_pool_native_kunpeng", assign_req_to_token_pool_native_kunpeng);

    // Second-round MTP performance kernels
    m.def(
        "get_last_loc_kunpeng(Tensor req_to_token, Tensor req_pool_indices, "
        "Tensor prefix_lens, Tensor(a!) out) -> ()");
    m.impl("get_last_loc_kunpeng", get_last_loc_kunpeng);

    m.def(
        "assign_draft_cache_locs_kunpeng(Tensor req_pool_indices, Tensor(a!) req_to_token, "
        "Tensor seq_lens, Tensor out_cache_loc, int speculative_num_steps) -> ()");
    m.impl("assign_draft_cache_locs_kunpeng", assign_draft_cache_locs_kunpeng);

    m.def(
        "create_extend_after_decode_kunpeng(Tensor verified_id, Tensor seq_lens, "
        "Tensor accept_lens, Tensor(a!) positions, Tensor(b!) new_verified_id) -> ()");
    m.impl("create_extend_after_decode_kunpeng", create_extend_after_decode_kunpeng);

    m.def(
        "compute_position_kunpeng(Tensor extend_prefix_lens, Tensor extend_seq_lens, "
        "Tensor(a!) positions, Tensor(b!) extend_start_loc) -> ()");
    m.impl("compute_position_kunpeng", compute_position_kunpeng);

    m.def(
        "verify_mtp_kunpeng("
        "Tensor logits, Tensor hidden, Tensor candidates, Tensor retrieve_index, "
        "Tensor(a!) seq_lens, Tensor out_cache_loc, Tensor output_ids_len, "
        "Tensor max_new_tokens, Tensor vocab_size, "
        "Tensor stop_ids_flat, Tensor stop_ids_off, "
        "Tensor eos_ids_flat, Tensor eos_ids_off, "
        "Tensor ignore_eos, int nv, int page_size, "
        "Tensor req_pool_indices, Tensor(b!) req_to_token, Tensor(c!) seq_lens_cpu, "
        "Tensor temperatures, Tensor top_ks, Tensor top_ps, "
        "float threshold_single, float threshold_acc, "
        "Tensor coins, Tensor coins_final"
        ") -> Tensor[]");
    m.impl("verify_mtp_kunpeng", verify_mtp_kunpeng);
    m.def(
        "verify_mtp_compact_kunpeng("
        "Tensor logits, Tensor hidden, Tensor candidates, Tensor retrieve_index, "
        "Tensor(a!) seq_lens, Tensor out_cache_loc, Tensor output_ids_len, "
        "Tensor max_new_tokens, Tensor vocab_size, "
        "Tensor stop_ids_flat, Tensor stop_ids_off, "
        "Tensor eos_ids_flat, Tensor eos_ids_off, "
        "Tensor ignore_eos, int nv, int page_size, "
        "Tensor req_pool_indices, Tensor(b!) req_to_token, Tensor(c!) seq_lens_cpu, "
        "Tensor temperatures, Tensor top_ks, Tensor top_ps, "
        "float threshold_single, float threshold_acc, "
        "Tensor coins, Tensor coins_final, bool tokens_only=False, int shard=0"
        ") -> Tensor[]");
    m.impl("verify_mtp_compact_kunpeng", verify_mtp_compact_kunpeng);

    m.def(
        "gather_index_kunpeng(Tensor src_logits, Tensor src_hidden, "
        "Tensor indices, Tensor(a!) out_logits, Tensor(b!) out_hidden) -> ()");
    m.impl("gather_index_kunpeng", gather_index_kunpeng);

    // PP+MTP non-last-rank replication kernels (single parallel_for each,
    // shared predicates with verify_mtp_kunpeng; not graph ops)
    m.def(
        "pp_mtp_check_finish_kunpeng("
        "Tensor accepted_tokens, Tensor num_accepted, Tensor out_ids_len, "
        "Tensor max_new_tokens, Tensor vocab_size, "
        "Tensor stop_ids_flat, Tensor stop_ids_off, "
        "Tensor eos_ids_flat, Tensor eos_ids_off, Tensor ignore_eos"
        ") -> Tensor[]");
    m.impl("pp_mtp_check_finish_kunpeng", pp_mtp_check_finish_kunpeng);

    m.def(
        "evict_rejected_drafts_kunpeng(Tensor num_accepted, Tensor out_cache_loc, "
        "Tensor seq_lens, int draft_token_num, int page_size) -> Tensor");
    m.impl("evict_rejected_drafts_kunpeng", evict_rejected_drafts_kunpeng);

    // set_kv_buffer (MLA KV cache write)
    m.def("set_kv_buffer_kunpeng(Tensor(a!) kv_buffer, Tensor loc, Tensor cache_k) -> ()");
    m.impl("set_kv_buffer_kunpeng", set_kv_buffer_kunpeng);

    m.def("set_kv_buffer_2_kunpeng(Tensor(a!) kv_buffer, Tensor loc, Tensor k_nope, Tensor k_pe) -> ()");
    m.impl("set_kv_buffer_2_kunpeng", set_kv_buffer_2_kunpeng);

    // hicache_page_copy (L1 <-> L2 page gather-scatter for the hierarchical cache)
    m.def(
        "hicache_page_copy_kunpeng("
        "Tensor(a!) dst, Tensor src, Tensor dst_indices, Tensor src_indices) -> ()");
    m.impl("hicache_page_copy_kunpeng", hicache_page_copy_kunpeng);

    // Serial L2 <-> L3 page (de)serialization (safe from HiCache storage threads).
    m.def(
        "hicache_page_flatten_kunpeng("
        "Tensor kv_buffer, Tensor(a!) out, int index, int page_size, bool page_first) -> ()");
    m.impl("hicache_page_flatten_kunpeng", hicache_page_flatten_kunpeng);

    m.def(
        "hicache_page_unflatten_kunpeng("
        "Tensor(a!) kv_buffer, Tensor flat, int index, int page_size, bool page_first) -> ()");
    m.impl("hicache_page_unflatten_kunpeng", hicache_page_unflatten_kunpeng);

    // Two-tier HiCache (SGLANG_KUNPENG_HICACHE_L1L3_ONLY): one call per batch
    // moves a whole batch of pages between the per-layer L1 device tensors and
    // the flat L3 blobs. Serial by design: the callers are the HiCache storage
    // threads, where kutacc::parallel_for is unsafe.
    m.def(
        "hicache_page_flatten_batch_kunpeng("
        "Tensor[] layers, Tensor(a!) out, Tensor page_starts, int page_size) -> ()");
    m.impl("hicache_page_flatten_batch_kunpeng", hicache_page_flatten_batch_kunpeng);

    m.def(
        "hicache_page_unflatten_batch_kunpeng("
        "Tensor[] layers, Tensor flat, Tensor page_starts, int page_size) -> ()");
    m.impl("hicache_page_unflatten_batch_kunpeng", hicache_page_unflatten_batch_kunpeng);

    // Whole-batch L3 -> L2 load: one call reads a batch of coalesced page files
    // and scatters them into the L2 pools (see the kernel header comment in
    // hicache_page_copy.cpp: per-page calls make a HiCache storage thread
    // re-acquire the GIL once per page, which dominates the L3 prefetch cost).
    m.def(
        "hicache_page_load_coalesced_batch_kunpeng("
        "Tensor(a!) target_kv_buffer, Tensor target_indices, int target_page_size, "
        "Tensor? draft_kv_buffer, Tensor? draft_indices, int draft_page_size, str[] paths) "
        "-> (Tensor, Tensor)");
    m.impl("hicache_page_load_coalesced_batch_kunpeng",
           hicache_page_load_coalesced_batch_kunpeng);

    // copy (tensor copy for graph tracking)
    m.def("copy_kunpeng(Tensor(a!) dst, Tensor src) -> ()");
    m.impl("copy_kunpeng", copy_kunpeng);

    m.def("register_graph_kernels() -> ()");
    m.impl("register_graph_kernels", register_graph_kernels);

    // Inject graph_cpp submodule into sgl_kernel
    {
        py::module sgl_mod = py::module::import("sgl_kernel");
        py::module graph_mod = sgl_mod.def_submodule("graph_cpp", "Graph engine");
        init_graph_cpp(graph_mod);
    }
}
