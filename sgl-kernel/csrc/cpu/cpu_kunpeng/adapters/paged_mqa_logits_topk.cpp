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

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>

#include "register_graph_kernels.h"

// Real DSA indexer scoring kernel (kutacc adapter, bf16; see
// attention/indexer.cpp). Direct-write: output/workspace are
// caller-allocated tensors recorded as graph inputs (shape_infer returns
// no extra outputs), so the dispatch expands tensors as (q, kv, weight,
// block_tables, seq_lens, cur_lens, output, workspace) and scalars as
// (topk, output_coord, mode, row_start, row_rows) -- identical to the
// Python call order.
void paged_mqa_logits_topk_kunpeng(at::Tensor q, at::Tensor cur_kv_cache,
                                   at::Tensor weight, at::Tensor block_tables,
                                   at::Tensor seq_lens, at::Tensor cur_lens,
                                   at::Tensor output, at::Tensor workspace,
                                   int64_t topk, int64_t output_coord,
                                   int64_t mode, int64_t row_start,
                                   int64_t row_rows);

static KernelRegistrar _r_paged_mqa_logits_topk(
    "paged_mqa_logits_topk_kunpeng",
    make_dispatch_v<decltype(&paged_mqa_logits_topk_kunpeng),
                    &paged_mqa_logits_topk_kunpeng>);

// Real DSA indexer scoring kernel (kutacc adapter, fp8 e4m3 index-K cache;
// see attention/indexer.cpp). Direct-write, same graph contract as the bf16
// op: the dispatch expands tensors as (q, kv, k_scale, weight, block_tables,
// seq_lens, cur_lens, output, workspace) and scalars as (topk, output_coord,
// mode, row_start, row_rows) -- identical to the Python call order.
void paged_mqa_logits_topk_fp8_kunpeng(at::Tensor q, at::Tensor cur_kv_cache,
                                       at::Tensor k_scale, at::Tensor weight,
                                       at::Tensor block_tables, at::Tensor seq_lens,
                                       at::Tensor cur_lens, at::Tensor output,
                                       at::Tensor workspace, int64_t topk,
                                       int64_t output_coord, int64_t mode,
                                       int64_t row_start, int64_t row_rows);

static KernelRegistrar _r_paged_mqa_logits_topk_fp8(
    "paged_mqa_logits_topk_fp8_kunpeng",
    make_dispatch_v<decltype(&paged_mqa_logits_topk_fp8_kunpeng),
                    &paged_mqa_logits_topk_fp8_kunpeng>);

// Scores-only variants (distributed radix selection, see
// attention/indexer.cpp): no top-k selection; the dense local score vector
// all_scores [T, C] fp32, the per-row valid length slot_counts [T] int32 and
// the round-0 histogram round0_hist [T, 256] int32 are the direct-write
// outputs. Tensors in call order: (q, kv, weight, block_tables, seq_lens,
// cur_lens, all_scores, slot_counts, round0_hist, workspace,
// page_shard_pos_pages); scalars: (mode, row_start, row_rows). The fp8 variant
// inserts k_scale after kv.
void paged_mqa_logits_scores_kunpeng(at::Tensor q, at::Tensor cur_kv_cache,
                                     at::Tensor weight, at::Tensor block_tables,
                                     at::Tensor seq_lens, at::Tensor cur_lens,
                                     at::Tensor all_scores, at::Tensor slot_counts,
                                     at::Tensor round0_hist, at::Tensor workspace,
                                     int64_t mode, int64_t row_start, int64_t row_rows,
                                     at::Tensor page_shard_pos_pages);

static KernelRegistrar _r_paged_mqa_logits_scores(
    "paged_mqa_logits_scores_kunpeng",
    make_dispatch_v<decltype(&paged_mqa_logits_scores_kunpeng),
                    &paged_mqa_logits_scores_kunpeng>);

void paged_mqa_logits_scores_fp8_kunpeng(at::Tensor q, at::Tensor cur_kv_cache,
                                         at::Tensor k_scale, at::Tensor weight,
                                         at::Tensor block_tables, at::Tensor seq_lens,
                                         at::Tensor cur_lens, at::Tensor all_scores,
                                         at::Tensor slot_counts, at::Tensor round0_hist,
                                         at::Tensor workspace, int64_t mode, int64_t row_start,
                                         int64_t row_rows, at::Tensor page_shard_pos_pages);

static KernelRegistrar _r_paged_mqa_logits_scores_fp8(
    "paged_mqa_logits_scores_fp8_kunpeng",
    make_dispatch_v<decltype(&paged_mqa_logits_scores_fp8_kunpeng),
                    &paged_mqa_logits_scores_fp8_kunpeng>);
