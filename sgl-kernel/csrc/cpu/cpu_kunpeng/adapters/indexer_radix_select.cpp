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

#include "register_graph_kernels.h"

// Distributed radix selection ops (kutacc wrappers, see
// attention/indexer_radix_select.cpp). All direct-write: every tensor is
// caller-allocated inside the captured forward, so the dispatch expands
// tensors and scalars in the Python call order.

void indexer_radix_init_kunpeng(int64_t topk, at::Tensor scoring_seq_lens, int64_t rows_per_seq,
                                at::Tensor state, at::Tensor real_rows);

static KernelRegistrar _r_indexer_radix_init(
    "indexer_radix_init_kunpeng",
    make_dispatch_v<decltype(&indexer_radix_init_kunpeng), &indexer_radix_init_kunpeng>);

void indexer_radix_hist_kunpeng(at::Tensor scores, at::Tensor slot_counts, at::Tensor state,
                                int64_t digit, at::Tensor hist);

static KernelRegistrar _r_indexer_radix_hist(
    "indexer_radix_hist_kunpeng",
    make_dispatch_v<decltype(&indexer_radix_hist_kunpeng), &indexer_radix_hist_kunpeng>);

void indexer_radix_select_kunpeng(at::Tensor hist_gathered, int64_t num_ranks, int64_t topk,
                                  int64_t tie_cap, int64_t digit, at::Tensor gathered_rows, at::Tensor state,
                                  at::Tensor counts, at::Tensor flag);

static KernelRegistrar _r_indexer_radix_select(
    "indexer_radix_select_kunpeng",
    make_dispatch_v<decltype(&indexer_radix_select_kunpeng), &indexer_radix_select_kunpeng>);

void indexer_radix_emit_kunpeng(at::Tensor scores, at::Tensor slot_counts, at::Tensor pos_pages,
                                int64_t block_size, int64_t rows_per_seq, at::Tensor state, at::Tensor ids,
                                at::Tensor ids_n, at::Tensor ties, at::Tensor ties_n);

static KernelRegistrar _r_indexer_radix_emit(
    "indexer_radix_emit_kunpeng",
    make_dispatch_v<decltype(&indexer_radix_emit_kunpeng), &indexer_radix_emit_kunpeng>);

void indexer_radix_finish_kunpeng(at::Tensor counts, at::Tensor state, int64_t topk, at::Tensor output,
                                  at::Tensor tie_buf);

static KernelRegistrar _r_indexer_radix_finish(
    "indexer_radix_finish_kunpeng",
    make_dispatch_v<decltype(&indexer_radix_finish_kunpeng), &indexer_radix_finish_kunpeng>);
