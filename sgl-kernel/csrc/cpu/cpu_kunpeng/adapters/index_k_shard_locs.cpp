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

// Owner filter of the sharded index-K store (memory/index_k_shard_locs.cpp).
// The graph op signature is index_k_shard_write_locs_kunpeng(loc, group_size,
// page_size, rank) with one shape_infer output; the dispatch expands tensors as
// (loc, out) and scalars as (group_size, page_size, rank), matching this
// signature by type (see graph/type_traits.h).
void index_k_shard_write_locs_kunpeng(const at::Tensor &loc, int64_t group_size, int64_t page_size, int64_t rank,
                                      at::Tensor out);

static KernelRegistrar _r_index_k_shard_write_locs(
    "index_k_shard_write_locs_kunpeng",
    make_dispatch_v<decltype(&index_k_shard_write_locs_kunpeng), &index_k_shard_write_locs_kunpeng>);
