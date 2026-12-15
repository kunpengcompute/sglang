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

// Scatter of the distributed radix selection's winners / tie candidates into
// every rank's output / tie_buf (comm/scatter.cpp). The shm_fn marks output and
// tie_buf so capture upgrades both storages to the graph SHM pool and the
// replay takes the direct remote-write path.
void shm_scatter_topk_kunpeng(at::Tensor ids, at::Tensor ids_n, at::Tensor ties, at::Tensor ties_n,
                              at::Tensor counts, at::Tensor state, int64_t topk, int64_t num_ranks,
                              at::Tensor output, at::Tensor tie_buf);

static KernelRegistrar _r_shm_scatter_topk(
    "shm_scatter_topk_kunpeng",
    make_dispatch_v<decltype(&shm_scatter_topk_kunpeng), &shm_scatter_topk_kunpeng>);

// Row-limited histogram all-gather of the distributed radix selection
// (comm/allgather.cpp): only the first rows[0] rows of every rank are
// transferred. shm_fn marks input and output for the graph SHM pool.
void shm_allgather_rows_kunpeng(at::Tensor input, at::Tensor output, at::Tensor rows);

static KernelRegistrar _r_shm_allgather_rows(
    "shm_allgather_rows_kunpeng",
    make_dispatch_v<decltype(&shm_allgather_rows_kunpeng), &shm_allgather_rows_kunpeng>);

// Conditional all-gather of the round histograms (comm/allgather.cpp): the flag
// is written by indexer_radix_select_kunpeng and identical on every rank.
void shm_allgather_if_kunpeng(at::Tensor input, at::Tensor output, at::Tensor flag, at::Tensor rows);

static KernelRegistrar _r_shm_allgather_if(
    "shm_allgather_if_kunpeng",
    make_dispatch_v<decltype(&shm_allgather_if_kunpeng), &shm_allgather_if_kunpeng>);
