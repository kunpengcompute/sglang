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

#include <ATen/ATen.h>
#include <torch/all.h>

#include <cstdint>

namespace {

template <typename T>
void shard_locs(const T *src, T *dst, int64_t n, int64_t group_size, int64_t page_size, int64_t rank)
{
    const int64_t span = group_size * page_size;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t slot = static_cast<int64_t>(src[i]);
        // Negative slots are padding / foreign: they must never be attributed
        // to a rank (a raw -1 would floor-divide into the LAST rank).
        if (slot < 0 || (slot / page_size) % group_size != rank) {
            dst[i] = static_cast<T>(-1);
            continue;
        }
        dst[i] = static_cast<T>((slot / span) * page_size + slot % page_size);
    }
}

}  // namespace

/**
 * Owner filter for the sharded index-K store: the LOCAL row of every slot this
 * rank owns, -1 for every other slot (the store kernels already skip loc < 0).
 *
 *   page(slot)      = slot / page_size
 *   owner(slot)     = page(slot) % group_size
 *   local_row(slot) = (slot / (group_size * page_size)) * page_size + slot % page_size
 *
 * The shape and dtype are preserved: compaction would change the shape and
 * break graph capture, and the cost is one elementwise pass per step.
 *
 * This MUST be a registered graph op. The DeepSeek MLA runner does not enable
 * automatic ATen capture, so a plain-torch version would run ONCE at capture
 * time and never be replayed -- and its output storage is not a graph input,
 * which fails capture outright.
 */
void index_k_shard_write_locs_kunpeng(const at::Tensor &loc, int64_t group_size, int64_t page_size, int64_t rank,
                                      at::Tensor out)
{
    TORCH_CHECK(loc.dim() == 1, "index_k_shard_write_locs_kunpeng: loc must be 1-D, got dim ", loc.dim());
    TORCH_CHECK(out.dim() == 1, "index_k_shard_write_locs_kunpeng: out must be 1-D, got dim ", out.dim());
    TORCH_CHECK(loc.scalar_type() == at::kInt || loc.scalar_type() == at::kLong,
                "index_k_shard_write_locs_kunpeng: loc must be int32/int64, got ", loc.scalar_type());
    TORCH_CHECK(out.scalar_type() == loc.scalar_type(),
                "index_k_shard_write_locs_kunpeng: out dtype ", out.scalar_type(), " != loc dtype ",
                loc.scalar_type());
    TORCH_CHECK(out.sizes() == loc.sizes(), "index_k_shard_write_locs_kunpeng: out shape ", out.sizes(),
                " != loc shape ", loc.sizes());
    TORCH_CHECK(loc.is_contiguous() && out.is_contiguous(),
                "index_k_shard_write_locs_kunpeng: loc and out must be contiguous");
    TORCH_CHECK(group_size > 0, "index_k_shard_write_locs_kunpeng: group_size must be positive, got ", group_size);
    TORCH_CHECK(page_size > 0, "index_k_shard_write_locs_kunpeng: page_size must be positive, got ", page_size);
    TORCH_CHECK(rank >= 0 && rank < group_size, "index_k_shard_write_locs_kunpeng: rank ", rank,
                " outside [0, ", group_size, ")");

    const int64_t n = loc.numel();
    if (n == 0) {
        return;
    }
    if (loc.scalar_type() == at::kLong) {
        shard_locs<int64_t>(loc.data_ptr<int64_t>(), out.data_ptr<int64_t>(), n, group_size, page_size, rank);
    } else {
        shard_locs<int32_t>(loc.data_ptr<int32_t>(), out.data_ptr<int32_t>(), n, group_size, page_size, rank);
    }
}
