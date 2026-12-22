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

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <vector>

#include <kutacc.h>

namespace {

// Padding entry of a column this rank does NOT own: strictly ascending in the
// column index and above every real logical page, so the scoring kernel's
// `gpage * page_size < visible` test never lets it into the causal window.
// Mirrors _SHARD_PAD_PAGE in python/.../cpu_kunpeng/index_k_shard.py.
constexpr int64_t kShardPadPage = int64_t{1} << 30;

}  // namespace

/**
 * Local block table + global page table of the private index-K shard.
 *
 * block_table[b, j] is the PHYSICAL page of logical page j of sequence b (the
 * columns past ceil(seq_lens[b] / page_size) are padding and are never read).
 * This rank owns the logical pages whose physical page satisfies
 * `phys % N == rank` and keeps them at local page `phys / N`.
 *
 * Returns two int32 [batch, ceil(width / N)] tensors:
 *   local[b, l]  local page of the l-th owned logical page (0 in the padded tail)
 *   pos[b, l]    its GLOBAL logical page index; the padded tail holds
 *                (1 << 30) + l, strictly ascending and above every real page
 * so the local selection order is a restriction of the global one.
 *
 * NOT a graph op: this runs once per decode step in init_forward_metadata,
 * outside the capture, and its outputs are registered as graph INPUTS (same
 * pattern as build_block_table_kunpeng). One pass per row, parallel over rows.
 */
std::tuple<at::Tensor, at::Tensor> index_k_shard_tables_kunpeng(const at::Tensor &block_table,
    const at::Tensor &seq_lens, int64_t group_size, int64_t page_size, int64_t rank)
{
    TORCH_CHECK(block_table.dim() == 2, "index_k_shard_tables_kunpeng: block_table must be 2D [batch, pages], got dim ",
        block_table.dim());
    TORCH_CHECK(block_table.scalar_type() == at::kInt, "index_k_shard_tables_kunpeng: block_table must be int32, got ",
        block_table.scalar_type());
    TORCH_CHECK(block_table.is_contiguous(), "index_k_shard_tables_kunpeng: block_table must be contiguous");
    TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.size(0) == block_table.size(0),
        "index_k_shard_tables_kunpeng: seq_lens must be 1D with one entry per block-table row, got ", seq_lens.sizes(),
        " for ", block_table.size(0), " rows");
    TORCH_CHECK(seq_lens.scalar_type() == at::kInt || seq_lens.scalar_type() == at::kLong,
        "index_k_shard_tables_kunpeng: seq_lens must be int32 or int64, got ", seq_lens.scalar_type());
    TORCH_CHECK(seq_lens.is_contiguous(), "index_k_shard_tables_kunpeng: seq_lens must be contiguous");
    TORCH_CHECK(group_size >= 1, "index_k_shard_tables_kunpeng: group_size must be positive, got ", group_size);
    TORCH_CHECK(page_size > 0, "index_k_shard_tables_kunpeng: page_size must be positive, got ", page_size);
    TORCH_CHECK(rank >= 0 && rank < group_size, "index_k_shard_tables_kunpeng: rank ", rank, " outside [0, ",
        group_size, ")");

    const int64_t batch = block_table.size(0);
    const int64_t width = block_table.size(1);
    TORCH_CHECK(width < kShardPadPage, "index_k_shard_tables_kunpeng: block_table width ", width,
        " collides with the padding sentinel ", kShardPadPage);
    const int64_t local_width = (width + group_size - 1) / group_size;

    // local page 0 in the padded tail (never read), pad sentinel in pos_pages
    at::Tensor local = at::zeros({batch, local_width}, block_table.options());
    at::Tensor pos = at::empty({batch, local_width}, block_table.options());
    if (batch == 0 || local_width == 0) {
        return {local, pos};
    }

    const int32_t *bt = block_table.data_ptr<int32_t>();
    int32_t *lp = local.data_ptr<int32_t>();
    int32_t *pp = pos.data_ptr<int32_t>();
    const bool sl_long = seq_lens.scalar_type() == at::kLong;
    const int64_t *sl64 = sl_long ? seq_lens.data_ptr<int64_t>() : nullptr;
    const int32_t *sl32 = sl_long ? nullptr : seq_lens.data_ptr<int32_t>();

    // N is a power of two (8): mask / shift instead of a runtime div / mod.
    const bool pow2 = (group_size & (group_size - 1)) == 0;
    int shift = 0;
    while (pow2 && (int64_t{1} << shift) < group_size) {
        ++shift;
    }

    // One pass per row: scan the row's own pages, compact this rank's owned
    // ones at the front, pad the tail. Every task writes only its own rows.
    std::vector<int64_t> owned(static_cast<size_t>(batch), 0);
    kutacc::parallel_for(0, batch, 1, [&](int64_t begin, int64_t end) {
        for (int64_t b = begin; b < end; ++b) {
            const int64_t len = sl_long ? sl64[b] : static_cast<int64_t>(sl32[b]);
            int64_t np = len > 0 ? (len + page_size - 1) / page_size : 0;
            if (np > width) {
                np = width;
            }
            const int32_t *row = bt + b * width;
            int32_t *row_local = lp + b * local_width;
            int32_t *row_pos = pp + b * local_width;
            int64_t cnt = 0;
            for (int64_t j = 0; j < np; ++j) {
                const int32_t p = row[j];
                if (p < 0) {
                    continue;  // padding / never a real page
                }
                const bool mine = pow2 ? ((p & (group_size - 1)) == rank) : ((p % group_size) == rank);
                if (!mine) {
                    continue;
                }
                if (cnt < local_width) {
                    row_local[cnt] = pow2 ? (p >> shift) : static_cast<int32_t>(p / group_size);
                    row_pos[cnt] = static_cast<int32_t>(j);
                }
                ++cnt;
            }
            for (int64_t l = std::min<int64_t>(cnt, local_width); l < local_width; ++l) {
                row_pos[l] = static_cast<int32_t>(kShardPadPage + l);
            }
            owned[static_cast<size_t>(b)] = cnt;
        }
    });

    int64_t owned_max = 0;
    for (int64_t b = 0; b < batch; ++b) {
        owned_max = std::max(owned_max, owned[static_cast<size_t>(b)]);
    }
    TORCH_CHECK(owned_max <= local_width, "index_k_shard_tables_kunpeng: a row owns ", owned_max,
        " pages, more than the local table width ", local_width, " (block table width ", width, ", N=", group_size,
        ")");
    return {local, pos};
}
