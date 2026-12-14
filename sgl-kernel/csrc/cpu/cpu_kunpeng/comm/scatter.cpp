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
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "kunpeng_comm.h"
#include "../memory/kunpeng_shm.h"
#include <kutacc.h>

// Scatter of the distributed radix selection's results (see
// attention/indexer_radix_select.cpp).
//
// After the threshold rounds every rank holds its winners (ids, ids_n) and its
// tie candidates (ties, ties_n). counts[t, r] = (winners of rank r, ties of
// rank r) was derived from the SAME all-gathered histograms on every rank, so
// rank r knows where its block starts in EVERY rank's buffers:
//
//     winner j of rank r -> output[t, sum_{r'<r} winners(r') + j]
//     tie j of rank r    -> tie_buf[t, sum_{r'<r} min(ties(r'), need) + j]
//
// and writes it there directly: one collective, exactly k ids (plus the few
// tie candidates) received per row, no coordinator and no second broadcast.
//
// SHM path (graph capture / replay): output and tie_buf are graph-pool SHM
// storages, so the writes go straight into the peers' buffers and one fence
// publishes them; the slots are disjoint by construction (one owner per slot).
//
// Eager fallback: pull-based through a cached SHM send buffer, the same
// pattern shm_allgather_kunpeng uses (eager ranks are not in lockstep, so
// remote writes into a shared receive buffer would be unsafe).
void shm_scatter_topk_kunpeng(at::Tensor ids, at::Tensor ids_n, at::Tensor ties, at::Tensor ties_n,
                              at::Tensor counts, at::Tensor state, int64_t topk, int64_t num_ranks,
                              at::Tensor output, at::Tensor tie_buf)
{
    TORCH_CHECK(is_shm_initialized(), "shm_scatter_topk_kunpeng called before shm_pool_create_kunpeng");

    const int64_t rows = ids.size(0);
    TORCH_CHECK(topk > 0, "topk must be positive, got ", topk);
    TORCH_CHECK(ids.dim() == 2 && ids.scalar_type() == at::kInt && ids.size(1) == topk,
                "ids must be [rows, topk] int32, got ", ids.sizes(), " ", ids.scalar_type());
    TORCH_CHECK(ids_n.dim() == 1 && ids_n.scalar_type() == at::kInt && ids_n.size(0) == rows,
                "ids_n must be [rows] int32");
    const int64_t tie_cap = ties.size(1);
    TORCH_CHECK(ties.dim() == 3 && ties.scalar_type() == at::kInt && ties.size(0) == rows &&
                    ties.size(1) >= topk && ties.size(2) == 2,
                "ties must be [rows, >=topk, 2] int32, got ", ties.sizes());
    TORCH_CHECK(ties_n.dim() == 1 && ties_n.scalar_type() == at::kInt && ties_n.size(0) == rows,
                "ties_n must be [rows] int32");
    TORCH_CHECK(counts.dim() == 3 && counts.scalar_type() == at::kInt && counts.size(0) == rows &&
                    counts.size(1) == num_ranks && counts.size(2) == 2,
                "counts must be [rows, num_ranks, 2] int32, got ", counts.sizes());
    TORCH_CHECK(state.dim() == 2 && state.scalar_type() == at::kInt && state.size(0) == rows &&
                    state.size(1) == 8,
                "state must be [rows, 8] int32");
    TORCH_CHECK(output.dim() == 2 && output.scalar_type() == at::kInt && output.size(0) == rows &&
                    output.size(1) == topk,
                "output must be [rows, topk] int32, got ", output.sizes());
    const int64_t tie_cols = tie_buf.size(1);
    TORCH_CHECK(tie_buf.dim() == 3 && tie_buf.scalar_type() == at::kInt && tie_buf.size(0) == rows &&
                    tie_cols >= num_ranks * topk && tie_buf.size(2) == 2,
                "tie_buf must be [rows, >=num_ranks * topk, 2] int32, got ", tie_buf.sizes());
    TORCH_CHECK(ids.is_contiguous() && ids_n.is_contiguous() && ties.is_contiguous() &&
                    ties_n.is_contiguous() && counts.is_contiguous() && state.is_contiguous() &&
                    output.is_contiguous() && tie_buf.is_contiguous(),
                "shm_scatter_topk_kunpeng requires contiguous tensors");

    const int rank = get_intra_node_rank();
    const int size = get_intra_node_size();
    TORCH_CHECK(num_ranks == size, "shm_scatter_topk_kunpeng: num_ranks ", num_ranks,
                " != intra_node_size ", size, " (sub-group scatters unsupported)");
    if (rows == 0) {
        return;
    }

    const int32_t *id_p = ids.data_ptr<int32_t>();
    const int32_t *id_n = ids_n.data_ptr<int32_t>();
    const int32_t *tie_p = ties.data_ptr<int32_t>();
    const int32_t *tie_n = ties_n.data_ptr<int32_t>();
    const int32_t *cnt = counts.data_ptr<int32_t>();
    const int32_t *st = state.data_ptr<int32_t>();
    int32_t *my_out = output.data_ptr<int32_t>();
    int32_t *my_tie = tie_buf.data_ptr<int32_t>();

    // Where this rank's block starts, per row, and the consistency of the
    // local emit with the counts the last threshold round published.
    std::vector<int64_t> base_gt(static_cast<size_t>(rows));
    std::vector<int64_t> base_eq(static_cast<size_t>(rows));
    for (int64_t t = 0; t < rows; ++t) {
        const int64_t need = st[t * 8 + 1];
        int64_t bg = 0;
        int64_t be = 0;
        for (int64_t r = 0; r < rank; ++r) {
            bg += cnt[(t * num_ranks + r) * 2];
            be += std::min<int64_t>(cnt[(t * num_ranks + r) * 2 + 1], need);
        }
        const int64_t n_gt = id_n[t];
        const int64_t n_tie = tie_n[t];
        TORCH_CHECK(n_gt == cnt[(t * num_ranks + rank) * 2], "row ", t, ": emit wrote ", n_gt,
                    " winners but the counts say ", cnt[(t * num_ranks + rank) * 2]);
        TORCH_CHECK(n_tie == std::min<int64_t>(cnt[(t * num_ranks + rank) * 2 + 1], need), "row ", t,
                    ": emit wrote ", n_tie, " ties but the counts say ",
                    std::min<int64_t>(cnt[(t * num_ranks + rank) * 2 + 1], need));
        base_gt[static_cast<size_t>(t)] = bg;
        base_eq[static_cast<size_t>(t)] = be;
    }

    // One task per row that has something to scatter: the padded rows carry
    // nothing, and a task per empty row costs more than the nothing it writes.
    std::vector<int64_t> active;
    for (int64_t t = 0; t < rows; ++t) {
        if (id_n[t] > 0 || tie_n[t] > 0) {
            active.push_back(t);
        }
    }
    const int64_t n_active = static_cast<int64_t>(active.size());

    if (is_shm_tensor(output) && is_shm_tensor(tie_buf)) {
        std::vector<int32_t *> peer_out(static_cast<size_t>(size));
        std::vector<int32_t *> peer_tie(static_cast<size_t>(size));
        for (int r = 0; r < size; ++r) {
            get_peer_shm_baseptr(r, my_out, reinterpret_cast<void **>(&peer_out[static_cast<size_t>(r)]));
            get_peer_shm_baseptr(r, my_tie, reinterpret_cast<void **>(&peer_tie[static_cast<size_t>(r)]));
        }
        if (n_active > 0) kutacc::parallel_for(0, n_active, 1, [&](int64_t begin, int64_t end) {
            for (int64_t ai = begin; ai < end; ++ai) {
                const int64_t t = active[static_cast<size_t>(ai)];
                const int32_t *src_ids = id_p + t * topk;
                const int32_t *src_ties = tie_p + t * tie_cap * 2;
                const size_t id_bytes = static_cast<size_t>(id_n[t]) * sizeof(int32_t);
                const size_t tie_bytes = static_cast<size_t>(tie_n[t]) * 2 * sizeof(int32_t);
                for (int r = 0; r < size; ++r) {
                    std::memcpy(peer_out[static_cast<size_t>(r)] + t * topk + base_gt[static_cast<size_t>(t)],
                                src_ids, id_bytes);
                    std::memcpy(peer_tie[static_cast<size_t>(r)] +
                                    (t * tie_cols + base_eq[static_cast<size_t>(t)]) * 2,
                                src_ties, tie_bytes);
                }
            }
        });
        // every rank's writes are visible before its finish reads the buffer
        kupl_shm_fence(kupl_win_intra_node);
        return;
    }

    // Eager fallback: publish my block in a cached SHM send buffer, then pull
    // every rank's block into the local output / tie_buf at the same offsets.
    // Row layout (int32): [ids: topk][ties: 2 * topk][n_gt][n_tie].
    const int64_t row_words = 3 * topk + 2;
    at::Tensor send = get_or_create_shm_tensor(row_words, rows);
    TORCH_CHECK(send.numel() * send.element_size() >= rows * row_words * static_cast<int64_t>(sizeof(int32_t)),
                "shm_scatter_topk_kunpeng: SHM send buffer too small for ", rows, " x ", row_words,
                " int32");
    int32_t *s = reinterpret_cast<int32_t *>(send.data_ptr());
    for (int64_t t = 0; t < rows; ++t) {
        int32_t *row = s + t * row_words;
        std::memcpy(row, id_p + t * topk, static_cast<size_t>(topk) * sizeof(int32_t));
        std::memcpy(row + topk, tie_p + t * tie_cap * 2, static_cast<size_t>(topk) * 2 * sizeof(int32_t));
        row[3 * topk] = id_n[t];
        row[3 * topk + 1] = tie_n[t];
    }
    // all producer writes visible before the reads
    kupl_shm_fence(kupl_win_intra_node);

    std::vector<int32_t *> peer_send(static_cast<size_t>(size));
    for (int r = 0; r < size; ++r) {
        get_peer_shm_baseptr(r, s, reinterpret_cast<void **>(&peer_send[static_cast<size_t>(r)]));
    }
    kutacc::parallel_for(0, rows, 1, [&](int64_t begin, int64_t end) {
        for (int64_t t = begin; t < end; ++t) {
            const int64_t need = st[t * 8 + 1];
            int64_t bg = 0;
            int64_t be = 0;
            for (int r = 0; r < size; ++r) {
                const int32_t *row = ((r == rank) ? s : peer_send[static_cast<size_t>(r)]) + t * row_words;
                const int64_t n_gt = cnt[(t * num_ranks + r) * 2];
                const int64_t n_tie = std::min<int64_t>(cnt[(t * num_ranks + r) * 2 + 1], need);
                std::memcpy(my_out + t * topk + bg, row, static_cast<size_t>(n_gt) * sizeof(int32_t));
                std::memcpy(my_tie + (t * tie_cols + be) * 2, row + topk,
                            static_cast<size_t>(n_tie) * 2 * sizeof(int32_t));
                bg += n_gt;
                be += n_tie;
            }
        }
    });
    // all reads done before any producer overwrites the send buffers
    kupl_shm_fence(kupl_win_intra_node);
}
