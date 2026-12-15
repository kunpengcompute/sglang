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

// Thin ATen wrappers of the kutacc distributed radix selection ops
// (kutacc::indexer_radix_*, see kutacc.h). All of them are direct-write graph
// ops: every tensor is caller-allocated, so shape_infer returns no extra
// outputs and the graph replay re-runs them.
//
// The protocol, per layer and per step:
//   paged_mqa_logits_scores_{,fp8_}kunpeng   -> scores [T, C]   (attention/indexer.cpp)
//   indexer_radix_init_kunpeng               -> state
//   4 x { indexer_radix_hist_kunpeng -> shm_allgather_if_kunpeng -> indexer_radix_select_kunpeng }
//   indexer_radix_emit_kunpeng               -> ids / ties of this rank
//   shm_scatter_topk_kunpeng                 -> every rank's output / tie_buf
//   indexer_radix_finish_kunpeng             -> output [T, topk], ascending ids

#include <ATen/ATen.h>
#include <torch/all.h>

#include <cstdint>

#include <kutacc.h>

#include "../utils/utils.h"

#if defined(KUTACC_FEATURE_INDEXER_RADIX_SELECT)
#define SGLANG_KUTACC_HAS_INDEXER_RADIX_SELECT 1
#else
#define SGLANG_KUTACC_HAS_INDEXER_RADIX_SELECT 0
#endif

#define SGLANG_INDEXER_RADIX_REQUIRE()                                                                   \
    TORCH_CHECK(SGLANG_KUTACC_HAS_INDEXER_RADIX_SELECT,                                                   \
                "This KuTACC build does not provide the distributed radix selection "                     \
                "(KUTACC_FEATURE_INDEXER_RADIX_SELECT); install a matching KuTACC release")

// state: [rows, 8] int32, see kutacc.h indexer_radix_init. scoring_seq_lens is
// the scoring view ([batch] int32, padded sequences zeroed) and real_rows
// ([1] int32) receives the number of leading rows that carry work.
void indexer_radix_init_kunpeng(int64_t topk, at::Tensor scoring_seq_lens, int64_t rows_per_seq,
                                at::Tensor state, at::Tensor real_rows)
{
    SGLANG_INDEXER_RADIX_REQUIRE();
    TORCH_CHECK(state.dim() == 2 && state.scalar_type() == at::kInt, "state must be a 2D int32 tensor");
    TORCH_CHECK(scoring_seq_lens.dim() == 1 && scoring_seq_lens.scalar_type() == at::kInt,
                "scoring_seq_lens must be a 1D int32 tensor");
    TORCH_CHECK(real_rows.dim() == 1 && real_rows.scalar_type() == at::kInt,
                "real_rows must be a 1D int32 tensor");
    TORCH_CHECK(state.is_contiguous() && scoring_seq_lens.is_contiguous() && real_rows.is_contiguous(),
                "state, scoring_seq_lens and real_rows must be contiguous");
    kutacc::indexer_radix_init(static_cast<int>(topk), to_kutacc<int, 1>(scoring_seq_lens),
                               static_cast<int>(rows_per_seq), to_kutacc<int, 2>(state),
                               to_kutacc<int, 1>(real_rows));
}

// scores: [rows, C] float32 local score vector (paged_mqa_logits_scores_kunpeng).
// slot_counts: [rows] int32 valid local slots per row -- only
// scores[t, 0..slot_counts[t]) is read, the pool-sized padding never is.
// hist:   [rows, 256] int32 direct-write.
void indexer_radix_hist_kunpeng(at::Tensor scores, at::Tensor slot_counts, at::Tensor state,
                                int64_t digit, at::Tensor hist)
{
    SGLANG_INDEXER_RADIX_REQUIRE();
    TORCH_CHECK(scores.dim() == 2 && scores.scalar_type() == at::kFloat, "scores must be a 2D float32 tensor");
    TORCH_CHECK(slot_counts.dim() == 1 && slot_counts.scalar_type() == at::kInt,
                "slot_counts must be a 1D int32 tensor");
    TORCH_CHECK(hist.dim() == 2 && hist.scalar_type() == at::kInt, "hist must be a 2D int32 tensor");
    TORCH_CHECK(scores.is_contiguous() && slot_counts.is_contiguous() && hist.is_contiguous(),
                "scores, slot_counts and hist must be contiguous");
    kutacc::indexer_radix_hist(to_kutacc<float, 2>(scores), to_kutacc<int, 1>(slot_counts),
                               to_kutacc<int, 2>(state), static_cast<int>(digit), to_kutacc<int, 2>(hist));
}

// hist_gathered: [num_ranks * gathered_rows, 256] int32 (rank-major, only the
// real rows were gathered). gathered_rows: [1] int32.
// counts: [rows, num_ranks, 2] int32 direct-write; flag: [1] int32 direct-write.
void indexer_radix_select_kunpeng(at::Tensor hist_gathered, int64_t num_ranks, int64_t topk,
                                  int64_t tie_cap, int64_t digit, at::Tensor gathered_rows, at::Tensor state,
                                  at::Tensor counts, at::Tensor flag)
{
    SGLANG_INDEXER_RADIX_REQUIRE();
    TORCH_CHECK(hist_gathered.dim() == 2 && hist_gathered.scalar_type() == at::kInt,
                "hist_gathered must be a 2D int32 tensor");
    TORCH_CHECK(gathered_rows.dim() == 1 && gathered_rows.scalar_type() == at::kInt,
                "gathered_rows must be a 1D int32 tensor");
    TORCH_CHECK(counts.dim() == 3 && counts.scalar_type() == at::kInt, "counts must be a 3D int32 tensor");
    TORCH_CHECK(flag.dim() == 1 && flag.scalar_type() == at::kInt, "flag must be a 1D int32 tensor");
    TORCH_CHECK(hist_gathered.is_contiguous() && gathered_rows.is_contiguous() && counts.is_contiguous() &&
                    flag.is_contiguous(),
                "hist_gathered, gathered_rows, counts and flag must be contiguous");
    kutacc::indexer_radix_select(to_kutacc<int, 2>(hist_gathered), static_cast<int>(num_ranks),
                                 static_cast<int>(topk), static_cast<int>(tie_cap), static_cast<int>(digit),
                                 to_kutacc<int, 1>(gathered_rows), to_kutacc<int, 2>(state),
                                 to_kutacc<int, 3>(counts), to_kutacc<int, 1>(flag));
}

// pos_pages: [batch, local_pages] int32 (the page table of this rank's shard).
// slot_counts: [rows] int32 valid local slots per row.
// ids [rows, topk] / ids_n [rows] / ties [rows, topk, 2] / ties_n [rows]: direct-write.
void indexer_radix_emit_kunpeng(at::Tensor scores, at::Tensor slot_counts, at::Tensor pos_pages,
                                int64_t block_size, int64_t rows_per_seq, at::Tensor state, at::Tensor ids,
                                at::Tensor ids_n, at::Tensor ties, at::Tensor ties_n)
{
    SGLANG_INDEXER_RADIX_REQUIRE();
    TORCH_CHECK(slot_counts.dim() == 1 && slot_counts.scalar_type() == at::kInt,
                "slot_counts must be a 1D int32 tensor");
    TORCH_CHECK(pos_pages.dim() == 2 && pos_pages.scalar_type() == at::kInt,
                "pos_pages must be a 2D int32 tensor");
    TORCH_CHECK(ids.dim() == 2 && ids.scalar_type() == at::kInt, "ids must be a 2D int32 tensor");
    TORCH_CHECK(ids_n.dim() == 1 && ids_n.scalar_type() == at::kInt, "ids_n must be a 1D int32 tensor");
    TORCH_CHECK(ties.dim() == 3 && ties.scalar_type() == at::kInt, "ties must be a 3D int32 tensor");
    TORCH_CHECK(ties_n.dim() == 1 && ties_n.scalar_type() == at::kInt, "ties_n must be a 1D int32 tensor");
    TORCH_CHECK(slot_counts.is_contiguous() && pos_pages.is_contiguous() && ids.is_contiguous() &&
                    ids_n.is_contiguous() && ties.is_contiguous() && ties_n.is_contiguous(),
                "slot_counts, pos_pages, ids, ids_n, ties and ties_n must be contiguous");
    kutacc::indexer_radix_emit(to_kutacc<float, 2>(scores), to_kutacc<int, 1>(slot_counts),
                               to_kutacc<int, 2>(pos_pages), static_cast<int>(block_size),
                               static_cast<int>(rows_per_seq), to_kutacc<int, 2>(state),
                               to_kutacc<int, 2>(ids), to_kutacc<int, 1>(ids_n),
                               to_kutacc<int, 3>(ties), to_kutacc<int, 1>(ties_n));
}

// output [rows, topk] int32 (winners scattered by their owners) and
// tie_buf [rows, num_ranks * topk, 2] int32 (gathered tie candidates) are
// rewritten in place: ascending ids, -1 padding.
void indexer_radix_finish_kunpeng(at::Tensor counts, at::Tensor state, int64_t topk, at::Tensor output,
                                  at::Tensor tie_buf)
{
    SGLANG_INDEXER_RADIX_REQUIRE();
    TORCH_CHECK(output.dim() == 2 && output.scalar_type() == at::kInt, "output must be a 2D int32 tensor");
    TORCH_CHECK(tie_buf.dim() == 3 && tie_buf.scalar_type() == at::kInt, "tie_buf must be a 3D int32 tensor");
    TORCH_CHECK(output.is_contiguous() && tie_buf.is_contiguous(), "output and tie_buf must be contiguous");
    kutacc::indexer_radix_finish(to_kutacc<int, 3>(counts), to_kutacc<int, 2>(state), static_cast<int>(topk),
                                 to_kutacc<int, 2>(output), to_kutacc<int, 3>(tie_buf));
}
