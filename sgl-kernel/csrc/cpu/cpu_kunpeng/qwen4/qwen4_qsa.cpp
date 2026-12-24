// Copyright 2026. Licensed under the Apache License, Version 2.0.
// Qwen4 QSA state preparation and physical-slot sparse attention.  The index
// scorer itself remains the public KuTACC BF16 SME paged-MQA implementation.
#include <ATen/ATen.h>
#include "qwen4_bucket.h"
#include <torch/library.h>
#include <kutacc.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cstdlib>
#include <new>
#include <type_traits>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#if defined(__AARCH64EL__) && __has_include(<kutacc_sparse_pv.h>)
#include <kutacc_sparse_pv.h>
#define SGLANG_KUTACC_PV_ZIP
#endif
#endif
#include "cpu_kunpeng/adapters/register_graph_kernels.h"
#include "qwen4_layout.h"

// For the one-request 4096-row graph only. Row permutation preserves 128-row panels.
static inline int real_qrow(int i) {
    return (i / 128 % 2 ? 31 - i / 256 : i / 256) * 128 + i % 128;
}
static inline int virtual_qrow(int i) {
    return (i < 2048 ? 2 * (i / 128) : 63 - 2 * (i / 128)) * 128 + i % 128;
}
void qwen4_topk_window(at::Tensor q, at::Tensor cur_kv_cache, at::Tensor weight, at::Tensor block_tables,
                       at::Tensor seq_lens, at::Tensor cur_lens, at::Tensor output, at::Tensor workspace,
                       int64_t topk, int64_t output_coord, int64_t mode, int64_t row_start, int64_t row_rows);

namespace {
using BF = at::BFloat16;

float norm_weight(const at::Tensor& w, int64_t i) {
    return w.scalar_type() == at::kFloat ? w.data_ptr<float>()[i] : float(w.data_ptr<BF>()[i]);
}

// Gemma norm is computed in FP32, then rounded to the input BF16 dtype.
// RoPE uses BF16 factors and explicit BF16 products, matching the upstream
// portable apply_rotary_emb path (rather than silently changing its rounding).
void norm_rope(const BF* input, BF* output, int64_t dim, const at::Tensor& weight, double eps,
               const int64_t* pos, const float* cos_sin, int64_t cos_stride, const int32_t* axis,
               int64_t rotary_dim) {
    float sum = 0;
    for (int64_t d = 0; d < dim; ++d) sum += float(input[d]) * float(input[d]);
    const float inv = 1.0f / std::sqrt(sum / dim + float(eps));
    for (int64_t d = 0; d < dim; ++d) output[d] = BF(float(input[d]) * inv * (1.0f + norm_weight(weight, d)));
    const int64_t half = rotary_dim / 2;
    for (int64_t d = 0; d < half; ++d) {
        const float* cs = cos_sin + pos[axis[d]] * cos_stride;
        const BF c(cs[d]), s(cs[d + half]);
        const BF x = output[d], y = output[d + half];
        const BF xc(float(x) * float(c)), ys(float(y) * float(s));
        const BF yc(float(y) * float(c)), xs(float(x) * float(s));
        output[d] = BF(float(xc) - float(ys));
        output[d + half] = BF(float(yc) + float(xs));
    }
}

int64_t sequence_for_row(const int32_t* qsl, int64_t batch, int64_t row) {
    return std::upper_bound(qsl, qsl + batch + 1, row) - qsl - 1;
}
} // namespace

// All output/state tensors are caller-owned; no hidden per-forward allocation.
// Packed A: [2 K panels][4096 rows in groups of 16][1024], packed W:
// [16 N panels][2 K panels][40 x 1024]. Keep K reduction and BF16 conversion intact.
// Only qwen4_qsa_prepare_window with the SAME score_first may consume this output.
void qwen4_qsa_project_window(at::Tensor packed, at::Tensor weight, at::Tensor sw, at::Tensor sx,
                              at::Tensor prefixes, at::Tensor out, at::Tensor scratch, int64_t first) {
    constexpr int64_t M = 4096, N = 640, K = 2048, H = 128, Local = 256, TK = 1024, TN = 40, NK = 160,
                      TM = M / 4;
    static_assert((N - NK) % TN == 0 && NK >= H && (NK / TN) * (K / TK) * (M / TM) == 32);
    static_assert(M * K / 2 + M * NK <= 2 * M * N && 2 * M * NK + 1024 <= M * N);
    static_assert(Local * K / 2 + 2 * Local * N + 1024 <= 2 * M * N);
    TORCH_CHECK(first >= 0 && first <= M - Local && first % Local == 0 && kutacc::get_thread_num() == 32);
    for (auto& t : {packed, weight, sw, sx, prefixes, out, scratch})
        TORCH_CHECK(t.device().is_cpu() && t.is_contiguous());
    TORCH_CHECK(packed.numel() == M * K && weight.size(0) == N && weight.size(1) == K && sw.numel() == N &&
                sx.numel() == M && prefixes.numel() == 1 && out.size(0) == M && out.size(1) == N &&
                scratch.numel() >= 2 * M * N + 1024);
    auto* a = packed.data_ptr<int8_t>();
    auto* w = weight.data_ptr<int8_t>();
    auto* ws = sw.data_ptr<float>();
    auto* xs = sx.data_ptr<float>();
    auto* y = reinterpret_cast<bfloat16_t*>(out.data_ptr<at::BFloat16>());
    auto* tmp = reinterpret_cast<bfloat16_t*>(scratch.data_ptr<at::BFloat16>());
    const auto original = [&]() {
        kutacc::s8_s8_packed_gemm_bf16_dq(M, N, K, {M, TN, TK}, a, w, xs, ws, y, tmp);
    };
    if (prefixes.data_ptr<int32_t>()[0] < 0) {
        original();
        return;
    }
    alignas(64) float ordered[Local];
    // Reorder full 16-row panels by memcpy.
    auto* panel = reinterpret_cast<int8_t*>(tmp);
    auto* tail = tmp + M * K / 2;
    kutacc::parallel_for(0, 32, 1, [&](int64_t b, int64_t e) {
        for (int64_t t = b; t < e; ++t) {
            const int64_t offset = (t % 4) * TM / 4;
            const int64_t from = (t / 4 % 2) * M + (t / 8) * TM + offset;
            std::memcpy(panel + t * (TM / 4) * TK, a + from * TK, (TM / 4) * TK);
        }
    });
    // Last four 40-column panels include 32 redundant Q channels, then all K.
    // Reuse the not-yet-live destination as split-K scratch for this GEMM.
    kutacc::s8_s8_packed_gemm_bf16_dq(M, NK, K, {TM, TN, TK}, panel, w + (N - NK) * K, xs, ws + (N - NK), tail,
                                      y);
    kutacc::parallel_for(0, M, 1, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) {
            std::memcpy(y + i * N + N - H, tail + i * NK + NK - H, H * sizeof(bfloat16_t));
            if (i < Local) {
                auto origin = real_qrow(first + i);
                ordered[i] = xs[origin];
                for (int j = 0; j < 2; ++j)
                    std::memcpy(panel + (j * Local + i) * TK, a + (j * M + origin) * TK, TK);
            }
        }
    });
    kutacc::s8_s8_packed_gemm_bf16_dq(Local, N, K, {Local, TN, TK}, panel, w, ordered, ws, tail,
                                      tmp + Local * K / 2);
    kutacc::parallel_for(0, Local, 1, [&](int64_t b, int64_t e) {
        for (auto i = b; i < e; ++i) std::memcpy(y + real_qrow(first + i) * N, tail + i * N, N * sizeof(*y));
    });
}

void qwen4_qsa_prepare_window(at::Tensor qk, at::Tensor qw, at::Tensor kw, at::Tensor qsl, at::Tensor req_ids,
                              at::Tensor state_ids, at::Tensor prefixes, at::Tensor rope_positions,
                              at::Tensor page_tables, at::Tensor compressed, at::Tensor raw_state,
                              at::Tensor rope_state, at::Tensor state_lengths, at::Tensor raw_checkpoints,
                              at::Tensor rope_checkpoints, at::Tensor checkpoint_lengths, at::Tensor qout,
                              at::Tensor synthetic_tables, at::Tensor compressed_lengths, at::Tensor cos_sin,
                              at::Tensor axis_map, double eps, int64_t ratio, int64_t rotary_dim, bool verify,
                              int64_t checkpoint_offset, int64_t score_first) {

    const int64_t rows = qk.size(0), dim = compressed.size(2);
    const int64_t heads = qout.size(1), batch = req_ids.numel();
    const int64_t pages = page_tables.size(1), page_size = compressed.size(1);
    const int64_t steps = raw_checkpoints.size(1) - 1;
    TORCH_CHECK(qk.scalar_type() == at::kBFloat16 && qk.is_contiguous());
    TORCH_CHECK(qk.size(1) == (heads + 1) * dim && qout.size(2) == dim);
    TORCH_CHECK((qw.scalar_type() == at::kFloat || qw.scalar_type() == at::kBFloat16) &&
                (kw.scalar_type() == at::kFloat || kw.scalar_type() == at::kBFloat16));
    TORCH_CHECK(ratio >= 2 && ratio <= 16 && dim <= 256);
    TORCH_CHECK(rotary_dim > 0 && rotary_dim % 2 == 0 && rotary_dim <= dim);
    TORCH_CHECK(qsl.scalar_type() == at::kInt && req_ids.scalar_type() == at::kInt &&
                state_ids.scalar_type() == at::kInt && prefixes.scalar_type() == at::kInt);
    TORCH_CHECK(rope_positions.scalar_type() == at::kLong && rope_positions.size(1) == 3);
    TORCH_CHECK(page_tables.scalar_type() == at::kInt && page_tables.is_contiguous());
    TORCH_CHECK(compressed.scalar_type() == at::kBFloat16 && compressed.is_contiguous());
    TORCH_CHECK(raw_state.scalar_type() == at::kBFloat16 && raw_state.size(1) == ratio);
    TORCH_CHECK(cos_sin.scalar_type() == at::kFloat && axis_map.scalar_type() == at::kInt);
    const auto* qs = qsl.data_ptr<int32_t>();
    const auto* ri = req_ids.data_ptr<int32_t>();
    const auto* si = state_ids.data_ptr<int32_t>();
    const auto* pf = prefixes.data_ptr<int32_t>();
    const auto* rp = rope_positions.data_ptr<int64_t>();
    const auto* pt = page_tables.data_ptr<int32_t>();
    const auto* in = qk.data_ptr<BF>();
    auto* raw = raw_state.data_ptr<BF>();
    auto* ropes = rope_state.data_ptr<int64_t>();
    auto* lengths = state_lengths.data_ptr<int32_t>();
    auto* cp = raw_checkpoints.data_ptr<BF>();
    auto* rc = rope_checkpoints.data_ptr<int64_t>();
    auto* cl = checkpoint_lengths.data_ptr<int32_t>();
    auto* ck = compressed.data_ptr<BF>();
    auto* qo = qout.data_ptr<BF>();
    auto* st = synthetic_tables.data_ptr<int32_t>();
    auto* sl = compressed_lengths.data_ptr<int32_t>();
    const auto* cs = cos_sin.data_ptr<float>();
    const auto* ax = axis_map.data_ptr<int32_t>();
    const int64_t state_elems = ratio * dim, rope_elems = ratio * 3;
    TORCH_CHECK(qs[0] == 0 && qs[batch] == rows);
    for (int64_t b = 0; b < batch; ++b) {
        if (pf[b] < 0) continue; // explicit scheduler padding, not request slot 0
        TORCH_CHECK(si[b] >= 0 && si[b] < raw_state.size(0));
        TORCH_CHECK(ri[b] >= 0 && ri[b] < page_tables.size(0));
        if (pf[b] == 0) {
            // A scheduler slot may belong to a previous, finished request.
            // Prefix zero starts a new sequence on eager AND graph replay;
            // no stale pending key or RoPE coordinate may enter its first group.
            std::fill(raw + si[b] * state_elems, raw + (si[b] + 1) * state_elems, BF(0));
            std::fill(ropes + si[b] * rope_elems, ropes + (si[b] + 1) * rope_elems, 0);
            lengths[si[b]] = 0;
            std::fill(cl + si[b] * (steps + 1), cl + (si[b] + 1) * (steps + 1), -1);
        }
        TORCH_CHECK(lengths[si[b]] == pf[b], "QSA pending state/prefix mismatch");
        TORCH_CHECK(!verify || (checkpoint_offset >= 0 && checkpoint_offset + qs[b + 1] - qs[b] <= steps));
        if (verify && checkpoint_offset == 0) {
            std::fill(cl + si[b] * (steps + 1), cl + (si[b] + 1) * (steps + 1), -1);
            std::memcpy(cp + si[b] * (steps + 1) * state_elems, raw + si[b] * state_elems,
                        state_elems * sizeof(BF));
            std::memcpy(rc + si[b] * (steps + 1) * rope_elems, ropes + si[b] * rope_elems,
                        rope_elems * sizeof(int64_t));
            cl[si[b] * (steps + 1)] = pf[b];
        } else if (verify) {
            TORCH_CHECK(cl[si[b] * (steps + 1) + checkpoint_offset] == pf[b],
                        "QSA draft checkpoint continuation mismatch");
        }
    }
    // The rank consumes only this query window. All ranks still publish all K groups.
    const bool window = !verify && rows == 4096 && batch == 1 && pf[0] >= 0 && score_first >= 0 &&
                        score_first <= rows - 256 && score_first % 256 == 0;
    const bool pair = window && ratio == 4;
    auto write_query = [&](int64_t i, int64_t b) {
        for (int64_t h = 0; h < heads; ++h)
            norm_rope(in + (pair ? real_qrow(i) : i) * (heads + 1) * dim + h * dim, qo + (i * heads + h) * dim,
                      dim, qw, eps, rp + (pair ? real_qrow(i) : i) * 3, cs, cos_sin.stride(0), ax, rotary_dim);
        std::memcpy(st + i * pages, pt + ri[b] * pages, pages * sizeof(int32_t));
    };
    // No pending-ring writes until every completed group has read its old
    // prefix members.  Rows may therefore run in parallel without races.
    kutacc::parallel_for(0, rows, 1, [&](int64_t begin, int64_t end) {
        for (int64_t row = begin; row < end; ++row) {
            const int64_t b = sequence_for_row(qs, batch, row);
            if (pf[b] < 0) {
                std::fill(qo + row * heads * dim, qo + (row + 1) * heads * dim, BF(0));
                std::fill(st + row * pages, st + (row + 1) * pages, 0);
                sl[row] = 0;
                continue;
            }
            const int64_t pos = pf[b] + row - qs[b];
            if (!window)
                write_query(row, b);
            else if ((row & 15) == 0)
                write_query(score_first + row / 16, 0);
            sl[row] = pair ? (pf[0] + real_qrow(row) + 1) / ratio : (pos + 1) / ratio;
            if ((pos + 1) % ratio != 0) continue;
            const int64_t block = pos / ratio;
            TORCH_CHECK(block / page_size < pages, "QSA compressed capacity exceeded");
            const int64_t page = pt[ri[b] * pages + block / page_size];
            TORCH_CHECK(page >= 0 && page < compressed.size(0));
            BF pooled[256];
            int64_t first_rope[3];
            if (ratio == 4) {
                const BF* source[4];
                for (int j = 0; j < 4; ++j) {
                    const int64_t member = block * 4 + j;
                    source[j] = member < pf[b] ? raw + (si[b] * ratio + j) * dim
                                               : in + ((qs[b] + member - pf[b]) * (heads + 1) + heads) * dim;
                }
                for (int64_t d = 0; d < dim; ++d) {
                    float v = 0.f;
                    for (int j = 0; j < 4; ++j) v += float(source[j][d]);
                    pooled[d] = BF(v / 4.f);
                }
            } else
                for (int64_t d = 0; d < dim; ++d) {
                    float sum = 0;
                    for (int64_t j = 0; j < ratio; ++j) {
                        const int64_t member = block * ratio + j;
                        if (member < pf[b])
                            sum += float(raw[(si[b] * ratio + member % ratio) * dim + d]);
                        else {
                            const int64_t member_row = qs[b] + member - pf[b];
                            sum += float(in[member_row * (heads + 1) * dim + heads * dim + d]);
                        }
                    }
                    pooled[d] = BF(sum / ratio);
                }
            const int64_t first = block * ratio;
            const int64_t* group_rope =
                first < pf[b] ? ropes + (si[b] * ratio + first % ratio) * 3 : rp + (qs[b] + first - pf[b]) * 3;
            std::copy(group_rope, group_rope + 3, first_rope);
            // Replicated indexers can share ck across ranks. norm_rope reads
            // back the normalized output during rotation, so keep its
            // intermediate values private and publish only the finished key.
            BF rotated[256];
            norm_rope(pooled, rotated, dim, kw, eps, first_rope, cs, cos_sin.stride(0), ax, rotary_dim);
            std::memcpy(ck + (page * page_size + block % page_size) * dim, rotated, dim * sizeof(BF));
        }
    });
    // One worker owns each request ring.  Verify keeps ALL intermediate
    // snapshots, including the pre-verify snapshot at step zero.
    kutacc::parallel_for(0, batch, 1, [&](int64_t begin, int64_t end) {
        for (int64_t b = begin; b < end; ++b) {
            if (pf[b] < 0) continue;
            // Only the final write per ring slot survives outside verify.
            const int64_t first_live =
                verify ? int64_t(qs[b]) : std::max<int64_t>(qs[b], int64_t(qs[b + 1]) - ratio);
            for (int64_t row = first_live; row < qs[b + 1]; ++row) {
                const int64_t pos = pf[b] + row - qs[b], slot = pos % ratio;
                std::memcpy(raw + (si[b] * ratio + slot) * dim, in + row * (heads + 1) * dim + heads * dim,
                            dim * sizeof(BF));
                std::memcpy(ropes + (si[b] * ratio + slot) * 3, rp + row * 3, 3 * sizeof(int64_t));
                if (verify) {
                    const int64_t step = checkpoint_offset + row - qs[b] + 1;
                    std::memcpy(cp + (si[b] * (steps + 1) + step) * state_elems, raw + si[b] * state_elems,
                                state_elems * sizeof(BF));
                    std::memcpy(rc + (si[b] * (steps + 1) + step) * rope_elems, ropes + si[b] * rope_elems,
                                rope_elems * sizeof(int64_t));
                    cl[si[b] * (steps + 1) + step] = pos + 1;
                }
            }
            lengths[si[b]] = pf[b] + qs[b + 1] - qs[b];
        }
    });
}
void qwen4_qsa_prepare(at::Tensor qk, at::Tensor qw, at::Tensor kw, at::Tensor qsl, at::Tensor req_ids,
                       at::Tensor state_ids, at::Tensor prefixes, at::Tensor rope_positions,
                       at::Tensor page_tables, at::Tensor compressed, at::Tensor raw_state,
                       at::Tensor rope_state, at::Tensor state_lengths, at::Tensor raw_checkpoints,
                       at::Tensor rope_checkpoints, at::Tensor checkpoint_lengths, at::Tensor qout,
                       at::Tensor synthetic_tables, at::Tensor compressed_lengths, at::Tensor cos_sin,
                       at::Tensor axis_map, double eps, int64_t ratio, int64_t rotary_dim, bool verify,
                       int64_t checkpoint_offset) {
    qwen4_qsa_prepare_window(qk, qw, kw, qsl, req_ids, state_ids, prefixes, rope_positions, page_tables,
                             compressed, raw_state, rope_state, state_lengths, raw_checkpoints,
                             rope_checkpoints, checkpoint_lengths, qout, synthetic_tables, compressed_lengths,
                             cos_sin, axis_map, eps, ratio, rotary_dim, verify, checkpoint_offset, -1);
}

void qwen4_qsa_expand(at::Tensor block_indices, at::Tensor qsl, at::Tensor req_ids, at::Tensor prefixes,
                      at::Tensor req_to_token, at::Tensor slots, at::Tensor counts, int64_t ratio,
                      bool paired) {
    const int64_t rows = block_indices.size(0), topk = block_indices.size(1);
    const int64_t capacity = slots.size(1), batch = req_ids.numel();
    TORCH_CHECK(capacity >= topk * ratio + ratio - 1);
    TORCH_CHECK(req_to_token.scalar_type() == at::kInt && req_to_token.stride(1) == 1);
    const auto* blocks = block_indices.data_ptr<int32_t>();
    const auto* qs = qsl.data_ptr<int32_t>();
    const auto* req = req_ids.data_ptr<int32_t>();
    const auto* pf = prefixes.data_ptr<int32_t>();
    const auto* table = req_to_token.data_ptr<int32_t>();
    auto* out = slots.data_ptr<int32_t>();
    auto* nout = counts.data_ptr<int32_t>();
    const bool pair = paired && rows == 4096 && topk == 512 && batch == 1 && pf[0] >= 0;
    kutacc::parallel_for(0, rows, 1, [&](int64_t begin, int64_t end) {
        for (int64_t row = begin; row < end; ++row) {
            const int64_t b = sequence_for_row(qs, batch, row);
            int32_t* dst = out + row * capacity;
            int64_t n = 0;
            if (pf[b] >= 0) {
                const int64_t visible = pf[b] + row - qs[b] + 1;
                TORCH_CHECK(visible <= req_to_token.size(1));
                const auto* mapping = table + req[b] * req_to_token.stride(0);
                const int64_t complete = visible / ratio;
                const int ir = pair ? virtual_qrow(row) : row;
                for (int64_t i = 0; i < topk; ++i) {
                    const int32_t block = blocks[ir * topk + i];
                    if (block < 0 || block >= complete) continue;
                    if (ratio == 4)
                        std::memcpy(dst + n, mapping + int64_t(block) * 4, 16);
                    else
                        std::memcpy(dst + n, mapping + int64_t(block) * ratio, ratio * sizeof(*dst));
                    n += ratio;
                }
                for (int64_t pos = complete * ratio; pos < visible; ++pos) dst[n++] = mapping[pos];
            }
            std::fill(dst + n, dst + capacity, -1);
            nout[row] = n;
        }
    });
}

namespace {
float dot_bf16(const BF* a, const BF* b, int64_t dim) {
    float sum = 0;
    int64_t d = 0;
#if defined(__ARM_FEATURE_SVE)
    svfloat32_t acc = svdup_f32(0);
    for (; d + svcnth() <= dim; d += svcnth())
        acc = svbfdot_f32(acc, svld1_bf16(svptrue_b16(), reinterpret_cast<const bfloat16_t*>(a + d)),
                          svld1_bf16(svptrue_b16(), reinterpret_cast<const bfloat16_t*>(b + d)));
    sum = svaddv_f32(svptrue_b32(), acc);
#endif
    for (; d < dim; ++d) sum += float(a[d]) * float(b[d]);
    return sum;
}

#if defined(__ARM_FEATURE_SVE)
// Eight independent keys keep precisely the original per-key BF16-dot order.
// End all vector accumulator lifetimes before the caller enters std::exp.
__attribute__((noinline)) void dot8_bf16_d256(const BF* query, const BF* const* keys, float* scores) {
    const svbool_t pg = svptrue_b16();
    svfloat32_t a0 = svdup_f32(0), a1 = svdup_f32(0);
    svfloat32_t a2 = svdup_f32(0), a3 = svdup_f32(0);
    svfloat32_t a4 = svdup_f32(0), a5 = svdup_f32(0);
    svfloat32_t a6 = svdup_f32(0), a7 = svdup_f32(0);
    for (int64_t d = 0; d < 256; d += svcnth()) {
        const svbfloat16_t qv = svld1_bf16(pg, reinterpret_cast<const bfloat16_t*>(query + d));
        a0 = svbfdot_f32(a0, qv, svld1_bf16(pg, reinterpret_cast<const bfloat16_t*>(keys[0] + d)));
        a1 = svbfdot_f32(a1, qv, svld1_bf16(pg, reinterpret_cast<const bfloat16_t*>(keys[1] + d)));
        a2 = svbfdot_f32(a2, qv, svld1_bf16(pg, reinterpret_cast<const bfloat16_t*>(keys[2] + d)));
        a3 = svbfdot_f32(a3, qv, svld1_bf16(pg, reinterpret_cast<const bfloat16_t*>(keys[3] + d)));
        a4 = svbfdot_f32(a4, qv, svld1_bf16(pg, reinterpret_cast<const bfloat16_t*>(keys[4] + d)));
        a5 = svbfdot_f32(a5, qv, svld1_bf16(pg, reinterpret_cast<const bfloat16_t*>(keys[5] + d)));
        a6 = svbfdot_f32(a6, qv, svld1_bf16(pg, reinterpret_cast<const bfloat16_t*>(keys[6] + d)));
        a7 = svbfdot_f32(a7, qv, svld1_bf16(pg, reinterpret_cast<const bfloat16_t*>(keys[7] + d)));
    }
    scores[0] = svaddv_f32(svptrue_b32(), a0);
    scores[1] = svaddv_f32(svptrue_b32(), a1);
    scores[2] = svaddv_f32(svptrue_b32(), a2);
    scores[3] = svaddv_f32(svptrue_b32(), a3);
    scores[4] = svaddv_f32(svptrue_b32(), a4);
    scores[5] = svaddv_f32(svptrue_b32(), a5);
    scores[6] = svaddv_f32(svptrue_b32(), a6);
    scores[7] = svaddv_f32(svptrue_b32(), a7);
}
#endif
} // namespace

namespace {
// Map a sampled set of hot physical pages to one local buffer per call.
// Misses always use the original physical slot. Sampling affects cost only.
#if defined(__ARM_FEATURE_SVE)
#include "qsa_strip.h"
// The top half of a first chunk has a common dense prefix; test every physical panel.
#if defined(KUTACC_FEATURE_SPARSE_QK_16X256)
// One 64-byte load supplies both halves. Interleaving zero in the low
// halfword preserves every BF16 payload, without a conversion or rounding.
#ifdef SGLANG_KUTACC_PV_ZIP
static const bool use_pv_zip = [] {
    const char* v = std::getenv("SGLANG_KUNPENG_QWEN4_QSA_ZIP");
    return v && std::strcmp(v, "1") == 0;
}();
#endif
static inline void pv_prefill(float* acc, const qsa_strip::Values& tile, int length) {
#ifdef SGLANG_KUTACC_PV_ZIP
    if (use_pv_zip) return kutacc::tiles::sparse_pv256(acc, tile.v, tile.a, tile.b, length);
#endif
    qsa_strip::pv(acc, tile, length);
}
// A small non-mirrored query set. The original split-rows route takes
// precedence. Coordinates are still physical and may repeat or be unsorted.
static const bool qsa_direct_mode = [] {
    const char* env = std::getenv("SGLANG_KUNPENG_QWEN4_QSA_DIRECT");
    return env && !std::strcmp(env, "2");
}();
__attribute__((noinline)) static void direct_qsa(
    const BF* query, const BF* keys, const BF* values,
    int64_t k_stride, int64_t v_stride, int64_t key_rows,
    const int32_t* ids, int n, float scale, qsa_strip::State& s) {
    using namespace qsa_strip;
    s.maximum = -INFINITY;
    s.denom = 0.f;
    std::fill_n(s.acc, width, 0.f);
    Values tile;
    constexpr int ahead = 16;
    for (int first = 0; first < n; ) {
        const int length = std::min(n-first, block);
        for (int j = 0; j < length; j += 8) {
            const int size = std::min(8, length - j);
            const BF* ptrs[8];
            float scores[8];
            for (int i = 0; i < size; ++i) {
                const int u = first + j + i;
                const int id = ids[u];
                TORCH_CHECK(id >= 0 && id < key_rows, "QSA invalid physical KV slot");
                ptrs[i] = keys + id*k_stride;
                tile.v[j+i] = values + id*v_stride;
                if (u < n - ahead) {
                    const int future = ids[u + ahead];
                    if (future >= 0 && future < key_rows) {
                        for (int d = 0; d < width; d += 32) {
                            __builtin_prefetch(keys + future*k_stride + d, 0, 3);
                            __builtin_prefetch(values + future*v_stride + d, 0, 3);
                        }
                    }
                }
            }
            if (size == 8) dot8_bf16_d256(query, ptrs, scores);
            else for (int i = 0; i < size; ++i) scores[i] = dot_bf16(query, ptrs[i], width);
            for (int i = 0; i < size; ++i)
                weights(scores[i]*scale, s, tile.a[j+i], tile.b[j+i]);
        }
        pv_prefill(s.acc, tile, length);
        first += length;
    }
}
// Reuse one packed query across equal 32-key panels in the causal front.
static void score_causal_front(const qsa_strip::Inputs& x, int begin, int end) {
    using namespace qsa_strip;
    for (int t = begin / 32; t < end / 32; t++) {
        int r = t / 4 * 16 + t % 4 * 512;
        State st[16] = {};
        int common = 2048;
        for (int i = 0; i < 16; i++) {
            st[i].maximum = -INFINITY;
            st[i].count = x.counts[r + i];
            TORCH_CHECK(st[i].count >= 0 && st[i].count <= x.capacity);
            common = std::min(common, st[i].count / 32 * 32);
        }
        alignas(64) uint8_t packed[kutacc::kSparseQkPackBytes];
        if (common) kutacc::sparse_qk_pack_bf16_16x256(x.q + r * 256, packed);
        for (int j = 0; j < common; j += 32) {
            auto ids = x.ids + r * x.slot_stride + j;
            bool same = true;
            for (int i = 1; i < 16 && same; i++)
                same = !memcmp(ids, ids + x.slot_stride * i, 32 * sizeof(int32_t));
            if (!same) {
                for (int i = 0; i < 16; i++) advance<true>(x, r + i, j, st[i], 32);
                continue;
            }
            const void* k[32];
            Values tile;
            for (int l = 0; l < 32; l++) {
                auto slot = x.slot(ids, l);
                k[l] = x.ptr(x.k, x.local_k, slot);
                tile.v[l] = x.ptr(x.v, x.local_v, slot);
            }
            float scores[16 * 32];
            kutacc::sparse_qk_bf16_16x256(packed, k, 32, scores);
            for (int i = 0; i < 16; i++) {
                for (int l = 0; l < 32; l++) weights(scores[i * 32 + l] * x.scale, st[i], tile.a[l], tile.b[l]);
                pv_prefill(st[i].acc, tile, 32);
            }
        }
        for (int i = 0; i < 16; i++) {
            for (int j = common; j < st[i].count; j += block) advance<true>(x, r + i, j, st[i]);
            auto inv = st[i].denom > 0 ? 1.f / st[i].denom : 0.f;
            for (int d = 0; d < 256; d++) x.out[(r + i) * x.out_stride + d] = BF(st[i].acc[d] * inv);
        }
    }
}

// Collect adjacent low-occupancy panels into a contiguous interval in each
// query's already-sorted list. Retain the original order within every row.
static const int sparse_ratio = [] {
    auto* v = std::getenv("SGLANG_KUNPENG_QWEN4_QSA_SPARSE_RATIO");
    if (!v) return 0;
    char* end = nullptr;
    long t = std::strtol(v, &end, 10);
    return end != v && !*end && t >= 1 && t <= 64 ? int(t) : 0;
}();
__attribute__((noinline)) static void direct_span(const qsa_strip::Inputs& x, int r,
        int begin, int end, qsa_strip::State& s) {
    using namespace qsa_strip;
    const auto* ids = x.ids + r*x.slot_stride;
    const auto* q = x.q + r*x.q_stride;
    for (int j = begin; j < end; j += block) {
        const int n = std::min(block, end-j);
        Values tile;
        for (int a = 0; a < n; a += 8) {
            const int m = std::min(n-a, 8);
            const BF* keys[8];
            float z[8];
            for (int i = 0; i < m; ++i) {
                const auto slot = x.slot(ids,j+a+i);
                keys[i] = x.ptr(x.k,x.local_k,slot);
                tile.v[a+i] = x.ptr(x.v,x.local_v,slot);
            }
            if (m == 8) dot8_bf16_d256(q,keys,z);
            else for (int i = 0; i < m; ++i) z[i] = dot_bf16(q, keys[i], width);
            for (int i = 0; i < m; ++i)
                weights(z[i] * x.scale,s,tile.a[a+i],tile.b[a+i]);
        }
        pv_prefill(s.acc,tile,n);
    }
}
// Preserve each query's selected order. Equal logical group IDs can share
// scores only after all four physical slots have been compared.
template <bool Stream = false>
__attribute__((noinline)) static void score_sparse_range(const qsa_strip::Inputs& x, int r,
                                                         const int32_t* logical, bool paired,
                                                         qsa_strip::State* keep = nullptr,
                                                         int* positions = nullptr, bool last = true,
                                                         int64_t group_end = INT64_MAX,
                                                         int direct_ratio = sparse_ratio) {
    using namespace qsa_strip;
    State storage[Stream ? 1 : 16] = {};
    auto* state = Stream ? keep + r : storage;
    int cursor[16] = {};
    int stop[16];
    int pending[16];
    const int ratio = svcnth() == 32 ? direct_ratio : 0;
    alignas(64) uint8_t packed[kutacc::kSparseQkPackBytes];
    alignas(64) float score[16 * 256];
    const void* keys[256];
    bool ready = false;
    const int32_t* groups[16];
    for (int i = 0; i < 16; i++) {
        groups[i] = logical + (paired ? virtual_qrow(r + i) : r + i) * 512;
        state[i].count = x.counts[r + i];
        TORCH_CHECK(state[i].count >= 0 && state[i].count <= x.capacity && state[i].count < 2052);
        if constexpr (Stream)
            cursor[i] = positions[r + i];
        else
            state[i].maximum = -INFINITY;
        pending[i] = cursor[i];
    }
    for (;;) {
        int low = 0x7fffffff;
        for (int i = 0; i < 16; i++)
            if (cursor[i] + 4 <= state[i].count) low = std::min(low, groups[i][cursor[i] / 4]);
        if (low == 0x7fffffff || low >= group_end) break;
        TORCH_CHECK(low >= 0 && low < 0x7fffff00);
        const int base = low & ~63;
        for (int i = 0; i < 16; i++) {
            const auto* g = groups[i];
            int p = cursor[i];
            while (p + 4 <= state[i].count && g[p / 4] < base + 64) p += 4;
            stop[i] = p;
        }
        int col[64];
        const int32_t* first[64] = {};
        bool ok = true;
        int n = 0;
        for (int i = 0; i < 16 && ok; i++) {
            const auto* g = groups[i];
            const auto* row = x.ids + (r + i) * x.slot_stride;
            for (int j = cursor[i]; j < stop[i]; j += 4) {
                int id = g[j / 4] - base;
                if (unsigned(id) >= 64) {
                    ok = false;
                    break;
                }
                if (!first[id]) {
                    first[id] = row + j;
                    col[id] = n;
                    n += 4;
                } else if (std::memcmp(first[id], row + j, 16) != 0) {
                    ok = false;
                    break;
                }
            }
        }
        int k = (n + 15) & ~15;
        ok = ok && n > 0;
        if (ratio) {
            int useful = 0;
            for (int i = 0; i < 16; ++i) useful += stop[i]-cursor[i];
            if (ok && 16*k >= ratio*useful) {
                for (int i = 0; i < 16; ++i) cursor[i] = stop[i];
                continue;
            }
            for (int i = 0; i < 16; ++i) {
                if (cursor[i] > pending[i]) direct_span(x,r+i,pending[i],cursor[i],state[i]);
                pending[i] = stop[i];
            }
        }
        if (ok) {
            if (!ready) {
                kutacc::sparse_qk_pack_bf16_16x256(x.q + r * 256, packed);
                ready = true;
            }
            for (int h = 0; h < 64; h++)
                if (first[h]) {
                    for (int j = 0; j < 4; j++) keys[col[h] + j] = x.ptr(x.k, x.local_k, x.slot(first[h], j));
                }
            for (int j = n; j < k; j++) keys[j] = keys[0];
            kutacc::sparse_qk_bf16_16x256(packed, keys, k, score);
        }
        for (int i = 0; i < 16; i++) {
            auto& s = state[i];
            const auto* g = groups[i];
            const auto* row = x.ids + (r + i) * x.slot_stride;
            for (int j = cursor[i]; j < stop[i]; j += block) {
                const int m = std::min(block, stop[i] - j);
                if (!ok) {
                    advance<true>(x, r + i, j, s, m);
                    continue;
                }
                Values tile;
                for (int a = 0; a < m; a += 4) {
                    const float* z = score + i * k + col[g[(j + a) / 4] - base];
                    for (int u = 0; u < 4; u++) {
                        int pos = a + u;
                        tile.v[pos] = x.ptr(x.v, x.local_v, row[j + pos]);
                        weights(z[u] * x.scale, s, tile.a[pos], tile.b[pos]);
                    }
                }
                pv_prefill(s.acc, tile, m);
            }
            cursor[i] = stop[i];
        }
    }
    if (ratio) {
        for (int i = 0; i < 16; ++i)
            if (cursor[i] > pending[i]) direct_span(x,r+i,pending[i],cursor[i],state[i]);
    }
    if constexpr (Stream) {
        if (!last) {
            for (int i = 0; i < 16; i++) positions[r + i] = cursor[i];
            return;
        }
    }
    for (int i = 0; i < 16; i++) {
        auto& s = state[i];
        if (cursor[i] < s.count) advance<true>(x, r + i, cursor[i], s);
        const auto inv = s.denom > 0 ? 1.f / s.denom : 0.f;
        for (int d = 0; d < 256; d++) x.out[(r + i) * x.out_stride + d] = BF(s.acc[d] * inv);
    }
}

// A worker owns eight 16-row strips separated by 512 query positions.
static void score_sparse_rows(const qsa_strip::Inputs& x, const int32_t* logical, bool paired) {
    // The increasing causal front belongs to one unprefixed request only.
    // Two matching boundary counts cannot identify a mixed prefill batch.
    const bool front = paired && x.counts[0] == 1 && x.counts[2047] == 2048;
    kutacc::parallel_for(0, 4096, 1, [&](int64_t begin, int64_t end) {
        TORCH_CHECK(end - begin == 128 && begin % 128 == 0 && svcnth() == 32);
        if (front) score_causal_front(x, begin, end);
        for (int t = front ? 4 : 0; t < 8; t++)
            score_sparse_range(x, (begin / 128) * 16 + t * 512, logical, paired);
    });
}
#endif
#endif
struct LocalKV {
    static constexpr int64_t page = 64, capacity = 16384, width = 256;
    const BF* k;
    const BF* v;
    const int32_t* page_base;

    static LocalKV fill(float* storage, int64_t key_rows, const BF* kp, const BF* vp, const int32_t* ids,
                        const int32_t* ns, int64_t rows, int64_t stride, int64_t max_selected) {
        const int64_t pages = (key_rows + page - 1) / page;
        auto* keys = reinterpret_cast<BF*>(storage);
        auto* values = keys + capacity * width;
        auto* map = reinterpret_cast<int32_t*>(values + capacity * width);
        auto* order = map + pages;
        std::fill_n(map, pages, 0);
        // Sample one query per 64 rows, one slot per compressed group.
        for (int64_t r = rows - 1; r >= 0; r -= 64) {
            TORCH_CHECK(ns[r] >= 0 && ns[r] <= max_selected);
            for (int64_t j = 0; j < ns[r]; j += 4) {
                const auto s = ids[r * stride + j];
                TORCH_CHECK(s >= 0 && s < key_rows, "QSA invalid sampled slot");
                ++map[s / page];
            }
        }
        int64_t n = 0;
        for (int64_t i = 0; i < pages; ++i)
            if (map[i]) order[n++] = i;
        if (n > capacity / page) {
            std::nth_element(order, order + capacity / page, order + n, [map](int32_t a, int32_t b) {
                return map[a] == map[b] ? a < b : map[a] > map[b];
            });
            n = capacity / page;
        }
        std::fill_n(map, pages, -1);
        if (n)
            kutacc::parallel_for(0, n, 1, [&](int64_t begin, int64_t end) {
                for (int64_t i = begin; i < end; ++i) {
                    const int64_t src = order[i] * page;
                    const auto bytes = std::min(page, key_rows - src) * width * sizeof(BF);
                    std::memcpy(keys + i * page * width, kp + src * width, bytes);
                    std::memcpy(values + i * page * width, vp + src * width, bytes);
                    map[order[i]] = i * page;
                }
            });
        return {keys, values, map};
    }
};
#if defined(__ARM_FEATURE_SVE) && defined(KUTACC_FEATURE_SPARSE_QK_16X256)
// Keep all query states live across disjoint, ordered parts of the history.
// Each part fits one reusable mirror. Physical pages that do not fit remain
// readable through Inputs::ptr. Only an optimization for a single request.
static bool stream_sparse_rows(qsa_strip::Inputs x, const int32_t* logical, float* scratch, int64_t bytes,
                               int64_t rows, int64_t team, bool paired) {
    using namespace qsa_strip;
    constexpr int groups = 512, ratio = 4;
    if (team <= 0 || rows <= 0 || rows > bytes / int64_t(sizeof(State)) || team > rows) return false;
    auto logical_row = [&](int64_t r) { return (paired ? int64_t(virtual_qrow(r)) : r) * groups; };
    constexpr int page = LocalKV::page, panel = 64;
    const int64_t pages = (x.key_rows + page - 1) / page;
    const int64_t pitch = (pages + 63) & ~int64_t(63);
    const int64_t meta = sizeof(State) * rows + sizeof(int) * (2 * rows + 2 * pages) + team * pitch;
    const int64_t offset = (meta + 63) & ~int64_t(63);
    const int64_t page_bytes = 2 * width * sizeof(BF) * page;
    if (bytes < offset + page_bytes || reinterpret_cast<uintptr_t>(scratch) % 64) return false;
    const int64_t room = (bytes - offset) / page_bytes;
    // Leave one spare page for a non-page-aligned starting slot.
    const int64_t step = (room - 1) * page / (ratio * panel) * panel;
    if (step <= 0) return false;
    int64_t end = 0;
    for (int64_t r = 0; r < rows; ++r) {
        if (x.counts[r] < groups * ratio || x.counts[r] >= (groups + 1) * ratio ||
            x.counts[r] > x.capacity) return false;
        int last = logical[logical_row(r) + groups - 1];
        if (last < 0 || int64_t(last) >= x.key_rows / ratio) return false;
        end = std::max(end, int64_t(last) + 1);
    }
    static const bool hybrid = [] {
        const auto* v = std::getenv("SGLANG_KUNPENG_QWEN4_QSA_HYBRID");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (end * ratio <= LocalKV::capacity && !(paired && hybrid)) return false;
    auto* state = reinterpret_cast<State*>(scratch);
    auto* cursor = reinterpret_cast<int*>(state + rows);
    auto* stop = cursor + rows;
    auto* map = stop + rows;
    auto* order = map + pages;
    auto* hits = reinterpret_cast<uint8_t*>(order + pages);
    auto* keys = reinterpret_cast<BF*>(reinterpret_cast<uint8_t*>(scratch) + offset);
    auto* values = keys + room * page * width;
    auto* invalid = hits;
    std::fill_n(invalid, team, uint8_t(0));
    kutacc::parallel_for(0, team, 1, [&](int64_t lo, int64_t hi) {
        for (int w = lo; w < hi; ++w) {
            for (int64_t r = (w * rows) / team; r < ((w + 1) * rows) / team; ++r) {
                const auto* g = logical + logical_row(r);
                if (g[0] < 0 || !std::is_sorted(g, g + groups)) invalid[w] = 1;
                ::new (static_cast<void*>(state + r)) State{};
                state[r].maximum = -INFINITY;
                cursor[r] = 0;
            }
        }
    });
    if (std::find(invalid, invalid + team, 1) != invalid + team) return false;
    x.local_k = keys;
    x.local_v = values;
    x.table = map;
    const auto* counts = x.counts;
    x.counts = stop;
    const int64_t words = pitch / 64;
    // Existing pitch is one byte per page rounded to 64. Two bitmaps
    // need only a quarter of that pitch. Leave the mirror offset unchanged.
    if (reinterpret_cast<uintptr_t>(hits) % alignof(uint64_t)) return false;
    auto* seen = reinterpret_cast<uint64_t*>(hits) + words;
    for (int64_t start = 0; start < end; start += step) {
        const bool last = start + step >= end;
        kutacc::parallel_for(0, team, 1, [&](int64_t lo, int64_t hi) {
            for (int w = lo; w < hi; ++w) {
                auto* used = reinterpret_cast<uint64_t*>(hits + w * pitch);
                std::fill_n(used, words, uint64_t(0));
                for (int64_t r = (w * rows) / team; r < ((w + 1) * rows) / team; ++r) {
                    const auto* g = logical + logical_row(r);
                    const auto* ids = x.ids + r * x.slot_stride;
                    int j = cursor[r];
                    for (; j < groups * ratio && g[j / ratio] < start + step; j += ratio) {
                        const auto id = x.slot(ids, j);
                        const auto p = id / page;
                        used[p >> 6] |= uint64_t(1) << (p & 63);
                    }
                    // Preserve the generic path's 8-key grouping at a window boundary.
                    stop[r] = last ? counts[r] : (paired ? j : (j & ~7));
                }
            }
        });
        int n = 0;
        std::fill_n(map, pages, -1);
        std::fill_n(seen, words, uint64_t(0));
        for (int w = 0; w < team && n < room; ++w) {
            const auto* used = reinterpret_cast<const uint64_t*>(hits + w * pitch);
            for (int64_t word = 0; word < words && n < room; ++word) {
                auto fresh = used[word] & ~seen[word];
                seen[word] |= fresh;
                while (fresh && n < room) {
                    const int p = int(word * 64 + __builtin_ctzll(fresh));
                    order[n] = p;
                    map[p] = n++ * page;
                    fresh &= fresh - 1;
                }
            }
        }
        if (n) kutacc::parallel_for(0, n, 1, [&](int64_t lo, int64_t hi) {
            for (int64_t j = lo; j < hi; ++j) {
                int64_t src = int64_t(order[j]) * page;
                size_t copy = std::min<int64_t>(page, x.key_rows - src) * width * sizeof(BF);
                std::memcpy(keys + j * page * width, x.k + src * width, copy);
                std::memcpy(values + j * page * width, x.v + src * width, copy);
            }
        });
        kutacc::parallel_for(0, team, 1, [&](int64_t lo, int64_t hi) {
            TORCH_CHECK(svcnth() == 32);
            for (int w = lo; w < hi; ++w) {
                if (paired) {
                    if (!hybrid) {
                        for (int r = w * 16; r < rows; r += team * 16)
                            score_sparse_range<true>(x, r, logical, true, state, cursor, last);
                        continue;
                    }
                    // Data-dependent work per worker, excluding the incomplete causal tail.
                    // The dense case keeps a 256-slot KV band hot while visiting all its
                    // 16-query strips. Otherwise defer low-occupancy rectangles across
                    // the full wave to feed the original ordered eight-key dot product.
                    const int64_t fence = std::min(start + step, end);
                    int64_t used = 0;
                    for (int r = w * 16; r < rows; r += team * 16)
                        for (int i = r; i < r + 16; ++i) used += (stop[i] - cursor[i]) & ~3;
                    const bool dense = used >= 3 * (fence - start) * ratio;
                    const int64_t span = dense ? panel : step;
                    const int direct = dense ? 0 : 4;
                    for (int64_t a = start; a < fence; a += span) {
                        const int64_t b = std::min(a + span, fence);
                        for (int r = w * 16; r < rows; r += team * 16)
                            score_sparse_range<true>(x, r, logical, true, state, cursor,
                                                     last && b == end, b, direct);
                    }
                    continue;
                }
                for (int64_t r = (w * rows) / team; r < ((w + 1) * rows) / team; ++r) {
                    auto& s = state[r];
                    s.count = stop[r];
                    for (int j = cursor[r]; j < s.count; j += block) advance<false>(x, r, j, s);
                    cursor[r] = s.count;
                    if (last) {
                        const float inv = s.denom > 0.f ? 1.f / s.denom : 0.f;
                        auto* dst = x.out + r * x.out_stride;
                        for (int d = 0; d < width; ++d) dst[d] = BF(s.acc[d] * inv);
                    }
                }
            }
        });
    }
    return true;
}
#endif
} // namespace

void qwen4_qsa_attention_window(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor slots, at::Tensor counts,
                                at::Tensor out, at::Tensor scratch, double scale, at::Tensor indices,
                                bool paired) {
    const auto* logical =
        (indices.defined() && indices.dim() == 2 && indices.size(0) == 4096 && indices.size(1) == 512 &&
         indices.is_contiguous() && indices.scalar_type() == at::kInt)
            ? indices.data_ptr<int32_t>()
            : nullptr;

    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
                v.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16);
    const int64_t rows = q.size(0), heads = q.size(1), dim = q.size(2), dv = v.size(2);
    const int64_t kv_heads = k.size(1), workers = kutacc::get_thread_num();
    TORCH_CHECK(heads % kv_heads == 0 && k.size(0) == v.size(0) && v.size(1) == kv_heads);
    TORCH_CHECK(q.stride(2) == 1 && k.stride(2) == 1 && v.stride(2) == 1 && out.stride(2) == 1);
    TORCH_CHECK(scratch.scalar_type() == at::kFloat && scratch.numel() >= workers * dv);
    const auto* qp = q.data_ptr<BF>();
    const auto* kp = k.data_ptr<BF>();
    const auto* vp = v.data_ptr<BF>();
    const auto* ids = slots.data_ptr<int32_t>();
    const auto* ns = counts.data_ptr<int32_t>();
    auto* op = out.data_ptr<BF>();
    auto* sp = scratch.data_ptr<float>();
    // Tensor geometry is immutable during this synchronous kernel. Resolve
    // metadata once, outside the per-selected-key worker loop.
    const int64_t key_rows = k.size(0);
    const int64_t q_stride0 = q.stride(0), q_stride1 = q.stride(1);
    const int64_t k_stride0 = k.stride(0), k_stride1 = k.stride(1);
    const int64_t v_stride0 = v.stride(0), v_stride1 = v.stride(1);
    const int64_t out_stride0 = out.stride(0), out_stride1 = out.stride(1);
    const int64_t slots_stride0 = slots.stride(0);
    const int64_t split_words = slots.dim() == 2 ? workers * dv + rows * (2 * slots.size(1) + 1) : -1;
    const bool striped = scratch.numel() == split_words + workers;
    // When there are fewer queries than workers, split QK by selected keys
    // and PV by independent value columns. Never reduce reordered partial sums.
    if (rows > 0 && rows < workers && heads == 1 && kv_heads == 1 && dim == 256 && dv == 256 &&
        slots.dim() == 2 && slots.size(0) == rows && slots.stride(1) == 1 && counts.is_contiguous() &&
        counts.numel() == rows && scratch.is_contiguous() &&
        (scratch.numel() == split_words || striped)) {
        constexpr int64_t stripe = 32; // one 64-byte line of BF16 V
        int64_t lanes = std::min<int64_t>(workers / rows, dv / stripe);
        if (lanes > 1) {
            const auto cap = slots.size(1);
            auto *alpha = sp + workers * dv, *beta = alpha + rows * cap, *inv = beta + rows * cap;
            for (int64_t r = 0; r < rows; ++r)
                TORCH_CHECK(ns[r] >= 0 && ns[r] <= cap, "QSA selected count out of range");
            kutacc::parallel_for(0, rows * lanes, 1, [&](int64_t begin, int64_t end) {
                for (auto t = begin; t < end; ++t) {
                    const int64_t r = t / lanes, lane = t % lanes, n = ns[r];
                    const auto* query = qp + r * q_stride0;
                    const auto* row = ids + r * slots_stride0;
                    const int64_t last = n * (lane + 1) / lanes;
                    float high = -INFINITY;
                    for (int64_t j = n * lane / lanes; j < last; ++j) {
                        const int64_t slot = row[j];
                        TORCH_CHECK(slot >= 0 && slot < key_rows, "QSA invalid physical KV slot");
                        if (j + 4 < last && row[j + 4] >= 0 && row[j + 4] < key_rows)
                            for (int64_t d = 0; d < dim; d += stripe)
                                __builtin_prefetch(kp + row[j + 4] * k_stride0 + d, 0, 1);
                        const float score = dot_bf16(query, kp + slot * k_stride0, dim) * float(scale);
                        beta[r * cap + j] = score;
                        if (striped) high = std::max(high, score);
                    }
                    if (striped) sp[split_words + t] = high;
                }
            });
            if (striped) {
                // Max is prefix-composable. The denominator is not: keep its
                // complete FP32 recurrence on one worker and in key order.
                const auto* peaks = sp + split_words;
                kutacc::parallel_for(0, rows * lanes, 1, [&](int64_t begin, int64_t end) {
                    for (auto t = begin; t < end; ++t) {
                        const int64_t r = t / lanes, lane = t % lanes, n = ns[r];
                        float mx = -INFINITY;
                        for (int64_t u = r * lanes; u < t; ++u) mx = std::max(mx, peaks[u]);
                        const int64_t last = r * cap + n * (lane + 1) / lanes;
                        for (int64_t j = r * cap + n * lane / lanes; j < last; ++j) {
                            const float score = beta[j], next = std::max(mx, score);
                            const float a = mx - next, b = score - next;
                            alpha[j] = a == 0.f ? 1.f : std::exp(a);
                            beta[j] = b == 0.f ? 1.f : std::exp(b);
                            mx = next;
                        }
                    }
                });
            }
            kutacc::parallel_for(0, rows, 1, [&](int64_t begin, int64_t end) {
                for (auto r = begin; r < end; ++r) {
                    if (striped) {
                        float denom = 0.f;
                        for (int64_t j = r * cap; j < r * cap + ns[r]; ++j)
                            denom = denom * alpha[j] + beta[j];
                        inv[r] = denom > 0.f ? 1.f / denom : 0.f;
                        continue;
                    }
                    float mx = -INFINITY, denom = 0.f;
                    for (int64_t j = r * cap; j < r * cap + ns[r]; ++j) {
                        const float score = beta[j], next = std::max(mx, score);
                        const float a = mx - next, b = score - next;
                        alpha[j] = a == 0.f ? 1.f : std::exp(a);
                        beta[j] = b == 0.f ? 1.f : std::exp(b);
                        denom = denom * alpha[j] + beta[j];
                        mx = next;
                    }
                    inv[r] = denom > 0.f ? 1.f / denom : 0.f;
                }
            });
            kutacc::parallel_for(0, rows * lanes, 1, [&](int64_t begin, int64_t end) {
                for (auto t = begin; t < end; ++t) {
                    const int64_t r = t / lanes, lane = t % lanes;
                    const int64_t lo = (dv / stripe * lane / lanes) * stripe;
                    const int64_t hi = (dv / stripe * (lane + 1) / lanes) * stripe;
                    auto* acc = sp + t * dv;
                    const auto* row = ids + r * slots_stride0;
#if defined(__ARM_FEATURE_SVE)
                    if (rows == 4 && workers == 32 && hi - lo == 32 && svcntw() == 16) {
                        qsa_strip::columns32(vp + lo, v_stride0, row, alpha + r * cap, beta + r * cap, ns[r],
                                             acc + lo);
                        for (int64_t d = lo; d < hi; ++d) op[r * out_stride0 + d] = BF(acc[d] * inv[r]);
                        continue;
                    }
#endif
                    std::fill(acc + lo, acc + hi, 0.f);
                    for (int64_t j = 0; j < ns[r]; ++j) {
                        if (j + 8 < ns[r]) __builtin_prefetch(vp + row[j + 8] * v_stride0 + lo, 0, 1);
                        const auto* value = vp + row[j] * v_stride0;
                        const float a = alpha[r * cap + j], b = beta[r * cap + j];
                        for (int64_t d = lo; d < hi; ++d) acc[d] = acc[d] * a + float(value[d]) * b;
                    }
                    for (int64_t d = lo; d < hi; ++d) op[r * out_stride0 + d] = BF(acc[d] * inv[r]);
                }
            });
            return;
        }
    }
    const bool prefetch_enabled = rows <= 128 || key_rows > 21504;
    // Parallelize rows as well as heads.  The public library's sparse-prefill
    // sequence*head grid leaves a TP16 single-request call on one worker.
    const int64_t local_words =
        LocalKV::capacity * LocalKV::width + 2 * ((key_rows + LocalKV::page - 1) / LocalKV::page);
    LocalKV local{};
    if (rows > 128 && heads == 1 && kv_heads == 1 && dim == 256 && dv == 256 &&
        scratch.numel() >= workers * dv + local_words && scratch.is_contiguous() && k.is_contiguous() &&
        v.is_contiguous()) {
#if defined(__ARM_FEATURE_SVE) && defined(KUTACC_FEATURE_SPARSE_QK_16X256)
        static const bool stream = [] {
            const char* v = std::getenv("SGLANG_KUNPENG_QWEN4_QSA_WAVE");
            return v && std::strcmp(v, "1") == 0;
        }();
        // PR387 provides a virtual row permutation for the original paired
        // graph only. Other graphs keep the regular unpermuted row order.
        const auto* stream_ids = paired
            ? (workers == 32 ? logical : nullptr)
            : (!logical && indices.defined() && indices.dim() == 2 &&
               indices.size(0) == rows && indices.size(1) == 512 && indices.is_contiguous() &&
               indices.scalar_type() == at::kInt ? indices.data_ptr<int32_t>() : nullptr);
        if (stream && stream_ids && slots.dim() == 2 &&
            slots.size(0) == rows && slots.stride(1) == 1 && counts.is_contiguous() &&
            counts.numel() == rows && k_stride0 == 256 && v_stride0 == 256 && q_stride0 == 256 &&
            out_stride0 == 256 && svcnth() == 32 &&
            stream_sparse_rows({qp, kp, vp, ids, ns, op, nullptr, nullptr, nullptr,
                                q_stride0, out_stride0, slots_stride0, key_rows, slots.size(1),
                                float(scale), prefetch_enabled},
                               stream_ids, sp, scratch.numel() * int64_t(sizeof(float)), rows,
                               workers, paired)) return;
#endif
        local = LocalKV::fill(sp + workers * dv, key_rows, kp, vp, ids, ns, rows, slots_stride0, slots.size(1));
    }
    const int64_t strip_limit = slots.size(1);
    const bool strip_ok = rows == 4096 && heads == 1 && workers == 32 && local.page_base &&
                          slots.stride(1) == 1 && counts.is_contiguous() && counts.numel() == rows &&
                          k_stride0 == 256 && v_stride0 == 256;
#if defined(__ARM_FEATURE_SVE) && defined(KUTACC_FEATURE_SPARSE_QK_16X256)
    if (strip_ok && logical && q_stride0 == 256 && out_stride0 == 256 && svcnth() == 32) {
        score_sparse_rows({qp, kp, vp, ids, ns, op, local.k, local.v, local.page_base, q_stride0, out_stride0,
                           slots_stride0, key_rows, strip_limit, float(scale), prefetch_enabled},
                          logical, paired);
        return;
    }
#endif
    auto run = [&](auto cached) {
        auto lookup = [&](const BF* original, const BF* mirror, int64_t slot, int64_t stride,
                          int64_t head_offset) {
            if constexpr (decltype(cached)::value) {
                const int32_t base = local.page_base[slot / LocalKV::page];
                if (base >= 0) return mirror + (base + slot % LocalKV::page) * LocalKV::width;
            }
            return original + slot * stride + head_offset;
        };
        kutacc::parallel_for(0, rows * heads, 1, [&](int64_t begin, int64_t end) {
#if defined(__ARM_FEATURE_SVE)
#if defined(KUTACC_FEATURE_SPARSE_QK_16X256)
            if constexpr (!decltype(cached)::value) {
                if (qsa_direct_mode && svcnth() == 32 && rows <= 4 * workers &&
                    heads == 1 && kv_heads == 1 && dim == 256 && dv == 256 &&
                    slots.dim() == 2 && slots.size(0) == rows && slots.stride(1) == 1 &&
                    counts.is_contiguous() && counts.numel() == rows) {
                    for (auto r = begin; r < end; ++r) {
                        TORCH_CHECK(ns[r] >= 0 && ns[r] <= strip_limit, "QSA bad row count");
                        qsa_strip::State s;
                        direct_qsa(qp + r*q_stride0, kp, vp, k_stride0, v_stride0, key_rows,
                           ids + r*slots_stride0, ns[r], float(scale), s);
                        const float inv = s.denom > 0.f ? 1.f / s.denom : 0.f;
                        for (int d = 0; d < 256; ++d) op[r*out_stride0+d] = BF(s.acc[d]*inv);
                    }
                    return;
                }
            }
#endif
            // SVE VL is per thread: qualify on the worker which runs dot8.
            const bool dot8_eligible = rows > 128 && dim == 256 && svcnth() == 32;
            if constexpr (decltype(cached)::value) {
                if (strip_ok && dot8_eligible) {
                    const qsa_strip::Inputs inputs{qp,
                                                   kp,
                                                   vp,
                                                   ids,
                                                   ns,
                                                   op,
                                                   local.k,
                                                   local.v,
                                                   local.page_base,
                                                   q_stride0,
                                                   out_stride0,
                                                   slots_stride0,
                                                   key_rows,
                                                   strip_limit,
                                                   float(scale),
                                                   prefetch_enabled};
                    qsa_strip::run<8, false>(inputs, begin, end);
                    return;
                }
            }
#endif
            const int64_t tid = rows * heads == 1 ? 0 : kutacc::get_thread_id();
            float* acc = sp + tid * dv;
            for (int64_t task = begin; task < end; ++task) {
                // Distribute eight-row strips across the 32 workers. Each row still
                // processes the same ordered physical slots, including duplicates.
                const int64_t row = (rows == 4096 && heads == 1 && workers == 32 && local.page_base)
                                        ? ((task % 128) / 8 * 256 + task / 128 * 8 + task % 8)
                                        : task / heads;
                const int64_t h = task % heads;
                const int64_t kh = h / (heads / kv_heads);
                const BF* query = qp + row * q_stride0 + h * q_stride1;
                float max_score = -INFINITY, denom = 0;
                std::fill(acc, acc + dv, 0.0f);
#if defined(__ARM_FEATURE_SVE)
                float block_scores[8];
                int64_t score_begin = 0, score_end = 0;
#endif
                for (int64_t j = 0; j < ns[row]; ++j) {
                    const int64_t slot = ids[row * slots_stride0 + j];
                    TORCH_CHECK(slot >= 0 && slot < key_rows, "QSA invalid physical KV slot");
                    // Hint only: keep actual reads, checks and recurrence in order.
                    constexpr int64_t lookahead = 4;
                    constexpr int64_t cacheline_elements = 64 / sizeof(BF);
                    if (prefetch_enabled && j + lookahead < ns[row]) {
                        const int64_t future = ids[row * slots_stride0 + j + lookahead];
                        if (future >= 0 && future < key_rows) {
                            const BF* future_key = lookup(kp, local.k, future, k_stride0, kh * k_stride1);
                            const BF* future_value = lookup(vp, local.v, future, v_stride0, kh * v_stride1);
                            for (int64_t d = 0; d < dim; d += cacheline_elements)
                                __builtin_prefetch(future_key + d, 0, 3);
                            for (int64_t d = 0; d < dv; d += cacheline_elements)
                                __builtin_prefetch(future_value + d, 0, 3);
                        }
                    }
                    const BF* key = lookup(kp, local.k, slot, k_stride0, kh * k_stride1);
                    const BF* value = lookup(vp, local.v, slot, v_stride0, kh * v_stride1);
#if defined(__ARM_FEATURE_SVE)
                    if (dot8_eligible && j >= score_end && ns[row] - j >= 8) {
                        const BF* keys[8];
                        bool valid_block = true;
                        for (int64_t b = 0; b < 8; ++b) {
                            const int64_t candidate = ids[row * slots_stride0 + j + b];
                            if (candidate < 0 || candidate >= key_rows) {
                                valid_block = false;
                                break;
                            }
                            keys[b] = lookup(kp, local.k, candidate, k_stride0, kh * k_stride1);
                        }
                        // A bad future slot falls back to the original loop: its
                        // original current-slot check still throws at the same j.
                        if (valid_block) {
                            dot8_bf16_d256(query, keys, block_scores);
                            score_begin = j;
                            score_end = j + 8;
                        }
                    }
                    const float score =
                        (j < score_end ? block_scores[j - score_begin] : dot_bf16(query, key, dim)) *
                        float(scale);
#else
                const float score = dot_bf16(query, key, dim) * float(scale);
#endif
                    const float next_max = std::max(max_score, score);
                    // exp(+/-0) is exactly one. Keep the FP32 recurrence and
                    // selected-slot order unchanged; nonzero/NaN deltas still use
                    // the same std::exp, including the first-key exp(-infinity).
                    const float alpha_delta = max_score - next_max;
                    const float beta_delta = score - next_max;
                    const float alpha = alpha_delta == 0.0f ? 1.0f : std::exp(alpha_delta);
                    const float beta = beta_delta == 0.0f ? 1.0f : std::exp(beta_delta);
                    for (int64_t d = 0; d < dv; ++d) acc[d] = acc[d] * alpha + float(value[d]) * beta;
                    denom = denom * alpha + beta;
                    max_score = next_max;
                }
                BF* dst = op + row * out_stride0 + h * out_stride1;
                const float inv = denom > 0 ? 1.0f / denom : 0.0f;
                for (int64_t d = 0; d < dv; ++d) dst[d] = BF(acc[d] * inv);
            }
        });
    };
    if (local.page_base)
        run(std::true_type{});
    else
        run(std::false_type{});
}

// Prefill-only alternate QK implementation. All matrix storage is supplied
// by the graph; the public pack/GEMM calls run outside the PV parallel region.
void qwen4_qsa_attention(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor slots, at::Tensor counts,
                         at::Tensor out, at::Tensor scratch, double scale) {
    qwen4_qsa_attention_window(q, k, v, slots, counts, out, scratch, scale, at::Tensor{}, false);
}

void qwen4_qsa_attention_sme_qk(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor slots, at::Tensor counts,
                                at::Tensor out, at::Tensor scratch, double scale) {
    constexpr int64_t dim = 256, query_block = 128, workers = 32;
    constexpr int64_t alignment = 64, cap = 32 * 1024 * 1024;
    TORCH_CHECK(q.device().is_cpu() && k.device().is_cpu() && v.device().is_cpu() && slots.device().is_cpu() &&
                    counts.device().is_cpu() && out.device().is_cpu() && scratch.device().is_cpu(),
                "QSA SME QK requires CPU tensors");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
                    v.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 &&
                    slots.scalar_type() == at::kInt && counts.scalar_type() == at::kInt &&
                    scratch.scalar_type() == at::kByte,
                "QSA SME QK tensor dtypes");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && out.dim() == 3 && slots.dim() == 2 &&
                    counts.dim() == 1 && scratch.dim() == 1,
                "QSA SME QK tensor ranks");
    const int64_t rows = q.size(0), key_rows = k.size(0);
    TORCH_CHECK(rows > 0 && key_rows > 0 && key_rows <= cap / (3 * dim * int64_t(sizeof(BF))) &&
                    q.size(1) == 1 && q.size(2) == dim && k.size(1) == 1 && k.size(2) == dim &&
                    v.sizes() == k.sizes() && out.sizes() == q.sizes() && slots.size(0) == rows &&
                    counts.numel() == rows,
                "QSA SME QK geometry/capacity");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() && slots.is_contiguous() &&
                    counts.is_contiguous() && out.is_contiguous() && scratch.is_contiguous(),
                "QSA SME QK requires contiguous storage");
    TORCH_CHECK(kutacc::get_thread_num() == workers, "QSA SME QK requires exactly32 KuPL workers");
    const int64_t padded_keys = (key_rows + 1023) / 1024 * 1024;
    const int64_t matrix_bytes = padded_keys * dim * int64_t(sizeof(BF));
    const int64_t query_bytes = query_block * dim * int64_t(sizeof(BF));
    const int64_t score_bytes = query_block * padded_keys * int64_t(sizeof(float));
    const int64_t accumulator_bytes = workers * dim * int64_t(sizeof(float));
    const int64_t needed = 2 * matrix_bytes + query_bytes + score_bytes + accumulator_bytes + alignment;
    TORCH_CHECK(needed <= cap && scratch.numel() >= needed,
                "QSA SME QK scratch exceeds32MiB or supplied capacity: need=", needed);
    auto* bytes = scratch.data_ptr<uint8_t>();
    TORCH_CHECK(reinterpret_cast<uintptr_t>(bytes) % alignment == 0, "QSA SME QK scratch must be64B aligned");
    TORCH_CHECK(!scratch.is_alias_of(q) && !scratch.is_alias_of(k) && !scratch.is_alias_of(v) &&
                    !scratch.is_alias_of(slots) && !scratch.is_alias_of(counts) && !scratch.is_alias_of(out),
                "QSA SME QK scratch must not alias inputs/output");
    // Every preceding size is a multiple of64, including the final dummy slot.
    auto* raw_key = reinterpret_cast<BF*>(bytes);
    auto* packed_key = reinterpret_cast<bfloat16_t*>(bytes + matrix_bytes);
    auto* packed_query = reinterpret_cast<bfloat16_t*>(bytes + 2 * matrix_bytes);
    auto* scores = reinterpret_cast<float*>(bytes + 2 * matrix_bytes + query_bytes);
    auto* accumulators = reinterpret_cast<float*>(bytes + 2 * matrix_bytes + query_bytes + score_bytes);
    auto* dummy =
        reinterpret_cast<float*>(bytes + 2 * matrix_bytes + query_bytes + score_bytes + accumulator_bytes);
    const auto* qp = q.data_ptr<BF>();
    const auto* kp = k.data_ptr<BF>();
    const auto* vp = v.data_ptr<BF>();
    const auto* ids = slots.data_ptr<int32_t>();
    const auto* ns = counts.data_ptr<int32_t>();
    auto* op = out.data_ptr<BF>();
    const int64_t slots_stride0 = slots.stride(0), slots_width = slots.size(1);
    const int64_t v_stride0 = v.stride(0), out_stride0 = out.stride(0);
    // Direct DDR -> padded pack input. No intermediate full K graph copy.
    kutacc::parallel_for(0, key_rows, 1, [&](int64_t lo, int64_t hi) {
        std::memcpy(raw_key + lo * dim, kp + lo * dim, (hi - lo) * dim * sizeof(BF));
    });
    std::memset(raw_key + key_rows * dim, 0, (padded_keys - key_rows) * dim * sizeof(BF));
    const int64_t tile_n = padded_keys / workers;
    kutacc::bf16_gemm_pack(padded_keys, dim, tile_n, dim, reinterpret_cast<bfloat16_t*>(raw_key), packed_key);
    for (int64_t first = 0; first < rows; first += query_block) {
        const int64_t block_rows = std::min(query_block, rows - first);
        kutacc::bf16_gemm_pack(block_rows, dim, block_rows, dim,
                               reinterpret_cast<bfloat16_t*>(const_cast<BF*>(qp + first * dim)), packed_query);
        // Ksplit=1, exactly32 N tasks. Even a final one-row block uses SME.
        kutacc::bf16_packed_gemm_f32(block_rows, padded_keys, dim,
                                     kutacc::MatrixTilingBlock{block_rows, tile_n, dim}, packed_query,
                                     packed_key, scores, dummy);
        kutacc::parallel_for(0, block_rows, 1, [&](int64_t begin, int64_t end) {
            const int64_t tid = block_rows == 1 ? 0 : kutacc::get_thread_id();
            float* acc = accumulators + tid * dim;
            for (int64_t local_row = begin; local_row < end; ++local_row) {
                const int64_t row = first + local_row;
                TORCH_CHECK(ns[row] >= 0 && ns[row] <= slots_width, "QSA SME QK selected count out of bounds");
                float max_score = -INFINITY, denom = 0;
                std::fill(acc, acc + dim, 0.0f);
                for (int64_t j = 0; j < ns[row]; ++j) {
                    const int64_t slot = ids[row * slots_stride0 + j];
                    TORCH_CHECK(slot >= 0 && slot < key_rows, "QSA invalid physical KV slot");
                    const BF* value = vp + slot * v_stride0;
                    const float score = scores[local_row * padded_keys + slot] * float(scale);
                    const float next_max = std::max(max_score, score);
                    const float alpha_delta = max_score - next_max;
                    const float beta_delta = score - next_max;
                    const float alpha = alpha_delta == 0.0f ? 1.0f : std::exp(alpha_delta);
                    const float beta = beta_delta == 0.0f ? 1.0f : std::exp(beta_delta);
                    for (int64_t d = 0; d < dim; ++d) acc[d] = acc[d] * alpha + float(value[d]) * beta;
                    denom = denom * alpha + beta;
                    max_score = next_max;
                }
                BF* dst = op + row * out_stride0;
                const float inv = denom > 0 ? 1.0f / denom : 0.0f;
                for (int64_t d = 0; d < dim; ++d) dst[d] = BF(acc[d] * inv);
            }
        });
    }
}

void qwen4_qsa_commit(at::Tensor state_ids, at::Tensor accepted, at::Tensor raw_state, at::Tensor rope_state,
                      at::Tensor lengths, at::Tensor raw_checkpoints, at::Tensor rope_checkpoints,
                      at::Tensor checkpoint_lengths) {
    const int64_t batch = state_ids.numel(), checkpoints = raw_checkpoints.size(1);
    const int64_t re = raw_state.size(1) * raw_state.size(2), pe = rope_state.size(1) * 3;
    const auto* ids = state_ids.data_ptr<int32_t>();
    const auto* n = accepted.data_ptr<int32_t>();
    for (int64_t b = 0; b < batch; ++b) {
        TORCH_CHECK(n[b] >= 0 && n[b] < checkpoints);
        const int64_t slot = ids[b], index = slot * checkpoints + n[b];
        TORCH_CHECK(slot >= 0 && slot < raw_state.size(0));
        TORCH_CHECK(checkpoint_lengths.data_ptr<int32_t>()[index] >= 0,
                    "QSA commit selected an unrecorded checkpoint");
        std::memcpy(raw_state.data_ptr<BF>() + slot * re, raw_checkpoints.data_ptr<BF>() + index * re,
                    re * sizeof(BF));
        std::memcpy(rope_state.data_ptr<int64_t>() + slot * pe,
                    rope_checkpoints.data_ptr<int64_t>() + index * pe, pe * sizeof(int64_t));
        lengths.data_ptr<int32_t>()[slot] = checkpoint_lengths.data_ptr<int32_t>()[index];
    }
}

void qwen4_qsa_snapshot(at::Tensor state_ids, at::Tensor raw_state, at::Tensor rope_state, at::Tensor lengths,
                        at::Tensor raw_checkpoints, at::Tensor rope_checkpoints,
                        at::Tensor checkpoint_lengths) {
    const int64_t batch = state_ids.numel(), checkpoints = raw_checkpoints.size(1);
    const int64_t re = raw_state.size(1) * raw_state.size(2), pe = rope_state.size(1) * 3;
    const auto* ids = state_ids.data_ptr<int32_t>();
    for (int64_t b = 0; b < batch; ++b) {
        const int64_t slot = ids[b];
        TORCH_CHECK(slot >= 0 && slot < raw_state.size(0));
        std::memcpy(raw_checkpoints.data_ptr<BF>() + slot * checkpoints * re,
                    raw_state.data_ptr<BF>() + slot * re, re * sizeof(BF));
        std::memcpy(rope_checkpoints.data_ptr<int64_t>() + slot * checkpoints * pe,
                    rope_state.data_ptr<int64_t>() + slot * pe, pe * sizeof(int64_t));
        auto* cl = checkpoint_lengths.data_ptr<int32_t>() + slot * checkpoints;
        std::fill(cl, cl + checkpoints, -1);
        cl[0] = lengths.data_ptr<int32_t>()[slot];
    }
}

// Dense real verification rows only. Preserve both destinations, including
// the last writer of repeated physical slots. Validate before any store.
void qwen4_qsa_write_kv(at::Tensor keys, at::Tensor values, at::Tensor loc, at::Tensor k, at::Tensor v) {
    for (const auto* x : {&keys, &values, &k, &v})
        TORCH_CHECK(x->device().is_cpu() && x->scalar_type() == at::kBFloat16 &&
                    x->dim() == 3 && x->is_contiguous());
    TORCH_CHECK(keys.sizes() == values.sizes() && k.sizes() == v.sizes() &&
                keys.sizes().slice(1) == k.sizes().slice(1) && loc.device().is_cpu() &&
                loc.is_contiguous() && loc.dim() == 1 && loc.numel() == k.size(0) &&
                k.size(1) > 0 && k.size(2) > 0);
    // Shared DDR pools may be disjoint views of one backing allocation.
    const auto separate = [](const at::Tensor& a, const at::Tensor& b) {
        const auto p = reinterpret_cast<uintptr_t>(a.data_ptr());
        const auto q = reinterpret_cast<uintptr_t>(b.data_ptr());
        return p < q ? q - p >= a.nbytes() : p - q >= b.nbytes();
    };
    TORCH_CHECK(separate(keys, values) && separate(keys, k) && separate(keys, v) &&
                separate(values, k) && separate(values, v) && separate(keys, loc) && separate(values, loc));
    const auto* rows = loc.data_ptr<int64_t>();
    const auto n = loc.numel(), width = k.size(1) * k.size(2);
    for (int64_t i = 0; i < n; ++i)
        TORCH_CHECK(rows[i] >= 0 && rows[i] < keys.size(0), "QSA invalid physical KV slot");
    const auto *ks = k.data_ptr<BF>(), *vs = v.data_ptr<BF>();
    auto *kd = keys.data_ptr<BF>(), *vd = values.data_ptr<BF>();
    for (int64_t i = 0; i < n; ++i) {
        std::memcpy(kd + rows[i] * width, ks + i * width, sizeof(BF) * width);
        std::memcpy(vd + rows[i] * width, vs + i * width, sizeof(BF) * width);
    }
}

// Only valid real rows may reach main KV. Never scatter a padded sentinel.
void qwen4_put_real(at::Tensor pool, at::Tensor loc, at::Tensor values, at::Tensor qsl) {
    TORCH_CHECK(qsl.scalar_type() == at::kInt && qsl.is_contiguous() && qsl.numel() >= 3);
    const int64_t live = qsl.data_ptr<int32_t>()[qsl.numel() - 2];
    TORCH_CHECK(live > 0 && live <= values.size(0) && loc.numel() == values.size(0));
    // Draft Extend buckets include a trailing storage segment. Its locations
    // can be sentinels. Only the prefix ending at qsl[-2] is materialized.
    static const bool fast = [] {
        auto* v = std::getenv("SGLANG_KUNPENG_QWEN4_DRAFT_KV");
        return v && std::strcmp(v,"1")==0;
    }();
    if (fast && live <= kutacc::get_thread_num() && pool.device().is_cpu() &&
        values.device().is_cpu() && loc.device().is_cpu() && pool.dim()==3 &&
        values.dim()==3 && pool.sizes().slice(1)==values.sizes().slice(1) &&
        pool.scalar_type()==at::kBFloat16 && values.scalar_type()==at::kBFloat16 &&
        loc.scalar_type()==at::kLong && loc.dim()==1 && loc.is_contiguous() &&
        pool.is_contiguous() && values.is_contiguous()) {
        auto* dst = pool.data_ptr<BF>();
        const auto* src = values.data_ptr<BF>();
        const auto* slots = loc.data_ptr<int64_t>();
        const int64_t pitch = values.size(1)*values.size(2);
        const auto p = reinterpret_cast<uintptr_t>(dst), q = reinterpret_cast<uintptr_t>(src);
        TORCH_CHECK(p < q ? q-p >= pool.nbytes() : p-q >= values.nbytes());
        for (int64_t i = 0; i < live; ++i)
            TORCH_CHECK(slots[i]>=0 && slots[i]<pool.size(0), "Invalid Draft Extend KV slot");
        for (int64_t i = 0; i < live; ++i)
            std::memcpy(dst+slots[i]*pitch,src+i*pitch,pitch*sizeof(BF));
        return;
    }
    pool.index_copy_(0, loc.narrow(0, 0, live), values.narrow(0, 0, live));
}
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("qwen4_put_real(Tensor(a!) pool, Tensor loc, Tensor values, Tensor qsl) -> ()");
    m.impl("qwen4_put_real", qwen4_put_real);
    m.def("qwen4_qsa_write_kv(Tensor(a!) keys, Tensor(b!) values, Tensor loc, Tensor k, Tensor v) -> ()");
    m.impl("qwen4_qsa_write_kv", qwen4_qsa_write_kv);
    m.def("qwen4_topk_window(Tensor q, Tensor kv, Tensor weight, Tensor tables, Tensor lengths, Tensor cur, "
          "Tensor(a!) output, Tensor(b!) scratch, int topk, int coord, int mode, int start, int rows) -> ()");
    m.impl("qwen4_topk_window", qwen4_topk_window);
    m.def("qwen4_qsa_project_window(Tensor packed, Tensor weight, Tensor sw, Tensor sx, Tensor prefixes, "
          "Tensor(a!) out, Tensor(b!) scratch, int first) -> ()");
    m.impl("qwen4_qsa_project_window", qwen4_qsa_project_window);
    m.def("qwen4_qsa_prepare(Tensor qk, Tensor qw, Tensor kw, Tensor qsl, Tensor req_ids, Tensor state_ids, "
          "Tensor prefixes, Tensor rope_positions, Tensor page_tables, Tensor(a!) compressed, Tensor(b!) "
          "raw_state, Tensor(c!) rope_state, Tensor(d!) state_lengths, Tensor(e!) raw_checkpoints, Tensor(f!) "
          "rope_checkpoints, Tensor(g!) checkpoint_lengths, Tensor(h!) qout, Tensor(i!) synthetic_tables, "
          "Tensor(j!) compressed_lengths, Tensor cos_sin, Tensor axis_map, float eps, int ratio, int "
          "rotary_dim, bool verify, int checkpoint_offset) -> ()");
    m.impl("qwen4_qsa_prepare", qwen4_qsa_prepare);
    m.def("qwen4_qsa_prepare_window(Tensor qk, Tensor qw, Tensor kw, Tensor qsl, Tensor req_ids, Tensor "
          "state_ids, Tensor prefixes, Tensor rope_positions, Tensor page_tables, Tensor(a!) compressed, "
          "Tensor(b!) raw_state, Tensor(c!) rope_state, Tensor(d!) state_lengths, Tensor(e!) raw_checkpoints, "
          "Tensor(f!) rope_checkpoints, Tensor(g!) checkpoint_lengths, Tensor(h!) qout, Tensor(i!) "
          "synthetic_tables, Tensor(j!) compressed_lengths, Tensor cos_sin, Tensor axis_map, float eps, int "
          "ratio, int rotary_dim, bool verify, int checkpoint_offset, int score_first) -> ()");
    m.impl("qwen4_qsa_prepare_window", qwen4_qsa_prepare_window);
    m.def("qwen4_qsa_expand(Tensor block_indices, Tensor qsl, Tensor req_ids, Tensor prefixes, Tensor "
          "req_to_token, Tensor(a!) slots, Tensor(b!) counts, int ratio, bool paired) -> ()");
    m.impl("qwen4_qsa_expand", qwen4_qsa_expand);
    m.def("qwen4_qsa_attention(Tensor q, Tensor k, Tensor v, Tensor slots, Tensor counts, Tensor(a!) out, "
          "Tensor(b!) scratch, float scale) -> ()");
    m.impl("qwen4_qsa_attention", qwen4_qsa_attention);
    m.def("qwen4_qsa_attention_window(Tensor q, Tensor k, Tensor v, Tensor slots, Tensor counts, Tensor(a!) "
          "out, Tensor(b!) scratch, float scale, Tensor indices, bool paired) -> ()");
    m.impl("qwen4_qsa_attention_window", qwen4_qsa_attention_window);
    m.def("qwen4_qsa_attention_sme_qk(Tensor q, Tensor k, Tensor v, Tensor slots, Tensor counts, Tensor(a!) "
          "out, Tensor(b!) scratch, float scale) -> ()");
    m.impl("qwen4_qsa_attention_sme_qk", qwen4_qsa_attention_sme_qk);
    m.def("qwen4_qsa_commit(Tensor state_ids, Tensor accepted, Tensor(a!) raw_state, Tensor(b!) rope_state, "
          "Tensor(c!) lengths, Tensor raw_checkpoints, Tensor rope_checkpoints, Tensor checkpoint_lengths) -> "
          "()");
    m.impl("qwen4_qsa_commit", qwen4_qsa_commit);
    m.def("qwen4_qsa_snapshot(Tensor state_ids, Tensor raw_state, Tensor rope_state, Tensor lengths, "
          "Tensor(a!) raw_checkpoints, Tensor(b!) rope_checkpoints, Tensor(c!) checkpoint_lengths) -> ()");
    m.impl("qwen4_qsa_snapshot", qwen4_qsa_snapshot);
}
#define QSA_GRAPH_REGISTER(name)                                                                               \
    static KernelRegistrar graph_##name(#name, make_dispatch_v<decltype(&name), &name>);
QSA_GRAPH_REGISTER(qwen4_qsa_prepare)
QSA_GRAPH_REGISTER(qwen4_qsa_prepare_window)
QSA_GRAPH_REGISTER(qwen4_qsa_project_window)
QSA_GRAPH_REGISTER(qwen4_qsa_expand)
QSA_GRAPH_REGISTER(qwen4_put_real)
QSA_GRAPH_REGISTER(qwen4_qsa_write_kv)
// Keep all query/length coordinates global. The paged index scorer reads
// only its own output window. Each visible logical page gets a local number.
static void local_index_topk(at::Tensor q, at::Tensor kv, at::Tensor weight, at::Tensor table,
                             at::Tensor lengths, at::Tensor cur, at::Tensor out, at::Tensor scratch,
                             int64_t topk, int64_t coord, int64_t mode, int64_t first, int64_t rows) {
    const int64_t pages = table.size(1);
    const int64_t work = 32 * pages * 32 * 8;
    const int64_t local_bytes = pages * 8192;
    const int64_t bytes = work + local_bytes + 4096 * pages * 4;
    if (scratch.numel() == bytes && q.size(0) == 4096 && rows == 256 && mode == 0) {
        TORCH_CHECK(first >= 0 && first <= 4096 - rows && table.size(0) == 4096 && kv.dim() == 3 &&
                    kv.size(1) == 32 && kv.size(2) == 128 && kv.scalar_type() == at::kBFloat16 &&
                    kv.is_contiguous() && scratch.is_contiguous() && scratch.scalar_type() == at::kByte &&
                    lengths.numel() == 4096 && lengths.is_contiguous() && table.stride(1) == 1 &&
                    cur.numel() == 4096 && cur.is_contiguous() && kutacc::get_thread_num() == 32);
        const auto* ns = lengths.data_ptr<int32_t>();
        const auto* counts = cur.data_ptr<int32_t>();
        const auto* origin = table.data_ptr<int32_t>() + first * table.stride(0);
        bool same = std::all_of(counts, counts + 4096, [](int n) { return n == 1; });
        int64_t n = 0;
        for (int64_t i = first; same && i < first + rows; ++i) {
            const int64_t visible = (int64_t(ns[i]) + 31) / 32;
            same = ns[i] >= 0 && visible <= pages &&
                   !std::memcmp(origin, origin + (i - first) * table.stride(0), visible * sizeof(int32_t));
            n = std::max(n, visible);
        }
        if (same && n) {
            auto* local = scratch.data_ptr<uint8_t>() + work;
            auto* page_map = reinterpret_cast<int32_t*>(local + local_bytes);
            const auto* src = reinterpret_cast<const uint8_t*>(kv.data_ptr());
            for (int64_t j = 0; j < n; ++j) {
                TORCH_CHECK(origin[j] >= 0 && origin[j] < kv.size(0), "invalid compressed key page");
                std::memcpy(local + j * 8192, src + int64_t(origin[j]) * 8192, 8192);
            }
            // Unscored rows are outside the contract of qwen4_topk_window.
            for (int64_t i = first; i < first + rows; ++i)
                for (int64_t j = 0; j < pages; ++j) page_map[i * pages + j] = j;
            kv = at::from_blob(local, {pages, 32, 128}, kv.options());
            table = at::from_blob(page_map, table.sizes(), table.options());
        }
        scratch = scratch.narrow(0, 0, work);
    }
    qwen4_topk_window(q, kv, weight, table, lengths, cur, out, scratch, topk, coord, mode, first, rows);
}

static KernelRegistrar graph_qwen4_topk_window("qwen4_topk_window",
                                               make_dispatch_v<decltype(&local_index_topk), &local_index_topk>);
QSA_GRAPH_REGISTER(qwen4_qsa_attention)
QSA_GRAPH_REGISTER(qwen4_qsa_attention_window)
QSA_GRAPH_REGISTER(qwen4_qsa_attention_sme_qk)
QSA_GRAPH_REGISTER(qwen4_qsa_commit)
QSA_GRAPH_REGISTER(qwen4_qsa_snapshot)

// Post-verification only. State owners stay separate; no graph input is rebound.
// Each checkpoint includes the unadvanced position at step zero.
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("qwen4_commit_selected(Tensor ids, Tensor counts, Tensor(a!)[] live, Tensor[] snapshot, int triples) "
          "-> ()",
          [](at::Tensor ids, at::Tensor counts, at::TensorList live, at::TensorList snapshot, int64_t triples) {
              TORCH_CHECK(ids.device().is_cpu() && counts.device().is_cpu() && ids.is_contiguous() &&
                              counts.is_contiguous() && ids.numel() == counts.numel() &&
                              live.size() == snapshot.size() && triples >= 0 &&
                              size_t(triples) <= live.size() / 3,
                          "bad Qwen4 checkpoint list");
              const auto* slot = ids.data_ptr<int32_t>();
              const auto* count = counts.data_ptr<int32_t>();
              for (size_t i = 0; i < live.size(); ++i) {
                  const auto& dst = live[i];
                  const auto& src = snapshot[i];
                  TORCH_CHECK(dst.device().is_cpu() && src.device().is_cpu() && dst.is_contiguous() &&
                                  src.is_contiguous() && dst.scalar_type() == src.scalar_type() &&
                                  dst.dim() > 0 && src.dim() == dst.dim() + 1 && dst.size(0) == src.size(0) &&
                                  dst.size(0) > 0 && dst.sizes().slice(1) == src.sizes().slice(2) &&
                                  !dst.is_alias_of(src),
                              "bad Qwen4 checkpoint shape");
                  const auto steps = src.size(1);
                  const bool qsa = i < size_t(3 * triples);
                  for (int64_t b = 0; b < ids.numel(); ++b) {
                      if (!qsa && (slot[b] < 0 || count[b] <= 0)) continue; // PLE skips negative steps.
                      TORCH_CHECK(slot[b] >= 0 && slot[b] < dst.size(0) && count[b] >= 0 && count[b] < steps);
                      auto index = int64_t(slot[b]) * steps + count[b];
                      if (qsa && i % 3 == 2) {
                          TORCH_CHECK(src.dim() == 2 && src.data_ptr<int32_t>()[index] >= 0,
                                      "unrecorded QSA checkpoint");
                      }
                  }
              }
              for (size_t i = 0; i < live.size(); ++i) {
                  const auto& dst = live[i];
                  const auto& src = snapshot[i];
                  const auto bytes = dst.numel() / dst.size(0) * dst.element_size();
                  if (!bytes) continue;
                  for (int64_t b = 0; b < ids.numel(); ++b) {
                      if (i >= size_t(3 * triples) && (slot[b] < 0 || count[b] <= 0)) continue;
                      auto index = int64_t(slot[b]) * src.size(1) + count[b];
                      std::memcpy(static_cast<char*>(dst.data_ptr()) + slot[b] * bytes,
                                  static_cast<const char*>(src.data_ptr()) + index * bytes, bytes);
                  }
              }
          });
}
