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

#include <arm_bf16.h>
#include <kutacc.h>

#include <cstring>

#ifndef SGLANG_KUTACC_HAS_BF16_PACKED_GEMM_F32
#define SGLANG_KUTACC_HAS_BF16_PACKED_GEMM_F32 1
#endif

#ifndef SGLANG_KUTACC_HAS_BATCHED_BF16_GEMM
#define SGLANG_KUTACC_HAS_BATCHED_BF16_GEMM 1
#endif
#include <torch/extension.h>

#include "common.h"
#include "sgl_kernel_ops.h"
#include "tiling.h"

void bf16_gemm_pack_kunpeng(at::Tensor input, at::Tensor out, int64_t split_r, int64_t split_c)
{
    TORCH_CHECK(input.dim() == 2, "input must be 2D [r, c]");
    TORCH_CHECK(out.dim() == 2, "out must be 2D [r, c]");

    int64_t r = input.size(0);
    int64_t c = input.size(1);

    TORCH_CHECK(out.size(0) == r && out.size(1) == c, "input and out shape mismatch");

    bfloat16_t *input_ptr = reinterpret_cast<bfloat16_t *>(input.data_ptr());
    bfloat16_t *out_ptr = reinterpret_cast<bfloat16_t *>(out.data_ptr());

    kutacc::bf16_gemm_pack(r, c, split_r, split_c, input_ptr, out_ptr);
}

void batched_gemm_woqs8_allthreads_kunpeng(at::Tensor act, at::Tensor weight, at::Tensor rscale, at::Tensor cscale,
                                           at::Tensor out)
{
    TORCH_CHECK(act.dim() == 3, "act must be 3D [bs, m, k]");
    TORCH_CHECK(weight.dim() == 3, "weight must be 3D [bs, n, k]");
    TORCH_CHECK(out.dim() == 3, "out must be 3D [bs, m, n]");

    TORCH_CHECK(act.stride(2) == 1, "act.stride(2) must be 1");
    TORCH_CHECK(weight.stride(2) == 1, "weight.stride(2) must be 1");
    TORCH_CHECK(out.stride(2) == 1, "out.stride(2) must be 1");

    TORCH_CHECK(act.scalar_type() == at::kBFloat16, "act must be bfloat16");
    TORCH_CHECK(weight.scalar_type() == at::kChar, "weight must be int8");
    TORCH_CHECK(out.scalar_type() == at::kBFloat16, "out must be bfloat16");

    int64_t bs = act.size(0);
    int64_t m = act.size(1);
    int64_t n = weight.size(1);
    int64_t k = act.size(2);

    TORCH_CHECK(weight.size(0) == bs && weight.size(2) == k, "weight shape mismatch");
    TORCH_CHECK(out.size(0) == bs && out.size(1) == m && out.size(2) == n, "out shape mismatch");

    float *rscale_ptr = nullptr;
    if (rscale.defined()) {
        TORCH_CHECK(rscale.dim() == 3, "rscale must be 3D");
        TORCH_CHECK(rscale.size(0) == bs && rscale.size(1) == n && rscale.size(2) == 1, "rscale shape mismatch");
        TORCH_CHECK(rscale.scalar_type() == at::kFloat, "rscale must be float32");
        rscale_ptr = rscale.data_ptr<float>();
    }

    float *cscale_ptr = nullptr;
    if (cscale.defined()) {
        TORCH_CHECK(cscale.dim() == 3, "cscale must be 3D");
        TORCH_CHECK(cscale.size(0) == bs && cscale.size(1) == k && cscale.size(2) == 1, "cscale shape mismatch");
        TORCH_CHECK(cscale.scalar_type() == at::kFloat, "cscale must be float32");
        cscale_ptr = cscale.data_ptr<float>();
    }

    int64_t stride_bs = out.stride(0);
    int64_t stride_m = out.stride(1);

    kutacc::batch_bf16_s8_packed_gemm_bf16(bs, m, n, k, stride_bs, stride_m,
                                           reinterpret_cast<bfloat16_t *>(act.data_ptr()), weight.data_ptr<int8_t>(),
                                           reinterpret_cast<bfloat16_t *>(out.data_ptr()), rscale_ptr, cscale_ptr);
}

void batched_gemm_pack_allthreads_kunpeng(at::Tensor input, at::Tensor out)
{
    TORCH_CHECK(input.dim() == 3, "input must be 3D [bs, m, n]");
    TORCH_CHECK(out.dim() == 3, "out must be 3D [bs, m, n]");
    TORCH_CHECK(out.stride(1) == out.size(2), "out dim 2 must be contiguous");
    TORCH_CHECK(out.stride(0) == out.size(1) * out.size(2), "out dim 1 must be contiguous");

    int64_t bs = input.size(0);
    int64_t m = input.size(1);
    int64_t n = input.size(2);

    int64_t stride_bs = input.stride(0);
    int64_t stride_m = input.stride(1);

    int64_t dtype = 0;
    if (input.scalar_type() == at::kChar) {
        dtype = 1;
    } else if (input.scalar_type() == at::kBFloat16) {
        dtype = 2;
    }
    TORCH_CHECK(dtype != 0, "input must be int8 or bfloat16");

    kutacc::batch_bf16_gemm_pack(bs, m, n, stride_bs, stride_m, input.data_ptr(), out.data_ptr(), dtype);
}

at::Tensor batched_bgemm_prepack_kunpeng(const at::Tensor &weight)
{
    // [B, K, N] -> [B, N, K] transpose + SME pack (dtype=2 B-matrix micro-tile
    // layout) for batch_bf16_bf16_packed_gemm_bf16 consumed by
    // batched_bgemm_kunpeng.
    // Loader side: w_kc [H, qk_nope, kv_lora] / w_vc [H, kv_lora, v_head]
    // (BMM semantics [B, K, N]).
    TORCH_CHECK(weight.dim() == 3, "weight must be 3D [B, K, N]");
    TORCH_CHECK(weight.scalar_type() == at::kBFloat16, "weight must be BF16");
    const int64_t K = weight.size(1);
    const int64_t N = weight.size(2);
    TORCH_CHECK(K % 32 == 0 && N % 32 == 0,
                "batched_bgemm_prepack_kunpeng: requires k % 32 == 0 and n % 32 == 0"
                " (SME bgemm constraint), got k=",
                K, ", n=", N);
    auto w_t = weight.transpose(1, 2).contiguous();  // [B, N, K]
    auto packed = at::empty_like(w_t);
    kutacc::batch_bf16_gemm_pack(w_t.size(0), N, K, w_t.stride(0), w_t.stride(1),
                                 w_t.data_ptr(), packed.data_ptr(), 2);
    return packed;
}

void batched_bgemm_kunpeng(at::Tensor input, at::Tensor weight, at::Tensor output, at::Tensor workspace)
{
#if SGLANG_KUTACC_HAS_BATCHED_BF16_GEMM
    //   input     [B, M, K] bf16 (outer dims may be strided, e.g. a transpose
    //             view; last dim contiguous)
    //   weight    [B, N, K] bf16 (SME-packed output of
    //             batched_bgemm_prepack_kunpeng)
    //   output    [B, M, N] bf16 (written directly; outer dims may be strided)
    //   workspace [B*M*K] bf16 (caller-provided act SME pack scratch;
    //             contiguous)
    // The act is SME-packed into workspace per call, then consumed by
    // batch_bf16_bf16_packed_gemm_bf16 (MOPA outer product, arbitrary m,
    // k/n must be %32==0); see kutacc.h for the layout contract. workspace is
    // preallocated by the caller (eager: HBW; graph: alloc_buffer freezes it
    // into a graph-owned buffer) to avoid allocating a DDR scratch buffer on
    // every forward.
    TORCH_CHECK(input.dim() == 3, "input must be 3D [B, M, K]");
    TORCH_CHECK(weight.dim() == 3, "weight must be 3D [B, N, K]");
    TORCH_CHECK(output.dim() == 3, "output must be 3D [B, M, N]");
    TORCH_CHECK(input.scalar_type() == at::kBFloat16, "input must be BF16");
    TORCH_CHECK(weight.scalar_type() == at::kBFloat16, "weight must be BF16");
    TORCH_CHECK(output.scalar_type() == at::kBFloat16, "output must be BF16");
    TORCH_CHECK(workspace.scalar_type() == at::kBFloat16, "workspace must be BF16");
    TORCH_CHECK(input.stride(2) == 1, "input last dim must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous (prepacked)");
    TORCH_CHECK(output.stride(2) == 1, "output last dim must be contiguous");
    TORCH_CHECK(workspace.is_contiguous(), "workspace must be contiguous");

    const int64_t B = input.size(0);
    const int64_t M = input.size(1);
    const int64_t K = input.size(2);
    const int64_t N = weight.size(1);

    TORCH_CHECK(weight.size(0) == B && weight.size(2) == K, "weight shape mismatch");
    TORCH_CHECK(output.size(0) == B && output.size(1) == M && output.size(2) == N,
                "output shape mismatch");
    TORCH_CHECK(K % 32 == 0 && N % 32 == 0,
                "batched_bgemm_kunpeng: requires k % 32 == 0 and n % 32 == 0"
                " (SME bgemm constraint), got k=",
                K, ", n=", N);
    if (B == 0 || M == 0 || N == 0 || K == 0)
        return;

    TORCH_CHECK(workspace.numel() >= B * M * K, "workspace too small: need at least ", B * M * K,
                " bf16 elements for act pack, got ", workspace.numel());
    kutacc::batch_bf16_gemm_pack(B, M, K, input.stride(0), input.stride(1),
                                 input.data_ptr(), workspace.data_ptr(), 2);
    kutacc::batch_bf16_bf16_packed_gemm_bf16(
        B, M, N, K, output.stride(0), output.stride(1),
        reinterpret_cast<bfloat16_t *>(workspace.data_ptr()),
        reinterpret_cast<bfloat16_t *>(weight.data_ptr()),
        reinterpret_cast<bfloat16_t *>(output.data_ptr()));

#else
    TORCH_CHECK(false, "This KuTACC build does not provide SGLANG_KUTACC_HAS_BATCHED_BF16_GEMM; install a matching KuTACC release to use batched_bgemm_kunpeng");
#endif
}

namespace {

// Shared implementation of the bf16 packed GEMM entries: validates operands and
// runs kutacc::bf16_packed_gemm. A non-positive tile_* means "resolve from the
// tiling plan table"; the tuning entry passes the tiling explicitly.
void run_bf16_packed_gemm(at::Tensor input, at::Tensor weight, at::Tensor output, at::Tensor workspace,
                          int64_t tile_m, int64_t tile_n, int64_t tile_k)
{
    TORCH_CHECK(input.scalar_type() == at::kBFloat16, "input must be bfloat16");
    TORCH_CHECK(weight.scalar_type() == at::kBFloat16, "weight must be bfloat16");
    TORCH_CHECK(output.scalar_type() == at::kBFloat16, "output must be bfloat16");
    TORCH_CHECK(workspace.scalar_type() == at::kBFloat16, "workspace must be bfloat16");

    TORCH_CHECK(input.dim() == 2, "input must be 2D [m, k]");
    TORCH_CHECK(weight.dim() == 2, "weight must be 2D [n, k]");
    TORCH_CHECK(output.dim() == 2, "output must be 2D [m, n]");

    int64_t m = input.size(0);
    int64_t n = weight.size(0);
    int64_t k = input.size(1);

    TORCH_CHECK(weight.size(1) == k, "A.k != W.k");
    TORCH_CHECK(output.size(0) == m && output.size(1) == n, "output shape mismatch");

    // Idle (all-padding) graph replay runs this op with m == 0; the tiling plan
    // would return tile_m == 0 and trip the check below. Zero rows -> no-op.
    if (m == 0 || n == 0 || k == 0)
        return;

    if (tile_m <= 0 || tile_n <= 0 || tile_k <= 0) {
        std::tie(tile_m, tile_n, tile_k) = bgemm_find_optimal_tiling_plan(m, n, k);
    }
    TORCH_CHECK(tile_m > 0 && tile_n > 0 && tile_k > 0, "tiling must be positive, got [", tile_m, ", ", tile_n, ", ",
                tile_k, "]");
    TORCH_CHECK(n % tile_n == 0, "tile_n=", tile_n, " does not divide n=", n);
    TORCH_CHECK(k % tile_k == 0, "tile_k=", tile_k, " does not divide k=", k);
    TORCH_CHECK(tile_k % 2 == 0, "bf16_packed_gemm kernel only support tile_k % 2 == 0");

    int64_t blocks_in_k = k / tile_k;
    if (blocks_in_k > 1) {
        // The +1024 margin covers the L2 prefetch over-read in reduce_filter
        // (prefetch_dis <= 288 elements), which does not fault but must stay in-bounds.
        TORCH_CHECK(workspace.numel() >= blocks_in_k * n * m + 1024, "workspace is out of memory! shape=[", m, ", ", n,
                    ", ", k, "], tile=[", tile_m, ", ", tile_n, ", ", tile_k,
                    "], workspace.numel()=", workspace.numel());
    }

    kutacc::MatrixTilingBlock t = std::make_tuple(tile_m, tile_n, tile_k);
    bfloat16_t *tmpc = reinterpret_cast<bfloat16_t *>(workspace.data_ptr());
    kutacc::bf16_packed_gemm(m, n, k, t, reinterpret_cast<bfloat16_t *>(input.data_ptr()),
                             reinterpret_cast<bfloat16_t *>(weight.data_ptr()),
                             reinterpret_cast<bfloat16_t *>(output.data_ptr()), tmpc);
}

}  // namespace

void bf16_packed_gemm_kunpeng(at::Tensor input, at::Tensor weight, at::Tensor output, at::Tensor workspace,
                              int64_t num_threads)
{
    run_bf16_packed_gemm(input, weight, output, workspace, -1, -1, -1);
}

// Benchmark/tuning entry: identical kernel to bf16_packed_gemm_kunpeng, but the
// tiling comes from the caller instead of the plan lookup. Consumed by
// scripts/cpu_kunpeng/tools/tune_bf16_decode_tiling.py; not used at runtime.
void bf16_packed_gemm_tiled_kunpeng(at::Tensor input, at::Tensor weight, at::Tensor output, at::Tensor workspace,
                                    int64_t tile_m, int64_t tile_n, int64_t tile_k)
{
    run_bf16_packed_gemm(input, weight, output, workspace, tile_m, tile_n, tile_k);
}

// Benchmark helper for the decode tiling autotuner: read every byte of the
// buffer once with the KuTACC thread pool to evict L2/L3 between timed calls.
// This mirrors kutacc's test/flash_mla/cache_flush.h. The flush must run on the
// same KuPL executor pool as the GEMM: doing it with a torch/OpenMP team wakes
// the KuPL workers afterwards and that wake-up latency lands in the next timed
// call (observed as a ~200us "fixed cost" on a 28us kernel).
void cache_flush_kunpeng(at::Tensor buffer)
{
    TORCH_CHECK(buffer.scalar_type() == at::kByte, "flush buffer must be uint8");
    TORCH_CHECK(buffer.is_contiguous(), "flush buffer must be contiguous");

    uint8_t *data = buffer.data_ptr<uint8_t>();
    const int64_t nbytes = buffer.numel();
    const int64_t num_threads = kutacc::get_thread_num();
    kutacc::parallel_for(0, num_threads, 1, [&](int64_t, int64_t) {
        const int64_t tid = kutacc::get_thread_id();
        int64_t begin = nbytes * tid / num_threads;
        int64_t end = nbytes * (tid + 1) / num_threads;
        volatile uint64_t sink = 0;
        // Word-wise XOR keeps the flush bandwidth-bound; volatile keeps the
        // loads alive without needing the result anywhere.
        while (begin < end && (begin & 7) != 0) sink ^= data[begin++];
        for (; begin + 8 <= end; begin += 8) {
            uint64_t word;
            memcpy(&word, data + begin, sizeof(word));
            sink ^= word;
        }
        for (; begin < end; ++begin) sink ^= data[begin];
        (void)sink;
    });
}

void bf16_packed_gemm_f32_kunpeng(at::Tensor input, at::Tensor weight, at::Tensor output, at::Tensor workspace,
                                  int64_t num_threads)
{
#if SGLANG_KUTACC_HAS_BF16_PACKED_GEMM_F32
    TORCH_CHECK(input.scalar_type() == at::kBFloat16, "input must be bfloat16");
    TORCH_CHECK(weight.scalar_type() == at::kBFloat16, "weight must be bfloat16");
    TORCH_CHECK(output.scalar_type() == at::kFloat, "output must be float32");
    TORCH_CHECK(workspace.scalar_type() == at::kFloat, "workspace must be float32");

    TORCH_CHECK(input.dim() == 2, "input must be 2D [m, k]");
    TORCH_CHECK(weight.dim() == 2, "weight must be 2D [n, k]");
    TORCH_CHECK(output.dim() == 2, "output must be 2D [m, n]");

    int64_t m = input.size(0);
    int64_t n = weight.size(0);
    int64_t k = input.size(1);

    TORCH_CHECK(weight.size(1) == k, "A.k != W.k");
    TORCH_CHECK(output.size(0) == m && output.size(1) == n, "output shape mismatch");

    // Same idle-replay guard as run_bf16_packed_gemm: zero rows -> no-op.
    if (m == 0 || n == 0 || k == 0)
        return;

    kutacc::MatrixTilingBlock t = bgemm_find_optimal_tiling_plan(m, n, k);
    auto [tile_m, tile_n, tile_k] = t;

    TORCH_CHECK(tile_k % 2 == 0, "bf16_packed_gemm_f32 kernel only support tile_k % 2 == 0");

    int64_t blocks_in_k = k / tile_k;
    if (blocks_in_k > 1) {
        // The +1024 margin covers the L2 prefetch over-read in reduce_filter
        // (prefetch_dis <= 288 elements), which does not fault but must stay in-bounds.
        TORCH_CHECK(workspace.numel() >= blocks_in_k * n * m + 1024, "workspace is out of memory! shape=[", m, ", ", n,
                    ", ", k, "], tile=[", tile_m, ", ", tile_n, ", ", tile_k,
                    "], workspace.numel()=", workspace.numel());
    }

    float *tmpc = reinterpret_cast<float *>(workspace.data_ptr());
    kutacc::bf16_packed_gemm_f32(m, n, k, t, reinterpret_cast<bfloat16_t *>(input.data_ptr()),
                                 reinterpret_cast<bfloat16_t *>(weight.data_ptr()),
                                 reinterpret_cast<float *>(output.data_ptr()), tmpc);
#else
    TORCH_CHECK(false, "This KuTACC build does not provide bf16_packed_gemm_f32; install a matching KuTACC release to use the FP32 router GEMM");
#endif
}

void bf16_gemm_prepack_kunpeng(at::Tensor &weight, int64_t batch_size)
{
    int64_t m = weight.size(0);
    int64_t k = weight.size(1);
    int64_t workspace_size = m * k * weight.element_size();
    auto workspace = at::empty({workspace_size}, weight.options().dtype(at::kByte));
    kutacc::MatrixTilingBlock t = bgemm_find_optimal_tiling_plan(batch_size, m, k);
    bfloat16_t *i_ptr = reinterpret_cast<bfloat16_t *>(weight.data_ptr());
    bfloat16_t *o_ptr = reinterpret_cast<bfloat16_t *>(workspace.data_ptr());
    TORCH_CHECK(std::get<2>(t) % 2 == 0, "bgemm_pack k%2 != 0");
    kutacc::bf16_gemm_pack(m, k, std::get<1>(t), std::get<2>(t), i_ptr, o_ptr);
    memcpy(i_ptr, o_ptr, m * k * weight.element_size());
}

at::Tensor bf16_linear_kunpeng(const at::Tensor &input, const at::Tensor &weight, const at::Tensor &bias)
{
    TORCH_CHECK(input.scalar_type() == at::kBFloat16, "input must be BF16");
    TORCH_CHECK(weight.scalar_type() == at::kBFloat16, "weight must be BF16");

    int64_t m = input.size(0);
    int64_t n = weight.size(0);
    int64_t k = input.size(1);
    TORCH_CHECK(weight.size(1) == k, "input.k != weight.k");

    kutacc::MatrixTilingBlock t = bgemm_find_optimal_tiling_plan(m, n, k);
    auto [tile_m, tile_n, tile_k] = t;

    auto pack_bf16 = at::empty({m, k}, input.options());
    bf16_gemm_pack_kunpeng(input, pack_bf16, tile_m, tile_k);

    auto output = at::empty({m, n}, input.options());

    int64_t blocks_in_k = k / tile_k;
    int64_t workspace_size = blocks_in_k * n * m + 1024;
    auto workspace = at::empty({workspace_size}, input.options());

    bf16_packed_gemm_kunpeng(pack_bf16, weight, output, workspace, kutacc::get_thread_num());

    if (bias.defined() && bias.numel() > 0) {
        output.add_(bias);
    }

    return output;
}

at::Tensor bf16_bmm_prepack_kunpeng(const at::Tensor &weight, int64_t batch_size)
{
    TORCH_CHECK(weight.dim() == 3, "weight must be 3D [B, K, N]");
    TORCH_CHECK(weight.scalar_type() == at::kBFloat16, "weight must be BF16");

    int64_t B = weight.size(0);
    int64_t K = weight.size(1);
    int64_t N = weight.size(2);

    // Compute tiling using batch_size as M for optimal performance
    kutacc::MatrixTilingBlock t = bgemm_find_optimal_tiling_plan(batch_size, N, K);

    auto [tile_m, tile_n, tile_k] = t;
    TORCH_CHECK(tile_k % 2 == 0, "bmm_bf16_prepack: tile_k % 2 != 0");

    // Create output tensor [B, N, K] (transposed + packed per head)
    auto packed_weight = at::empty({B, N, K}, weight.options());

    for (int64_t b = 0; b < B; b++) {
        auto w_slice = weight[b];          // [K, N]
        auto pw_slice = packed_weight[b];  // [N, K]

        // Transpose [K, N] → [N, K], then pack in-place
        auto w_t = w_slice.t().contiguous();

        bfloat16_t *i_ptr = reinterpret_cast<bfloat16_t *>(w_t.data_ptr());
        bfloat16_t *o_ptr = reinterpret_cast<bfloat16_t *>(pw_slice.data_ptr());
        kutacc::bf16_gemm_pack(N, K, tile_n, tile_k, i_ptr, o_ptr);
    }

    return packed_weight;
}

void bmm_kunpeng(at::Tensor input, at::Tensor weight, at::Tensor output)
{
    TORCH_CHECK(input.dim() == 3, "input must be 3D [B, M, K]");
    TORCH_CHECK(weight.dim() == 3, "weight must be 3D [B, N, K]");
    TORCH_CHECK(output.dim() == 3, "output must be 3D [B, M, N]");
    TORCH_CHECK(input.scalar_type() == at::kBFloat16, "input must be BF16");
    TORCH_CHECK(weight.scalar_type() == at::kBFloat16, "weight must be BF16");
    TORCH_CHECK(output.scalar_type() == at::kBFloat16, "output must be BF16");
    TORCH_CHECK(input.stride(2) == 1, "input last dim must be contiguous");

    int64_t B = input.size(0);
    int64_t M = input.size(1);
    int64_t K = input.size(2);
    int64_t N = weight.size(1);

    TORCH_CHECK(weight.size(0) == B && weight.size(2) == K, "weight shape mismatch");
    TORCH_CHECK(output.size(0) == B && output.size(1) == M && output.size(2) == N,
                "output shape mismatch");

    kutacc::MatrixTilingBlock t = bgemm_find_optimal_tiling_plan(M, N, K);

    int64_t tile_m, tile_n, tile_k;
    std::tie(tile_m, tile_n, tile_k) = t;
    TORCH_CHECK(tile_k % 2 == 0, "bmm_kunpeng: tile_k % 2 != 0");

    int64_t blocks_in_k = K / tile_k;

    int64_t workspace_size = blocks_in_k * N * M + 1024;

    int64_t grain = std::max(int64_t(1), B / at::get_num_threads());
    kutacc::parallel_for(0, B, grain, [&](int64_t start, int64_t end) {
        auto local_packed = at::empty({M, K}, input.options());
        auto local_ws = at::empty({workspace_size}, input.options());
        bfloat16_t *local_tmpc = reinterpret_cast<bfloat16_t *>(local_ws.data_ptr());

        for (int64_t b = start; b < end; b++) {
            bf16_gemm_pack_kunpeng(input[b], local_packed, tile_m, tile_k);

            kutacc::bf16_packed_gemm(M, N, K, t, reinterpret_cast<bfloat16_t *>(local_packed.data_ptr()),
                                     reinterpret_cast<bfloat16_t *>(weight[b].data_ptr()),
                                     reinterpret_cast<bfloat16_t *>(output[b].data_ptr()), local_tmpc);
        }
    });
}