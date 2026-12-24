// Single-node EP MoE: replicated input, local experts, common SHM reduction.
// All live output/scratch tensors are declared by the Python GraphOp caller.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <kutacc.h>
#include <cstdio>
#include <cstdlib>
#include <arm_bf16.h>
#include <arm_sve.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <variant>
#include <vector>
using ScalarArg = std::variant<bool, int64_t, double, std::string>;
namespace {
void cpu(const at::Tensor& x, at::ScalarType type) {
    TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == type && x.is_contiguous(),
                "Qwen4 MoE requires contiguous CPU tensors of exact dtype");
}
void route(at::Tensor logits, at::Tensor ids, at::Tensor weights, at::Tensor token_ids, at::Tensor offsets,
           at::Tensor positions, int64_t first, int64_t owned, bool renormalize) {
    TORCH_CHECK(logits.device().is_cpu() && logits.is_contiguous() && logits.dim() == 2,
                "Qwen4 router logits layout");
    TORCH_CHECK(logits.scalar_type() == at::kBFloat16 || logits.scalar_type() == at::kFloat,
                "Qwen4 router logits dtype");
    cpu(ids, at::kInt);
    cpu(weights, at::kFloat);
    cpu(token_ids, at::kInt);
    cpu(offsets, at::kInt);
    cpu(positions, at::kInt);
    const int64_t m = logits.size(0), e = logits.size(1), top = ids.size(1);
    TORCH_CHECK(m > 0 && e <= 256 && e >= top && top > 0 && top <= 8 && owned > 0 && owned <= 18 &&
                    first >= 0 && first + owned <= e && ids.sizes() == weights.sizes() &&
                    ids.sizes() == positions.sizes() && ids.size(0) == m && token_ids.numel() >= m * top &&
                    offsets.numel() >= owned + 1,
                "Qwen4 router extents");
    auto* ip = ids.data_ptr<int32_t>();
    auto* wp = weights.data_ptr<float>();
    kutacc::parallel_for(0, m, 1, [&](int64_t begin, int64_t end) {
        for (int64_t r = begin; r < end; ++r) {
            float values[256];
            int order[256];
            float maximum = -INFINITY;
            for (int j = 0; j < e; ++j) {
                float v = logits.scalar_type() == at::kFloat
                              ? logits.data_ptr<float>()[r * e + j]
                              : float(logits.data_ptr<at::BFloat16>()[r * e + j]);
                TORCH_CHECK(std::isfinite(v), "Qwen4 router produced nonfinite logits");
                values[j] = v;
                order[j] = j;
                maximum = std::max(maximum, v);
            }
            std::partial_sort(order, order + top, order + e, [&](int a, int b) {
                return values[a] > values[b] || (values[a] == values[b] && a < b);
            });
            float denominator = 0;
            if (renormalize)
                for (int j = 0; j < top; ++j) denominator += std::exp(values[order[j]] - maximum);
            else
                for (int j = 0; j < e; ++j) denominator += std::exp(values[j] - maximum);
            for (int j = 0; j < top; ++j) {
                ip[r * top + j] = order[j];
                wp[r * top + j] = std::exp(values[order[j]] - maximum) / denominator;
            }
        }
    });
    auto* off = offsets.data_ptr<int32_t>();
    std::fill(off, off + offsets.numel(), 0);
    for (int64_t z = 0; z < m * top; ++z) {
        int local = ip[z] - first;
        if (local >= 0 && local < owned) ++off[local + 1];
    }
    for (int64_t z = 1; z < offsets.numel(); ++z) off[z] += off[z - 1];
    int32_t cursor[18];
    for (int j = 0; j < owned; ++j) cursor[j] = off[j];
    auto* tp = token_ids.data_ptr<int32_t>();
    auto* pp = positions.data_ptr<int32_t>();
    std::fill(tp, tp + token_ids.numel(), 0);
    for (int64_t r = 0; r < m; ++r)
        for (int j = 0; j < top; ++j) {
            const auto z = r * top + j;
            const int local = ip[z] - first;
            if (local >= 0 && local < owned) {
                const auto at = cursor[local]++;
                tp[at] = r;
                pp[z] = at;
            } else
                pp[z] = -1;
        }
}
// Transport payload is raw I32: ids followed by the F32 weight bit patterns.
// This is the same top-k/tie/exp order as route(), without local assignment
// side products that would be discarded immediately before AllGather.
void route_payload(at::Tensor logits, at::Tensor payload, bool renormalize) {
    TORCH_CHECK(logits.device().is_cpu() && logits.is_contiguous() && logits.dim() == 2 &&
                    (logits.scalar_type() == at::kBFloat16 || logits.scalar_type() == at::kFloat),
                "Qwen4 router payload logits layout/dtype");
    cpu(payload, at::kInt);
    TORCH_CHECK(payload.dim() == 2 && payload.size(0) == logits.size(0) && payload.size(1) % 2 == 0,
                "Qwen4 router payload layout");
    const int64_t m = logits.size(0), e = logits.size(1), top = payload.size(1) / 2;
    TORCH_CHECK(m > 0 && top > 0 && top <= 8 && e >= top && e <= 256, "Qwen4 router payload extents");
    auto* out = payload.data_ptr<int32_t>();
    kutacc::parallel_for(0, m, 1, [&](int64_t begin, int64_t end) {
        for (int64_t r = begin; r < end; ++r) {
            float values[256];
            int order[256];
            float maximum = -INFINITY;
            for (int j = 0; j < e; ++j) {
                float v = logits.scalar_type() == at::kFloat
                              ? logits.data_ptr<float>()[r * e + j]
                              : float(logits.data_ptr<at::BFloat16>()[r * e + j]);
                TORCH_CHECK(std::isfinite(v), "Qwen4 router produced nonfinite logits");
                values[j] = v;
                order[j] = j;
                maximum = std::max(maximum, v);
            }
            std::partial_sort(order, order + top, order + e, [&](int a, int b) {
                return values[a] > values[b] || (values[a] == values[b] && a < b);
            });
            float denominator = 0;
            if (renormalize)
                for (int j = 0; j < top; ++j) denominator += std::exp(values[order[j]] - maximum);
            else
                for (int j = 0; j < e; ++j) denominator += std::exp(values[j] - maximum);
            for (int j = 0; j < top; ++j) {
                out[r * 2 * top + j] = order[j];
                const float weight = std::exp(values[order[j]] - maximum) / denominator;
                std::memcpy(out + r * 2 * top + top + j, &weight, sizeof(weight));
            }
        }
    });
}
// Read-only row views may retain the interleaved payload's 2*top stride.
// Keep outputs contiguous; ownership/order of token_ids and positions is unchanged.
void assign(at::Tensor ids, at::Tensor token_ids, at::Tensor offsets, at::Tensor positions, int64_t first,
            int64_t owned) {
    TORCH_CHECK(ids.device().is_cpu() && ids.scalar_type() == at::kInt && ids.dim() == 2 &&
                    ids.stride(1) == 1 && ids.stride(0) >= ids.size(1),
                "Qwen4 assignment ids row view");
    cpu(token_ids, at::kInt);
    cpu(offsets, at::kInt);
    cpu(positions, at::kInt);
    TORCH_CHECK(ids.dim() == 2 && ids.sizes() == positions.sizes() && token_ids.dim() == 1 &&
                    offsets.dim() == 1,
                "Qwen4 assignment layout");
    const int64_t m = ids.size(0), top = ids.size(1);
    TORCH_CHECK(m > 0 && top > 0 && top <= 8 && owned > 0 && owned <= 18 && first >= 0 &&
                    first + owned <= 256 && token_ids.numel() >= m * top && offsets.numel() >= owned + 1,
                "Qwen4 assignment extents");
    const auto* ip = ids.data_ptr<int32_t>();
    const auto ids_stride = ids.stride(0);
    auto* off = offsets.data_ptr<int32_t>();
    std::fill(off, off + offsets.numel(), 0);
    if (m >= 512) {
        // Stable ordering by expert, piece and original token. No atomic insertion.
        constexpr int64_t parts = 32;
        alignas(64) int32_t base[parts][32] = {};
        auto *tp = token_ids.data_ptr<int32_t>(), *pp = positions.data_ptr<int32_t>();
        auto pass = [&](bool write) {
            kutacc::parallel_for(0, parts, 1, [&](int64_t lo, int64_t hi) {
                for (auto i = lo; i < hi; ++i)
                    for (auto r = m * i / parts; r < m * (i + 1) / parts; ++r)
                        for (int64_t j = 0; j < top; ++j) {
                            auto e = int64_t(ip[r * ids_stride + j]) - first;
                            int32_t pos = -1;
                            if (e >= 0 && e < owned) {
                                pos = base[i][e]++;
                                if (write) tp[pos] = r;
                            }
                            if (write) pp[r * top + j] = pos;
                        }
            });
        };
        pass(false);
        int32_t total = 0;
        for (int e = 0; e < owned; ++e) {
            for (int i = 0; i < parts; ++i) {
                auto cnt = base[i][e];
                base[i][e] = total;
                total += cnt;
            }
            off[e + 1] = total;
        }
        std::fill(off + owned + 1, off + offsets.numel(), total);
        std::fill(tp + total, tp + token_ids.numel(), 0);
        pass(true);
        return;
    }
    for (int64_t r = 0; r < m; ++r)
        for (int64_t j = 0; j < top; ++j) {
            int local = ip[r * ids_stride + j] - first;
            if (local >= 0 && local < owned) ++off[local + 1];
        }
    for (int64_t z = 1; z < offsets.numel(); ++z) off[z] += off[z - 1];
    int32_t cursor[18];
    for (int j = 0; j < owned; ++j) cursor[j] = off[j];
    auto* tp = token_ids.data_ptr<int32_t>();
    auto* pp = positions.data_ptr<int32_t>();
    std::fill(tp, tp + token_ids.numel(), 0);
    for (int64_t r = 0; r < m; ++r)
        for (int j = 0; j < top; ++j) {
            const auto z = r * top + j;
            const int local = ip[r * ids_stride + j] - first;
            if (local >= 0 && local < owned) {
                const auto at = cursor[local]++;
                tp[at] = r;
                pp[z] = at;
            } else
                pp[z] = -1;
        }
}
inline svuint32_t bf16_rne_bits(svbool_t pg, svfloat32_t value);
void reduce(at::Tensor rows, at::Tensor positions, at::Tensor weights, at::Tensor output) {
    cpu(rows, at::kBFloat16);
    cpu(positions, at::kInt);
    cpu(output, at::kBFloat16);
    TORCH_CHECK(weights.device().is_cpu() && weights.scalar_type() == at::kFloat && weights.dim() == 2 &&
                    weights.stride(1) == 1 && weights.stride(0) >= weights.size(1),
                "Qwen4 combine weights row view");
    const auto weight_stride = weights.stride(0);
    const auto m = output.size(0), h = output.size(1), top = positions.size(1);
    TORCH_CHECK(rows.dim() == 2 && rows.size(1) == h && positions.size(0) == m &&
                    positions.sizes() == weights.sizes(),
                "Qwen4 local combine extents");
    const auto* p = positions.data_ptr<int32_t>();
    const auto* w = weights.data_ptr<float>();
    const auto* x = rows.data_ptr<at::BFloat16>();
    auto* o = output.data_ptr<at::BFloat16>();
    const auto row_capacity = rows.size(0);
    if (h == 0) return;
    // route() admits top<=8. Preserve the independent op's wider-top behavior
    // without dynamic scratch: only the bounded path below uses stack caches.
    constexpr int64_t cached_top = 8;
    if (top > cached_top) {
        kutacc::parallel_for(0, m, 1, [&](int64_t begin, int64_t end) {
            for (auto r = begin; r < end; ++r) {
                for (int64_t j = 0; j < top; ++j) {
                    const auto at = p[r * top + j];
                    if (at >= 0) TORCH_CHECK(at < row_capacity, "Qwen4 local combine row outside capacity");
                }
                for (int64_t d = 0; d < h; ++d) {
                    float sum = 0;
                    for (int64_t j = 0; j < top; ++j) {
                        const auto at = p[r * top + j];
                        if (at >= 0) sum += float(x[int64_t(at) * h + d]) * w[r * weight_stride + j];
                    }
                    o[r * h + d] = at::BFloat16(sum);
                }
            }
        });
        return;
    }
    kutacc::parallel_for(0, m, 1, [&](int64_t begin, int64_t end) {
        for (auto r = begin; r < end; ++r) {
            const at::BFloat16* selected_rows[cached_top];
            float selected_weights[cached_top];
            int64_t count = 0;
            for (int64_t j = 0; j < top; ++j) {
                const auto at = p[r * top + j];
                if (at >= 0) {
                    TORCH_CHECK(at < row_capacity, "Qwen4 local combine row outside capacity");
                    selected_rows[count] = x + int64_t(at) * h;
                    selected_weights[count] = w[r * weight_stride + j];
                    ++count;
                }
            }
            if (count == 0) {
                std::fill(o + r * h, o + (r + 1) * h, at::BFloat16(0.f));
                continue;
            }
            for (int64_t d = 0; d < h; d += svcntw()) {
                const auto pg = svwhilelt_b32(d, h);
                auto sum = svdup_n_f32(0.f);
                for (int64_t j = 0; j < count; ++j) {
                    auto bits = svld1uh_u32(pg, reinterpret_cast<const uint16_t*>(selected_rows[j] + d));
                    auto v = svreinterpret_f32_u32(svlsl_n_u32_x(pg, bits, 16));
                    sum = svmla_n_f32_x(pg, sum, v, selected_weights[j]);
                }
                svst1h_u32(pg, reinterpret_cast<uint16_t*>(o + r * h + d), bf16_rne_bits(pg, sum));
            }
        }
    });
}
// Integer RNE implements the same staged BF16 stores as separate ATen
// multiply and add. Keeping that rounding boundary forbids an FMA shortcut.
inline svuint32_t bf16_rne_bits(svbool_t pg, svfloat32_t value) {
    const auto bits = svreinterpret_u32_f32(value);
    const auto bias = svadd_n_u32_x(pg, svand_n_u32_x(pg, svlsr_n_u32_x(pg, bits, 16), 1), 0x7fffu);
    const auto rounded = svlsr_n_u32_x(pg, svadd_u32_x(pg, bits, bias), 16);
    const auto nan = svcmpgt_n_u32(pg, svand_n_u32_x(pg, bits, 0x7fffffffu), 0x7f800000u);
    return svsel_u32(nan, svdup_n_u32(0x7fc0u), rounded);
}
void shared_add(at::Tensor local, at::Tensor shared, at::Tensor sigmoid_gate, at::Tensor output) {
    cpu(local, at::kBFloat16);
    cpu(shared, at::kBFloat16);
    cpu(sigmoid_gate, at::kBFloat16);
    cpu(output, at::kBFloat16);
    TORCH_CHECK(local.dim() == 2 && shared.sizes() == local.sizes() && output.sizes() == local.sizes() &&
                    sigmoid_gate.dim() == 2 && sigmoid_gate.size(0) == local.size(0) &&
                    sigmoid_gate.size(1) == 1,
                "Qwen4 shared contribution extents");
    const auto m = local.size(0), h = local.size(1);
    const auto* a = reinterpret_cast<const uint16_t*>(local.data_ptr<at::BFloat16>());
    const auto* b = reinterpret_cast<const uint16_t*>(shared.data_ptr<at::BFloat16>());
    const auto* g = sigmoid_gate.data_ptr<at::BFloat16>();
    auto* out = reinterpret_cast<uint16_t*>(output.data_ptr<at::BFloat16>());
    kutacc::parallel_for(0, m, 1, [&](int64_t begin, int64_t end) {
        for (auto r = begin; r < end; ++r)
            for (int64_t d = 0; d < h; d += svcntw()) {
                const auto pg = svwhilelt_b32(d, h);
                const auto av = svreinterpret_f32_u32(svlsl_n_u32_x(pg, svld1uh_u32(pg, a + r * h + d), 16));
                const auto bv = svreinterpret_f32_u32(svlsl_n_u32_x(pg, svld1uh_u32(pg, b + r * h + d), 16));
                const auto product = svmul_n_f32_x(pg, bv, float(g[r]));
                const auto rounded = svreinterpret_f32_u32(svlsl_n_u32_x(pg, bf16_rne_bits(pg, product), 16));
                svst1h_u32(pg, out + r * h + d, bf16_rne_bits(pg, svadd_f32_x(pg, av, rounded)));
            }
    });
}
void bf16_experts(at::Tensor input, at::Tensor w13, at::Tensor w2, at::Tensor token_ids, at::Tensor offsets,
                  at::Tensor output, at::Tensor gathered, at::Tensor packed, at::Tensor gateup,
                  at::Tensor activated) {
    for (const auto& x : {input, w13, w2, output, gathered, packed, gateup, activated}) cpu(x, at::kBFloat16);
    cpu(token_ids, at::kInt);
    cpu(offsets, at::kInt);
    const auto m = input.size(0), h = input.size(1), ne = w13.size(0), inter = w2.size(2);
    TORCH_CHECK(w13.dim() == 3 && w2.dim() == 3 && w13.size(1) == 2 * inter && w13.size(2) == h &&
                    w2.size(0) == ne && w2.size(1) == h && h % 32 == 0 && (2 * inter) % 32 == 0 &&
                    offsets.numel() == ne + 1 && gathered.numel() >= m * h &&
                    packed.numel() >= m * std::max(h, inter) && gateup.numel() >= m * 2 * inter &&
                    activated.numel() >= m * inter && output.size(1) == h,
                "Qwen4 BF16 expert geometry/workspace");
    auto* off = offsets.data_ptr<int32_t>();
    auto* ids = token_ids.data_ptr<int32_t>();
    auto* x = input.data_ptr<at::BFloat16>();
    auto* g = gathered.data_ptr<at::BFloat16>();
    auto* pk = reinterpret_cast<bfloat16_t*>(packed.data_ptr());
    auto* gu = gateup.data_ptr<at::BFloat16>();
    auto* a = activated.data_ptr<at::BFloat16>();
    TORCH_CHECK(off[0] == 0 && off[ne] >= 0 && off[ne] <= output.size(0), "Qwen4 BF16 expert offsets");
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t count = off[e + 1] - off[e];
        if (count == 0) continue;
        TORCH_CHECK(count > 0 && count <= m, "An expert cannot receive duplicate top-k assignments");
        kutacc::parallel_for(0, count, 1, [&](int64_t begin, int64_t end) {
            for (auto r = begin; r < end; ++r) {
                auto src = ids[off[e] + r];
                TORCH_CHECK(src >= 0 && src < m, "MoE token id");
                std::memcpy(g + r * h, x + int64_t(src) * h, h * sizeof(at::BFloat16));
            }
        });
        kutacc::bf16_gemm_pack(count, h, count, h, reinterpret_cast<bfloat16_t*>(g), pk);
        bfloat16_t sentinel{};
        kutacc::bf16_packed_gemm(
            count, 2 * inter, h, {count, (2 * inter) / 32, h}, pk,
            reinterpret_cast<bfloat16_t*>(w13.data_ptr<at::BFloat16>() + e * 2 * inter * h),
            reinterpret_cast<bfloat16_t*>(gu), &sentinel);
        kutacc::parallel_for(0, count, 1, [&](int64_t begin, int64_t end) {
            for (auto r = begin; r < end; ++r)
                for (int64_t d = 0; d < inter; ++d) {
                    const float gate = float(gu[r * 2 * inter + d]);
                    a[r * inter + d] =
                        at::BFloat16((gate / (1 + std::exp(-gate))) * float(gu[r * 2 * inter + inter + d]));
                }
        });
        kutacc::bf16_gemm_pack(count, inter, count, inter, reinterpret_cast<bfloat16_t*>(a), pk);
        kutacc::bf16_packed_gemm(
            count, h, inter, {count, h / 32, inter}, pk,
            reinterpret_cast<bfloat16_t*>(w2.data_ptr<at::BFloat16>() + e * h * inter),
            reinterpret_cast<bfloat16_t*>(output.data_ptr<at::BFloat16>() + int64_t(off[e]) * h), &sentinel);
    }
}
} // namespace
extern "C" __attribute__((visibility("default"))) void
qwen4_moe_route_dispatch(std::vector<at::Tensor>& t, const std::vector<ScalarArg>& s) {
    TORCH_CHECK(t.size() == 6 && s.size() == 3, "Qwen4 route ABI");
    route(t[0], t[1], t[2], t[3], t[4], t[5], std::get<int64_t>(s[0]), std::get<int64_t>(s[1]),
          std::get<bool>(s[2]));
}
extern "C" __attribute__((visibility("default"))) void
qwen4_moe_route_payload_dispatch(std::vector<at::Tensor>& t, const std::vector<ScalarArg>& s) {
    TORCH_CHECK(t.size() == 2 && s.size() == 1, "Qwen4 router payload ABI");
    route_payload(t[0], t[1], std::get<bool>(s[0]));
}
extern "C" __attribute__((visibility("default"))) void
qwen4_moe_shared_add_dispatch(std::vector<at::Tensor>& t, const std::vector<ScalarArg>& s) {
    TORCH_CHECK(t.size() == 4 && s.empty(), "Qwen4 shared contribution ABI");
    shared_add(t[0], t[1], t[2], t[3]);
}
extern "C" __attribute__((visibility("default"))) void
qwen4_moe_assign_dispatch(std::vector<at::Tensor>& t, const std::vector<ScalarArg>& s) {
    TORCH_CHECK(t.size() == 4 && s.size() == 2, "Qwen4 assignment ABI");
    assign(t[0], t[1], t[2], t[3], std::get<int64_t>(s[0]), std::get<int64_t>(s[1]));
}
extern "C" __attribute__((visibility("default"))) void
qwen4_moe_reduce_dispatch(std::vector<at::Tensor>& t, const std::vector<ScalarArg>& s) {
    TORCH_CHECK(t.size() == 4 && s.empty(), "Qwen4 combine ABI");
    reduce(t[0], t[1], t[2], t[3]);
}
extern "C" __attribute__((visibility("default"))) void
qwen4_moe_bf16_dispatch(std::vector<at::Tensor>& t, const std::vector<ScalarArg>& s) {
    TORCH_CHECK(t.size() == 10 && s.empty(), "Qwen4 BF16 expert ABI");
    bf16_experts(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9]);
}
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("qwen4_moe_route_payload(Tensor logits, Tensor(a!) payload, bool renormalize) -> ()", &route_payload);
    m.def("qwen4_moe_shared_add(Tensor local, Tensor shared, Tensor sigmoid_gate, Tensor(a!) output) -> ()",
          &shared_add);
    m.def("qwen4_moe_route(Tensor logits, Tensor(a!) ids, Tensor(b!) weights, Tensor(c!) token_ids, Tensor(d!) "
          "offsets, Tensor(e!) positions, int first, int owned, bool renormalize) -> ()",
          &route);
    m.def("qwen4_moe_assign(Tensor ids, Tensor(a!) token_ids, Tensor(b!) offsets, Tensor(c!) positions, int "
          "first, int owned) -> ()",
          &assign);
    m.def("qwen4_moe_reduce(Tensor rows, Tensor positions, Tensor weights, Tensor(a!) output) -> ()", &reduce);
    m.def("qwen4_moe_bf16(Tensor input, Tensor w13, Tensor w2, Tensor token_ids, Tensor offsets, Tensor(a!) "
          "output, Tensor(b!) gathered, Tensor(c!) packed, Tensor(d!) gateup, Tensor(e!) activated) -> ()",
          &bf16_experts);
}
