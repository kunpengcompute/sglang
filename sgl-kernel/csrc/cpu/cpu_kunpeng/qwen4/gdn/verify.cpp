// The kernel takes disjoint V columns of every head for the entire recurrence.
// The original tensor checks, checkpoint slot checks and per-column math remain.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>
#include <ATen/ATen.h>
#include <kutacc.h>

using ScalarArg = std::variant<bool, int64_t, double, std::string>;

namespace {
inline float bf16_to_float(uint16_t value)
{
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

inline uint16_t float_to_bf16(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t rounding_bias = 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline float softplus(float x)
{
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

struct GdnVerifyArgs {
    const float *A_log;
    const uint16_t *dt_bias;
    const uint16_t *q;
    const uint16_t *k;
    const uint16_t *v;
    const uint16_t *a;
    const uint16_t *b;
    const float *state;
    float *checkpoints;
    const int32_t *state_indices;
    const int32_t *checkpoint_indices;
    uint16_t *output;
    int64_t steps;
    int64_t q_stride;
    int64_t k_stride;
    int64_t v_stride;
    int64_t a_stride;
    int64_t b_stride;
    float query_scale;
};

static void check(const at::Tensor &t, at::ScalarType dtype)
{
    TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == dtype && t.is_contiguous(),
                "Qwen registered op requires contiguous CPU tensors with exact dtype");
}
// Rowwise-dense but non-contiguous rows: the caller keeps a strided producer
// partition (token stride > row width) instead of repacking it.
static void check_rows(const at::Tensor &t, at::ScalarType dtype)
{
    TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == dtype && t.dim() >= 1 && t.stride(-1) == 1 &&
                    (t.dim() < 3 || t.stride(1) == t.size(-1)),
                "Qwen registered op requires CPU tensors with dense rows");
}
static const uint16_t *bf(const at::Tensor &t)
{
    return reinterpret_cast<const uint16_t *>(t.data_ptr());
}
static uint16_t *bf_out(at::Tensor &t)
{
    return reinterpret_cast<uint16_t *>(t.data_ptr());
}

struct Norms {
    float q, k, decay, beta;
};
inline Norms scales(const GdnVerifyArgs &a, int64_t token, int h)
{
    const auto *q = a.q + token * a.q_stride, *k = a.k + token * a.k_stride;
    float q_sum = 0.0f, k_sum = 0.0f;
    for (int d = 0; d < 128; ++d) {
        const float qv = bf16_to_float(q[d]), kv = bf16_to_float(k[d]);
        q_sum += qv * qv;
        k_sum += kv * kv;
    }
    const float gate =
        -std::exp(a.A_log[h]) * softplus(bf16_to_float(a.a[token * a.a_stride + h]) + bf16_to_float(a.dt_bias[h]));
    return {a.query_scale / std::sqrt(q_sum + 1e-6f), 1.0f / std::sqrt(k_sum + 1e-6f), std::exp(gate),
            1.0f / (1.0f + std::exp(-bf16_to_float(a.b[token * a.b_stride + h])))};
}
// Explicit 16-lane chunks keep short slices vectorized even under full unroll.
using V16 = float __attribute__((vector_size(64)));
inline V16 load16(const float *p)
{
    V16 a;
    std::memcpy(&a, p, sizeof(a));
    return a;
}
template <int W>
__attribute__((noinline)) void columns(const GdnVerifyArgs &a, int64_t batch, int h, int first)
{
    constexpr int K = 128, V = 128, H = 2, slab = K * V * H, lanes = W / 16;
    const int64_t index = h * K * V + first;
    const float *src = a.state + int64_t(a.state_indices[batch]) * slab + index;
    float *dst = a.checkpoints + int64_t(a.checkpoint_indices[batch]) * a.steps * slab + index;
    int64_t token = batch * a.steps;
    auto cur = scales(a, token, h);
    V16 memory[lanes], delta[lanes], acc[lanes];
    for (int64_t step = 0; step < a.steps; ++step, ++token) {
        const uint16_t *q = a.q + token * a.q_stride, *k = a.k + token * a.k_stride;
        const auto *v = a.v + token * a.v_stride + h * V + first;
        auto *out = a.output + token * H * V + h * V + first;
        std::memset(memory, 0, sizeof(memory));
        for (int d = 0; d < K; ++d) {
            const float kv = bf16_to_float(k[d]) * cur.k;
#pragma clang loop unroll(full)
            for (int j = 0; j < lanes; ++j)
                memory[j] += load16(src + d * V + 16 * j) * cur.decay * kv;
        }
#pragma clang loop unroll(full)
        for (int j = 0; j < lanes; ++j) {
            V16 value;
            for (int k = 0; k < 16; ++k)
                value[k] = bf16_to_float(v[16 * j + k]);
            delta[j] = (value - memory[j]) * cur.beta;
            acc[j] = V16{};
        }
        const bool more = step + 1 < a.steps;
        const Norms next = more ? scales(a, token + 1, h) : Norms{};
        for (int d = 0; d < K; ++d) {
            const float kv = bf16_to_float(k[d]) * cur.k;
            const float qv = bf16_to_float(q[d]) * cur.q;
#pragma clang loop unroll(full)
            for (int j = 0; j < lanes; ++j) {
                const V16 updated = load16(src + d * V + 16 * j) * cur.decay + kv * delta[j];
                std::memcpy(dst + d * V + 16 * j, &updated, sizeof(updated));
                acc[j] += updated * qv;
            }
        }
#pragma clang loop unroll(full)
        for (int j = 0; j < lanes; ++j)
            for (int k = 0; k < 16; ++k)
                out[16 * j + k] = float_to_bf16(acc[j][k]);
        cur = next;
        src = dst;
        if (more) dst += slab;
    }
}
// Split disjoint columns until each worker has a task or only a cache
// line remains. A worker owns the same columns for every speculative step.
void verify(const GdnVerifyArgs &args, int64_t batch)
{
    constexpr int64_t heads_per_request = 2;
    const int64_t heads = batch * heads_per_request;
    int64_t parts = 1;
    while (parts < 8 && heads * parts * 2 <= kutacc::get_thread_num())
        parts *= 2;
    const int64_t width = 128 / parts;
    kutacc::parallel_for(0, heads * parts, 1, [&](int64_t first, int64_t last) {
        for (auto i = first; i < last; ++i) {
            const auto h = i / parts;
            const auto b = h / heads_per_request;
            const int v = h % heads_per_request;
            const int offset = (i % parts) * width;
            switch (width) {
                case 16:
                    columns<16>(args, b, v, offset);
                    break;
                case 32:
                    columns<32>(args, b, v, offset);
                    break;
                case 64:
                    columns<64>(args, b, v, offset);
                    break;
                default:
                    columns<128>(args, b, v, offset);
                    break;
            }
        }
    });
}
}  // namespace
extern "C" __attribute__((visibility("default"))) void q4_gdn_slab_dispatch(std::vector<at::Tensor> &t,
                                                                            const std::vector<ScalarArg> &s)
{
    // A, bias, q, k, v, a, b, persistent_state, state_indices,
    // checkpoints, checkpoint_indices; output.
    TORCH_CHECK(t.size() == 12 && s.empty(), "GDN verify graph dispatch ABI mismatch");
    check(t[0], at::kFloat);
    check(t[7], at::kFloat);
    check(t[8], at::kInt);
    check(t[9], at::kFloat);
    check(t[10], at::kInt);
    // a/b keep the strided projection partition; q/k/v keep the fused qkv row
    // slice. All five are rowwise dense, so no repack is required.
    check(t[1], at::kBFloat16);
    for (int i : {2, 3, 4, 5, 6})
        check_rows(t[i], at::kBFloat16);
    check(t[11], at::kBFloat16);
    TORCH_CHECK(t[2].dim() == 3 && t[3].sizes() == t[2].sizes() && t[4].dim() == 3 && t[5].dim() == 2 &&
                    t[6].sizes() == t[5].sizes() && t[7].dim() == 4 && t[9].dim() == 5,
                "GDN verify graph ranks/shapes mismatch");
    const auto tokens = t[2].size(0), hq = t[2].size(1), dk = t[2].size(2);
    const auto hv = t[4].size(1), dv = t[4].size(2), steps = t[9].size(1);
    const auto state_slots = t[7].size(0), checkpoint_slots = t[9].size(0);
    TORCH_CHECK(steps > 0 && tokens > 0 && tokens % steps == 0, "GDN verify token/step layout");
    const auto batch = tokens / steps;
    TORCH_CHECK(batch > 0 && hq == 1 && hv == 2 && dk == 128 && dv == 128 && t[4].size(0) == tokens &&
                    t[5].size(0) == tokens && t[5].size(1) == hv && t[6].size(1) == hv && t[0].numel() == hv &&
                    t[1].numel() == hv && t[7].size(1) == hv && t[7].size(2) == dk && t[7].size(3) == dv &&
                    t[9].size(2) == hv && t[9].size(3) == dk && t[9].size(4) == dv && t[8].numel() == batch &&
                    t[10].numel() == batch && t[11].sizes() == t[4].sizes(),
                "GDN verify graph shape contract");
    const auto *state_idx = static_cast<const int32_t *>(t[8].data_ptr());
    const auto *checkpoint_idx = static_cast<const int32_t *>(t[10].data_ptr());
    for (int64_t i = 0; i < batch; ++i) {
        TORCH_CHECK(state_idx[i] >= 0 && state_idx[i] < state_slots, "GDN verify state slot out of bounds");
        TORCH_CHECK(checkpoint_idx[i] >= 0 && checkpoint_idx[i] < checkpoint_slots,
                    "GDN verify checkpoint slot out of bounds");
        for (int64_t j = 0; j < i; ++j) {
            TORCH_CHECK(state_idx[i] != state_idx[j], "Duplicate GDN verify state slot");
            TORCH_CHECK(checkpoint_idx[i] != checkpoint_idx[j], "Duplicate GDN verify checkpoint slot");
        }
    }
    const GdnVerifyArgs args{t[0].data_ptr<float>(),
                             bf(t[1]),
                             bf(t[2]),
                             bf(t[3]),
                             bf(t[4]),
                             bf(t[5]),
                             bf(t[6]),
                             t[7].data_ptr<float>(),
                             t[9].data_ptr<float>(),
                             state_idx,
                             checkpoint_idx,
                             bf_out(t[11]),
                             steps,
                             t[2].stride(0),
                             t[3].stride(0),
                             t[4].stride(0),
                             t[5].stride(0),
                             t[6].stride(0),
                             1.0f / std::sqrt(static_cast<float>(dk))};
    verify(args, batch);
}
