#include <kutacc_conv_verify.h>
// Decode causal-conv arithmetic, request scheduling and Graph adapters.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ATen/ATen.h>
#include <atomic>
#include <algorithm>
#include <kutacc.h>
#include <arm_sve.h>
#include <string>
#include <variant>
#include <vector>

using ScalarArg = std::variant<bool, int64_t, double, std::string>;

namespace {

inline float bf16_to_float(uint16_t value)
{
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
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

inline float silu(float value)
{
    return value / (1.0f + std::exp(-value));
}

}  // namespace

// MTP target verify: run the depthwise causal convolution for `steps`
// speculative tokens of each request in one call and snapshot the window into
// the layer's checkpoint block. The persistent state slot is read-only; step
// s > 0 rolls the window from checkpoint s-1, matching the per-step decode
// arithmetic exactly (FP32 product sum -> BF16 round -> SiLU).
//
// Logical contracts:
//   input        [batch * steps, dim] BF16, dense rows with input_stride
//                elements between tokens (the strided projection partition)
//   states       [slots, dim, 3] BF16, channel-contiguous [channel*3 + t]
//   weight       [dim, 4] BF16, contiguous
//   checkpoints  [checkpoint_slots, steps, dim, 3] BF16, same channel layout
//   output       [batch * steps, dim] BF16, contiguous
// Immutable lookup of the original verify SiLU. Prefill uses a different formula.
// Build once after rank binding, before graph replay. Model state is never cached.
namespace {
struct VerifyLut {
    alignas(64) uint16_t value[65536];
    VerifyLut()
    {
        for (int i = 0; i < 65536; ++i)
            value[i] = float_to_bf16(silu(bf16_to_float(uint16_t(i))));
    }
};
const uint16_t *lookup()
{
    static const VerifyLut t;
    return t.value;
}
}  // namespace
#define EXPORT extern "C" __attribute__((visibility("default")))
EXPORT int q4_verify_conv_init()
{
    return lookup()[0] == 0;
}
static void q4_verify_conv_execute(const uint16_t *x, const uint16_t *states, const uint16_t *weight, const int32_t *si,
                                   uint16_t *ck, const int32_t *ci, uint16_t *out, int64_t batch, int64_t steps,
                                   int64_t dim, int64_t stride)
{
    const auto *lut = lookup();
    auto body = [&](int64_t first, int64_t last) {
        for (auto r = first; r < last; ++r) {
            kutacc::tiles::conv::verify_channels(x + r * steps * stride, states + int64_t(si[r]) * dim * 3, weight,
                            ck + int64_t(ci[r]) * steps * dim * 3, out + r * steps * dim, steps, dim, stride, 0, dim,
                            lut);
        }
    };
    if (batch > 1) {
        kutacc::parallel_for(0, batch, 1, body);
        return;
    }
    body(0, batch);
}

namespace {
void check(const at::Tensor &t, at::ScalarType dt)
{
    TORCH_CHECK(t.device().is_cpu() && t.is_contiguous() && t.scalar_type() == dt, "verify window layout");
}
void check_rows(const at::Tensor &t, at::ScalarType dt)
{
    TORCH_CHECK(t.device().is_cpu() && t.dim() == 2 && t.stride(1) == 1 && t.stride(0) >= t.size(1) &&
                    t.scalar_type() == dt && t.size(1) > 0,
                "verify window rows");
}
}  // namespace
EXPORT void q4_verify_conv_dispatch(std::vector<at::Tensor> &t, const std::vector<ScalarArg> &s)
{
    // input, persistent conv state, weights, dynamic slots,
    // checkpoints, dynamic checkpoint slots; output.
    TORCH_CHECK(t.size() == 7 && s.empty(), "Conv verify graph dispatch ABI mismatch");
    // The input keeps the strided qkv partition: rows are dense, the token
    // stride comes from the producer.
    check_rows(t[0], at::kBFloat16);
    for (int i : {1, 2, 4, 6})
        check(t[i], at::kBFloat16);
    check(t[3], at::kInt);
    check(t[5], at::kInt);
    TORCH_CHECK(t[0].dim() == 2 && t[1].dim() == 3 && t[2].dim() == 2 && t[4].dim() == 4, "Conv verify graph ranks");
    const auto tokens = t[0].size(0), dim = t[0].size(1), steps = t[4].size(1);
    const auto state_slots = t[1].size(0), checkpoint_slots = t[4].size(0);
    TORCH_CHECK(tokens > 0 && steps > 0 && tokens % steps == 0, "Conv verify token/step layout");
    const auto batch = tokens / steps;
    TORCH_CHECK(batch > 0 && batch <= 256 && t[1].size(1) == dim && t[1].size(2) == 3 && t[2].size(0) == dim &&
                    t[2].size(1) == 4 && t[4].size(2) == dim && t[4].size(3) == 3 && t[3].numel() == batch &&
                    t[5].numel() == batch && t[6].sizes() == t[0].sizes(),
                "Conv verify graph shape contract");
    const auto *state_idx = static_cast<const int32_t *>(t[3].data_ptr());
    const auto *checkpoint_idx = static_cast<const int32_t *>(t[5].data_ptr());
    for (int64_t i = 0; i < batch; ++i) {
        TORCH_CHECK(state_idx[i] >= 0 && state_idx[i] < state_slots, "Conv verify state slot out of bounds");
        TORCH_CHECK(checkpoint_idx[i] >= 0 && checkpoint_idx[i] < checkpoint_slots,
                    "Conv verify checkpoint slot out of bounds");
        for (int64_t j = 0; j < i; ++j) {
            TORCH_CHECK(state_idx[i] != state_idx[j], "Duplicate conv verify state slot");
            TORCH_CHECK(checkpoint_idx[i] != checkpoint_idx[j], "Duplicate conv verify checkpoint slot");
        }
    }
    auto ptr = [&](int i) { return reinterpret_cast<uint16_t *>(t[i].data_ptr<at::BFloat16>()); };
    q4_verify_conv_execute(ptr(0), ptr(1), ptr(2), state_idx, ptr(4), checkpoint_idx, ptr(6), batch, steps, dim,
                           t[0].stride(0));
}
