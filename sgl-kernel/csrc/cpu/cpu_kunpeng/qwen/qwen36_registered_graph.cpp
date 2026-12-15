// Small operator adapters for the existing 0904 GraphOpRegistry ABI.
// Model layer order and graph memory planning remain in the common engine.
#include <ATen/ATen.h>
#include <kutacc.h>
#include <atomic>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>
#include "qwen36_graph_limits.h"

using ScalarArg = std::variant<bool, int64_t, double, std::string>;
extern "C" int qwen36_gdn_decode_with_workspace(const float *, const uint16_t *, const uint16_t *,
                                                const uint16_t *, const uint16_t *,
                                                const uint16_t *, const uint16_t *, float *,
                                                const int32_t *, uint16_t *, int64_t, int64_t,
                                                int64_t, int64_t, int64_t, int64_t, float *,
                                                int64_t);
extern "C" int qwen36_gdn_rmsnorm_gated_bf16_serial(const uint16_t *, const uint16_t *,
                                                    const uint16_t *, uint16_t *, int64_t, int64_t,
                                                    float);
static std::atomic<uint64_t> recurrence_calls{0}, norm_calls{0};
extern "C" int qwen36_gdn_causal_conv_bf16_row_major(const uint16_t *, uint16_t *, const uint16_t *,
                                                     const int32_t *, uint16_t *, int64_t, int64_t,
                                                     int64_t);
extern "C" int qwen36_gqa_decode_bf16_serial_with_workspace(const uint16_t *, const uint16_t *,
                                                            const uint16_t *, const int32_t *,
                                                            uint16_t *, float *, int64_t, int64_t,
                                                            int64_t, int64_t, float, float *,
                                                            int64_t);
extern "C" int qwen36_gqa_decode_bf16_parallel_with_workspace(const uint16_t *, const uint16_t *,
                                                              const uint16_t *, const int32_t *,
                                                              uint16_t *, float *, int64_t, int64_t,
                                                              int64_t, int64_t, float, float *,
                                                              int64_t);
extern "C" int qwen36_gqa_decode_dense_bf16_with_workspace(
    const uint16_t *, const uint16_t *, const uint16_t *, const int32_t *, uint16_t *, float *,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, float, float *, int64_t);
static std::atomic<uint64_t> conv_calls{0}, gqa_calls{0};
extern "C" int qwen36_attention_qkv_layout_bf16(const uint16_t *, uint16_t *, uint16_t *,
                                                uint16_t *, uint16_t *, int64_t, int64_t);
extern "C" int qwen36_attention_qknorm_rope_bf16(const uint16_t *, const uint16_t *,
                                                 const uint16_t *, const uint16_t *,
                                                 const uint16_t *, const int64_t *, uint16_t *,
                                                 uint16_t *, int64_t, int64_t, float, int64_t);
extern "C" int qwen36_attention_qknorm_rope_dense_bf16(
    const uint16_t *, const uint16_t *, const uint16_t *, const uint16_t *, const uint16_t *,
    const int64_t *, uint16_t *, uint16_t *, int64_t, int64_t, int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t, float, int64_t);

extern "C" int qwen36_attention_qknorm_mrope_bf16(
    const uint16_t *, const uint16_t *, const uint16_t *, const uint16_t *,
    const uint16_t *, const int64_t *, uint16_t *, uint16_t *, int64_t, int64_t,
    float, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);

static void check(const at::Tensor &t, at::ScalarType dtype) {
    TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == dtype && t.is_contiguous(),
                "Qwen registered op requires contiguous CPU tensors with exact dtype");
}
// Rowwise-dense but non-contiguous rows: the caller keeps a strided producer
// partition (token stride > row width) instead of repacking it.
static void check_rows(const at::Tensor &t, at::ScalarType dtype) {
    TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == dtype && t.dim() >= 1 &&
                    t.stride(-1) == 1 && (t.dim() < 3 || t.stride(1) == t.size(-1)),
                "Qwen registered op requires CPU tensors with dense rows");
}
static const uint16_t *bf(const at::Tensor &t) {
    return reinterpret_cast<const uint16_t *>(t.data_ptr());
}
static uint16_t *bf_out(at::Tensor &t) { return reinterpret_cast<uint16_t *>(t.data_ptr()); }

extern "C" void qwen_graph_qkv_dispatch(std::vector<at::Tensor> &t,
                                        const std::vector<ScalarArg> &s) {
    TORCH_CHECK(t.size() == 5 && s.empty(), "QKV graph ABI");
    for (const auto &x : t)
        check(x, at::kBFloat16);
    const auto rows = t[0].size(0);
    TORCH_CHECK(rows > 0 && t[0].sizes() == at::IntArrayRef({rows, 1536}) &&
                    t[1].sizes() == at::IntArrayRef({rows, 512}) && t[2].sizes() == t[1].sizes() &&
                    t[3].sizes() == at::IntArrayRef({rows, 256}) && t[4].sizes() == t[3].sizes(),
                "QKV graph shapes");
    auto rc = qwen36_attention_qkv_layout_bf16(bf(t[0]), bf_out(t[1]), bf_out(t[2]), bf_out(t[3]),
                                               bf_out(t[4]), rows, 2);
    TORCH_CHECK(rc == 0, "QKV graph kernel error ", rc);
}

extern "C" void qwen_graph_rope_dispatch(std::vector<at::Tensor> &t,
                                         const std::vector<ScalarArg> &s) {
    TORCH_CHECK(t.size() == 8 && (s.size() == 2 || s.size() == 6), "QKNorm RoPE graph ABI");
    for (int i : {0, 1, 2, 3, 4, 6, 7})
        check(t[i], at::kBFloat16);
    check(t[5], at::kLong);
    const auto rows = t[0].size(0);
    TORCH_CHECK(rows > 0 && t[0].sizes() == at::IntArrayRef({rows, 512}) &&
                    t[1].sizes() == at::IntArrayRef({rows, 256}) && t[2].numel() == 256 &&
                    t[3].numel() == 256 && t[4].dim() == 2 && t[4].size(1) == 64 &&
                    (t[5].numel() == rows || t[5].sizes() == at::IntArrayRef({3, rows})) &&
                    t[6].sizes() == t[0].sizes() && t[7].sizes() == t[1].sizes(),
                "QKNorm RoPE shapes");
    auto *pos = static_cast<const int64_t *>(t[5].data_ptr());
    const int64_t axes = t[5].numel() / rows;
    const auto section_t = s.size() == 6 ? std::get<int64_t>(s[2]) : 0;
    const auto section_h = s.size() == 6 ? std::get<int64_t>(s[3]) : 0;
    const auto section_w = s.size() == 6 ? std::get<int64_t>(s[4]) : 0;
    const auto interleaved = s.size() == 6 ? std::get<bool>(s[5]) : false;
    // Legacy text-only records carry repeated position axes and no sections.
    const int64_t effective_axes = axes == 3 && section_t + section_h + section_w == 32 ? 3 : 1;
    for (int64_t axis = 0; axis < axes; ++axis)
        for (int64_t row = 0; row < rows; ++row) {
            TORCH_CHECK(pos[axis * rows + row] >= 0 && pos[axis * rows + row] < t[4].size(0),
                        "RoPE position out of range");
            TORCH_CHECK(effective_axes == 3 || pos[axis * rows + row] == pos[row],
                        "Three-axis RoPE requires configured sections");
        }
    auto rc = qwen36_attention_qknorm_mrope_bf16(
        bf(t[0]), bf(t[1]), bf(t[2]), bf(t[3]), bf(t[4]), pos, bf_out(t[6]), bf_out(t[7]), rows,
        t[4].size(0), static_cast<float>(std::get<double>(s[0])), std::get<int64_t>(s[1]),
        effective_axes, section_t, section_h, section_w, interleaved);
    TORCH_CHECK(rc == 0, "QKNorm RoPE kernel error ", rc);
}

extern "C" void qwen_graph_qknorm_rope_dense_dispatch(std::vector<at::Tensor> &t,
                                                      const std::vector<ScalarArg> &s) {
    TORCH_CHECK(t.size() == 8 && s.size() == 6, "Dense QKNorm RoPE graph ABI");
    for (int i : {0, 1})
        TORCH_CHECK(t[i].device().is_cpu() && t[i].scalar_type() == at::kBFloat16 &&
                        t[i].dim() == 2 && t[i].stride(1) == 1,
                    "Dense QKNorm RoPE requires a 2D BF16 q/k view with unit head stride");
    for (int i : {2, 3, 4, 6, 7})
        check(t[i], at::kBFloat16);
    check(t[5], at::kLong);
    const auto rows = t[0].size(0);
    const auto query_heads = std::get<int64_t>(s[0]);
    const auto key_heads = std::get<int64_t>(s[1]);
    const auto head_dim = std::get<int64_t>(s[2]);
    const auto rotary_dim = std::get<int64_t>(s[3]);
    TORCH_CHECK(rows > 0 && t[0].dim() == 2 && t[1].dim() == 2 &&
                    t[0].size(1) == query_heads * head_dim &&
                    t[1].size(1) == key_heads * head_dim && t[5].numel() == rows &&
                    t[4].dim() == 2 && t[4].size(1) == rotary_dim &&
                    t[6].sizes() == t[0].sizes() && t[7].sizes() == t[1].sizes(),
                "Dense QKNorm RoPE shapes");
    auto *pos = static_cast<const int64_t *>(t[5].data_ptr());
    for (int64_t row = 0; row < rows; ++row)
        TORCH_CHECK(pos[row] >= 0 && pos[row] < t[4].size(0),
                    "Dense RoPE position out of range");
    auto rc = qwen36_attention_qknorm_rope_dense_bf16(
        bf(t[0]), bf(t[1]), bf(t[2]), bf(t[3]), bf(t[4]), pos, bf_out(t[6]), bf_out(t[7]),
        rows, t[4].size(0), t[0].stride(0), t[1].stride(0), query_heads, key_heads, head_dim,
        rotary_dim, static_cast<float>(std::get<double>(s[4])), std::get<int64_t>(s[5]));
    TORCH_CHECK(rc == 0, "Dense QKNorm RoPE kernel error ", rc);
}

extern "C" void qwen_graph_gdn_dispatch(std::vector<at::Tensor> &t,
                                        const std::vector<ScalarArg> &s) {
    // A, bias, q, k, v, a, b, persistent_state, dynamic_indices; output.
    TORCH_CHECK(t.size() == 11 && s.empty(), "GDN graph dispatch ABI mismatch");
    check(t[0], at::kFloat);
    check(t[7], at::kFloat);
    check(t[8], at::kInt);
    check(t[9], at::kFloat);
    TORCH_CHECK(t[9].dim() == 1, "GDN workspace must be 1D");
    for (int i : {1, 2, 3, 4, 5, 6, 10})
        check(t[i], at::kBFloat16);
    TORCH_CHECK(t[2].dim() == 3 && t[3].sizes() == t[2].sizes() && t[4].dim() == 3 &&
                    t[7].dim() == 4,
                "GDN graph tensor ranks/shapes mismatch");
    auto b = t[2].size(0), hq = t[2].size(1), dk = t[2].size(2);
    auto hv = t[4].size(1), dv = t[4].size(2), slots = t[7].size(0);
    TORCH_CHECK(b > 0 && b <= qwen_graph_limits::decode_tokens && hq > 0 && hv % hq == 0 && dk == 128 && dv == 128 &&
                    t[4].size(0) == b && t[0].numel() == hv && t[1].numel() == hv &&
                    t[5].numel() == b * hv && t[6].numel() == b * hv && t[7].size(1) == hv &&
                    t[7].size(2) == dk && t[7].size(3) == dv && t[8].numel() == b &&
                    t[10].sizes() == t[4].sizes() && t[9].numel() >= b * (2 * hq + 3 * dv),
                "GDN graph shape contract");
    const uintptr_t ws_begin = reinterpret_cast<uintptr_t>(t[9].data_ptr());
    const uintptr_t ws_end = ws_begin + t[9].numel() * t[9].element_size();
    for (size_t i = 0; i < t.size(); ++i)
        if (i != 9) {
            const uintptr_t begin = reinterpret_cast<uintptr_t>(t[i].data_ptr());
            const uintptr_t end = begin + t[i].numel() * t[i].element_size();
            TORCH_CHECK(ws_end <= begin || end <= ws_begin, "GDN workspace must not alias tensors");
        }
    const auto *idx = static_cast<const int32_t *>(t[8].data_ptr());
    for (int64_t i = 0; i < b; ++i) {
        TORCH_CHECK(idx[i] >= 0 && idx[i] < slots, "GDN graph state slot out of bounds");
        for (int64_t j = 0; j < i; ++j)
            TORCH_CHECK(idx[i] != idx[j], "Duplicate GDN request state slot");
    }
    int rc = qwen36_gdn_decode_with_workspace(
        static_cast<const float *>(t[0].data_ptr()), bf(t[1]), bf(t[2]), bf(t[3]), bf(t[4]),
        bf(t[5]), bf(t[6]), static_cast<float *>(t[7].data_ptr()), idx, bf_out(t[10]), slots, b, hq,
        hv, dk, dv, static_cast<float *>(t[9].data_ptr()), t[9].numel());
    TORCH_CHECK(rc == 0, "GDN graph native failure: ", rc);
    ++recurrence_calls;
}

extern "C" int qwen36_gdn_verify_with_workspace(
    const float *, const uint16_t *, const uint16_t *, const uint16_t *, const uint16_t *,
    const uint16_t *, const uint16_t *, const float *, const int32_t *, float *, const int32_t *,
    uint16_t *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t, int64_t, float *, int64_t);

extern "C" void qwen_graph_gdn_verify_dispatch(std::vector<at::Tensor> &t,
                                               const std::vector<ScalarArg> &s) {
    // A, bias, q, k, v, a, b, persistent_state, state_indices,
    // checkpoints, checkpoint_indices, workspace; output.
    TORCH_CHECK(t.size() == 13 && s.empty(), "GDN verify graph dispatch ABI mismatch");
    check(t[0], at::kFloat);
    check(t[7], at::kFloat);
    check(t[8], at::kInt);
    check(t[9], at::kFloat);
    check(t[10], at::kInt);
    check(t[11], at::kFloat);
    TORCH_CHECK(t[11].dim() == 1, "GDN verify workspace must be 1D");
    // a/b keep the strided projection partition; q/k/v keep the fused qkv row
    // slice. All four are rowwise dense, so no repack is required.
    check(t[1], at::kBFloat16);
    for (int i : {2, 3, 4, 5, 6})
        check_rows(t[i], at::kBFloat16);
    check(t[12], at::kBFloat16);
    TORCH_CHECK(t[2].dim() == 3 && t[3].sizes() == t[2].sizes() && t[4].dim() == 3 &&
                    t[5].dim() == 2 && t[6].sizes() == t[5].sizes() && t[7].dim() == 4 &&
                    t[9].dim() == 5,
                "GDN verify graph ranks/shapes mismatch");
    const auto tokens = t[2].size(0), hq = t[2].size(1), dk = t[2].size(2);
    const auto hv = t[4].size(1), dv = t[4].size(2), steps = t[9].size(1);
    const auto state_slots = t[7].size(0), checkpoint_slots = t[9].size(0);
    TORCH_CHECK(steps > 0 && tokens > 0 && tokens % steps == 0, "GDN verify token/step layout");
    const auto batch = tokens / steps;
    TORCH_CHECK(batch > 0 && batch <= qwen_graph_limits::decode_tokens && hq > 0 && hv % hq == 0 &&
                    t[4].size(0) == tokens && t[5].size(0) == tokens && t[5].size(1) == hv &&
                    t[6].size(1) == hv && t[0].numel() == hv && t[1].numel() == hv &&
                    t[7].size(1) == hv && t[7].size(2) == dk && t[7].size(3) == dv &&
                    t[9].size(2) == hv &&
                    t[9].size(3) == dk && t[9].size(4) == dv && t[8].numel() == batch &&
                    t[10].numel() == batch && t[12].sizes() == t[4].sizes() &&
                    t[11].numel() >= batch * (2 * hq + 3 * dv),
                "GDN verify graph shape contract");
    const uintptr_t ws_begin = reinterpret_cast<uintptr_t>(t[11].data_ptr());
    const uintptr_t ws_end = ws_begin + t[11].numel() * t[11].element_size();
    for (size_t i = 0; i < t.size(); ++i)
        if (i != 11) {
            const uintptr_t begin = reinterpret_cast<uintptr_t>(t[i].data_ptr());
            const uintptr_t end = begin + t[i].numel() * t[i].element_size();
            TORCH_CHECK(ws_end <= begin || end <= ws_begin,
                        "GDN verify workspace must not alias tensors");
        }
    const auto *state_idx = static_cast<const int32_t *>(t[8].data_ptr());
    const auto *checkpoint_idx = static_cast<const int32_t *>(t[10].data_ptr());
    for (int64_t i = 0; i < batch; ++i) {
        TORCH_CHECK(state_idx[i] >= 0 && state_idx[i] < state_slots,
                    "GDN verify state slot out of bounds");
        TORCH_CHECK(checkpoint_idx[i] >= 0 && checkpoint_idx[i] < checkpoint_slots,
                    "GDN verify checkpoint slot out of bounds");
        for (int64_t j = 0; j < i; ++j) {
            TORCH_CHECK(state_idx[i] != state_idx[j], "Duplicate GDN verify state slot");
            TORCH_CHECK(checkpoint_idx[i] != checkpoint_idx[j],
                        "Duplicate GDN verify checkpoint slot");
        }
    }
    int rc = qwen36_gdn_verify_with_workspace(
        static_cast<const float *>(t[0].data_ptr()), bf(t[1]), bf(t[2]), bf(t[3]), bf(t[4]),
        bf(t[5]), bf(t[6]), static_cast<const float *>(t[7].data_ptr()), state_idx,
        static_cast<float *>(t[9].data_ptr()), checkpoint_idx, bf_out(t[12]), state_slots,
        checkpoint_slots, batch, steps, hq, hv, dk, dv, t[2].stride(0), t[3].stride(0),
        t[4].stride(0), t[5].stride(0), t[6].stride(0),
        static_cast<float *>(t[11].data_ptr()), t[11].numel());
    TORCH_CHECK(rc == 0, "GDN verify graph native failure: ", rc);
}

extern "C" void qwen_graph_norm_dispatch(std::vector<at::Tensor> &t,
                                         const std::vector<ScalarArg> &s) {
    TORCH_CHECK(t.size() == 4 && s.size() == 1, "Norm graph dispatch ABI mismatch");
    for (const auto &x : t)
        check(x, at::kBFloat16);
    TORCH_CHECK(t[0].dim() == 2 && t[0].size(1) == 128 && t[0].size(0) > 0 &&
                    t[0].size(0) <= qwen_graph_limits::gated_norm_rows && t[1].dim() == 1 &&
                    t[1].numel() == 128 && t[2].sizes() == t[0].sizes() &&
                    t[3].sizes() == t[0].sizes(),
                "Norm graph shape contract");
    int rc = qwen36_gdn_rmsnorm_gated_bf16_serial(bf(t[0]), bf(t[1]), bf(t[2]), bf_out(t[3]),
                                                  t[0].size(0), t[0].size(1),
                                                  static_cast<float>(std::get<double>(s[0])));
    TORCH_CHECK(rc == 0, "Norm graph native failure: ", rc);
    ++norm_calls;
}

extern "C" uint64_t qwen_graph_gdn_calls() { return recurrence_calls.load(); }
extern "C" uint64_t qwen_graph_norm_calls() { return norm_calls.load(); }

extern "C" void qwen_graph_conv_dispatch(std::vector<at::Tensor> &t,
                                         const std::vector<ScalarArg> &s) {
    // input, persistent conv state, weights, dynamic slots; output.
    TORCH_CHECK(t.size() == 5 && s.empty(), "Conv graph dispatch ABI mismatch");
    for (int i : {0, 1, 2, 4})
        check(t[i], at::kBFloat16);
    check(t[3], at::kInt);
    TORCH_CHECK(t[0].dim() == 2 && t[1].dim() == 3 && t[2].dim() == 2, "Conv graph ranks");
    auto b = t[0].size(0), dim = t[0].size(1), slots = t[1].size(0);
    TORCH_CHECK(b > 0 && b <= qwen_graph_limits::decode_tokens && t[1].size(1) == dim && t[1].size(2) == 3 &&
                    t[2].size(0) == dim && t[2].size(1) == 4 && t[3].numel() == b &&
                    t[4].sizes() == t[0].sizes(),
                "Conv graph shapes");
    const auto *idx = static_cast<const int32_t *>(t[3].data_ptr());
    for (int64_t i = 0; i < b; ++i) {
        TORCH_CHECK(idx[i] >= 0 && idx[i] < slots, "Conv graph slot out of bounds");
        for (int64_t j = 0; j < i; ++j)
            TORCH_CHECK(idx[i] != idx[j], "Duplicate conv slot");
    }
    int rc = qwen36_gdn_causal_conv_bf16_row_major(bf(t[0]), bf_out(t[1]), bf(t[2]), idx,
                                                   bf_out(t[4]), slots, b, dim);
    TORCH_CHECK(rc == 0, "Conv graph native failure: ", rc);
    ++conv_calls;
}

static int64_t integer_at(const at::Tensor &tensor, int64_t index) {
    return tensor.scalar_type() == at::kInt
               ? static_cast<const int32_t *>(tensor.data_ptr())[index]
               : static_cast<const int64_t *>(tensor.data_ptr())[index];
}

// Opt-in split-KV (flash-decoding) driver over libkunpeng_llm SME; see
// qwen36_gqa_splitkv.cpp.  Nonzero return = fall back to the legacy path.
extern "C" int qwen36_gqa_decode_splitkv_bf16(const uint16_t *, const uint16_t *,
                                              const uint16_t *, const int32_t *,
                                              const int32_t *, const int32_t *,
                                              uint16_t *, int64_t, int64_t,
                                              int64_t, int64_t, int64_t, float);

extern "C" void qwen_graph_gqa_dispatch(std::vector<at::Tensor> &t,
                                        const std::vector<ScalarArg> &s) {
    // q,K,V,request table,dynamic requests,dynamic lengths; output,scratch.
    TORCH_CHECK(t.size() == 8 && s.size() == 1, "GQA graph dispatch ABI mismatch");
    for (int i : {0, 1, 2, 6})
        check(t[i], at::kBFloat16);
    check(t[3], at::kInt);
    check(t[7], at::kFloat);
    for (int i : {4, 5}) {
        TORCH_CHECK(t[i].device().is_cpu() && t[i].is_contiguous() &&
                        (t[i].scalar_type() == at::kInt || t[i].scalar_type() == at::kLong),
                    "GQA graph dynamic metadata must be CPU int32/int64");
    }
    TORCH_CHECK(t[0].dim() == 3 && t[1].dim() == 3 && t[2].sizes() == t[1].sizes() &&
                    t[3].dim() == 2,
                "GQA graph ranks");
    auto batch = t[0].size(0), heads = t[0].size(1), dim = t[0].size(2),
         capacity = t[3].size(1), slots = t[1].size(0);
    const auto kv_heads = t[1].size(1);
    const bool dense = !(heads == 2 || heads == 6) || dim != 256 || kv_heads != 1;
    TORCH_CHECK(batch > 0 && batch <= qwen_graph_limits::decode_tokens && heads > 0 &&
                    dim > 0 && dim % 64 == 0 && kv_heads > 0 && heads % kv_heads == 0 &&
                    t[1].size(2) == dim && t[4].numel() == batch && t[5].numel() == batch &&
                    t[6].sizes() == t[0].sizes() && t[7].dim() == 1 &&
                    t[7].numel() >= heads * (capacity + dim),
                "GQA graph shapes");
    const uintptr_t scratch_begin = reinterpret_cast<uintptr_t>(t[7].data_ptr());
    const uintptr_t scratch_end = scratch_begin + t[7].numel() * t[7].element_size();
    for (size_t i = 0; i < t.size(); ++i)
        if (i != 7) {
            const uintptr_t begin = reinterpret_cast<uintptr_t>(t[i].data_ptr());
            const uintptr_t end = begin + t[i].numel() * t[i].element_size();
            TORCH_CHECK(scratch_end <= begin || end <= scratch_begin,
                        "GQA scratch must not alias tensors");
        }
    const auto *table = static_cast<const int32_t *>(t[3].data_ptr());
    for (int64_t row = 0; row < batch; ++row) {
        auto req = integer_at(t[4], row), len = integer_at(t[5], row);
        TORCH_CHECK(req >= 0 && req < t[3].size(0) && len > 0 && len <= capacity,
                    "GQA graph request/length out of bounds");
        const auto *indices = table + req * capacity;
        for (int64_t j = 0; j < len; ++j)
            TORCH_CHECK(indices[j] >= 0 && indices[j] < slots, "GQA graph KV slot out of bounds");
    }
    if (!dense) {
        // Opt-in split-KV route (SGLANG_KUNPENG_GQA_SPLITKV=1, checked
        // inside); nonzero return = disabled / library missing / misaligned
        // pages -> the per-row legacy loop below keeps reference numerics.
        int32_t req[qwen_graph_limits::decode_tokens];
        int32_t len[qwen_graph_limits::decode_tokens];
        for (int64_t row = 0; row < batch; ++row) {
            req[row] = (int32_t)integer_at(t[4], row);
            len[row] = (int32_t)integer_at(t[5], row);
        }
        if (qwen36_gqa_decode_splitkv_bf16(
                bf(t[0]), bf(t[1]), bf(t[2]), table, req, len,
                reinterpret_cast<uint16_t *>(t[6].data_ptr()), batch, heads,
                capacity, slots, t[3].size(0),
                (float)std::get<double>(s[0])) == 0) {
            ++gqa_calls;
            return;
        }
    }
    for (int64_t row = 0; row < batch; ++row) {
        const auto req_row = integer_at(t[4], row);
        const auto len_row = integer_at(t[5], row);
        const auto *indices = table + req_row * capacity;
        int rc;
        if (dense) {
            rc = qwen36_gqa_decode_dense_bf16_with_workspace(
                bf(t[0]) + row * heads * dim, bf(t[1]), bf(t[2]), indices,
                bf_out(t[6]) + row * heads * dim,
                static_cast<float *>(t[7].data_ptr()), len_row, slots, heads, kv_heads, dim,
                t[1].stride(0), static_cast<float>(std::get<double>(s[0])),
                static_cast<float *>(t[7].data_ptr()) + heads * capacity, heads * dim);
        } else {
            auto fn = len_row >= 384 ? qwen36_gqa_decode_bf16_parallel_with_workspace
                                     : qwen36_gqa_decode_bf16_serial_with_workspace;
            rc = fn(bf(t[0]) + row * heads * dim, bf(t[1]), bf(t[2]), indices,
                    bf_out(t[6]) + row * heads * dim,
                    static_cast<float *>(t[7].data_ptr()), len_row, slots, heads, dim,
                    static_cast<float>(std::get<double>(s[0])),
                    static_cast<float *>(t[7].data_ptr()) + heads * capacity, heads * dim);
        }
        TORCH_CHECK(rc == 0, "GQA graph native failure: ", rc);
    }
    ++gqa_calls;
}
extern "C" uint64_t qwen_graph_conv_calls() { return conv_calls.load(); }
extern "C" uint64_t qwen_graph_gqa_calls() { return gqa_calls.load(); }

extern "C" int qwen36_gdn_conv_verify_bf16_row_major(
    const uint16_t *, const uint16_t *, const uint16_t *, const int32_t *, uint16_t *,
    const int32_t *, uint16_t *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);

extern "C" void qwen_graph_conv_verify_dispatch(std::vector<at::Tensor> &t,
                                                const std::vector<ScalarArg> &s) {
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
    TORCH_CHECK(t[0].dim() == 2 && t[1].dim() == 3 && t[2].dim() == 2 && t[4].dim() == 4,
                "Conv verify graph ranks");
    const auto tokens = t[0].size(0), dim = t[0].size(1), steps = t[4].size(1);
    const auto state_slots = t[1].size(0), checkpoint_slots = t[4].size(0);
    TORCH_CHECK(tokens > 0 && steps > 0 && tokens % steps == 0, "Conv verify token/step layout");
    const auto batch = tokens / steps;
    TORCH_CHECK(batch > 0 && batch <= qwen_graph_limits::decode_tokens && t[1].size(1) == dim && t[1].size(2) == 3 &&
                    t[2].size(0) == dim && t[2].size(1) == 4 && t[4].size(2) == dim &&
                    t[4].size(3) == 3 && t[3].numel() == batch && t[5].numel() == batch &&
                    t[6].sizes() == t[0].sizes(),
                "Conv verify graph shape contract");
    const auto *state_idx = static_cast<const int32_t *>(t[3].data_ptr());
    const auto *checkpoint_idx = static_cast<const int32_t *>(t[5].data_ptr());
    for (int64_t i = 0; i < batch; ++i) {
        TORCH_CHECK(state_idx[i] >= 0 && state_idx[i] < state_slots,
                    "Conv verify state slot out of bounds");
        TORCH_CHECK(checkpoint_idx[i] >= 0 && checkpoint_idx[i] < checkpoint_slots,
                    "Conv verify checkpoint slot out of bounds");
        for (int64_t j = 0; j < i; ++j) {
            TORCH_CHECK(state_idx[i] != state_idx[j], "Duplicate conv verify state slot");
            TORCH_CHECK(checkpoint_idx[i] != checkpoint_idx[j],
                        "Duplicate conv verify checkpoint slot");
        }
    }
    // Unique slots were validated above. Requests are independent; keep each
    // request's four steps, arithmetic and checkpoint order in the raw kernel.
    // B=1 retains the original serial path without a thread-pool launch.
    if (batch == 1) {
        const int rc = qwen36_gdn_conv_verify_bf16_row_major(
            bf(t[0]), bf(t[1]), bf(t[2]), state_idx, bf_out(t[4]), checkpoint_idx, bf_out(t[6]),
            state_slots, checkpoint_slots, batch, steps, dim, t[0].stride(0));
        TORCH_CHECK(rc == 0, "Conv verify graph native failure: ", rc);
    } else {
        std::atomic<int> status{0};
        kutacc::parallel_for(0, batch, 1, [&](int64_t begin, int64_t end) {
            for (int64_t row = begin; row < end; ++row) {
                const int rc = qwen36_gdn_conv_verify_bf16_row_major(
                    bf(t[0]) + row * steps * t[0].stride(0), bf(t[1]), bf(t[2]),
                    state_idx + row, bf_out(t[4]), checkpoint_idx + row,
                    bf_out(t[6]) + row * steps * dim, state_slots, checkpoint_slots,
                    1, steps, dim, t[0].stride(0));
                if (rc != 0) status.store(rc, std::memory_order_relaxed);
            }
        });
        TORCH_CHECK(status.load(std::memory_order_relaxed) == 0,
                    "Conv verify request-parallel native failure");
    }
}

