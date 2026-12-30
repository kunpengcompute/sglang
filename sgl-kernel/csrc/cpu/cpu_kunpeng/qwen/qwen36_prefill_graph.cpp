// Record-only GraphOp adapters for segmented prefill using the existing math.
// No model sequence, allocator, executor, or numerical kernel is duplicated.
#include <ATen/ATen.h>
#include <algorithm>
#include <c10/util/SmallVector.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <kutacc.h>
#include <string>
#include <torch/library.h>
#include <unordered_set>
#include <variant>
#include <vector>

#include "qwen_tilelang_gdn_prefill.h"

using ScalarArg = std::variant<bool, int64_t, double, std::string>;
void qwen_conv_w4_segments(const uint16_t *input, const float *weight, uint16_t *state,
                           const bool *initial, const int32_t *qsl, const int64_t *slots,
                           uint16_t *output, int64_t sequences, int64_t channels, int64_t m,
                           int64_t sc, int64_t st);
extern "C" int qwen36_gdn_prefill_parallel_with_workspace(const uint16_t *, const uint16_t *,
                                                          const uint16_t *, const float *,
                                                          const float *, float *, const int32_t *,
                                                          uint16_t *, int64_t, int64_t, int64_t,
                                                          int64_t, int64_t, int64_t, int64_t,
                                                          float *, int64_t);
extern "C" int qwen36_gdn_prefill_with_workspace(const uint16_t *, const uint16_t *,
                                                 const uint16_t *, const float *, const float *,
                                                 float *, const int32_t *, uint16_t *, int64_t,
                                                 int64_t, int64_t, int64_t, int64_t, int64_t,
                                                 float *, int64_t);
extern "C" int qwen36_gdn_prefill_parallel_with_multi_track_workspace(
    const uint16_t *, const uint16_t *, const uint16_t *, const float *, const float *, float *,
    const int32_t *, uint16_t *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
    float *, const int32_t *, const int32_t *, float *, int64_t);
#include "qwen_prefill_kv_major.h"
void qwen_prefill_flash_shared_gather(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                      at::Tensor, at::Tensor, at::Tensor, int64_t, double);

void qwen_prefill_flash_shared_gather_indices_checked(at::Tensor,at::Tensor,at::Tensor,at::Tensor,
    at::Tensor,at::Tensor,at::Tensor,at::Tensor,int64_t,double);
namespace {
bool metadata_fast() {static const bool v=[] {const auto*p=std::getenv("SGLANG_KUNPENG_QWEN_PREFILL_META_FAST");return p && !std::strcmp(p,"1");}();return v;}
void check(const at::Tensor &t, at::ScalarType dtype) {
    TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == dtype && t.is_contiguous(),
                "Prefill graph requires contiguous CPU tensors of exact dtype");
}
int64_t integer(const at::Tensor &t, int64_t offset = 0) {
    TORCH_CHECK(t.device().is_cpu() && t.is_contiguous() && offset < t.numel(),
                "Prefill graph integer metadata");
    if (t.scalar_type() == at::kInt)
        return t.data_ptr<int32_t>()[offset];
    TORCH_CHECK(t.scalar_type() == at::kLong, "Prefill graph metadata must be int32/int64");
    return t.data_ptr<int64_t>()[offset];
}
void no_overlap(const at::Tensor &a, const at::Tensor &b) {
    const auto x = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto y = reinterpret_cast<uintptr_t>(b.data_ptr());
    TORCH_CHECK(x + a.nbytes() <= y || y + b.nbytes() <= x,
                "Prefill graph mutated buffers must not overlap inputs or each other");
}
void isolated(std::vector<at::Tensor> &t, std::initializer_list<int> writes) {
    for (int i : writes)
        for (size_t j = 0; j < t.size(); ++j)
            if (j != static_cast<size_t>(i))
                no_overlap(t[i], t[j]);
}
int64_t validate_cu(const at::Tensor &qsl, int64_t m) {
    check(qsl, at::kInt);
    TORCH_CHECK(m > 0 && qsl.dim() == 1 && qsl.numel() >= 2,
                "GDN extend live token/sequence metadata");
    const auto sequences = qsl.numel() - 1;
    TORCH_CHECK(integer(qsl, 0) == 0 && integer(qsl, sequences) == m,
                "GDN extend requires complete live token coverage");
    for (int64_t seq = 0; seq < sequences; ++seq)
        TORCH_CHECK(integer(qsl, seq) >= 0 && integer(qsl, seq) <= integer(qsl, seq + 1) &&
                        integer(qsl, seq + 1) <= m,
                    "GDN extend invalid interval");
    return sequences;
}
void validate_extend_metadata(const at::Tensor &qsl, const at::Tensor &indices, int64_t slots) {
    check(qsl, at::kInt);
    TORCH_CHECK(qsl.dim() == 1 && qsl.numel() >= 2, "GDN extend live token/sequence metadata");
    const auto live = integer(qsl, qsl.numel() - 1);
    const auto sequences = validate_cu(qsl, live);
    TORCH_CHECK(slots > 0 && indices.device().is_cpu() && indices.is_contiguous() &&
                    (indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong) &&
                    indices.dim() == 1 && indices.numel() == sequences,
                "GDN extend global slot metadata");
    for (int64_t seq = 0; seq < sequences; ++seq) {
        const auto slot = integer(indices, seq);
        TORCH_CHECK(slot > 0 && slot < slots, "GDN extend slot out of range or padded dummy");
        for (int64_t before = 0; before < seq; ++before)
            TORCH_CHECK(slot != integer(indices, before), "GDN extend duplicate slots");
    }
}

void conv(std::vector<at::Tensor> &t, bool metadata_validated = false) {
    TORCH_CHECK(t.size() == 7, "Segmented conv prefill graph ABI");
    check(t[1], at::kFloat);
    check(t[2], at::kBFloat16);
    check(t[3], at::kBool);
    check(t[6], at::kBFloat16);
    TORCH_CHECK(t[0].device().is_cpu() && t[0].scalar_type() == at::kBFloat16 &&
                    t[0].dim() == 2 && (t[0].is_contiguous() ||
                    (t[0].stride(0) == 1 && t[0].stride(1) == t[0].size(0))),
                "Segmented conv requires dense or transposed input");
    const int64_t channels = t[0].size(0), m = t[0].size(1);
    TORCH_CHECK(channels > 0 && m > 0 && m <= 4096 &&
                    t[1].sizes() == at::IntArrayRef({channels, 4}) && t[2].dim() == 3 &&
                    t[2].size(1) == channels && t[2].size(2) == 3 &&
                    t[6].sizes() == t[0].sizes(), "Segmented conv shapes");
    if (!metadata_validated)
        validate_extend_metadata(t[5], t[4], t[2].size(0));
    const auto sequences = t[5].numel() - 1;
    TORCH_CHECK(sequences > 0 && sequences <= m && t[3].dim() == 1 &&
                t[3].numel() == sequences && integer(t[5], sequences) <= m,
                "Segmented conv sequence bounds");
    c10::SmallVector<int64_t, 8> slots;
    for (int64_t i = 0; i < sequences; ++i) {
        TORCH_CHECK(integer(t[5], i+1) > integer(t[5], i), "Empty conv segment");
        slots.push_back(integer(t[4], i));
    }
    isolated(t, {2, 6});
    qwen_conv_w4_segments(static_cast<const uint16_t *>(t[0].data_ptr()), t[1].data_ptr<float>(),
        static_cast<uint16_t *>(t[2].data_ptr()), t[3].data_ptr<bool>(), t[5].data_ptr<int32_t>(),
        slots.data(), static_cast<uint16_t *>(t[6].data_ptr()), sequences, channels, m,
        t[0].stride(0), t[0].stride(1));
}

int64_t attention_segments(const at::Tensor &table, const at::Tensor &req,
                           const at::Tensor &seq, const at::Tensor &prefix,
                           const at::Tensor &count, const at::Tensor &start,
                           int64_t m, int64_t slots, int64_t capacity,
                           bool check_indices = true) {
    check(table, at::kInt);
    TORCH_CHECK(table.dim() == 2 && m > 0 && m <= 4096 && slots > 0 && capacity > 0 &&
                    capacity % 1024 == 0 && req.dim() == 1 && req.numel() > 0 &&
                    req.numel() <= m, "Shared prefill segmented metadata shapes");
    const auto batches = req.numel();
    for (const auto &meta : {req, seq, prefix, count, start}) {
        TORCH_CHECK(meta.dim() == 1 && meta.numel() == batches,
                    "Shared prefill requires one metadata element per request");
        (void)integer(meta);
    }
    int64_t covered = 0;
    std::unordered_set<int64_t> requests;
    for (int64_t batch = 0; batch < batches; ++batch) {
        const auto r = integer(req, batch), length = integer(seq, batch);
        const auto p = integer(prefix, batch), n = integer(count, batch);
        TORCH_CHECK(r >= 0 && r < table.size(0) && requests.insert(r).second &&
                        p >= 0 && p <= table.size(1) && n > 0 && n <= m - covered &&
                        length == p + n && length <= table.size(1) && length <= capacity &&
                        integer(start, batch) == covered,
                    "Shared prefill invalid request/length/partition metadata");
        if (check_indices) {
            const auto *indices = table.data_ptr<int32_t>() + r * table.size(1);
            for (int64_t row = 0; row < length; ++row)
                TORCH_CHECK(indices[row] >= 0 && indices[row] < slots,
                            "Shared prefill KV index out of range");
        }
        covered += n;
    }
    TORCH_CHECK(covered <= m, "Shared prefill segments overflow the token count");
    TORCH_CHECK(m - covered <= 4096, "Shared prefill padding tail is unbounded");
    return batches;
}

void validate_prefill_kv(std::vector<at::Tensor> &t, int64_t m, int64_t slots,
                         int64_t capacity, bool write_cache) {
    TORCH_CHECK(t.size() == 7, "Prefill KV validation graph ABI");
    // With stores, validate historical slots in the conflict scan below.
    // Each tail entry must equal an already bounds-checked output slot.
    const auto batches = attention_segments(t[0], t[1], t[2], t[3], t[4], t[5],
                                            m, slots, capacity, !write_cache);
    TORCH_CHECK(t[6].dim() == 1 && t[6].numel() == m, "Prefill KV output locations");
    (void)integer(t[6]);
    if (!write_cache) return;
    // Only the live prefix is stored; the padding tail carries the -1 skip
    // sentinel that set_kv_buffer_kunpeng never writes.
    //
    // The readers are hoisted out of the row loops: this check runs for every
    // layer of a captured graph, and integer() would re-validate the tensor
    // (device, contiguity, dtype) on each of the ~live rows.
    const auto out_loc = t[6].data_ptr();
    const auto out_loc_i32 = t[6].scalar_type() == at::kInt;
    auto slot_at = [out_loc, out_loc_i32](int64_t row) -> int64_t {
        return out_loc_i32 ? static_cast<const int32_t *>(out_loc)[row]
                           : static_cast<const int64_t *>(out_loc)[row];
    };
    int64_t live = 0;
    for (int64_t batch = 0; batch < batches; ++batch)
        live += integer(t[4], batch);
    TORCH_CHECK(live <= m, "Prefill KV live coverage exceeds the token count");
    const int64_t base = slot_at(0);
    bool contiguous = metadata_fast() && base >= 0 && live <= slots && base <= slots - live;
    if (contiguous)
        for (int64_t row = 1; row < live; ++row)
            if (slot_at(row) != base + row) { contiguous = false; break; }
    std::unordered_set<int64_t> written;
    if (!contiguous) written.reserve(live);
    if (!contiguous) for (int64_t row = 0; row < live; ++row) {
        const auto slot = slot_at(row);
        TORCH_CHECK(slot >= 0 && slot < slots && written.insert(slot).second,
                    "Prefill KV writes require unique valid output locations");
    }
    for (int64_t batch = 0; batch < batches; ++batch) {
        const auto req = integer(t[1], batch), prefix = integer(t[3], batch);
        const auto count = integer(t[4], batch), start = integer(t[5], batch);
        const auto *indices = t[0].data_ptr<int32_t>() + req * t[0].size(1);
        for (int64_t row = 0; row < prefix; ++row) {
            const int64_t slot = indices[row];
            TORCH_CHECK(slot >= 0 && slot < slots, "Shared prefill KV index out of range");
            TORCH_CHECK(contiguous ? (slot < base || slot >= base + live) : !written.count(slot),
                        "Prefill KV write would overwrite a request's live prefix");
        }
        for (int64_t row = 0; row < count; ++row)
            TORCH_CHECK(indices[prefix + row] == slot_at(start + row),
                        "Prefill KV output locations disagree with request table");
    }
}

void gdn(std::vector<at::Tensor> &t, int64_t grain) {
    TORCH_CHECK(t.size() == 9 && grain == 32, "GDN prefill graph ABI");
    for (int i : {0, 1, 2, 8})
        check(t[i], at::kBFloat16);
    for (int i : {3, 4, 5, 7})
        check(t[i], at::kFloat);
    check(t[6], at::kInt);
    TORCH_CHECK(t[0].dim() == 4 && t[0].size(0) == 1 && t[0].size(1) > 0 && t[0].size(1) <= 4096 &&
                    t[1].sizes() == t[0].sizes() && t[2].dim() == 4 && t[2].size(0) == 1 &&
                    t[2].size(1) == t[0].size(1) && t[8].sizes() == t[2].sizes(),
                "GDN prefill graph token shapes");
    const auto m = integer(t[6], t[6].numel() - 1);
    TORCH_CHECK(m > 0 && m <= t[0].size(1), "GDN prefill live tokens exceed the row count");
    const auto hk = t[0].size(2), dk = t[0].size(3);
    const auto hv = t[2].size(2), dv = t[2].size(3);
    const auto sequences = validate_cu(t[6], m);
    const auto required =
        (m <= 32 ? 2 * hk + 3 * dv
                 : 2 * m * hk + sequences * hv * ((dv + grain - 1) / grain) * 3 * grain);
    TORCH_CHECK(hk == 1 && (hv == 2 || hv == 3) && dk == 128 && dv == 128 &&
                    t[3].numel() == t[0].size(1) * hv && t[4].numel() == t[3].numel() &&
                    t[5].sizes() == at::IntArrayRef({sequences, hv, dk, dv}) && t[7].dim() == 1 &&
                    t[7].numel() >= required,
                "GDN prefill graph state/metadata/workspace shapes");
    isolated(t, {5, 7, 8});
    if (m <= 32) {
        const auto rc = qwen36_gdn_prefill_with_workspace(
            reinterpret_cast<const uint16_t *>(t[0].data_ptr()),
            reinterpret_cast<const uint16_t *>(t[1].data_ptr()),
            reinterpret_cast<const uint16_t *>(t[2].data_ptr()), t[3].data_ptr<float>(),
            t[4].data_ptr<float>(), t[5].data_ptr<float>(), t[6].data_ptr<int32_t>(),
            reinterpret_cast<uint16_t *>(t[8].data_ptr()), sequences, m, hk, hv, dk, dv,
            t[7].data_ptr<float>(), t[7].numel());
        TORCH_CHECK(rc == 0, "GDN serial prefill graph kernel error ", rc);
    } else {
        const auto rc = qwen36_gdn_prefill_parallel_with_workspace(
            reinterpret_cast<const uint16_t *>(t[0].data_ptr()),
            reinterpret_cast<const uint16_t *>(t[1].data_ptr()),
            reinterpret_cast<const uint16_t *>(t[2].data_ptr()), t[3].data_ptr<float>(),
            t[4].data_ptr<float>(), t[5].data_ptr<float>(), t[6].data_ptr<int32_t>(),
            reinterpret_cast<uint16_t *>(t[8].data_ptr()), sequences, m, hk, hv, dk, dv, grain,
            t[7].data_ptr<float>(), t[7].numel());
        TORCH_CHECK(rc == 0, "GDN prefill graph kernel error ", rc);
    }
    // Padding tail: the kernels only produce the live rows; zero the rest so
    // uninitialized pool bytes (possibly NaN/Inf) never reach the residual
    // stream and the finiteness-checked rmsnorm/quant kernels downstream.
    // The boundary is recomputed from qsl on every execution, like the
    // shared() tail.
    if (m < t[8].size(1))
        std::memset(static_cast<uint16_t *>(t[8].data_ptr()) + m * hv * dv, 0,
                    (t[8].size(1) - m) * hv * dv * sizeof(uint16_t));
}
void gdn_multi_checkpoint(std::vector<at::Tensor> &t, int64_t grain) {
    // Replay hands over inputs first and the fresh output last, so the output
    // must sit at the end of the ABI rather than next to q/k/v.
    TORCH_CHECK((t.size() == 16 ||
                 t.size() == 16 + QWEN_TL_GDN_PREFILL_SCRATCH_COUNT) &&
                    grain == 32,
                "GDN multi-checkpoint prefill graph ABI");
    for (int i : {0, 1, 2, 8, 9, 15}) check(t[i], at::kBFloat16);
    for (int i : {3, 4, 5, 7, 12}) check(t[i], at::kFloat);
    for (int i : {6, 10, 11, 13, 14}) check(t[i], at::kInt);
    TORCH_CHECK(t[0].dim() == 4 && t[0].size(0) == 1 && t[0].size(1) > 0 &&
                    t[0].size(1) <= 4096 && t[1].sizes() == t[0].sizes() &&
                    t[2].dim() == 4 && t[2].size(0) == 1 && t[2].size(1) == t[0].size(1) &&
                    t[15].sizes() == t[2].sizes(),
                "GDN multi-checkpoint token shapes");
    // Power-of-2 bucket padding appends rows that belong to no segment: tensor
    // shapes use the padded row count, while the recurrence and the workspace
    // contract follow the live token count carried by qsl.
    const auto padded_tokens = t[0].size(1), hk = t[0].size(2), dk = t[0].size(3);
    const auto hv = t[2].size(2), dv = t[2].size(3);
    const auto m = integer(t[6], t[6].numel() - 1);
    TORCH_CHECK(m > 0 && m <= padded_tokens,
                "GDN multi-checkpoint live tokens exceed the row count");
    const auto sequences = validate_cu(t[6], m);
    // Tracking always runs the parallel recurrence, so its workspace layout
    // applies to short prefills as well.
    const auto required =
        2 * m * hk + sequences * hv * ((dv + grain - 1) / grain) * 3 * grain;
    TORCH_CHECK(hk == 1 && (hv == 2 || hv == 3) && dk == 128 && dv == 128 &&
                    t[3].numel() == padded_tokens * hv &&
                    t[4].numel() == padded_tokens * hv &&
                    t[5].sizes() == at::IntArrayRef({sequences, hv, dk, dv}) && t[7].dim() == 1 &&
                    t[7].numel() >= required,
                "GDN multi-checkpoint state/metadata/workspace shapes");
    TORCH_CHECK(t[8].dim() == 2 && t[8].size(0) == padded_tokens && t[8].size(1) > 0 &&
                    t[9].dim() == 3 && t[9].size(0) > 0 && t[9].size(1) == t[8].size(1),
                "GDN multi-checkpoint conv snapshot shapes");
    const auto width = t[9].size(2);
    const auto rows = t[10].numel();
    TORCH_CHECK(width > 0 && width <= 4096 && rows > 0 && t[11].numel() == rows &&
                    t[14].numel() == rows &&
                    t[12].sizes() == at::IntArrayRef({rows, hv, dk, dv}) &&
                    t[13].numel() == sequences + 1 && integer(t[13], 0) == 0 &&
                    integer(t[13], sequences) <= rows,
                "GDN multi-checkpoint tracking shapes");
    for (int64_t seq = 0; seq < sequences; ++seq)
        TORCH_CHECK(integer(t[13], seq) <= integer(t[13], seq + 1),
                    "GDN multi-checkpoint track offsets");
    for (int64_t row = 0; row < rows; ++row) {
        const auto start = integer(t[11], row);
        TORCH_CHECK(integer(t[10], row) >= 0 && integer(t[10], row) < t[9].size(0),
                    "GDN multi-checkpoint conv snapshot slot");
        // Negative starts mark static-shape padding rows, which never capture.
        if (start < 0)
            continue;
        TORCH_CHECK(start + width <= m, "GDN multi-checkpoint conv snapshot window");
    }
    isolated(t, {5, 7, 9, 12, 15});
    const auto channels = t[8].size(1);
    const auto *src = static_cast<const uint16_t *>(t[8].data_ptr());
    auto *dst = static_cast<uint16_t *>(t[9].data_ptr());
    for (int64_t row = 0; row < rows; ++row) {
        const auto start = integer(t[11], row);
        if (start < 0) continue;
        auto *snapshot = dst + integer(t[10], row) * channels * width;
        for (int64_t c = 0; c < channels; ++c)
            for (int64_t j = 0; j < width; ++j)
                snapshot[c * width + j] = src[(start+j)*channels+c];
    }
    bool tilelang_done = false;
    if (t.size() == 16 + QWEN_TL_GDN_PREFILL_SCRATCH_COUNT) {
        tilelang_done = qwen_tilelang_gdn_prefill_multi_track_run(
            t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[15],
            t[12], t[13], t[14], t.data() + 16,
            QWEN_TL_GDN_PREFILL_SCRATCH_COUNT);
    }
    if (!tilelang_done) {
        const auto rc = qwen36_gdn_prefill_parallel_with_multi_track_workspace(
            reinterpret_cast<const uint16_t *>(t[0].data_ptr()),
            reinterpret_cast<const uint16_t *>(t[1].data_ptr()),
            reinterpret_cast<const uint16_t *>(t[2].data_ptr()), t[3].data_ptr<float>(),
            t[4].data_ptr<float>(), t[5].data_ptr<float>(), t[6].data_ptr<int32_t>(),
            reinterpret_cast<uint16_t *>(t[15].data_ptr()), sequences, m, hk, hv, dk, dv,
            grain, t[12].data_ptr<float>(), t[13].data_ptr<int32_t>(),
            t[14].data_ptr<int32_t>(), t[7].data_ptr<float>(), t[7].numel());
        TORCH_CHECK(rc == 0, "GDN multi-checkpoint prefill graph kernel error ", rc);
    }
    // Padding tail: the kernel only produces the live rows; zero the rest so
    // uninitialized pool bytes (possibly NaN/Inf) never reach the residual
    // stream and the finiteness-checked rmsnorm/quant kernels downstream.
    // The boundary is recomputed from qsl on every execution, like gdn().
    if (m < t[15].size(1))
        std::memset(static_cast<uint16_t *>(t[15].data_ptr()) + m * hv * dv, 0,
                    (t[15].size(1) - m) * hv * dv * sizeof(uint16_t));
    // A target equal to the request's extend length snapshots the state after
    // its last token, which the recurrence has just produced in place.
    float *track = t[12].data_ptr<float>();
    const float *final_state = t[5].data_ptr<float>();
    const int64_t head = hv * dk * dv;
    for (int64_t seq = 0; seq < sequences; ++seq) {
        const auto length = integer(t[6], seq + 1) - integer(t[6], seq);
        for (int64_t row = integer(t[13], seq); row < integer(t[13], seq + 1); ++row) {
            if (integer(t[14], row) != length)
                continue;
            std::memcpy(track + row * head, final_state + seq * head,
                        static_cast<size_t>(head) * sizeof(float));
        }
    }
}
void shared(std::vector<at::Tensor> &t, double scale, bool metadata_validated = false) {
    TORCH_CHECK(t.size() == 15, "Shared prefill graph ABI");
    for (int i : {0, 1, 2, 9, 10, 11, 12, 13})
        check(t[i], at::kBFloat16);
    check(t[3], at::kInt);
    check(t[14], at::kByte);
    TORCH_CHECK(t[0].dim() == 3 && t[0].size(1) > 0 && t[0].size(2) > 0 &&
                    t[0].size(2) % 64 == 0 && t[0].size(0) > 0 &&
                    t[0].size(0) <= 4096 && t[9].sizes() == t[0].sizes(),
                "Shared prefill query/output shape");
    const auto m = t[0].size(0), dim = t[0].size(2), heads = t[0].size(1);
    TORCH_CHECK(t[1].dim() == 3 && t[1].size(1) > 0 && t[1].size(2) == dim &&
                    t[2].sizes() == t[1].sizes(),
                "Shared prefill KV shape");
    const auto kv_heads = t[1].size(1);
    TORCH_CHECK(heads % kv_heads == 0, "Shared prefill GQA grouping");
    TORCH_CHECK(t[11].dim() == 3 && t[11].size(1) == heads && t[11].size(2) == dim &&
                    t[12].sizes() == t[11].sizes(),
                "Shared prefill packed buffers");
    const auto capacity = t[11].size(0);
    const auto threads = kutacc::get_thread_num();
    const auto blocks = kutacc::get_flash_attention_block();
    const auto br = std::get<0>(blocks), bc = std::get<1>(blocks);
    auto scratch_bytes = qwen_prefill_flash_scratch_bytes(threads, br, bc, dim);
    scratch_bytes = std::max(scratch_bytes, qwen_prefill_kv_major_workspace(4096, heads, dim));
    TORCH_CHECK(threads == 32 && br > 0 && bc > 0 && std::isfinite(scale) && scale > 0,
                "Shared prefill kernel configuration");
    TORCH_CHECK(capacity > 0 && capacity % 1024 == 0 && t[14].dim() == 1 &&
                    t[14].numel() >= scratch_bytes && t[10].dim() == 3 && t[10].size(0) >= m + br &&
                    t[10].size(1) == heads && t[10].size(2) == dim &&
                    t[13].sizes() == t[10].sizes(),
                "Shared prefill capacity");
    // Only the Qwen graph composition that checked these exact live tensors
    // before its KV stores may reuse that validation. Public eager entries
    // take the default checked path; never cache validation across batches.
    const auto batches = metadata_validated ? t[4].numel() :
        attention_segments(t[3], t[4], t[5], t[6], t[7], t[8], m, t[1].size(0), capacity);
    isolated(t, {9, 10, 11, 12, 13, 14});
    int64_t covered = 0;
    for (int64_t batch = 0; batch < batches; ++batch) {
        const auto req = integer(t[4], batch), length = integer(t[5], batch);
        const auto count = integer(t[7], batch), start = integer(t[8], batch);
        auto gather = metadata_fast() ? qwen_prefill_flash_shared_gather_indices_checked
                                      : qwen_prefill_flash_shared_gather;
        gather(t[0].narrow(0, start, count), t[1], t[2],
               t[3].select(0, req).narrow(0, 0, length),
               t[9].narrow(0, start, count), t[11], t[12], t[14], count, scale);
        covered += count;
    }
    // Only the live prefix [0, covered) was produced by the segments; zero
    // the padding tail so stale graph-pool bytes never leak downstream. The
    // boundary is recomputed from the live metadata on every execution, so a
    // captured graph replays correctly for any live count in its bucket (a
    // Python-side slice here would freeze the capture batch's boundary).
    if (covered < m)
        std::memset(static_cast<uint16_t *>(t[9].data_ptr()) + covered * heads * dim, 0,
                    (m - covered) * heads * dim * sizeof(uint16_t));
}
} // namespace

extern "C" void qwen_graph_validate_extend_metadata_dispatch(std::vector<at::Tensor> &t,
                                                             const std::vector<ScalarArg> &s) {
    TORCH_CHECK(t.size() == 2 && s.size() == 1, "GDN extend validation graph ABI");
    validate_extend_metadata(t[0], t[1], std::get<int64_t>(s[0]));
}
extern "C" void qwen_graph_gdn_prefill_dispatch(std::vector<at::Tensor> &t,
                                                const std::vector<ScalarArg> &s) {
    TORCH_CHECK(s.size() == 1, "GDN prefill graph scalar ABI");
    gdn(t, std::get<int64_t>(s[0]));
}
extern "C" void qwen_graph_gdn_prefill_multi_checkpoint_dispatch(
    std::vector<at::Tensor> &t, const std::vector<ScalarArg> &s) {
    TORCH_CHECK(s.size() == 1, "GDN multi-checkpoint prefill graph scalar ABI");
    gdn_multi_checkpoint(t, std::get<int64_t>(s[0]));
}
extern "C" void qwen_graph_prefill_shared_dispatch(std::vector<at::Tensor> &t,
                                                   const std::vector<ScalarArg> &s) {
    TORCH_CHECK(s.size() == 1 || (s.size() == 2 && std::holds_alternative<bool>(s[1])),
                "Shared prefill graph scalar ABI");
    shared(t, std::get<double>(s[0]), s.size() == 2 && std::get<bool>(s[1]));
}
extern "C" void qwen_graph_conv_prefill_dispatch(std::vector<at::Tensor> &t,
                                                const std::vector<ScalarArg> &s) {
    TORCH_CHECK(s.empty() || (s.size() == 1 && std::holds_alternative<bool>(s[0])),
                "Segmented conv prefill scalar ABI");
    conv(t, !s.empty() && std::get<bool>(s[0]));
}
extern "C" void qwen_graph_validate_prefill_kv_dispatch(std::vector<at::Tensor> &t,
                                                      const std::vector<ScalarArg> &s) {
    TORCH_CHECK(s.size() == 4, "Prefill KV validation scalar ABI");
    validate_prefill_kv(t, std::get<int64_t>(s[0]), std::get<int64_t>(s[1]),
                         std::get<int64_t>(s[2]), std::get<bool>(s[3]));
}
static at::Tensor eager_gdn(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor g, at::Tensor beta,
                            at::Tensor state, at::Tensor qsl, at::Tensor workspace, int64_t grain) {
    auto out = at::empty_like(v);
    std::vector<at::Tensor> t{q, k, v, g, beta, state, qsl, workspace, out};
    gdn(t, grain);
    return out;
}
static at::Tensor eager_gdn_multi_checkpoint(at::Tensor q, at::Tensor k, at::Tensor v,
                                             at::Tensor g, at::Tensor beta, at::Tensor state,
                                             at::Tensor qsl, at::Tensor workspace,
                                             at::Tensor mixed_qkv, at::Tensor conv,
                                             at::Tensor conv_dst, at::Tensor conv_start,
                                             at::Tensor track_states, at::Tensor track_offsets,
                                             at::Tensor track_tokens, int64_t grain) {
    auto out = at::empty_like(v);
    std::vector<at::Tensor> t{q,           k,             v,          g,     beta,
                              state,       qsl,           workspace,  mixed_qkv, conv,
                              conv_dst,    conv_start,    track_states, track_offsets,
                              track_tokens, out};
    gdn_multi_checkpoint(t, grain);
    return out;
}
static void eager_shared(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor table, at::Tensor req,
                         at::Tensor seq, at::Tensor prefix, at::Tensor count, at::Tensor start,
                         at::Tensor out, at::Tensor qb, at::Tensor pk, at::Tensor pv, at::Tensor ob,
                         at::Tensor scratch, double scale) {
    std::vector<at::Tensor> t{q,     k,   v,  table, req, seq, prefix, count,
                              start, out, qb, pk,    pv,  ob,  scratch};
    shared(t, scale);
}
static at::Tensor eager_conv(at::Tensor x, at::Tensor weight, at::Tensor state, at::Tensor initial,
                              at::Tensor indices, at::Tensor qsl) {
    auto out = at::empty(x.sizes(), x.options());
    std::vector<at::Tensor> t{x, weight, state, initial, indices, qsl, out};
    conv(t);
    return out;
}
static void eager_validate_kv(at::Tensor table, at::Tensor req, at::Tensor seq, at::Tensor prefix,
                               at::Tensor count, at::Tensor start, at::Tensor locations,
                               int64_t m, int64_t slots, int64_t capacity, bool write_cache) {
    std::vector<at::Tensor> t{table, req, seq, prefix, count, start, locations};
    validate_prefill_kv(t, m, slots, capacity, write_cache);
}
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("qwen_registered_conv_prefill(Tensor x, Tensor weight, Tensor(a!) state, Tensor initial, "
          "Tensor indices, Tensor qsl) -> Tensor", &eager_conv);
    m.def("qwen_registered_validate_prefill_kv(Tensor table, Tensor req, Tensor seq, Tensor prefix, "
          "Tensor count, Tensor start, Tensor locations, int tokens, int slots, int capacity, "
          "bool write_cache) -> ()", &eager_validate_kv);
    m.def("qwen_registered_validate_extend_metadata(Tensor qsl, Tensor indices, int slots) -> ()",
          &validate_extend_metadata);
    m.def("qwen_registered_gdn_prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
          "Tensor(a!) state, Tensor qsl, Tensor(b!) workspace, int grain) -> Tensor",
          &eager_gdn);
    m.def("qwen_registered_gdn_prefill_multi_checkpoint(Tensor q, Tensor k, Tensor v, Tensor g, "
          "Tensor beta, Tensor(a!) state, Tensor qsl, Tensor(b!) workspace, Tensor mixed_qkv, "
          "Tensor(c!) conv, Tensor conv_dst, Tensor conv_start, Tensor(d!) track_states, "
          "Tensor track_offsets, Tensor track_tokens, int grain) -> Tensor",
          &eager_gdn_multi_checkpoint);
    m.def("qwen_registered_prefill_shared(Tensor q, Tensor k, Tensor v, Tensor table, Tensor req, "
          "Tensor seq, Tensor prefix, Tensor count, Tensor start, Tensor(a!) out, Tensor(b!) qb, "
          "Tensor(c!) pk, Tensor(d!) pv, Tensor(e!) ob, Tensor(f!) scratch, float scale) -> ()",
          &eager_shared);
}
