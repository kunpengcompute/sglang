#include <cstring>
// GraphOpRegistry dispatch for the TileLang GDN prefill kernel.
//
// The kernel is compiled by TileLang at runtime (one .so per concrete shape)
// and its `extern "C" void call(uint8_t* ...)` entry is registered here from
// Python.  Replay therefore stays a pure C++ call: the common graph plans and
// owns every buffer, and this module only looks the kernel up by shape.
//
// The FLA chunked kernel consumes a per-sequence C=32 aligned token layout.
// The common graph buffers are laid out as flat live rows, so replay packs the
// padded inputs / padded qsl / token map on every execution and zeroes the
// output padding tail from the same live boundary.  The Python eager wrapper
// does the same pack.
#include <ATen/ATen.h>
#include "qwen_tilelang_gdn_prefill.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace {

using ScalarArg = std::variant<bool, int64_t, double, std::string>;
// tokens, sequences, q_heads, v_heads, key_dim, value_dim, grain
using ShapeKey = std::array<int64_t, 7>;
// Single FLA kernel:
// Qp, Kp, Vp, Gp, Betap, KcT, QcT, TINV, W, NBEG, ES, LAM, DBLK, BV,
// State, QSLp, OF, TOKMAP, O, Sync.
using TilelangCall = void (*)(uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                              uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                              uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                              uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *);
// Same single kernel plus TrackStates, TrackOffsets, TrackTokens at the end.
using TilelangTrackCall = void (*)(uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                                    uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                                    uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                                    uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                                    uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                                    uint8_t *, uint8_t *, uint8_t *);

struct ShapeKeyHash {
    std::size_t operator()(const ShapeKey &key) const {
        std::size_t hash = 1469598103934665603ull;
        for (int64_t value : key) {
            hash ^= static_cast<std::size_t>(value);
            hash *= 1099511628211ull;
        }
        return hash;
    }
};

std::mutex g_kernels_mutex;
std::unordered_map<ShapeKey, TilelangCall, ShapeKeyHash> g_kernels;
std::unordered_map<ShapeKey, TilelangTrackCall, ShapeKeyHash> g_multi_track_kernels;

constexpr int64_t kChunk = 32;

// Must match Python's tilelang_gdn_prefill._padded_capacity: the per-sequence
// tail padding can add up to chunk-1 zero rows for every sequence.
int64_t padded_capacity(int64_t rows, int64_t sequences) {
    return ((rows + (kChunk - 1) * sequences + kChunk - 1) / kChunk) * kChunk;
}

void check(const at::Tensor &t, at::ScalarType dtype) {
    TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == dtype && t.is_contiguous(),
                "TileLang GDN prefill requires contiguous CPU tensors with exact dtype");
}

void check_shape(const at::Tensor &t, at::IntArrayRef shape, at::ScalarType dtype) {
    check(t, dtype);
    TORCH_CHECK(t.sizes() == shape, "TileLang GDN prefill scratch tensor shape mismatch");
}

void validate_qsl(const at::Tensor &qsl, int64_t rows, int64_t sequences) {
    check(qsl, at::kInt);
    TORCH_CHECK(qsl.dim() == 1 && qsl.numel() == sequences + 1,
                "TileLang GDN prefill qsl shape");
    const auto *cu = static_cast<const int32_t *>(qsl.data_ptr());
    TORCH_CHECK(cu[0] == 0 && cu[sequences] <= rows,
                "TileLang GDN prefill live token coverage");
    for (int64_t seq = 0; seq < sequences; ++seq) {
        TORCH_CHECK(cu[seq] >= 0 && cu[seq] <= cu[seq + 1] && cu[seq + 1] <= rows,
                    "TileLang GDN prefill invalid segment interval");
    }
}

void pack_inputs(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                 const float *g, const float *beta, const int32_t *cu,
                 int64_t sequences, int64_t q_heads, int64_t v_heads,
                 int64_t key_dim, int64_t value_dim, int64_t capacity,
                 uint16_t *qp, uint16_t *kp, uint16_t *vp, float *gp,
                 float *betap, int32_t *qslp, int32_t *tokmap) {
    std::fill(tokmap, tokmap + capacity, -1);
    qslp[0] = 0;
    int64_t dst = 0;
    for (int64_t seq = 0; seq < sequences; ++seq) {
        const int64_t lo = cu[seq];
        const int64_t hi = cu[seq + 1];
        const int64_t seg = hi - lo;
        const int64_t padded = ((seg + kChunk - 1) / kChunk) * kChunk;
        if (seg > 0) {
            std::memcpy(qp + dst * q_heads * key_dim, q + lo * q_heads * key_dim,
                        static_cast<std::size_t>(seg) * q_heads * key_dim *
                            sizeof(uint16_t));
            std::memcpy(kp + dst * q_heads * key_dim, k + lo * q_heads * key_dim,
                        static_cast<std::size_t>(seg) * q_heads * key_dim *
                            sizeof(uint16_t));
            std::memcpy(vp + dst * v_heads * value_dim, v + lo * v_heads * value_dim,
                        static_cast<std::size_t>(seg) * v_heads * value_dim *
                            sizeof(uint16_t));
            std::memcpy(gp + dst * v_heads, g + lo * v_heads,
                        static_cast<std::size_t>(seg) * v_heads * sizeof(float));
            std::memcpy(betap + dst * v_heads, beta + lo * v_heads,
                        static_cast<std::size_t>(seg) * v_heads * sizeof(float));
            for (int64_t i = 0; i < seg; ++i)
                tokmap[dst + i] = static_cast<int32_t>(lo + i);
        }
        // Zero the padded tail of every block so K=Q=V=0, exp(G)=1, Beta=0.
        for (int64_t i = seg; i < padded; ++i) {
            std::memset(qp + (dst + i) * q_heads * key_dim, 0,
                        q_heads * key_dim * sizeof(uint16_t));
            std::memset(kp + (dst + i) * q_heads * key_dim, 0,
                        q_heads * key_dim * sizeof(uint16_t));
            std::memset(vp + (dst + i) * v_heads * value_dim, 0,
                        v_heads * value_dim * sizeof(uint16_t));
            std::memset(gp + (dst + i) * v_heads, 0, v_heads * sizeof(float));
            std::memset(betap + (dst + i) * v_heads, 0, v_heads * sizeof(float));
        }
        dst += padded;
        TORCH_CHECK(dst <= capacity,
                    "TileLang GDN prefill padded token count exceeds capacity");
        qslp[seq + 1] = static_cast<int32_t>(dst);
    }
    // Rows past QSLp[-1] must also remain neutral for the striped local phase.
    if (dst < capacity) {
        const int64_t rem = capacity - dst;
        std::memset(qp + dst * q_heads * key_dim, 0,
                    static_cast<std::size_t>(rem) * q_heads * key_dim *
                        sizeof(uint16_t));
        std::memset(kp + dst * q_heads * key_dim, 0,
                    static_cast<std::size_t>(rem) * q_heads * key_dim *
                        sizeof(uint16_t));
        std::memset(vp + dst * v_heads * value_dim, 0,
                    static_cast<std::size_t>(rem) * v_heads * value_dim *
                        sizeof(uint16_t));
        std::memset(gp + dst * v_heads, 0,
                    static_cast<std::size_t>(rem) * v_heads * sizeof(float));
        std::memset(betap + dst * v_heads, 0,
                    static_cast<std::size_t>(rem) * v_heads * sizeof(float));
    }
}

} // namespace

extern "C" void qwen_tilelang_register_gdn_prefill(int64_t tokens, int64_t sequences,
                                                   int64_t q_heads, int64_t v_heads,
                                                   int64_t key_dim, int64_t value_dim,
                                                   int64_t grain, void *call) {
    TORCH_CHECK(call != nullptr, "TileLang GDN prefill kernel entry is null");
    std::lock_guard<std::mutex> lock(g_kernels_mutex);
    g_kernels[ShapeKey{tokens, sequences, q_heads, v_heads, key_dim, value_dim, grain}] =
        reinterpret_cast<TilelangCall>(call);
}

extern "C" void qwen_tilelang_register_gdn_prefill_multi_track(
    int64_t tokens, int64_t sequences, int64_t q_heads, int64_t v_heads,
    int64_t key_dim, int64_t value_dim, int64_t grain, void *call) {
    TORCH_CHECK(call != nullptr,
                "TileLang GDN multi-checkpoint prefill kernel entry is null");
    std::lock_guard<std::mutex> lock(g_kernels_mutex);
    g_multi_track_kernels[ShapeKey{tokens, sequences, q_heads, v_heads, key_dim,
                                   value_dim, grain}] =
        reinterpret_cast<TilelangTrackCall>(call);
}

extern "C" void qwen_graph_gdn_prefill_tilelang_dispatch(std::vector<at::Tensor> &t,
                                                         const std::vector<ScalarArg> &s) {
    // Q, K, V, G, Beta, persistent_state, cu_seqlens; then
    // O, padded inputs (Qp, Kp, Vp, Gp, Betap, QSLp, TOKMAP) and workspaces
    // (KcT, QcT, TINV, W, NBEG, ES, LAM, DBLK, BV, OF).
    TORCH_CHECK(t.size() == 25 && s.size() == 1,
                "TileLang GDN prefill graph dispatch ABI mismatch");
    check(t[0], at::kBFloat16);
    check(t[1], at::kBFloat16);
    check(t[2], at::kBFloat16);
    check(t[3], at::kFloat);
    check(t[4], at::kFloat);
    check(t[5], at::kFloat);
    check(t[6], at::kInt);
    TORCH_CHECK(t[0].dim() == 3 && t[1].dim() == 3 && t[2].dim() == 3 && t[3].dim() == 2 &&
                    t[4].dim() == 2 && t[5].dim() == 4 && t[6].dim() == 1 && t[7].dim() == 3,
                "TileLang GDN prefill graph ranks mismatch");
    const int64_t rows = t[0].size(0);
    const int64_t q_heads = t[0].size(1);
    const int64_t key_dim = t[0].size(2);
    const int64_t v_heads = t[2].size(1);
    const int64_t value_dim = t[2].size(2);
    const int64_t sequences = t[6].numel() - 1;
    const int64_t grain = std::get<int64_t>(s[0]);
    TORCH_CHECK(t[1].sizes() == t[0].sizes() && t[2].size(0) == rows &&
                    t[7].sizes() == t[2].sizes(),
                "TileLang GDN prefill token shapes");
    TORCH_CHECK(t[3].sizes() == at::IntArrayRef({rows, v_heads}) &&
                    t[4].sizes() == t[3].sizes(),
                "TileLang GDN prefill gate shapes");
    TORCH_CHECK(t[5].size(0) == sequences && t[5].size(1) == v_heads &&
                    t[5].size(2) == key_dim && t[5].size(3) == value_dim,
                "TileLang GDN prefill state shape");
    TORCH_CHECK(rows > 0 && sequences > 0 && sequences <= rows && q_heads > 0 &&
                    v_heads % q_heads == 0 && key_dim > 0 && value_dim > 0 &&
                    (grain == 16 || grain == 32) && value_dim % grain == 0,
                "TileLang GDN prefill geometry");
    // Re-read the live segment boundaries the kernels will use: they must stay
    // inside the row count and never move backwards.  Padding rows past
    // cu[sequences] are legal and only reach the output tail.
    validate_qsl(t[6], rows, sequences);
    const auto *cu = static_cast<const int32_t *>(t[6].data_ptr());

    const int64_t capacity = padded_capacity(rows, sequences);
    const int64_t maxblk = capacity / kChunk;
    check_shape(t[7], at::IntArrayRef({rows, v_heads, value_dim}), at::kBFloat16);
    check_shape(t[8], at::IntArrayRef({capacity, q_heads, key_dim}), at::kBFloat16);
    check_shape(t[9], at::IntArrayRef({capacity, q_heads, key_dim}), at::kBFloat16);
    check_shape(t[10], at::IntArrayRef({capacity, v_heads, value_dim}), at::kBFloat16);
    check_shape(t[11], at::IntArrayRef({capacity, v_heads}), at::kFloat);
    check_shape(t[12], at::IntArrayRef({capacity, v_heads}), at::kFloat);
    check_shape(t[13], at::IntArrayRef({sequences + 1}), at::kInt);
    check_shape(t[14], at::IntArrayRef({capacity}), at::kInt);
    check_shape(t[15], at::IntArrayRef({maxblk, q_heads, key_dim, kChunk}), at::kFloat);
    check_shape(t[16], at::IntArrayRef({maxblk, q_heads, key_dim, kChunk}), at::kFloat);
    check_shape(t[17], at::IntArrayRef({maxblk, v_heads, kChunk, kChunk}), at::kFloat);
    check_shape(t[18], at::IntArrayRef({maxblk, v_heads, kChunk, kChunk}), at::kFloat);
    check_shape(t[19], at::IntArrayRef({maxblk, v_heads, kChunk}), at::kFloat);
    check_shape(t[20], at::IntArrayRef({maxblk, v_heads, kChunk}), at::kFloat);
    check_shape(t[21], at::IntArrayRef({maxblk, v_heads, kChunk}), at::kFloat);
    check_shape(t[22], at::IntArrayRef({maxblk, v_heads}), at::kFloat);
    check_shape(t[23], at::IntArrayRef({capacity, v_heads, value_dim}), at::kFloat);
    check_shape(t[24], at::IntArrayRef({capacity, v_heads * value_dim}), at::kFloat);

    const ShapeKey key{rows, sequences, q_heads, v_heads, key_dim, value_dim, grain};
    TilelangCall call = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_kernels_mutex);
        auto it = g_kernels.find(key);
        TORCH_CHECK(it != g_kernels.end(),
                    "TileLang GDN prefill kernel is not compiled for tokens=", rows,
                    " seqs=", sequences, " hq=", q_heads, " hv=", v_heads, " kd=", key_dim,
                    " vd=", value_dim, " grain=", grain);
        call = it->second;
    }

    // ---- pack the C=32 aligned tail-masked layout ----
    auto *qp = static_cast<uint16_t *>(t[8].data_ptr());
    auto *kp = static_cast<uint16_t *>(t[9].data_ptr());
    auto *vp = static_cast<uint16_t *>(t[10].data_ptr());
    auto *gp = static_cast<float *>(t[11].data_ptr());
    auto *betap = static_cast<float *>(t[12].data_ptr());
    auto *qslp = static_cast<int32_t *>(t[13].data_ptr());
    auto *tokmap = static_cast<int32_t *>(t[14].data_ptr());
    const auto *q = static_cast<const uint16_t *>(t[0].data_ptr());
    const auto *k = static_cast<const uint16_t *>(t[1].data_ptr());
    const auto *v = static_cast<const uint16_t *>(t[2].data_ptr());
    const auto *g = static_cast<const float *>(t[3].data_ptr());
    const auto *beta = static_cast<const float *>(t[4].data_ptr());
    pack_inputs(q, k, v, g, beta, cu, sequences, q_heads, v_heads, key_dim,
                value_dim, capacity, qp, kp, vp, gp, betap, qslp, tokmap);

    // ---- single FLA kernel launch (prep -> global scan -> cvt phases) ----
    // The FLA kernel has two blocking task barriers.  The count is fixed by the
    // launch shape; keep a per-thread self-cleaning Sync buffer (zeroed on its
    // first allocation; the barrier resets itself after every launch).
    const int64_t num_tasks = sequences * v_heads * (value_dim / grain);
    thread_local std::vector<int32_t> sync;
    if (static_cast<int64_t>(sync.size()) != 2 + num_tasks) {
        sync.assign(static_cast<std::size_t>(2 + num_tasks), 0);
    }
    call(static_cast<uint8_t *>(t[8].data_ptr()), static_cast<uint8_t *>(t[9].data_ptr()),
         static_cast<uint8_t *>(t[10].data_ptr()), static_cast<uint8_t *>(t[11].data_ptr()),
         static_cast<uint8_t *>(t[12].data_ptr()), static_cast<uint8_t *>(t[15].data_ptr()),
         static_cast<uint8_t *>(t[16].data_ptr()), static_cast<uint8_t *>(t[17].data_ptr()),
         static_cast<uint8_t *>(t[18].data_ptr()), static_cast<uint8_t *>(t[19].data_ptr()),
         static_cast<uint8_t *>(t[20].data_ptr()), static_cast<uint8_t *>(t[21].data_ptr()),
         static_cast<uint8_t *>(t[22].data_ptr()), static_cast<uint8_t *>(t[23].data_ptr()),
         static_cast<uint8_t *>(t[5].data_ptr()), static_cast<uint8_t *>(t[13].data_ptr()),
         static_cast<uint8_t *>(t[24].data_ptr()), static_cast<uint8_t *>(t[14].data_ptr()),
         static_cast<uint8_t *>(t[7].data_ptr()),
         reinterpret_cast<uint8_t *>(sync.data()));

    // Only the live prefix is produced; zero the bucket-padding tail so stale
    // pool bytes (possibly NaN/Inf) never reach the residual stream and the
    // finiteness-checked rmsnorm/quant kernels downstream.  The boundary is
    // recomputed from the replayed qsl on every execution.
    const int64_t live = static_cast<int64_t>(cu[sequences]);
    if (live < rows)
        std::memset(static_cast<uint16_t *>(t[7].data_ptr()) + live * v_heads * value_dim,
                    0, (rows - live) * v_heads * value_dim * sizeof(uint16_t));
}

bool qwen_tilelang_gdn_prefill_multi_track_run(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    const at::Tensor &g, const at::Tensor &beta, at::Tensor &state,
    const at::Tensor &qsl, at::Tensor &output,
    const at::Tensor &track_states, const at::Tensor &track_offsets,
    const at::Tensor &track_tokens, const at::Tensor *scratch,
    int64_t scratch_count) {
    if (scratch == nullptr ||
        scratch_count != QWEN_TL_GDN_PREFILL_SCRATCH_COUNT)
        return false;
    if (q.dim() != 4 || k.dim() != 4 || v.dim() != 4 || q.size(0) != 1 ||
        v.size(0) != 1 || !(k.sizes() == q.sizes()) || v.size(1) != q.size(1))
        return false;
    const int64_t rows = q.size(1);
    const int64_t q_heads = q.size(2);
    const int64_t key_dim = q.size(3);
    const int64_t v_heads = v.size(2);
    const int64_t value_dim = v.size(3);
    const int64_t sequences = qsl.numel() - 1;
    if (rows <= 0 || sequences <= 0 || sequences > rows || q_heads <= 0 ||
        v_heads <= 0 || v_heads % q_heads != 0 || key_dim <= 0 ||
        value_dim <= 0)
        return false;
    const int64_t grain =
        value_dim % 16 == 0 ? 16 : (value_dim % 32 == 0 ? 32 : 0);
    if (grain == 0)
        return false;
    try {
        check(q, at::kBFloat16);
        check(k, at::kBFloat16);
        check(v, at::kBFloat16);
        check(g, at::kFloat);
        check(beta, at::kFloat);
        check(state, at::kFloat);
        check(qsl, at::kInt);
        check(output, at::kBFloat16);
        check(track_states, at::kFloat);
        check(track_offsets, at::kInt);
        check(track_tokens, at::kInt);
        if (g.numel() != rows * v_heads ||
            beta.numel() != rows * v_heads)
            return false;
        if (state.dim() != 4 || state.size(0) != sequences ||
            state.size(1) != v_heads || state.size(2) != key_dim ||
            state.size(3) != value_dim)
            return false;
        if (output.dim() != 4 || output.size(0) != 1 ||
            output.size(1) != rows || output.size(2) != v_heads ||
            output.size(3) != value_dim)
            return false;
        validate_qsl(qsl, rows, sequences);
        if (track_states.dim() != 4 || track_states.size(1) != v_heads ||
            track_states.size(2) != key_dim ||
            track_states.size(3) != value_dim)
            return false;
        const int64_t track_rows = track_states.size(0);
        if (track_rows <= 0 ||
            track_rows > QWEN_TL_GDN_PREFILL_TRACK_CAP ||
            track_offsets.dim() != 1 ||
            track_offsets.numel() != sequences + 1 ||
            track_tokens.dim() != 1 ||
            track_tokens.numel() != track_rows)
            return false;
    } catch (const std::exception &) {
        return false;
    }

    const auto *cu = static_cast<const int32_t *>(qsl.data_ptr());
    const int64_t capacity = padded_capacity(rows, sequences);
    const int64_t maxblk = capacity / kChunk;
    check_shape(scratch[0], at::IntArrayRef({capacity, q_heads, key_dim}),
                at::kBFloat16);
    check_shape(scratch[1], at::IntArrayRef({capacity, q_heads, key_dim}),
                at::kBFloat16);
    check_shape(scratch[2], at::IntArrayRef({capacity, v_heads, value_dim}),
                at::kBFloat16);
    check_shape(scratch[3], at::IntArrayRef({capacity, v_heads}), at::kFloat);
    check_shape(scratch[4], at::IntArrayRef({capacity, v_heads}), at::kFloat);
    check_shape(scratch[5], at::IntArrayRef({sequences + 1}), at::kInt);
    check_shape(scratch[6], at::IntArrayRef({capacity}), at::kInt);
    check_shape(scratch[7],
                at::IntArrayRef({maxblk, q_heads, key_dim, kChunk}),
                at::kFloat);
    check_shape(scratch[8],
                at::IntArrayRef({maxblk, q_heads, key_dim, kChunk}),
                at::kFloat);
    check_shape(scratch[9],
                at::IntArrayRef({maxblk, v_heads, kChunk, kChunk}),
                at::kFloat);
    check_shape(scratch[10],
                at::IntArrayRef({maxblk, v_heads, kChunk, kChunk}),
                at::kFloat);
    check_shape(scratch[11], at::IntArrayRef({maxblk, v_heads, kChunk}),
                at::kFloat);
    check_shape(scratch[12], at::IntArrayRef({maxblk, v_heads, kChunk}),
                at::kFloat);
    check_shape(scratch[13], at::IntArrayRef({maxblk, v_heads, kChunk}),
                at::kFloat);
    check_shape(scratch[14], at::IntArrayRef({maxblk, v_heads}), at::kFloat);
    check_shape(scratch[15], at::IntArrayRef({capacity, v_heads, value_dim}),
                at::kFloat);
    check_shape(scratch[16], at::IntArrayRef({capacity, v_heads * value_dim}),
                at::kFloat);

    const int64_t track_rows = track_states.size(0);
    const auto *track_off =
        static_cast<const int32_t *>(track_offsets.data_ptr());
    const auto *track_tok =
        static_cast<const int32_t *>(track_tokens.data_ptr());
    if (track_off[0] != 0)
        return false;
    for (int64_t seq = 0; seq < sequences; ++seq) {
        const int64_t begin = track_off[seq];
        const int64_t end = track_off[seq + 1];
        if (begin < 0 || end < begin || end > track_rows)
            return false;
        const int64_t length = static_cast<int64_t>(cu[seq + 1]) - cu[seq];
        int64_t previous = 0;
        for (int64_t row = begin; row < end; ++row) {
            const int64_t relative = track_tok[row];
            if (relative < 0)
                continue;
            // Internal targets must fall on a C=32 chunk boundary.  A target
            // equal to the segment length is filled by the graph wrapper from
            // the final state after the recurrence.
            if (relative <= previous || relative > length)
                return false;
            previous = relative;
            if (relative != length && relative % kChunk != 0)
                return false;
        }
    }

    const ShapeKey key{rows, sequences, q_heads, v_heads, key_dim, value_dim,
                       grain};
    TilelangTrackCall call = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_kernels_mutex);
        auto it = g_multi_track_kernels.find(key);
        if (it == g_multi_track_kernels.end())
            return false;
        call = it->second;
    }
    if (call == nullptr)
        return false;

    pack_inputs(
        static_cast<const uint16_t *>(q.data_ptr()),
        static_cast<const uint16_t *>(k.data_ptr()),
        static_cast<const uint16_t *>(v.data_ptr()),
        static_cast<const float *>(g.data_ptr()),
        static_cast<const float *>(beta.data_ptr()), cu, sequences, q_heads,
        v_heads, key_dim, value_dim, capacity,
        static_cast<uint16_t *>(scratch[0].data_ptr()),
        static_cast<uint16_t *>(scratch[1].data_ptr()),
        static_cast<uint16_t *>(scratch[2].data_ptr()),
        static_cast<float *>(scratch[3].data_ptr()),
        static_cast<float *>(scratch[4].data_ptr()),
        static_cast<int32_t *>(scratch[5].data_ptr()),
        static_cast<int32_t *>(scratch[6].data_ptr()));

    const int64_t num_tasks = sequences * v_heads * (value_dim / grain);
    thread_local std::vector<int32_t> sync;
    if (static_cast<int64_t>(sync.size()) != 2 + num_tasks) {
        sync.assign(static_cast<std::size_t>(2 + num_tasks), 0);
    }
    call(static_cast<uint8_t *>(scratch[0].data_ptr()),
         static_cast<uint8_t *>(scratch[1].data_ptr()),
         static_cast<uint8_t *>(scratch[2].data_ptr()),
         static_cast<uint8_t *>(scratch[3].data_ptr()),
         static_cast<uint8_t *>(scratch[4].data_ptr()),
         static_cast<uint8_t *>(scratch[7].data_ptr()),
         static_cast<uint8_t *>(scratch[8].data_ptr()),
         static_cast<uint8_t *>(scratch[9].data_ptr()),
         static_cast<uint8_t *>(scratch[10].data_ptr()),
         static_cast<uint8_t *>(scratch[11].data_ptr()),
         static_cast<uint8_t *>(scratch[12].data_ptr()),
         static_cast<uint8_t *>(scratch[13].data_ptr()),
         static_cast<uint8_t *>(scratch[14].data_ptr()),
         static_cast<uint8_t *>(scratch[15].data_ptr()),
         static_cast<uint8_t *>(state.data_ptr()),
         static_cast<uint8_t *>(scratch[5].data_ptr()),
         static_cast<uint8_t *>(scratch[16].data_ptr()),
         static_cast<uint8_t *>(scratch[6].data_ptr()),
         static_cast<uint8_t *>(output.data_ptr()),
         reinterpret_cast<uint8_t *>(sync.data()),
         static_cast<uint8_t *>(track_states.data_ptr()),
         static_cast<uint8_t *>(track_offsets.data_ptr()),
         static_cast<uint8_t *>(track_tokens.data_ptr()));
    return true;
}
