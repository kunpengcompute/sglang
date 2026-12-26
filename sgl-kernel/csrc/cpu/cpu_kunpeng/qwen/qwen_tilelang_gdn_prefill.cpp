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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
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
    const auto *cu = static_cast<const int32_t *>(t[6].data_ptr());
    TORCH_CHECK(cu[0] == 0 && cu[sequences] <= rows,
                "TileLang GDN prefill live token coverage");
    for (int64_t seq = 0; seq < sequences; ++seq) {
        TORCH_CHECK(cu[seq] >= 0 && cu[seq] <= cu[seq + 1] && cu[seq + 1] <= rows,
                    "TileLang GDN prefill invalid segment interval");
    }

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
    // The single kernel's local phase prepares every capacity/C block.  Rows
    // past QSLp[-1] must still be neutral (Q=K=V=0, G=0 -> decay=1, beta=0).
    if (dst < capacity) {
        const int64_t rem = capacity - dst;
        std::memset(qp + dst * q_heads * key_dim, 0,
                    static_cast<std::size_t>(rem) * q_heads * key_dim * sizeof(uint16_t));
        std::memset(kp + dst * q_heads * key_dim, 0,
                    static_cast<std::size_t>(rem) * q_heads * key_dim * sizeof(uint16_t));
        std::memset(vp + dst * v_heads * value_dim, 0,
                    static_cast<std::size_t>(rem) * v_heads * value_dim * sizeof(uint16_t));
        std::memset(gp + dst * v_heads, 0,
                    static_cast<std::size_t>(rem) * v_heads * sizeof(float));
        std::memset(betap + dst * v_heads, 0,
                    static_cast<std::size_t>(rem) * v_heads * sizeof(float));
    }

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
