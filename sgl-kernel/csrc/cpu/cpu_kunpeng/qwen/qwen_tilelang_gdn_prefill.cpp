#include <cstring>
// GraphOpRegistry dispatch for the TileLang GDN prefill kernel.
//
// The kernel itself is compiled by TileLang at runtime (one .so per concrete
// shape) and its `extern "C" void call(uint8_t* ...)` entry is registered here
// from Python. Replay therefore stays a pure C++ call: the common graph plans
// and owns every buffer, and this module only looks the kernel up by shape.
//
// The kernel walks each segment's live interval from `qsl`, so bucket-padded
// rows are never touched; the output padding tail is zeroed here from the same
// live boundary (a Python-side slice would freeze the capture batch's boundary
// into the graph).
#include <ATen/ATen.h>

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
// Q, K, V, G, Beta, State, CuS, O
using TilelangCall = void (*)(uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                              uint8_t *, uint8_t *);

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

void check(const at::Tensor &t, at::ScalarType dtype) {
    TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == dtype && t.is_contiguous(),
                "TileLang GDN prefill requires contiguous CPU tensors with exact dtype");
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
    // Q, K, V, G, Beta, persistent_state, cu_seqlens; output.
    TORCH_CHECK(t.size() == 8 && s.size() == 1,
                "TileLang GDN prefill graph dispatch ABI mismatch");
    check(t[0], at::kBFloat16);
    check(t[1], at::kBFloat16);
    check(t[2], at::kBFloat16);
    check(t[3], at::kFloat);
    check(t[4], at::kFloat);
    check(t[5], at::kFloat);
    check(t[6], at::kInt);
    check(t[7], at::kBFloat16);
    TORCH_CHECK(t[0].dim() == 3 && t[1].dim() == 3 && t[2].dim() == 3 && t[3].dim() == 2 &&
                    t[4].dim() == 2 && t[5].dim() == 4 && t[6].dim() == 1 && t[7].dim() == 3,
                "TileLang GDN prefill graph ranks mismatch");
    const int64_t tokens = t[0].size(0);
    const int64_t q_heads = t[0].size(1);
    const int64_t key_dim = t[0].size(2);
    const int64_t v_heads = t[2].size(1);
    const int64_t value_dim = t[2].size(2);
    const int64_t sequences = t[6].numel() - 1;
    const int64_t grain = std::get<int64_t>(s[0]);
    TORCH_CHECK(t[1].sizes() == t[0].sizes() && t[2].size(0) == tokens &&
                    t[7].sizes() == t[2].sizes(),
                "TileLang GDN prefill token shapes");
    TORCH_CHECK(t[3].sizes() == at::IntArrayRef({tokens, v_heads}) &&
                    t[4].sizes() == t[3].sizes(),
                "TileLang GDN prefill gate shapes");
    TORCH_CHECK(t[5].size(0) == sequences && t[5].size(1) == v_heads &&
                    t[5].size(2) == key_dim && t[5].size(3) == value_dim,
                "TileLang GDN prefill state shape");
    TORCH_CHECK(tokens > 0 && sequences > 0 && sequences <= tokens && q_heads > 0 &&
                    v_heads % q_heads == 0 && key_dim > 0 && value_dim > 0 && grain > 0 &&
                    grain % 32 == 0 && value_dim % grain == 0,
                "TileLang GDN prefill geometry");
    // Re-read the live segment boundaries the kernel will use: they must stay
    // inside the row count and never move backwards. Padding rows past
    // cu[sequences] are legal and only reach the output tail.
    const auto *cu = static_cast<const int32_t *>(t[6].data_ptr());
    TORCH_CHECK(cu[0] == 0 && cu[sequences] <= tokens,
                "TileLang GDN prefill live token coverage");
    for (int64_t seq = 0; seq < sequences; ++seq) {
        TORCH_CHECK(cu[seq] >= 0 && cu[seq] <= cu[seq + 1] && cu[seq + 1] <= tokens,
                    "TileLang GDN prefill invalid segment interval");
    }

    const ShapeKey key{tokens, sequences, q_heads, v_heads, key_dim, value_dim, grain};
    TilelangCall call = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_kernels_mutex);
        auto it = g_kernels.find(key);
        TORCH_CHECK(it != g_kernels.end(),
                    "TileLang GDN prefill kernel is not compiled for tokens=", tokens,
                    " seqs=", sequences, " hq=", q_heads, " hv=", v_heads, " kd=", key_dim,
                    " vd=", value_dim, " grain=", grain);
        call = it->second;
    }
    call(static_cast<uint8_t *>(t[0].data_ptr()), static_cast<uint8_t *>(t[1].data_ptr()),
         static_cast<uint8_t *>(t[2].data_ptr()), static_cast<uint8_t *>(t[3].data_ptr()),
         static_cast<uint8_t *>(t[4].data_ptr()), static_cast<uint8_t *>(t[5].data_ptr()),
         static_cast<uint8_t *>(t[6].data_ptr()), static_cast<uint8_t *>(t[7].data_ptr()));
    // Only the live prefix is produced; zero the bucket-padding tail so stale
    // pool bytes (possibly NaN/Inf) never reach the residual stream and the
    // finiteness-checked rmsnorm/quant kernels downstream. The boundary is
    // recomputed from the replayed qsl on every execution.
    const int64_t live = static_cast<int64_t>(cu[sequences]);
    if (live < tokens)
        std::memset(static_cast<uint16_t *>(t[7].data_ptr()) + live * v_heads * value_dim,
                    0, (tokens - live) * v_heads * value_dim * sizeof(uint16_t));
}
