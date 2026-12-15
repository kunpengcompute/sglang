#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>

// Optional experimental SDK symbols. The default path remains loadable with
// the original SDK; opt-in requires the matching private KuTACC build.
extern "C" int64_t kutacc_prefill_kv_major_workspace_bytes(
    int64_t, int64_t, int64_t, int64_t) __attribute__((weak));
extern "C" int kutacc_prefill_kv_major_bf16(
    const uint16_t *, const uint16_t *, const uint16_t *, const void *, int64_t,
    uint16_t *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
    float) __attribute__((weak));

inline bool qwen_prefill_kv_major_enabled() {
    static const bool enabled = [] {
        const char *v = std::getenv("SGLANG_KUNPENG_QWEN_PREFILL_KV_MAJOR");
        return v && !std::strcmp(v, "1");
    }();
    return enabled;
}
inline int64_t qwen_prefill_kv_major_workspace(int64_t rows, int64_t heads, int64_t dim) {
    const auto enabled = qwen_prefill_kv_major_enabled();
    if (!enabled || rows != 4096 || heads != 2 || dim != 256) return 0;
    TORCH_CHECK(kutacc_prefill_kv_major_workspace_bytes && kutacc_prefill_kv_major_bf16,
        "KV-major is opt-in and requires the experimental matching KuTACC SDK");
    return kutacc_prefill_kv_major_workspace_bytes(rows, heads, dim, kutacc::get_thread_num());
}

// Keep the graph capacity check and the indexed gather on the same layout.
// Each allocation in shared_from_packed starts on a 64-byte boundary.
inline int64_t qwen_prefill_flash_scratch_bytes(int64_t threads, int64_t br,
                                                int64_t bc, int64_t dim) {
    const auto aligned = [](int64_t n) { return (n + 63) / 64 * 64; };
    const int64_t rows = threads * br;
    return aligned(rows * dim * 2) + aligned(rows * bc * 4) +
           (br == 256 ? 1 : 2) * aligned(rows * dim * 4) + 4 * aligned(rows * 4);
}
