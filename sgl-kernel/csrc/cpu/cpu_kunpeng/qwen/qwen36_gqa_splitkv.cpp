// GQA decode split-KV (flash-decoding) driver over libkunpeng_llm.so
// kunpeng_flash_attention_varlen_forward_bf16 (Arm SME).

#ifndef _GNU_SOURCE
#define _GNU_SOURCE  // dladdr
#endif
//
// Rationale: the production
// decode geometry is Q2 (heads==2 sharing one kv head per rank); the varlen
// entry is single-threaded per (row, kv head) call — ~239us at L=1024 on one
// core — while the legacy kuTACC parallel kernel spreads one row over 32
// workers (~155us).  Splitting the KV range across P page-aligned chunks and
// combining the partials (bf16 partial O + fp32 lse weights, the standard
// flash-decoding combine) reaches ~90us at L=1024 / ~114us at L=2048 for
// rows=1 (fp32-reference err <= 3e-4).
//
// The library needs no modification: each partial is one varlen call with a
// page-table sub-pointer (pt + k0/16) and seqlen_k = min(chunk, len - k0);
// the entry already emits lse = m*ln2 + ln(l), so
//   O = sum_i w_i * O_i / sum_i w_i,   w_i = exp(lse_i - lse*),
//   lse* = max_i lse_i,  empty chunks carry lse = -inf.
//
// KV pool view: the token-slot pool ([cache_tokens][1][256]) is treated as a
// bs=16 paged pool (page stride 16*256); the page table maps page p of a
// request to slot/16 of its page-base token slot.  This is exact when the
// allocator hands out 16-slot aligned runs (KunpengPagedTokenToKVPoolAllocator
// page-aligned alloc); any misaligned slot makes the driver return nonzero so
// the caller falls back to the legacy path.
//
// Opt-in via SGLANG_KUNPENG_GQA_SPLITKV=1 (checked once); the library handle
// is resolved once (SGLANG_KUNPENG_LLM_SO overrides the probe order: next to
// this module's own .so, i.e. <site-packages>/triton/_C/).
//
// Thread model: kutacc::parallel_for over all (row, chunk) partials — the
// persistent kupl workers keep the library's per-thread KV tile cache warm.
// The combine runs on the calling thread after the parallel region (which
// joins), reading only fp32 lse + bf16 partials.

#include <kutacc.h>

#include <dlfcn.h>
#include <sys/mman.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int64_t kPage = 16;      // tokens per page == KV pool page size
constexpr int64_t kHeadDim = 256;
constexpr int64_t kPMax = 32;      // workspace sizing; P = clamp(Sk/128, 4, 32)

inline float bf16_to_f32(uint16_t v) {
    uint32_t bits = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t rounding_bias = 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)((bits + rounding_bias) >> 16);
}

typedef void (*fa_varlen_fn)(const void *, int64_t, const void *, int64_t,
                             int64_t, const void *, int64_t, int64_t, void *,
                             int64_t, float *, const int32_t *, int64_t,
                             int64_t, int64_t, int64_t, int64_t, int64_t,
                             int64_t, int64_t, int64_t, float);
typedef void (*fa_begin_launch_fn)(void);

bool splitkv_enabled() {
    static const bool enabled = [] {
        const char *env = std::getenv("SGLANG_KUNPENG_GQA_SPLITKV");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

// Contention gate: the chunk fan-out is rows*P concurrent fa
// calls, and under the full-forward / multi-rank environment the verify
// geometry (rows=4, scattered pages) regressed +56% vs the legacy per-row
// kernel even though it wins at decode rows<=2.  Engage split only up to
// SGLANG_KUNPENG_SPLITKV_MAX_ROWS rows (default 2 = the decode geometry
// where split is measured faster); larger batches fall back to legacy.
int splitkv_max_rows() {
    static const int max_rows = [] {
        const char *env = std::getenv("SGLANG_KUNPENG_SPLITKV_MAX_ROWS");
        if (env == nullptr || env[0] == '\0') return 2;
        return std::atoi(env);
    }();
    return max_rows;
}

// Probe order: SGLANG_KUNPENG_LLM_SO, then <site-packages>/triton/_C/
// libkunpeng_llm.so (derived from this module's own path).  One-time probe;
// the resolved pointers are cached in statics and copied out on every call
// (the once-init must not write through caller stack slots — on later calls
// the init lambda no longer runs, leaving the caller's pointers null).
bool fa_resolve(fa_varlen_fn *varlen, fa_begin_launch_fn *begin)
{
    static fa_varlen_fn s_varlen = nullptr;
    static fa_begin_launch_fn s_begin = nullptr;
    static const bool ok = [] {
        void *h = nullptr;
        if (const char *env = std::getenv("SGLANG_KUNPENG_LLM_SO"))
            h = dlopen(env, RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            Dl_info info{};
            if (dladdr((void *)&fa_resolve, &info) && info.dli_fname) {
                std::string self(info.dli_fname);
                const auto pos = self.rfind("sgl_kernel/");
                if (pos != std::string::npos) {
                    std::string cand =
                        self.substr(0, pos) + "triton/_C/libkunpeng_llm.so";
                    h = dlopen(cand.c_str(), RTLD_NOW | RTLD_LOCAL);
                }
            }
        }
        if (!h) return false;
        s_varlen = reinterpret_cast<fa_varlen_fn>(
            dlsym(h, "kunpeng_flash_attention_varlen_forward_bf16"));
        s_begin = reinterpret_cast<fa_begin_launch_fn>(
            dlsym(h, "kunpeng_llm_begin_launch"));
        if (!s_varlen || !s_begin) return false;
        s_begin();  // start a launch epoch so the tile-cache tags begin valid
        return true;
    }();
    if (!ok) return false;
    *varlen = s_varlen;
    *begin = s_begin;
    return true;
}

// Static staging buffers (the graph dispatch serializes driver calls, so no
// locking is required; grown on demand, kept alive for steady-state reuse).
// Each buffer is mmap'd with a PROT_NONE guard page behind it so an
// overrunning write faults at the offending instruction (the workspace is
// sized from untrusted runtime geometry).
#include <sys/mman.h>

struct GuardBuf {
    void *mem = nullptr;
    size_t mapped = 0;  // full mapping length, including the guard page
    void *get(size_t want) {
        if (mem && mapped - 4096 >= want) return mem;
        if (mem) munmap(mem, mapped);
        const size_t np = (want + 4095) / 4096;
        mem = mmap(nullptr, np * 4096 + 4096, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        mprotect((char *)mem + np * 4096, 4096, PROT_NONE);
        mapped = np * 4096 + 4096;
        return mem;
    }
};

struct SplitWs {
    GuardBuf pages;  // [batch x npages_max] int32 page ids
    GuardBuf pout;   // [batch x PMax x heads x 256] uint16 partial O
    GuardBuf plse;   // [batch x PMax x heads] float partial lse
};

SplitWs &split_ws() {
    static SplitWs ws;
    return ws;
}

}  // namespace

// Split-KV decode for one batch of Q2 rows (heads==2 contract, same as the
// graph dispatch).  Returns 0 on success; any nonzero value means "not
// applicable / failed" and the caller must fall back to the legacy per-row
// path (which produced the reference numerics).
extern "C" __attribute__((visibility("default"))) int
qwen36_gqa_decode_splitkv_bf16(
    const uint16_t *q, const uint16_t *k_pool, const uint16_t *v_pool,
    const int32_t *table, const int32_t *requests, const int32_t *lengths,
    uint16_t *output, int64_t batch, int64_t heads, int64_t capacity,
    int64_t cache_tokens, int64_t request_slots, float scale) {
    // One-shot engagement diagnostics (cold path only; the hot path does no
    // I/O — see the fprintf-vs-kupl-parallelism lesson in the plan doc).
    static std::atomic<unsigned> s_declined{0};  // bitmask over rc 1..6
    static std::atomic<bool> s_engaged{false};
    auto note_declined = [&](int rc) {
        const unsigned bit = 1u << rc;
        if (s_declined.fetch_or(bit, std::memory_order_relaxed) & bit) return;
        fprintf(stderr, "[gqa-splitkv] declined rc=%d (batch=%ld)\n", rc,
                (long)batch);
    };
    if (!splitkv_enabled() || heads != 2 || batch < 1 || batch > 256 ||
        capacity < kPage || (cache_tokens % kPage) != 0) {
        if (splitkv_enabled()) note_declined(1);
        return 1;
    }
    if (batch > splitkv_max_rows()) {
        note_declined(6);  // contention gate: too many rows -> legacy path
        return 6;
    }
    fa_varlen_fn fa = nullptr;
    fa_begin_launch_fn begin = nullptr;
    if (!fa_resolve(&fa, &begin)) {
        note_declined(2);
        return 2;
    }

    // per-row validation + page extraction (page-base slot must be aligned)
    int64_t max_len = 0;
    for (int64_t r = 0; r < batch; ++r) {
        const int64_t req = requests[r];
        const int64_t len = lengths[r];
        if (req < 0 || req >= request_slots || len < 1 || len > capacity) {
            note_declined(3);
            return 3;
        }
        if (len > max_len) max_len = len;
        const int32_t *trow = table + req * capacity;
        const int64_t npages = (len + kPage - 1) / kPage;
        for (int64_t p = 0; p < npages; ++p) {
            const int32_t base = trow[p * kPage];
            if (base < 0 || base % kPage != 0 || base >= cache_tokens) {
                note_declined(4);  // misaligned pool mapping -> legacy path
                return 4;
            }
        }
    }
    if (max_len < 2 * kPage) {
        note_declined(5);  // too short to be worth splitting
        return 5;
    }

    int64_t P = max_len / 128;
    if (P < 4) P = 4;
    if (P > kPMax) P = kPMax;

    SplitWs &ws = split_ws();
    const int64_t npages_max = (max_len + kPage - 1) / kPage;
    int32_t *pages = (int32_t *)ws.pages.get((size_t)batch * npages_max * 4);
    uint16_t *pout = (uint16_t *)ws.pout.get(
        (size_t)batch * kPMax * heads * kHeadDim * 2);
    float *plse = (float *)ws.plse.get((size_t)batch * kPMax * heads * 4);
    const int64_t ppc = (npages_max + P - 1) / P;  // pages per chunk
    {
        bool expected = false;
        if (s_engaged.compare_exchange_strong(expected, true))
            fprintf(stderr,
                    "[gqa-splitkv] engaged: batch=%ld max_len=%ld P=%ld\n",
                    (long)batch, (long)max_len, (long)P);
    }

    for (int64_t r = 0; r < batch; ++r) {
        const int64_t req = requests[r];
        const int64_t len = lengths[r];
        const int64_t npages_r = (len + kPage - 1) / kPage;
        const int32_t *trow = table + req * capacity;
        for (int64_t c = 0; c < P; ++c) {
            const int64_t k0p = c * ppc;
            if (k0p >= npages_r) {
                for (int64_t h = 0; h < heads; ++h)
                    plse[((size_t)r * kPMax + c) * heads + h] = -INFINITY;
                continue;
            }
            for (int64_t p = k0p; p < k0p + ppc && p < npages_r; ++p)
                pages[(size_t)r * npages_max + p] =
                    trow[p * kPage] / (int32_t)kPage;
        }
    }

    const float scale_log2 = scale * 1.4426950408889634f;
    begin();
    auto run_chunk = [&](int64_t i) {
        const int64_t r = i / P, c = i % P;
        const int64_t len = lengths[r];
        const int64_t npages_r = (len + kPage - 1) / kPage;
        const int64_t k0p = c * ppc;
        float *lse = plse + ((size_t)r * kPMax + c) * heads;
        if (k0p >= npages_r) return;  // lse already -inf
        const int64_t k0 = k0p * kPage;
        const int64_t span = ppc * kPage;
        const int64_t sk = span < len - k0 ? span : len - k0;
        fa(q + r * heads * kHeadDim, kHeadDim,
           k_pool, kPage * kHeadDim, kHeadDim,
           v_pool, kPage * kHeadDim, kHeadDim,
           pout + ((size_t)r * kPMax + c) * heads * kHeadDim,
           kHeadDim,
           lse, pages + (size_t)r * npages_max + k0p, kPage,
           0, heads, heads, sk, 0, 0, 0, kHeadDim, scale_log2);
    };
    kutacc::parallel_for(
        0, batch * P, 1,
        [&](int64_t lo, int64_t hi) {
            for (int64_t i = lo; i < hi; ++i) run_chunk(i);
        });
    for (int64_t r = 0; r < batch; ++r) {
        for (int64_t h = 0; h < heads; ++h) {
            double mstar = -1e300;
            for (int64_t c = 0; c < P; ++c) {
                const double lv = plse[((size_t)r * kPMax + c) * heads + h];
                if (lv > mstar) mstar = lv;
            }
            if (mstar == -1e300) continue;  // no data (cannot happen: len >= 1)
            double wsum = 0.0;
            for (int64_t c = 0; c < P; ++c) {
                const double w = std::exp(
                    (double)plse[((size_t)r * kPMax + c) * heads + h] - mstar);
                plse[((size_t)r * kPMax + c) * heads + h] = (float)w;
                wsum += w;
            }
            if (wsum <= 0.0) wsum = 1.0;
            uint16_t *orow = output + r * heads * kHeadDim + h * kHeadDim;
            for (int64_t d = 0; d < kHeadDim; ++d) {
                double acc = 0.0;
                for (int64_t c = 0; c < P; ++c) {
                    // 空 chunk 只写过 lse=-inf，pout 未被写入；
                    // 工作区复用后残留任意旧比特（Inf/NaN 图案），IEEE 下
                    // 0×Inf=0×NaN=NaN 会污染输出。权重（此处 plse 已被上一
                    // 循环覆写为 w=exp(lse-mstar)）为 0 的项对加权和贡献恒
                    // 为 0，直接跳过读取，顺带省掉无效乘加。
                    const double w = plse[((size_t)r * kPMax + c) * heads + h];
                    if (w == 0.0) continue;
                    const uint16_t *po = pout +
                        ((size_t)r * kPMax + c) * heads * kHeadDim + h * kHeadDim;
                    acc += w * (double)bf16_to_f32(po[d]);
                }
                orow[d] = f32_to_bf16((float)(acc / wsum));
            }
        }
    }
    return 0;
}
