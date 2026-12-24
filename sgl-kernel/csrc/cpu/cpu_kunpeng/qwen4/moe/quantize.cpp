// Decode target MoE routing with concurrent per-token quantization. No logits
// projection, collective traffic or expert execution is included.
#include "quantize_math.inc"
#include <atomic>
namespace rq {
using BF = at::BFloat16;
using T = std::vector<at::Tensor>;
using S = std::vector<ScalarArg>;
constexpr int E = 256, H = 2048, K = 8;
inline bool quant(const BF *x, int8_t *q, float *s)
{
    auto src = (const uint16_t *)x;
    auto p = svptrue_b16();
    auto p32 = svptrue_b32();
    auto a = svdup_u16(0), b = a, c = a, d = a;
    for (int j = 0; j < H; j += 128) {
        a = svmax_x(p, a, svand_x(p, svld1(p, src + j), 0x7fff));
        b = svmax_x(p, b, svand_x(p, svld1(p, src + j + 32), 0x7fff));
        c = svmax_x(p, c, svand_x(p, svld1(p, src + j + 64), 0x7fff));
        d = svmax_x(p, d, svand_x(p, svld1(p, src + j + 96), 0x7fff));
    }
    BF peak;
    peak.x = svmaxv_u16(p, svmax_x(p, svmax_x(p, a, b), svmax_x(p, c, d)));
    if (peak.x == 0) {
        *s = 1.f;
        std::memset(q, 0, H);
        return true;
    }
    // Original KuTACC handles warnings, tiny rows and reciprocal overflow.
    if (peak.x >= 0x7f80 || peak.x < 0x0080) return false;
    float scale = float(peak) / 127.f;
    if (!(scale >= std::numeric_limits<float>::min())) return false;
    float inv = 1.f / scale;
    *s = scale;
    auto zero = svdup_u16(0);
#pragma unroll(4)
    for (int j = 0; j < H; j += 64) {
        auto i0 = svld1(p, src + j), i1 = svld1(p, src + j + 32);
        auto v0 = svmul_x(p32, svreinterpret_f32(svzip1(zero, i0)), inv);
        auto v1 = svmul_x(p32, svreinterpret_f32(svzip2(zero, i0)), inv);
        auto v2 = svmul_x(p32, svreinterpret_f32(svzip1(zero, i1)), inv);
        auto v3 = svmul_x(p32, svreinterpret_f32(svzip2(zero, i1)), inv);
        auto f0 = svuzp1(svcvt_f16_x(p32, v0), svcvt_f16_x(p32, v1));
        auto f1 = svuzp1(svcvt_f16_x(p32, v2), svcvt_f16_x(p32, v3));
        auto t0 = svqxtnb_s16(svcvt_s16_x(p, svrintn_x(p, f0)));
        auto t1 = svqxtnb_s16(svcvt_s16_x(p, svrintn_x(p, f1)));
        svst1(svptrue_b8(), q + j, svuzp1(t0, t1));
    }
    return true;
}
inline bool topk(const BF *logits, int32_t *ids, float *w, bool renorm)
{
    auto p = svptrue_b32();
    alignas(64) uint32_t keys[E];
    auto invalid = svdup_u32(0), bias = svdup_u32(32768);
    // Signed zero ties compare equal in the original comparator. The low
    // eight bits reverse the expert index so max picks the lower index.
#pragma unroll(4)
    for (int j = 0; j < E; j += 16) {
        auto bits = svld1uh_u32(p, reinterpret_cast<const uint16_t *>(logits) + j);
        auto mag = svand_x(p, bits, 0x7fff);
        auto tiny = svcmplt(p, svsub_x(p, mag, 1), 127);
        auto nonfinite = svcmpge(p, mag, 0x7f80);
        invalid = svsel(svorr_z(p, tiny, nonfinite), bias, invalid);
        auto value = svsel(svcmpge(p, bits, 32768), svsub_x(p, bias, mag), svadd_x(p, bias, mag));
        svst1(p, keys + j, svorr_x(p, svlsl_x(p, value, 8), svindex_u32(255 - j, 0xffffffffu)));
    }
    if (svmaxv_u32(p, invalid)) return false;
    for (int k = 0; k < K; k++) {
        auto a = svdup_u32(0), b = a, c = a, d = a;
#pragma unroll
        for (int j = 0; j < E; j += 64) {
            a = svmax_x(p, a, svld1(p, keys + j));
            b = svmax_x(p, b, svld1(p, keys + j + 16));
            c = svmax_x(p, c, svld1(p, keys + j + 32));
            d = svmax_x(p, d, svld1(p, keys + j + 48));
        }
        int id = 255 - int(255 & svmaxv_u32(p, svmax_x(p, svmax_x(p, a, b), svmax_x(p, c, d))));
        ids[k] = id;
        keys[id] = 0;
    }
    float den = 0, maximum = float(logits[ids[0]]);
    if (renorm)
        for (int j = 0; j < K; j++)
            den += std::exp(float(logits[ids[j]]) - maximum);
    else
        for (int j = 0; j < E; j++)
            den += std::exp(float(logits[j]) - maximum);
    for (int j = 0; j < K; j++)
        w[j] = std::exp(float(logits[ids[j]]) - maximum) / den;
    return true;
}
void call(T &t, const S &s)
{
    TORCH_CHECK(t.size() == 9 && s.size() == 3);
    int64_t first = std::get<int64_t>(s[0]), owned = std::get<int64_t>(s[1]);
    bool renorm = std::get<bool>(s[2]);
    // logits, input, ids, weights, token_ids, offsets, positions, Q, scale
    const at::ScalarType types[] = {at::kBFloat16, at::kBFloat16, at::kInt,  at::kFloat, at::kInt,
                                    at::kInt,      at::kInt,      at::kChar, at::kFloat};
    for (int i = 0; i < 9; i++)
        cpu(t[i], types[i]);
    int64_t m = t[0].size(0);
    TORCH_CHECK(m > 0 && m <= 32 && first >= 0 && owned > 0 && owned <= 18 && first <= E - owned);
    TORCH_CHECK(t[0].sizes() == at::IntArrayRef({m, E}) && t[1].sizes() == at::IntArrayRef({m, H}));
    TORCH_CHECK(t[2].sizes() == at::IntArrayRef({m, K}) && t[3].sizes() == t[2].sizes() &&
                t[6].sizes() == t[2].sizes());
    TORCH_CHECK(t[4].numel() == m * K && t[5].numel() >= owned + 1 && t[7].sizes() == t[1].sizes() &&
                t[8].numel() == m);
    auto *logits = t[0].data_ptr<BF>();
    auto *x = t[1].data_ptr<BF>();
    auto *ids = t[2].data_ptr<int32_t>();
    auto *w = t[3].data_ptr<float>();
    auto *tok = t[4].data_ptr<int32_t>();
    auto *off = t[5].data_ptr<int32_t>();
    auto *pos = t[6].data_ptr<int32_t>();
    auto *q = t[7].data_ptr<int8_t>();
    auto *scale = t[8].data_ptr<float>();
    auto orig_route = [&]() { route(t[0], t[2], t[3], t[4], t[5], t[6], first, owned, renorm); };
    auto orig_quant = [&]() { kutacc::quant(m, H, reinterpret_cast<const bfloat16_t *>(x), H, q, H, scale); };
    std::atomic<bool> redo_route{false}, redo_quant{false};
    auto router = [&](int r) {
        if (!topk(logits + r * E, ids + r * K, w + r * K, renorm)) redo_route.store(true, std::memory_order_relaxed);
    };
    auto encode = [&](int r) {
        if (!quant(x + r * H, q + r * H, scale + r)) redo_quant.store(true, std::memory_order_relaxed);
    };
    kutacc::parallel_for(0, m, 1, [&](int64_t lo, int64_t hi) {
        for (int j = lo; j < hi; j++) {
            router(j);
            encode(j);
        }
    });
    if (redo_route.load(std::memory_order_relaxed))
        orig_route();
    else {
        int counts[18] = {};
        // Stable row-major expert assignment and padded offset tail.
        for (int z = 0; z < m * K; z++) {
            int e = ids[z] - first;
            if (unsigned(e) < owned) counts[e]++;
        }
        int cursor[18];
        off[0] = 0;
        for (int e = 0; e < owned; e++) {
            cursor[e] = off[e];
            off[e + 1] = off[e] + counts[e];
        }
        std::fill(off + owned + 1, off + t[5].numel(), off[owned]);
        std::fill(tok, tok + m * K, 0);
        for (int z = 0; z < m * K; z++) {
            int e = ids[z] - first;
            if (unsigned(e) < owned) {
                int at = cursor[e]++;
                tok[at] = z / K;
                pos[z] = at;
            } else
                pos[z] = -1;
        }
    }
    if (redo_quant.load(std::memory_order_relaxed)) orig_quant();
}
}  // namespace rq
extern "C" __attribute__((visibility("default"))) void q4_rq_dispatch(rq::T &t, const rq::S &s)
{
    rq::call(t, s);
}
