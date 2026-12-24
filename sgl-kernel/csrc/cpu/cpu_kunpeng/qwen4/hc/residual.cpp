#include "residual_math.inc"
#include <cstdlib>
namespace hc7 {
constexpr int H = 2048, W = 8192;
inline svuint32_t rne(svbool_t p, svfloat32_t v)
{
    // Use the architectural BF16 round-and-narrow and match Torch's NaN.
    auto u = svreinterpret_u32(svcvt_bf16_x(p, v));
    return svsel(svcmpuo(p, v, v), svdup_u32(0x7fc0), svand_x(p, u, 0xffffu));
}
inline svfloat32_t widen(svbool_t p, svuint32_t bits)
{
    return svreinterpret_f32(svlsl_x(p, bits, 16));
}
inline void mixture(int m, const BF *x, const BF *g, BF *out)
{
    constexpr int tile = 256;
    auto *tab = reinterpret_cast<const uint16_t *>(sigmoid_bf16_table());
    auto *src = reinterpret_cast<const uint16_t *>(x);
    auto *gate = reinterpret_cast<const uint16_t *>(g);
    auto *dst = reinterpret_cast<uint16_t *>(out);
    kutacc::parallel_for(0, m * (H / tile), 1, [&](int64_t lo, int64_t hi) {
        auto p = svptrue_b32();
        for (int pos = lo; pos < hi; pos++) {
            int row = pos / (H / tile), col = (pos * tile) % H;
#pragma unroll(2)
            for (int j = 0; j < tile; j += 16) {
                auto sum = svdup_f32(0);
#pragma unroll(4)
                for (int z = 0; z < 4; z++) {
                    int offset = (row * 4 + z) * H + col + j;
                    auto idx = svld1uh_u32(p, gate + offset);
                    auto a = widen(p, svld1uh_u32(p, src + offset));
                    auto b = widen(p, svld1uh_gather_u32index_u32(p, tab, idx));
                    sum = svadd_x(p, sum, widen(p, rne(p, svmul_x(p, a, b))));
                }
                svst1h_u32(p, dst + row * H + col + j, rne(p, svmul_x(p, sum, .25f)));
            }
        }
    });
}
inline void residual(int m, const BF *r, const BF *block, const BF *g, BF *y)
{
    auto *src = reinterpret_cast<const uint16_t *>(r);
    auto *branch = reinterpret_cast<const uint16_t *>(block);
    auto *dst = reinterpret_cast<uint16_t *>(y);
    constexpr int step = 512;
    constexpr int count = H / step;

    kutacc::parallel_for(0, m * 4 * count, 1, [&](int64_t lo, int64_t hi) {
        auto p = svptrue_b32();
        for (int pos = lo; pos < hi; pos++) {
            int k = pos / count, row = k / 4, start = pos % count * step;
            const float factor = float(g[k]);
            const uint16_t *a = src + k * H + start, *b = branch + row * H + start;
            uint16_t *out = dst + k * H + start;
#pragma unroll(4)
            for (int j = 0; j < step; j += 16) {
                {
                    if (j + 128 < step) {
                        svprfh(svptrue_b16(), a + j + 128, SV_PLDL1KEEP);
                        svprfh(svptrue_b16(), b + j + 128, SV_PLDL1KEEP);
                    }
                }
                auto v = widen(p, svld1uh_u32(p, b + j));
                auto x = widen(p, svld1uh_u32(p, a + j));
                auto prod = widen(p, rne(p, svmul_x(p, v, factor)));
                svst1h_u32(p, out + j, rne(p, svadd_x(p, x, prod)));
            }
        }
    });
}
using Tensors = std::vector<at::Tensor>;
using Args = std::vector<ScalarArg>;
template <int op>
void route(Tensors &t, Args &s)
{
    TORCH_CHECK(t.size() == (op == 0 ? 3 : 4) && s.size() == 1);
    auto h = std::get<int64_t>(s[0]);
    if (h != 4 || t[0].dim() != 2 || t[0].size(1) != W || t[0].size(0) > 65536 || svcntw() != 16 ||
        kutacc::get_thread_num() != 32) {
        if constexpr (op == 0)
            mix(t[0], t[1], t[2], h);
        else
            combine_prepared(t[0], t[1], t[2], t[3], h);
        return;
    }
    for (const auto &v : t)
        bf(v);
    int m = t[0].size(0);
    auto shape = [&](int i, int rows, int width) {
        return t[i].dim() == 2 && t[i].size(0) == rows && t[i].size(1) == width;
    };
    auto data = [&](int i) { return t[i].data_ptr<BF>(); };
    if constexpr (op == 0) {
        TORCH_CHECK(shape(1, m, W) && shape(2, m, H));
        mixture(m, data(0), data(1), data(2));
    } else {
        TORCH_CHECK(shape(1, m, H) && shape(2, m, 4) && shape(3, m, W));
        residual(m, data(0), data(1), data(2), data(3));
    }
}
}  // namespace hc7
extern "C" __attribute__((visibility("default"))) void q4_hc7_mix_dispatch(hc7::Tensors &t, hc7::Args &s)
{
    hc7::route<0>(t, s);
}
extern "C" __attribute__((visibility("default"))) void q4_hc7_prepared_dispatch(hc7::Tensors &t, hc7::Args &s)
{
    hc7::route<2>(t, s);
}
