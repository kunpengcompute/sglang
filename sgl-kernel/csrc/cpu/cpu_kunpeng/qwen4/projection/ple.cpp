#include "ple_math.inc"
#include <cstdlib>
namespace q4pc {
template <bool fast>
inline svuint32_t round_value(svbool_t p, svfloat32_t f)
{
    if constexpr (!fast) return qwen4_bf16_rne_bits(p, f);
    auto u = svreinterpret_u32(svcvt_bf16_x(p, f));
    return svsel(svcmpuo(p, f, f), svdup_u32(0x7fc0u), svand_x(p, u, 0xffffu));
}
#include "ple_block.inc"
using T = std::vector<at::Tensor>;
using Args = std::vector<ScalarArg>;
static void route(T &t, const Args &s)
{
    TORCH_CHECK(t.size() == 10 && s.size() == 2);
    auto m = t[0].size(0);
    auto dil = std::get<int64_t>(s[0]);
    auto verify = std::get<bool>(s[1]);
    const bool fallback = (verify || m < 64 || dil != 3 || t[0].dim() != 2 || t[0].size(1) != 8192 ||
                           t[2].numel() != 4 * 8192 || t[4].numel() != 1 || t[5].numel() != 1 || t[3].numel() != 2 ||
                           read_i(t[3], 0) != 0 || read_i(t[3], 1) != m || read_i(t[4], 0) < 0 || read_i(t[5], 0) < 0);
    using Kernel = decltype(&conv);
    Kernel kernel = fallback ? &conv : &blocked<32, true>;
    kernel(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[9], dil, verify, t[8]);
}
}  // namespace q4pc
extern "C" __attribute__((visibility("default"))) void q4_pc_dispatch(q4pc::T &t, const q4pc::Args &s)
{
    q4pc::route(t, s);
}
