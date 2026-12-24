// One 2048-wide branch per work item. Both the BF16 residual and the BF16
// normalized output stay live, preserving the next layer's residual skip.
#include "norm_kernel.h"
namespace hc10 {
void apply(int m, bool pre, const BF *residual, const BF *x, const BF *block, const BF *inject, const BF *gamma,
           float eps, BF *r, BF *n, int step)
{
    auto table = pre ? nullptr : sigmoid_bf16_table();
    const int units = m * 4;
    kutacc::parallel_for(0, units, 1, [&](int64_t lo, int64_t hi) {
        for (int k = lo; k < hi; ++k) {
            int j = k;
            int row = j / 4, b = j % 4;
            float gate;
            if (pre)
                gate = float(x[j]);
            else {
                auto dot = hc_inject_dot(x + row * W, inject + b * W, W);
                BF arg(rounded(dot) * .25f);
                gate = rounded(2.f * float(table[arg.x]));
            }
            branch(residual + j * H, block + row * step * H, gamma + b * H, gate, eps, r + j * H, n + j * H);
        }
    });
}
void call(T &t, const S &s)
{
    // pre carries an Mx4 gate matrix instead of Mx8192 normalized rows
    // and the block injection weight.
    TORCH_CHECK(s.size() == 2 || s.size() == 3);
    bool pre = std::get<bool>(s[0]);
    float eps = std::get<double>(s[1]);
    TORCH_CHECK(t.size() == (pre ? 6 : 7));
    auto m = t[0].size(0);
    int idx = pre ? 3 : 4;
    TORCH_CHECK(m > 0 && m <= 32 && t[0].dim() == 2 && t[0].size(1) == W && t[1].numel() == m * (pre ? 4 : W));
    // Keep the full contiguous producer as a graph input. No sliced tensor
    // crosses the replay boundary. A rank scalar opts into interleaved rows.
    const bool interleaved = s.size() == 3;
    const int64_t rank = interleaved ? std::get<int64_t>(s[2]) : 0;
    TORCH_CHECK(t[2].dim() == 2 && t[2].size(1) == H && t[2].size(0) % m == 0);
    const int64_t step = t[2].size(0) / m;
    TORCH_CHECK(rank >= 0 && rank < step && step <= 1024);
    TORCH_CHECK(interleaved ? pre : step == 1);
    TORCH_CHECK(t[2].numel() == m * step * H && (pre || t[3].numel() == 4 * W) && t[idx].numel() == W);
    TORCH_CHECK(t[idx + 1].sizes() == t[0].sizes() && t[idx + 2].sizes() == t[0].sizes());
    for (auto &a : t)
        bf(a);
    auto data = [&](int j) { return t[j].data_ptr<BF>(); };
    apply(m, pre, data(0), data(1), data(2) + rank * H, pre ? nullptr : data(3), data(idx), eps, data(idx + 1),
          data(idx + 2), int(step));
}
}  // namespace hc10
extern "C" __attribute__((visibility("default"))) void q4_hc_norm_dispatch(hc10::T &t, const hc10::S &s)
{
    hc10::call(t, s);
}
