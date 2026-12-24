// Included by qwen4_hc_ple.cpp. All result storage belongs to the GraphOp caller.
namespace {
void q4_silu(at::Tensor x, at::Tensor y, double scale) {
    bf(x);
    bf(y);
    TORCH_CHECK(x.sizes() == y.sizes());
    auto* src = x.data_ptr<BF>();
    auto* dst = y.data_ptr<BF>();
    const auto* lut = silu_bf16_table();
    kutacc::parallel_for(0, x.numel(), 256, [&](int64_t lo, int64_t hi) {
        for (auto i = lo; i < hi; ++i) dst[i] = lut[BF(float(src[i]) * float(scale)).x];
    });
}
void q4_sigmul(at::Tensor x, at::Tensor gate, at::Tensor y) {
    bf(x);
    bf(gate);
    bf(y);
    TORCH_CHECK(x.sizes() == gate.sizes() && x.sizes() == y.sizes());
    auto* src = x.data_ptr<BF>();
    auto* g = gate.data_ptr<BF>();
    auto* dst = y.data_ptr<BF>();
    const auto* lut = sigmoid_bf16_table();
    kutacc::parallel_for(0, x.numel(), 256, [&](int64_t lo, int64_t hi) {
#if defined(__ARM_FEATURE_SVE)
        for (int64_t i = lo; i < hi; i += svcntw()) {
            const auto pg = svwhilelt_b32(i, hi);
            const auto idx = svld1uh_u32(pg, reinterpret_cast<const uint16_t*>(g + i));
            const auto bits = svld1uh_gather_u32index_u32(pg, reinterpret_cast<const uint16_t*>(lut), idx);
            const auto arg = svld1uh_u32(pg, reinterpret_cast<const uint16_t*>(src + i));
            const auto result = svmul_f32_x(pg, svreinterpret_f32_u32(svlsl_n_u32_x(pg, bits, 16)),
                                            svreinterpret_f32_u32(svlsl_n_u32_x(pg, arg, 16)));
            svst1h_u32(pg, reinterpret_cast<uint16_t*>(dst + i), qwen4_bf16_rne_bits(pg, result));
        }
#else
  for(auto i=lo;i<hi;++i) dst[i]=BF(float(src[i])*float(lut[g[i].x]));
#endif
    });
}
void q4_join(at::Tensor hist, at::Tensor x, at::Tensor y) {
    bf(hist);
    bf(y);
    TORCH_CHECK(x.device().is_cpu() && x.dim() == 2 && hist.dim() == 3 && hist.size(0) == 1 &&
                hist.size(1) == x.size(0) &&
                y.sizes() == at::IntArrayRef({1, x.size(0), hist.size(2) + x.size(1)}));
    auto* a = hist.data_ptr<BF>();
    auto* b = x.data_ptr<BF>();
    auto* out = y.data_ptr<BF>();
    const auto n = hist.size(2), m = x.size(1), sc = x.stride(0), st = x.stride(1);
    kutacc::parallel_for(0, x.size(0), 1, [&](int64_t lo, int64_t hi) {
        for (auto j = lo; j < hi; ++j) {
            auto* d = out + j * (m + n);
            std::copy_n(a + j * n, n, d);
            for (int64_t t = 0; t < m; ++t) d[n + t] = b[j * sc + t * st];
        }
    });
}
} // namespace
extern "C" __attribute__((visibility("default"))) void qwen4_silu_dispatch(std::vector<at::Tensor>& t,
                                                                           std::vector<ScalarArg>& s) {
    q4_silu(t[0], t[1], std::get<double>(s[0]));
}
extern "C" __attribute__((visibility("default"))) void qwen4_sigmul_dispatch(std::vector<at::Tensor>& t,
                                                                             std::vector<ScalarArg>& s) {
    q4_sigmul(t[0], t[1], t[2]);
}
extern "C" __attribute__((visibility("default"))) void qwen4_join_dispatch(std::vector<at::Tensor>& t,
                                                                           std::vector<ScalarArg>& s) {
    q4_join(t[0], t[1], t[2]);
}
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("qwen4_silu(Tensor x, float scale)->Tensor");
    m.def("qwen4_sigmul(Tensor x, Tensor gate)->Tensor");
    m.def("qwen4_join(Tensor hist, Tensor x)->Tensor");
}
TORCH_LIBRARY_IMPL(sgl_kernel, CPU, m) {
    m.impl("qwen4_silu", [](at::Tensor x, double scale) {
        auto y = at::empty(x.sizes(), x.options());
        q4_silu(x, y, scale);
        return y;
    });
    m.impl("qwen4_sigmul", [](at::Tensor x, at::Tensor gate) {
        auto y = at::empty(x.sizes(), x.options());
        q4_sigmul(x, gate, y);
        return y;
    });
    m.impl("qwen4_join", [](at::Tensor hist, at::Tensor x) {
        auto y = at::empty({1, x.size(0), hist.size(2) + x.size(1)}, x.options());
        q4_join(hist, x, y);
        return y;
    });
}

void bf16_gemm_pack_kunpeng(at::Tensor, at::Tensor, int64_t, int64_t);
extern "C" __attribute__((visibility("default"))) void qwen4_silu_pack_dispatch(std::vector<at::Tensor>& t,
                                                                                std::vector<ScalarArg>& s) {
    q4_silu(t[0], t[1], std::get<double>(s[0]));
    bf16_gemm_pack_kunpeng(t[1], t[2], t[0].size(0), std::get<int64_t>(s[1]));
}
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("qwen4_silu_pack(Tensor x,float scale,int tk)->(Tensor,Tensor)");
}
TORCH_LIBRARY_IMPL(sgl_kernel, CPU, m) {
    m.impl("qwen4_silu_pack", [](at::Tensor x, double scale, int64_t tk) {
        auto temp = at::empty(x.sizes(), x.options()), out = at::empty(x.sizes(), x.options());
        q4_silu(x, temp, scale);
        bf16_gemm_pack_kunpeng(temp, out, x.size(0), tk);
        return std::make_tuple(temp, out);
    });
}

// The fixed destination is explicit: no [B,8192] graph intermediate.
namespace {
void q4_tail_into(at::Tensor x, at::Tensor qsl, at::Tensor y) {
    bf(x);
    bf(y);
    TORCH_CHECK(x.dim() == 2 && y.dim() == 2 && x.size(1) == y.size(1) && qsl.dim() == 1 &&
                qsl.numel() == y.size(0) + 1 && qsl.is_contiguous() && qsl.device().is_cpu() &&
                qsl.scalar_type() == at::kInt);
    auto* offsets = qsl.data_ptr<int32_t>();
    auto* src = x.data_ptr<BF>();
    auto* dst = y.data_ptr<BF>();
    for (int64_t i = 0; i < y.size(0); ++i) {
        const int64_t end = offsets[i + 1];
        TORCH_CHECK(end >= offsets[i] && end >= 0 && end <= x.size(0) && x.size(0) > 0);
        // cumsum(lengths)-1 gives -1 for an initial empty segment.
        const auto row = end == 0 ? x.size(0) - 1 : end - 1;
        std::memcpy(dst + i * y.size(1), src + row * x.size(1), x.size(1) * sizeof(BF));
    }
}
} // namespace
extern "C" __attribute__((visibility("default"))) void qwen4_tail_into_dispatch(std::vector<at::Tensor>& t,
                                                                                std::vector<ScalarArg>&) {
    q4_tail_into(t[0], t[1], t[2]);
}
TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("qwen4_tail_into(Tensor x,Tensor qsl,Tensor(a!) output)->()", &q4_tail_into);
}
