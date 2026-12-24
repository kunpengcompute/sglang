// FP32 block recurrence. Included inside qwen36_gdn_decode.cpp's
// private namespace, after the existing BF16 and pre-token snapshot helpers.
// Original public workspace and checkpoint ABIs are unchanged. Scratch is a
// bounded worker stack object, not persistent state or a graph pool allocation.
constexpr int64_t kGdnSmeBlock = 16;
constexpr int64_t kGdnSmeKey = 128;
struct alignas(64) GdnSmeScratch {
    float qt[kGdnSmeKey * kGdnSmeBlock];
    float kt[kGdnSmeKey * kGdnSmeBlock];
    float kk[kGdnSmeBlock * kGdnSmeBlock];
    float qk[kGdnSmeBlock * kGdnSmeBlock];
    float ks[kGdnSmeBlock * kGdnSmeBlock];
    float qs[kGdnSmeBlock * kGdnSmeBlock];
    float delta[kGdnSmeBlock * kGdnSmeBlock];
    float weighted[kGdnSmeBlock * kGdnSmeBlock];
    float a[kGdnSmeBlock * kGdnSmeBlock];
    float product[kGdnSmeBlock * kGdnSmeBlock];
    float decay[kGdnSmeBlock];
    float beta[kGdnSmeBlock];
    float prefix[kGdnSmeBlock];
};

__attribute__((target("sme"))) inline bool gdn_sme_vl512() {
    return svcntsw() == 16;
}

__attribute__((always_inline, target("sme"))) inline svfloat32_t gdn_sme_load_bf16(
    svbool_t pg, const uint16_t *source) __arm_streaming {
    return svreinterpret_f32_u32(svlsl_n_u32_x(pg, svld1uh_u32(pg, source), 16));
}

__attribute__((always_inline, target("sme"))) inline void gdn_sme_store_bf16(
    svbool_t pg, uint16_t *target, svfloat32_t value) __arm_streaming {
    const auto bits = svreinterpret_u32_f32(value);
    const auto lsb = svand_n_u32_x(pg, svlsr_n_u32_x(pg, bits, 16), 1);
    const auto rounded = svadd_u32_x(pg, svadd_n_u32_x(pg, bits, 0x7fffu), lsb);
    svst1h_u32(pg, target, svlsr_n_u32_x(pg, rounded, 16));
}

// A is K-major so each Z load supplies one column of A, while B is row-major.
// A single ZA32 tile is 16x16 at the admitted streaming VL512. All operands
// and accumulators are FP32; there is no BF16 state or delta conversion.
__attribute__((always_inline, target("sme"))) inline void gdn_sme_mm16(
    const float *a, int64_t lda, const float *b, int64_t ldb,
    float *c, int64_t ldc, int64_t m, int64_t n, int64_t k)
    __arm_streaming __arm_inout("za") {
    const auto pm = svwhilelt_b32(int64_t(0), m);
    const auto pn = svwhilelt_b32(int64_t(0), n);
    svzero_za();
    for (int64_t j = 0; j < k; ++j)
        svmopa_za32_f32_m(0, pm, pn, svld1_f32(pm, a + j * lda),
                         svld1_f32(pn, b + j * ldb));
    for (int64_t i = 0; i < m; ++i)
        svst1_f32(pn, c + i * ldc,
                  svread_hor_za32_f32_m(svdup_f32(0.0f), pn, 0, uint32_t(i)));
}

// Independent products retain their own increasing-K accumulation order.
// Share the right operand and interleave ZA0/ZA1, with one ZA clear per pair.
__attribute__((always_inline, target("sme"))) inline void gdn_sme_mm16_pair(
    const float *a0, const float *a1, int64_t lda, const float *b, int64_t ldb,
    float *c0, float *c1, int64_t ldc, int64_t m, int64_t n, int64_t k)
    __arm_streaming __arm_inout("za") {
    const auto pm = svwhilelt_b32(int64_t(0), m);
    const auto pn = svwhilelt_b32(int64_t(0), n);
    svzero_za();
    for (int64_t j = 0; j < k; ++j) {
        const auto rhs = svld1_f32(pn, b + j * ldb);
        svmopa_za32_f32_m(0, pm, pn, svld1_f32(pm, a0 + j * lda), rhs);
        svmopa_za32_f32_m(1, pm, pn, svld1_f32(pm, a1 + j * lda), rhs);
    }
    for (int64_t i = 0; i < m; ++i) {
        svst1_f32(pn, c0 + i * ldc,
            svread_hor_za32_f32_m(svdup_f32(0.0f), pn, 0, uint32_t(i)));
        svst1_f32(pn, c1 + i * ldc,
            svread_hor_za32_f32_m(svdup_f32(0.0f), pn, 1, uint32_t(i)));
    }
}


__attribute__((always_inline, target("sme"))) inline void gdn_sme_pack_qk(
    const uint16_t *q, const uint16_t *k, const float *qs, const float *ks,
    int64_t start, int64_t count, int64_t qh, int64_t q_heads, GdnSmeScratch &s)
    __arm_streaming {
    for (int64_t d = 0; d < 128; ++d) {
#pragma clang loop vectorize(disable) interleave(disable)
        for (int64_t i = 0; i < count; ++i) {
            const auto token = start + i, off = (token * q_heads + qh) * 128 + d;
            s.qt[d * 16 + i] = bf16_to_float(q[off]) * qs[token * q_heads + qh];
            s.kt[d * 16 + i] = bf16_to_float(k[off]) * ks[token * q_heads + qh];
        }
    }
}

__arm_new("za") __attribute__((target("sme")))
void gdn_sme_prepare_common(const uint16_t *q, const uint16_t *k,
    const float *qs, const float *ks, int64_t start, int64_t count,
    float *common, GdnSmeScratch &s) __arm_streaming {
    gdn_sme_pack_qk(q, k, qs, ks, start, count, 0, 1, s);
    // Inactive tails stay initialized, including diagnostic copies of the tile.
    for (int64_t i = 0; i < 512; i += 16)
        svst1_f32(svptrue_b32(), common + i, svdup_f32(0));
    gdn_sme_mm16_pair(s.kt, s.qt, 16, s.kt, 16,
                     common, common + 256, 16, count, count, 128);
}

// Ordinary ABI entry lets the domain callback remain non-streaming.
__attribute__((target("sme")))
void gdn_prepare_common_call(const uint16_t *q, const uint16_t *k,
    const float *qs, const float *ks, int64_t start, int64_t count, float *common) {
    GdnSmeScratch scratch;
    gdn_sme_prepare_common(q, k, qs, ks, start, count, common, scratch);
}


__arm_new("za") __attribute__((target("sme")))
void gdn_sme_chunk16(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                     const float *qscale, const float *kscale, float *state,
                     uint16_t *output, int64_t start, int64_t count,
                     int64_t qh, int64_t vh, int64_t q_heads,
                     int64_t v_heads, int64_t value_dim, int64_t first,
                     GdnSmeScratch &s, const float *common, bool dual, bool transpose) __arm_streaming {
    const auto pv = svptrue_b32();
#ifdef SGLANG_KUTACC_GDN_TILES
    const bool full = transpose && count == 16;
    if (full)
        kutacc::tiles::gdn_pack_full16(q, k, qscale, kscale, start, qh, q_heads, s.qt, s.kt);
    else
#endif
        gdn_sme_pack_qk(q, k, qscale, kscale, start, count, qh, q_heads, s);
    if (common) {
        for (int64_t i = 0; i < 256; i += 16) {
            svst1_f32(pv, s.kk + i, svld1_f32(pv, common + i));
            svst1_f32(pv, s.qk + i, svld1_f32(pv, common + 256 + i));
        }
    } else if (dual) {
        gdn_sme_mm16_pair(s.kt, s.qt, 16, s.kt, 16,
                         s.kk, s.qk, 16, count, count, 128);
    } else {
        gdn_sme_mm16(s.kt, 16, s.kt, 16, s.kk, 16, count, count, 128);
        gdn_sme_mm16(s.qt, 16, s.kt, 16, s.qk, 16, count, count, 128);
    }
    if (dual) {
        gdn_sme_mm16_pair(s.kt, s.qt, 16, state + first, value_dim,
                         s.ks, s.qs, 16, count, 16, 128);
    } else {
        gdn_sme_mm16(s.kt, 16, state + first, value_dim, s.ks, 16, count, 16, 128);
        gdn_sme_mm16(s.qt, 16, state + first, value_dim, s.qs, 16, count, 16, 128);
    }

    // D_i = beta_i (v_i - E_i k_i^T S0)
    //       - sum_{j<i} beta_i R_ij (k_i^T k_j) D_j.
    // R_ij is a short product of the original per-token exp(g), never E_i/E_j
    // (which could be 0/0 for strong decay). Forward substitution is FP32.
#ifdef SGLANG_KUTACC_GDN_TILES
    if (full) kutacc::tiles::gdn_scale_full16(s.qk, s.kk, s.a, s.beta, s.decay);
#else
    constexpr bool full = false;
#endif
    float cumulative = 1.0f;
    for (int64_t i = 0; i < count; ++i) {
        cumulative *= s.decay[i];
        s.prefix[i] = cumulative;
        if (!full) {
            float ratio = 1.0f;
            for (int64_t j = i; j >= 0; --j) {
                s.qk[i * 16 + j] *= ratio;
                s.kk[i * 16 + j] *= s.beta[i] * ratio;
                ratio *= s.decay[j];
            }
        }
        const auto vv = gdn_sme_load_bf16(
            pv, v + ((start + i) * v_heads + vh) * value_dim + first);
        auto d = svmul_f32_x(pv, svsub_f32_x(pv, vv,
                    svmul_n_f32_x(pv, svld1_f32(pv, s.ks + i * 16), cumulative)),
                    svdup_f32(s.beta[i]));
        if (!full) {
            for (int64_t j = 0; j < i; ++j)
                d = svmls_n_f32_x(pv, d, svld1_f32(pv, s.delta + j * 16), s.kk[i * 16 + j]);
        }
        svst1_f32(pv, s.delta + i * 16, d);
        // Future tokens are causally masked before the O matrix multiply.
        if (!full) {
            for (int64_t j = i + 1; j < count; ++j)
                s.qk[i * 16 + j] = 0.0f;
        }
    }

#ifdef SGLANG_KUTACC_GDN_TILES
    if (full) kutacc::tiles::gdn_solve_full16(s.delta, s.kk);
#endif

    // O = diag(E) Q S0 + lower(R .* QK^T) D. Pack only the small score
    // matrix into K-major A; no full-history scores or persistent KV copies.
    if (!full) {
        for (int64_t j = 0; j < count; ++j)
            for (int64_t i = 0; i < count; ++i)
                s.a[j * 16 + i] = s.qk[i * 16 + j];
    }
    gdn_sme_mm16(s.a, 16, s.delta, 16, s.product, 16, count, 16, count);
    for (int64_t i = 0; i < count; ++i) {
        const auto o = svmla_n_f32_x(pv, svld1_f32(pv, s.product + i * 16),
                                     svld1_f32(pv, s.qs + i * 16), s.prefix[i]);
        gdn_sme_store_bf16(pv, output + ((start + i) * v_heads + vh) * value_dim + first, o);
    }

    // S_end = E_end S0 + K^T diag(R_end,j) D. Each value-column worker owns
    // its disjoint S slice. Current S stays FP32 across chunks and checkpoints.
    float ratio = 1.0f;
    for (int64_t j = count - 1; j >= 0; --j) {
        svst1_f32(pv, s.weighted + j * 16,
                  svmul_n_f32_x(pv, svld1_f32(pv, s.delta + j * 16), ratio));
        ratio *= s.decay[j];
    }
    // Q is dead after QS. Reuse its existing scratch for the second A/C;
    // pairing two key-row blocks does not add a worker buffer or change stripes.
    for (int64_t base = 0; base < 128; base += dual ? 32 : 16) {
        auto *a2 = s.qt, *product2 = s.qt + 256;
#ifdef SGLANG_KUTACC_GDN_TILES
        if (full) {
            kutacc::tiles::transpose16(s.kt + base * 16, s.a);
            if (dual) kutacc::tiles::transpose16(s.kt + (base + 16) * 16, a2);
        } else
#endif
        {
            for (int64_t j = 0; j < count; ++j)
                for (int64_t d = 0; d < 16; ++d) {
                    s.a[j * 16 + d] = s.kt[(base + d) * 16 + j];
                    if (dual) a2[j * 16 + d] = s.kt[(base + 16 + d) * 16 + j];
                }
        }
        if (dual)
            gdn_sme_mm16_pair(s.a, a2, 16, s.weighted, 16,
                             s.product, product2, 16, 16, 16, count);
        else
            gdn_sme_mm16(s.a, 16, s.weighted, 16, s.product, 16, 16, 16, count);
        for (int64_t d = 0; d < (dual ? 32 : 16); ++d) {
            float *row = state + (base + d) * value_dim + first;
            const float *product = d < 16 ? s.product + d * 16 : product2 + (d - 16) * 16;
            const auto updated = svmla_n_f32_x(pv, svld1_f32(pv, product),
                                               svld1_f32(pv, row), s.prefix[count - 1]);
            svst1_f32(pv, row, updated);
        }
    }

}

// The ordinary ABI boundary owns streaming-mode transitions once per block,
// not once per token or matrix tile. libm and snapshot helpers remain outside
// streaming mode. Stack lifetime is precisely one column worker's invocation.
__attribute__((target("sme")))
void gdn_prefill_columns16_sme(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                              const float *g, const float *beta, float *state,
                              uint16_t *output, const float *qs, const float *ks,
                              int64_t start, int64_t end, int64_t q_heads,
                              int64_t v_heads, int64_t value_dim, int64_t qh,
                              int64_t vh, int64_t first, TrackCursor &track,
                              const float *common = nullptr, const float *decays = nullptr,
                              bool dual = false) {
    GdnSmeScratch scratch;
    static const bool transpose = [] {
        const auto *mode = std::getenv("SGLANG_KUNPENG_QWEN_GDN_TRANSPOSE");
        const auto *model = std::getenv("SGLANG_KUNPENG_QWEN4");
        return model && !std::strcmp(model, "1") && mode && !std::strcmp(mode, "4");
    }();
    for (int64_t token = start; token < end;) {
        snapshot_tracked_state(track, token, state, 128, value_dim, first, 16);
        int64_t stop = std::min(token + kGdnSmeBlock, end);
        if (track.remaining != 0) {
            const int64_t next = track.tokens == nullptr ? track.single_token
                                                        : track.token_base + *track.tokens;
            if (next > token && next < stop)
                stop = next; // preserve the existing exclusive-prefix snapshot
        }
        for (int64_t i = 0; i < stop - token; ++i) {
            scratch.decay[i] = decays ? decays[(token + i) * v_heads + vh]
                                    : std::exp(g[(token + i) * v_heads + vh]);
            scratch.beta[i] = beta[(token + i) * v_heads + vh];
        }
        gdn_sme_chunk16(q, k, v, qs, ks, state, output, token, stop - token,
                        qh, vh, q_heads, v_heads, value_dim, first, scratch,
                        common ? common + (token / 16) * 512 : nullptr, dual, transpose);
        token = stop;
    }
}
