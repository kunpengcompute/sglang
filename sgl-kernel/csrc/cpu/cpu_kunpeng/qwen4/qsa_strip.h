// Single-head BF16 Prefill. Worker-local state belongs to one row only.
// One strip per eight adjacent rows in the existing 4096-row permutation.
// The service selects this path only when the local mirror and SVE512 are available.
#pragma once
namespace qsa_strip {
constexpr int width = 256;
constexpr int block = 64;
struct alignas(64) State {
    float acc[width];
    float maximum, denom;
    int count;
};
struct Inputs {
    const BF* q;
    const BF* k;
    const BF* v;
    const int32_t* ids;
    const int32_t* counts;
    BF* out;
    const BF* local_k;
    const BF* local_v;
    const int32_t* table;
    int64_t q_stride, out_stride, slot_stride, key_rows, capacity;
    float scale;
    bool prefetch;
    inline int32_t slot(const int32_t* row, int pos) const {
        const auto n = row[pos];
        TORCH_CHECK(n >= 0 && n < key_rows, "QSA invalid physical KV slot");
        return n;
    }
    inline const BF* ptr(const BF* source, const BF* mirror, int32_t id) const {
        const int base = table[id / 64];
        return base >= 0 ? mirror + int64_t(base + id % 64) * width : source + int64_t(id) * width;
    }
    inline void hint(const int32_t* row, int j, int count) const {
        if (!prefetch || j + 4 >= count) return;
        const int idx = row[j + 4];
        if (idx < 0 || idx >= key_rows) return;
        const auto* key = ptr(k, local_k, idx);
        const auto* value = ptr(v, local_v, idx);
        for (int d = 0; d < width; d += 32) {
            __builtin_prefetch(key + d, 0, 3);
            __builtin_prefetch(value + d, 0, 3);
        }
    }
};
inline void weights(float z, State& s, float& a, float& b) {
    const float m = std::max(s.maximum, z);
    const float x = s.maximum - m, y = z - m;
    a = x == 0.f ? 1.f : std::exp(x);
    b = y == 0.f ? 1.f : std::exp(y);
    s.denom = s.denom * a + b;
    s.maximum = m;
}
struct Values {
    const BF* v[block];
    float a[block], b[block];
};

// Keep 16 independent accumulator vectors alive only across the PV loop.
// Never carry them across a scalar exp or a dot-product call.
__attribute__((noinline)) inline void pv(float* acc, const Values& tile, int length) {
    const auto pg = svptrue_b32();
#define Q4_COLS(OP)                                                                                            \
    OP(0) OP(1) OP(2) OP(3) OP(4) OP(5) OP(6) OP(7) OP(8) OP(9) OP(10) OP(11) OP(12) OP(13) OP(14) OP(15)
#define Q4_LOAD(i) auto z##i = svld1_f32(pg, acc + (i) * 16);
    Q4_COLS(Q4_LOAD)
#undef Q4_LOAD
    for (int j = 0; j < length; ++j) {
        const auto* p = reinterpret_cast<const uint16_t*>(tile.v[j]);
        const auto a = svdup_n_f32(tile.a[j]), b = svdup_n_f32(tile.b[j]);
#define Q4_UPDATE(i)                                                                                           \
    {                                                                                                          \
        const auto x = svld1uh_u32(pg, p + (i) * 16);                                                          \
        const auto v = svreinterpret_f32_u32(svlsl_n_u32_x(pg, x, 16));                                        \
        z##i = svmla_f32_x(pg, svmul_f32_x(pg, v, b), z##i, a);                                                \
    }
        Q4_COLS(Q4_UPDATE)
#undef Q4_UPDATE
    }
#define Q4_STORE(i) svst1_f32(pg, acc + (i) * 16, z##i);
    Q4_COLS(Q4_STORE)
#undef Q4_STORE
#undef Q4_COLS
}

template <bool Wide>
inline void advance(const Inputs& in, int64_t row, int first, State& s, int limit = block) {
    const auto* ids = in.ids + row * in.slot_stride;
    const auto* query = in.q + row * in.q_stride;
    const int end = std::min(first + limit, s.count);
    Values tile;
    for (int j = first; j < end; j += 8) {
        const int n = std::min(8, end - j);
        const BF* keys[8];
        const BF* values[8];
        float scores[8];
        for (int t = 0; t < n; ++t) {
            const int id = in.slot(ids, j + t);
            keys[t] = in.ptr(in.k, in.local_k, id);
            values[t] = in.ptr(in.v, in.local_v, id);
            in.hint(ids, j + t, s.count);
        }
        if (n == 8)
            dot8_bf16_d256(query, keys, scores);
        else
            for (int t = 0; t < n; ++t) scores[t] = dot_bf16(query, keys[t], width);
        for (int t = 0; t < n; ++t) {
            float a, b;
            weights(scores[t] * in.scale, s, a, b);
            if constexpr (Wide) {
                const int u = j - first + t;
                tile.a[u] = a;
                tile.b[u] = b;
                tile.v[u] = values[t];
            } else {
                for (int d = 0; d < width; ++d) s.acc[d] = s.acc[d] * a + float(values[t][d]) * b;
            }
        }
    }
    if constexpr (Wide) pv(s.acc, tile, end - first);
}

template <int Rows, bool Wide, int Step = block>
__attribute__((noinline)) void run(const Inputs& in, int64_t begin, int64_t end) {
    static_assert(Rows == 8 || Rows == 1);
    State state[Rows];
    for (int64_t pos = begin; pos < end;) {
        const int count = int(std::min<int64_t>(Rows - pos % Rows, end - pos));
        const int64_t r0 = (pos % 128) / 8 * 256 + pos / 128 * 8 + pos % 8;
        int longest = 0;
        for (int i = 0; i < count; ++i) {
            auto& s = state[i];
            s.count = in.counts[r0 + i];
            TORCH_CHECK(s.count >= 0 && s.count <= in.capacity, "QSA bad row count");
            longest = std::max(longest, s.count);
            s.maximum = -INFINITY;
            s.denom = 0.f;
            std::fill_n(s.acc, width, 0.f);
        }
        // Revisit a nearby query before streaming through the whole KV list.
        static_assert(Step > 0 && Step <= block);
        for (int t = 0; t < longest; t += Step)
            for (int i = 0; i < count; ++i)
                if (t < state[i].count) advance<Wide>(in, r0 + i, t, state[i], Step);
        for (int i = 0; i < count; ++i) {
            const auto& s = state[i];
            auto* dst = in.out + (r0 + i) * in.out_stride;
            const float inv = s.denom > 0 ? 1.f / s.denom : 0.f;
            for (int d = 0; d < width; ++d) dst[d] = BF(s.acc[d] * inv);
        }
        pos += count;
    }
}
} // namespace qsa_strip

namespace qsa_strip {
// Only for a physically validated slot list. The preceding QK pass has
// already validated every slot. Keep the original multiply then FMA order.
__attribute__((noinline)) inline void columns32(const BF* v, int64_t stride, const int32_t* ids, const float* a,
                                                const float* b, int n, float* dst) {
    const auto pg = svptrue_b32();
    auto z0 = svdup_f32(0.f), z1 = svdup_f32(0.f);
    for (int j = 0; j < n; ++j) {
        if (j + 8 < n) __builtin_prefetch(v + stride * ids[j + 8], 0, 1);
        const auto* p = reinterpret_cast<const uint16_t*>(v + stride * ids[j]);
        const auto l = svreinterpret_f32_u32(svlsl_n_u32_x(pg, svld1uh_u32(pg, p), 16));
        const auto h = svreinterpret_f32_u32(svlsl_n_u32_x(pg, svld1uh_u32(pg, p + 16), 16));
        const auto aa = svdup_f32(a[j]), bb = svdup_f32(b[j]);
        z0 = svmla_f32_x(pg, svmul_f32_x(pg, bb, l), z0, aa);
        z1 = svmla_f32_x(pg, svmul_f32_x(pg, bb, h), z1, aa);
    }
    svst1_f32(pg, dst, z0);
    svst1_f32(pg, dst + 16, z1);
}
} // namespace qsa_strip
