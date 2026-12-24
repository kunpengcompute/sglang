#include <algorithm>
#include <arm_sve.h>
#include <arm_sme.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdlib>
#include <vector>

#include <kutacc.h>
#if __has_include(<kutacc_gdn_sme.h>)
#include <kutacc_gdn_sme.h>
#define SGLANG_KUTACC_GDN_TILES
#endif

namespace {

inline float bf16_to_float(uint16_t value) {
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

inline uint16_t float_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t rounding_bias = 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline float softplus(float x) {
    if (x > 20.0f)
        return x;
    if (x < -20.0f)
        return std::exp(x);
    return std::log1p(std::exp(x));
}

// Exact width32/VL512 specialization. The public ABI and generic loop remain.
inline svfloat32_t load_bf16_columns16(svbool_t pg, const uint16_t *source) {
    return svreinterpret_f32_u32(svlsl_n_u32_x(pg, svld1uh_u32(pg, source), 16));
}

inline void store_bf16_columns16(svbool_t pg, uint16_t *target, svfloat32_t value) {
    const svuint32_t bits = svreinterpret_u32_f32(value);
    const svuint32_t lsb = svand_n_u32_x(pg, svlsr_n_u32_x(pg, bits, 16), 1);
    const svuint32_t rounded = svadd_u32_x(pg, svadd_n_u32_x(pg, bits, 0x7fffu), lsb);
    svst1h_u32(pg, target, svlsr_n_u32_x(pg, rounded, 16));
}

// Copy the current (pre-token) recurrent state slice of one head into the
// per-sequence snapshot buffer used by the mamba prefix cache. Layout matches
// ssm_states rows: [v_heads, key_dim, value_dim].
inline void snapshot_head_state(float *destination, const float *head_state, int64_t key_dim,
                                int64_t value_dim, int64_t first, int64_t width) {
    float *destination_first = destination + first;
    for (int64_t kd = 0; kd < key_dim; ++kd) {
        std::memcpy(destination_first + kd * value_dim, head_state + kd * value_dim + first,
                    static_cast<size_t>(width) * sizeof(float));
    }
}

struct TrackCursor {
    float *head;
    const int32_t *tokens;
    int64_t remaining;
    int64_t single_token;
    int64_t token_base;
    int64_t head_stride;
};

inline void snapshot_tracked_state(TrackCursor &track, int64_t token, const float *head_state,
                                   int64_t key_dim, int64_t value_dim, int64_t first,
                                   int64_t width) {
    if (track.remaining == 0)
        return;
    const int64_t track_token =
        track.tokens == nullptr ? track.single_token : track.token_base + *track.tokens;
    if (token != track_token)
        return;
    snapshot_head_state(track.head, head_state, key_dim, value_dim, first, width);
    if (track.tokens == nullptr) {
        track.remaining = 0;
    } else {
        ++track.tokens;
        --track.remaining;
        track.head += track.head_stride;
    }
}

#include "qwen_gdn_prefill_sme.h"

inline void gdn_prefill_columns32_register(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                                           const float *g, const float *beta, float *head_state,
                                           uint16_t *output, const float *qs, const float *ks,
                                           int64_t start, int64_t end, int64_t q_heads,
                                           int64_t v_heads, int64_t key_dim, int64_t value_dim,
                                           int64_t qh, int64_t vh, int64_t first, float *memory,
                                           float *delta, float *acc, TrackCursor &track) {
    const svbool_t pg = svptrue_b32();
    for (int64_t token = start; token < end; ++token) {
        snapshot_tracked_state(track, token, head_state, key_dim, value_dim, first, 32);
        const int64_t qb = (token * q_heads + qh) * key_dim;
        const int64_t vb = (token * v_heads + vh) * value_dim + first;
        const float decay = std::exp(g[token * v_heads + vh]);
        const svfloat32_t decay_v = svdup_n_f32(decay);
        svfloat32_t memory0 = svdup_n_f32(0.0f);
        svfloat32_t memory1 = svdup_n_f32(0.0f);
        for (int64_t kd = 0; kd < key_dim; ++kd) {
            const float kv = bf16_to_float(k[qb + kd]) * ks[token * q_heads + qh];
            const float *sr = head_state + kd * value_dim + first;
            const svfloat32_t kv_v = svdup_n_f32(kv);
            const svfloat32_t state_decay0 = svmul_f32_x(pg, decay_v, svld1_f32(pg, sr));
            const svfloat32_t state_decay1 = svmul_f32_x(pg, decay_v, svld1_f32(pg, sr + 16));
            // Match baseline FMAD(stateDecay, kv, memory), with no kd reassociation.
            memory0 = svmad_f32_x(pg, state_decay0, kv_v, memory0);
            memory1 = svmad_f32_x(pg, state_decay1, kv_v, memory1);
        }
        svst1_f32(pg, memory, memory0);
        svst1_f32(pg, memory + 16, memory1);
        const svfloat32_t beta_v = svdup_n_f32(beta[token * v_heads + vh]);
        const svfloat32_t delta0 =
            svmul_f32_x(pg, svsub_f32_x(pg, load_bf16_columns16(pg, v + vb), memory0), beta_v);
        const svfloat32_t delta1 =
            svmul_f32_x(pg, svsub_f32_x(pg, load_bf16_columns16(pg, v + vb + 16), memory1), beta_v);
        svst1_f32(pg, delta, delta0);
        svst1_f32(pg, delta + 16, delta1);
        svfloat32_t acc0 = svdup_n_f32(0.0f);
        svfloat32_t acc1 = svdup_n_f32(0.0f);
        for (int64_t kd = 0; kd < key_dim; ++kd) {
            const float kv = bf16_to_float(k[qb + kd]) * ks[token * q_heads + qh];
            const float qv = bf16_to_float(q[qb + kd]) * qs[token * q_heads + qh];
            float *sr = head_state + kd * value_dim + first;
            const svfloat32_t kv_v = svdup_n_f32(kv);
            const svfloat32_t qv_v = svdup_n_f32(qv);
            // Match baseline FMUL(kv,delta), FMLA(product,decay,state), FMLA(acc,qv,updated).
            const svfloat32_t updated0 =
                svmla_f32_x(pg, svmul_f32_x(pg, kv_v, delta0), decay_v, svld1_f32(pg, sr));
            const svfloat32_t updated1 =
                svmla_f32_x(pg, svmul_f32_x(pg, kv_v, delta1), decay_v, svld1_f32(pg, sr + 16));
            svst1_f32(pg, sr, updated0);
            svst1_f32(pg, sr + 16, updated1);
            acc0 = svmla_f32_x(pg, acc0, qv_v, updated0);
            acc1 = svmla_f32_x(pg, acc1, qv_v, updated1);
        }
        svst1_f32(pg, acc, acc0);
        svst1_f32(pg, acc + 16, acc1);
        store_bf16_columns16(pg, output + vb, acc0);
        store_bf16_columns16(pg, output + vb + 16, acc1);
    }
}

} // namespace

extern "C" int qwen36_gdn_decode_serial_with_workspace(
    const float *A_log, const uint16_t *dt_bias, const uint16_t *q, const uint16_t *k,
    const uint16_t *v, const uint16_t *a, const uint16_t *b, float *state,
    const int32_t *state_indices, uint16_t *output, int64_t state_slots, int64_t batch_size,
    int64_t q_heads, int64_t v_heads, int64_t key_dim, int64_t value_dim, float *workspace,
    int64_t workspace_numel) {
    if (batch_size <= 0 || q_heads <= 0 || v_heads <= 0 || key_dim <= 0 || value_dim <= 0 ||
        v_heads % q_heads != 0) {
        return 1;
    }
    const int64_t group_size = v_heads / q_heads;
    const float query_scale = 1.0f / std::sqrt(static_cast<float>(key_dim));
    constexpr float norm_eps = 1e-6f;
    const int64_t required = 2 * q_heads + 3 * value_dim;
    if (!workspace || workspace_numel < required)
        return 3;
    float *q_scales = workspace;
    float *k_scales = q_scales + q_heads;
    float *memory = k_scales + q_heads;
    float *delta = memory + value_dim;
    float *out_acc = delta + value_dim;

    // Intentionally serial: TP=16 already supplies process-level parallelism.
    for (int64_t batch = 0; batch < batch_size; ++batch) {
        for (int64_t head = 0; head < q_heads; ++head) {
            const int64_t q_base = (batch * q_heads + head) * key_dim;
            float q_sum = 0.0f;
            float k_sum = 0.0f;
            for (int64_t d = 0; d < key_dim; ++d) {
                const float q_value = bf16_to_float(q[q_base + d]);
                const float k_value = bf16_to_float(k[q_base + d]);
                q_sum += q_value * q_value;
                k_sum += k_value * k_value;
            }
            q_scales[head] = query_scale / std::sqrt(q_sum + norm_eps);
            k_scales[head] = 1.0f / std::sqrt(k_sum + norm_eps);
        }

        const int64_t state_slot = static_cast<int64_t>(state_indices[batch]);
        if (state_slot < 0 || state_slot >= state_slots)
            return 2;
        for (int64_t v_head = 0; v_head < v_heads; ++v_head) {
            std::fill_n(memory, value_dim, 0.0f);
            std::fill_n(out_acc, value_dim, 0.0f);
            const int64_t q_head = v_head / group_size;
            const int64_t q_base = (batch * q_heads + q_head) * key_dim;
            const int64_t state_base = ((state_slot * v_heads + v_head) * key_dim) * value_dim;
            const float gate =
                -std::exp(A_log[v_head]) * softplus(bf16_to_float(a[batch * v_heads + v_head]) +
                                                    bf16_to_float(dt_bias[v_head]));
            const float decay = std::exp(gate);
            const float beta =
                1.0f / (1.0f + std::exp(-bf16_to_float(b[batch * v_heads + v_head])));

            for (int64_t kd = 0; kd < key_dim; ++kd) {
                const float key_value = bf16_to_float(k[q_base + kd]) * k_scales[q_head];
                const float *state_row = state + state_base + kd * value_dim;
#pragma clang loop vectorize(enable)
                for (int64_t vd = 0; vd < value_dim; ++vd) {
                    memory[vd] += state_row[vd] * decay * key_value;
                }
            }
            const int64_t value_base = (batch * v_heads + v_head) * value_dim;
#pragma clang loop vectorize(enable)
            for (int64_t vd = 0; vd < value_dim; ++vd) {
                delta[vd] = (bf16_to_float(v[value_base + vd]) - memory[vd]) * beta;
            }
            for (int64_t kd = 0; kd < key_dim; ++kd) {
                const float key_value = bf16_to_float(k[q_base + kd]) * k_scales[q_head];
                const float query_value = bf16_to_float(q[q_base + kd]) * q_scales[q_head];
                float *state_row = state + state_base + kd * value_dim;
#pragma clang loop vectorize(enable)
                for (int64_t vd = 0; vd < value_dim; ++vd) {
                    const float updated = state_row[vd] * decay + key_value * delta[vd];
                    state_row[vd] = updated;
                    out_acc[vd] += updated * query_value;
                }
            }
#pragma clang loop vectorize(enable)
            for (int64_t vd = 0; vd < value_dim; ++vd) {
                output[value_base + vd] = float_to_bf16(out_acc[vd]);
            }
        }
    }
    return 0;
}

extern "C" int
qwen36_gdn_decode_with_workspace(const float *A_log, const uint16_t *dt_bias, const uint16_t *q,
                                 const uint16_t *k, const uint16_t *v, const uint16_t *a,
                                 const uint16_t *b, float *state, const int32_t *state_indices,
                                 uint16_t *output, int64_t state_slots, int64_t batch_size,
                                 int64_t q_heads, int64_t v_heads, int64_t key_dim,
                                 int64_t value_dim, float *workspace, int64_t workspace_numel) {
    // A request owns a state slot. Keep the B1/small-batch path, and distribute
    // independent requests over the existing NUMA-local pool for larger batches.
    if (batch_size <= 0 || q_heads <= 0 || v_heads <= 0 || key_dim <= 0 || value_dim <= 0 ||
        v_heads % q_heads)
        return 1;
    const int64_t stride = 2 * q_heads + 3 * value_dim;
    if (!workspace || workspace_numel < batch_size * stride)
        return 3;
    bool serial = batch_size < 8;
    for (int64_t i = 0; !serial && i < batch_size; ++i)
        for (int64_t j = 0; j < i; ++j)
            if (state_indices[i] == state_indices[j])
                serial = true;
    if (serial)
        return qwen36_gdn_decode_serial_with_workspace(
            A_log, dt_bias, q, k, v, a, b, state, state_indices, output, state_slots, batch_size,
            q_heads, v_heads, key_dim, value_dim, workspace, stride);
    std::atomic<int> status{0};
    kutacc::parallel_for(0, batch_size, 1, [&](int64_t begin, int64_t end) {
        for (int64_t row = begin; row < end; ++row) {
            int rc = qwen36_gdn_decode_serial_with_workspace(
                A_log, dt_bias, q + row * q_heads * key_dim, k + row * q_heads * key_dim,
                v + row * v_heads * value_dim, a + row * v_heads, b + row * v_heads, state,
                state_indices + row, output + row * v_heads * value_dim, state_slots, 1, q_heads,
                v_heads, key_dim, value_dim, workspace + row * stride, stride);
            if (rc)
                status.store(rc, std::memory_order_relaxed);
        }
    });
    return status.load(std::memory_order_relaxed);
}

// MTP target verify: run the recurrence for `steps` speculative tokens of each
// request in one call. The persistent state slot is read-only; every step
// writes its snapshot into the layer's checkpoint block, so step s > 0 reads
// the snapshot of step s-1 instead of re-gathering the persistent state.
// q/k/v/a/b are addressed with explicit token strides: the caller keeps the
// strided projection partitions instead of repacking them into dense rows.
// Arithmetic is identical to qwen36_gdn_decode_serial_with_workspace per token.
namespace {

// Everything one verify worker needs; a single instance is shared by all tasks.
struct GdnVerifyArgs {
    const float *A_log;
    const uint16_t *dt_bias;
    const uint16_t *q;
    const uint16_t *k;
    const uint16_t *v;
    const uint16_t *a;
    const uint16_t *b;
    const float *state;
    float *checkpoints;
    const int32_t *state_indices;
    const int32_t *checkpoint_indices;
    uint16_t *output;
    int64_t steps;
    int64_t q_heads;
    int64_t v_heads;
    int64_t key_dim;
    int64_t value_dim;
    int64_t group_size;
    int64_t q_stride;
    int64_t k_stride;
    int64_t v_stride;
    int64_t a_stride;
    int64_t b_stride;
    int64_t state_numel;
    float query_scale;
};

// One (request, v_head) slab of the recurrence: exactly the unit of work the
// tilelang kernel hands to one task (`batch * v_heads` tasks in total).
// `scratch` is three `value_dim` float vectors -- memory, delta, out_acc -- and
// belongs to the caller, so a worker reuses it across the tasks it owns.
//
// Two requests never share bytes here as long as their checkpoint slots differ:
// a head owns its own [key_dim, value_dim] slab of the state slot, of each
// checkpoint step, and of the output row. `state_indices` may repeat (the
// persistent state is read-only); `checkpoint_indices` must not, which the
// dispatcher below enforces by falling back to the serial order.
inline void gdn_verify_head_slice(const GdnVerifyArgs &args, int64_t batch, int64_t v_head,
                                  float *scratch) {
    constexpr float norm_eps = 1e-6f;
    const int64_t key_dim = args.key_dim;
    const int64_t value_dim = args.value_dim;
    const int64_t state_numel = args.state_numel;
    // The state / checkpoint slab of a head is [key_dim, value_dim]; its column
    // in V and in the output row is only `value_dim` wide.
    const int64_t slab_offset = v_head * key_dim * value_dim;
    const int64_t column_offset = v_head * value_dim;
    const int64_t q_head = v_head / args.group_size;
    const int64_t q_base = q_head * key_dim;
    float *memory = scratch;
    float *delta = memory + value_dim;
    float *out_acc = delta + value_dim;

    const int64_t state_slot = static_cast<int64_t>(args.state_indices[batch]);
    const int64_t checkpoint_slot = static_cast<int64_t>(args.checkpoint_indices[batch]);
    const float *initial = args.state + state_slot * state_numel + slab_offset;
    float *block = args.checkpoints + checkpoint_slot * args.steps * state_numel + slab_offset;
    uint16_t *output_head =
        args.output + (batch * args.steps * args.v_heads) * value_dim + column_offset;

    for (int64_t step = 0; step < args.steps; ++step) {
        const int64_t token = batch * args.steps + step;
        const float *source = step == 0 ? initial : block + (step - 1) * state_numel;
        float *target = block + step * state_numel;
        const uint16_t *q_row = args.q + token * args.q_stride;
        const uint16_t *k_row = args.k + token * args.k_stride;
        const uint16_t *v_row = args.v + token * args.v_stride;
        const uint16_t *a_row = args.a + token * args.a_stride;
        const uint16_t *b_row = args.b + token * args.b_stride;

        // Both norms are per q_head, but they are two dot products of key_dim
        // elements against a slab that is key_dim*value_dim larger, so
        // recomputing them per v_head is free and keeps tasks self-contained.
        float q_sum = 0.0f;
        float k_sum = 0.0f;
        for (int64_t d = 0; d < key_dim; ++d) {
            const float q_value = bf16_to_float(q_row[q_base + d]);
            const float k_value = bf16_to_float(k_row[q_base + d]);
            q_sum += q_value * q_value;
            k_sum += k_value * k_value;
        }
        const float q_scale = args.query_scale / std::sqrt(q_sum + norm_eps);
        const float k_scale = 1.0f / std::sqrt(k_sum + norm_eps);

        std::fill_n(memory, value_dim, 0.0f);
        std::fill_n(out_acc, value_dim, 0.0f);
        const float gate = -std::exp(args.A_log[v_head]) *
                           softplus(bf16_to_float(a_row[v_head]) +
                                    bf16_to_float(args.dt_bias[v_head]));
        const float decay = std::exp(gate);
        const float beta = 1.0f / (1.0f + std::exp(-bf16_to_float(b_row[v_head])));

        for (int64_t kd = 0; kd < key_dim; ++kd) {
            const float key_value = bf16_to_float(k_row[q_base + kd]) * k_scale;
            const float *state_row = source + kd * value_dim;
#pragma clang loop vectorize(enable)
            for (int64_t vd = 0; vd < value_dim; ++vd) {
                memory[vd] += state_row[vd] * decay * key_value;
            }
        }
        const uint16_t *v_row_head = v_row + column_offset;
        uint16_t *output_step = output_head + step * args.v_heads * value_dim;
#pragma clang loop vectorize(enable)
        for (int64_t vd = 0; vd < value_dim; ++vd) {
            delta[vd] = (bf16_to_float(v_row_head[vd]) - memory[vd]) * beta;
        }
        for (int64_t kd = 0; kd < key_dim; ++kd) {
            const float key_value = bf16_to_float(k_row[q_base + kd]) * k_scale;
            const float query_value = bf16_to_float(q_row[q_base + kd]) * q_scale;
            const float *source_row = source + kd * value_dim;
            float *target_row = target + kd * value_dim;
#pragma clang loop vectorize(enable)
            for (int64_t vd = 0; vd < value_dim; ++vd) {
                const float updated = source_row[vd] * decay + key_value * delta[vd];
                target_row[vd] = updated;
                out_acc[vd] += updated * query_value;
            }
        }
#pragma clang loop vectorize(enable)
        for (int64_t vd = 0; vd < value_dim; ++vd) {
            output_step[vd] = float_to_bf16(out_acc[vd]);
        }
    }
}

// Decomposition of the recurrence over the request pool:
//   0 = one serial walk (legacy order, no pool at all)
//   1 = one task per request
//   2 = one task per (request, v_head) -- the tilelang task grid (default)
// Kept behind an env switch so serial and parallel can be A/B tested in one
// build instead of across rebuilds.
inline int gdn_verify_parallel_mode() {
    static const int mode = []() {
        const char *raw = std::getenv("GDN_VERIFY_PARALLEL");
        if (raw == nullptr || *raw == '\0')
            return 2;
        const int parsed = std::atoi(raw);
        if (parsed < 0 || parsed > 2)
            return 2;
        return parsed;
    }();
    return mode;
}

} // namespace

extern "C" __attribute__((visibility("default"))) int qwen36_gdn_verify_with_workspace(
    const float *A_log, const uint16_t *dt_bias, const uint16_t *q, const uint16_t *k,
    const uint16_t *v, const uint16_t *a, const uint16_t *b, const float *state,
    const int32_t *state_indices, float *checkpoints, const int32_t *checkpoint_indices,
    uint16_t *output, int64_t state_slots, int64_t checkpoint_slots, int64_t batch_size,
    int64_t steps, int64_t q_heads, int64_t v_heads, int64_t key_dim, int64_t value_dim,
    int64_t q_stride, int64_t k_stride, int64_t v_stride, int64_t a_stride, int64_t b_stride,
    float *workspace, int64_t workspace_numel) {
    if (batch_size <= 0 || steps <= 0 || q_heads <= 0 || v_heads <= 0 || key_dim <= 0 ||
        value_dim <= 0 || v_heads % q_heads != 0)
        return 1;
    const int64_t stride = 2 * q_heads + 3 * value_dim;
    if (!workspace || workspace_numel < batch_size * stride)
        return 3;
    const int64_t state_numel = v_heads * key_dim * value_dim;
    for (int64_t batch = 0; batch < batch_size; ++batch) {
        const int64_t state_slot = static_cast<int64_t>(state_indices[batch]);
        const int64_t checkpoint_slot = static_cast<int64_t>(checkpoint_indices[batch]);
        if (state_slot < 0 || state_slot >= state_slots)
            return 2;
        if (checkpoint_slot < 0 || checkpoint_slot >= checkpoint_slots)
            return 2;
    }

    const GdnVerifyArgs args{A_log,
                             dt_bias,
                             q,
                             k,
                             v,
                             a,
                             b,
                             state,
                             checkpoints,
                             state_indices,
                             checkpoint_indices,
                             output,
                             steps,
                             q_heads,
                             v_heads,
                             key_dim,
                             value_dim,
                             v_heads / q_heads,
                             q_stride,
                             k_stride,
                             v_stride,
                             a_stride,
                             b_stride,
                             state_numel,
                             1.0f / std::sqrt(static_cast<float>(key_dim))};

    int mode = gdn_verify_parallel_mode();
    // Qwen4 TP16 has two local value heads. Keep the entire four-step
    // checkpoint chain on a single worker per request.
    static const bool qwen4 = [] {
        const char *value = std::getenv("SGLANG_KUNPENG_QWEN4");
        return value && value[0] == '1' && value[1] == 0;
    }();
    if (qwen4 && steps == 4 && q_heads == 1 && v_heads == 2 && batch_size <= 8) {
        mode = batch_size > 1 ? 1 : 0;
    }
    // Two requests sharing a checkpoint slot would have two workers writing the
    // same block. The graph dispatch rejects that, the eager path does not, so
    // keep the legacy serial order there instead of racing.
    for (int64_t i = 0; mode != 0 && i < batch_size; ++i)
        for (int64_t j = 0; j < i; ++j)
            if (checkpoint_indices[i] == checkpoint_indices[j])
                mode = 0;

    // The per-request workspace slice is 2*q_heads + 3*value_dim floats, i.e.
    // exactly one head's scratch, so serial and per-request tasks allocate
    // nothing: the legacy footprint is reused instead of adding a buffer.
    if (mode == 0) {
        for (int64_t batch = 0; batch < batch_size; ++batch)
            for (int64_t head = 0; head < v_heads; ++head)
                gdn_verify_head_slice(args, batch, head, workspace + batch * stride);
        return 0;
    }
    if (mode == 1) {
        kutacc::parallel_for(0, batch_size, 1, [&](int64_t begin, int64_t end) {
            for (int64_t batch = begin; batch < end; ++batch)
                for (int64_t head = 0; head < v_heads; ++head)
                    gdn_verify_head_slice(args, batch, head, workspace + batch * stride);
        });
        return 0;
    }

    // Head-level tasks: batch * v_heads independent slabs. The per-request
    // workspace only covers one head, so each worker takes one scratch vector
    // per call (batch * v_heads >= batch, so this is never more than the pool).
    const int64_t tasks = batch_size * v_heads;
    kutacc::parallel_for(0, tasks, 1, [&](int64_t begin, int64_t end) {
        std::vector<float> scratch(static_cast<size_t>(3 * value_dim));
        float *scratch_data = scratch.data();
        for (int64_t task = begin; task < end; ++task)
            gdn_verify_head_slice(args, task / v_heads, task % v_heads, scratch_data);
    });
    return 0;
}

extern "C" int qwen36_gdn_prefill_with_workspace(
    const uint16_t *q, const uint16_t *k, const uint16_t *v, const float *g, const float *beta,
    float *state, const int32_t *cu_seqlens, uint16_t *output, int64_t num_sequences,
    int64_t total_tokens, int64_t q_heads, int64_t v_heads, int64_t key_dim, int64_t value_dim,
    float *workspace, int64_t workspace_numel) {
    if (num_sequences <= 0 || total_tokens <= 0 || q_heads <= 0 || v_heads <= 0 || key_dim <= 0 ||
        value_dim <= 0 || v_heads % q_heads != 0) {
        return 1;
    }
    const int64_t group_size = v_heads / q_heads;
    const float query_scale = 1.0f / std::sqrt(static_cast<float>(key_dim));
    constexpr float norm_eps = 1e-6f;
    const int64_t required = 2 * q_heads + 3 * value_dim;
    if (!workspace || workspace_numel < required)
        return 3;
    float *q_scales = workspace;
    float *k_scales = q_scales + q_heads;
    float *memory = k_scales + q_heads;
    float *delta = memory + value_dim;
    float *out_acc = delta + value_dim;

    for (int64_t sequence = 0; sequence < num_sequences; ++sequence) {
        const int64_t start = cu_seqlens[sequence];
        const int64_t end = cu_seqlens[sequence + 1];
        if (start < 0 || end < start || end > total_tokens)
            return 2;
        for (int64_t token = start; token < end; ++token) {
            for (int64_t head = 0; head < q_heads; ++head) {
                const int64_t q_base = (token * q_heads + head) * key_dim;
                float q_sum = 0.0f;
                float k_sum = 0.0f;
                for (int64_t d = 0; d < key_dim; ++d) {
                    const float q_value = bf16_to_float(q[q_base + d]);
                    const float k_value = bf16_to_float(k[q_base + d]);
                    q_sum += q_value * q_value;
                    k_sum += k_value * k_value;
                }
                q_scales[head] = query_scale / std::sqrt(q_sum + norm_eps);
                k_scales[head] = 1.0f / std::sqrt(k_sum + norm_eps);
            }

            for (int64_t v_head = 0; v_head < v_heads; ++v_head) {
                std::fill_n(memory, value_dim, 0.0f);
                std::fill_n(out_acc, value_dim, 0.0f);
                const int64_t q_head = v_head / group_size;
                const int64_t q_base = (token * q_heads + q_head) * key_dim;
                const int64_t state_base = ((sequence * v_heads + v_head) * key_dim) * value_dim;
                const float decay = std::exp(g[token * v_heads + v_head]);

                for (int64_t kd = 0; kd < key_dim; ++kd) {
                    const float key_value = bf16_to_float(k[q_base + kd]) * k_scales[q_head];
                    const float *state_row = state + state_base + kd * value_dim;
#pragma clang loop vectorize(enable)
                    for (int64_t vd = 0; vd < value_dim; ++vd) {
                        memory[vd] += state_row[vd] * decay * key_value;
                    }
                }
                const int64_t value_base = (token * v_heads + v_head) * value_dim;
                const float beta_value = beta[token * v_heads + v_head];
#pragma clang loop vectorize(enable)
                for (int64_t vd = 0; vd < value_dim; ++vd) {
                    delta[vd] = (bf16_to_float(v[value_base + vd]) - memory[vd]) * beta_value;
                }
                for (int64_t kd = 0; kd < key_dim; ++kd) {
                    const float key_value = bf16_to_float(k[q_base + kd]) * k_scales[q_head];
                    const float query_value = bf16_to_float(q[q_base + kd]) * q_scales[q_head];
                    float *state_row = state + state_base + kd * value_dim;
#pragma clang loop vectorize(enable)
                    for (int64_t vd = 0; vd < value_dim; ++vd) {
                        const float updated = state_row[vd] * decay + key_value * delta[vd];
                        state_row[vd] = updated;
                        out_acc[vd] += updated * query_value;
                    }
                }
#pragma clang loop vectorize(enable)
                for (int64_t vd = 0; vd < value_dim; ++vd) {
                    output[value_base + vd] = float_to_bf16(out_acc[vd]);
                }
            }
        }
    }
    return 0;
}

namespace {

// Parallelize independent state columns, retaining the recurrence's token
// order and each column's FP32 accumulation order. Each worker keeps its
// state slice hot across the chunk; no per-token barrier or nested pool.
int qwen36_gdn_prefill_parallel_track_impl(
    const uint16_t *q, const uint16_t *k, const uint16_t *v, const float *g, const float *beta,
    float *state, const int32_t *cu_seqlens, uint16_t *output, int64_t num_sequences,
    int64_t total_tokens, int64_t q_heads, int64_t v_heads, int64_t key_dim, int64_t value_dim,
    int64_t column_grain, float *track_states, const int32_t *track_chunks, int64_t track_chunk,
    const int32_t *track_offsets, const int32_t *track_tokens, bool multi_track, float *workspace,
    int64_t workspace_numel) {
    if (num_sequences <= 0 || total_tokens <= 0 || q_heads <= 0 || v_heads <= 0 || key_dim <= 0 ||
        value_dim <= 0 || v_heads % q_heads)
        return 1;
    for (int64_t seq = 0; seq < num_sequences; ++seq)
        if (cu_seqlens[seq] < 0 || cu_seqlens[seq + 1] < cu_seqlens[seq] ||
            cu_seqlens[seq + 1] > total_tokens)
            return 2;
    if (multi_track) {
        if (track_offsets == nullptr || track_offsets[0] != 0)
            return 6;
        for (int64_t seq = 0; seq < num_sequences; ++seq)
            if (track_offsets[seq + 1] < track_offsets[seq])
                return 6;
        const int64_t num_tracks = track_offsets[num_sequences];
        if (num_tracks != 0 && (track_states == nullptr || track_tokens == nullptr))
            return 6;
        for (int64_t seq = 0; seq < num_sequences; ++seq) {
            const int64_t sequence_length = cu_seqlens[seq + 1] - cu_seqlens[seq];
            int32_t previous = 0;
            for (int64_t index = track_offsets[seq]; index < track_offsets[seq + 1]; ++index) {
                const int32_t relative = track_tokens[index];
                // Negative tokens are static-shape padding rows: the cursor
                // skips them and they never match a real token position.
                if (relative < 0)
                    continue;
                // A target equal to the sequence length snapshots the state
                // after the last token. The recurrence never reaches it, so the
                // caller fills that row from the final state afterwards.
                if (relative <= previous || relative > sequence_length)
                    return 7;
                previous = relative;
            }
        }
    } else if (track_states != nullptr) {
        if (track_chunks == nullptr || track_chunk <= 0)
            return 4;
        for (int64_t seq = 0; seq < num_sequences; ++seq) {
            const int32_t chunk = track_chunks[seq];
            if (chunk < 0)
                continue;
            const int64_t token =
                static_cast<int64_t>(cu_seqlens[seq]) + static_cast<int64_t>(chunk) * track_chunk;
            if (token < cu_seqlens[seq] || token >= cu_seqlens[seq + 1])
                return 5;
        }
    }
    const int64_t groups = v_heads / q_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(key_dim));
    const bool use_sme16 = total_tokens > 32 && total_tokens <= 4096 && q_heads == 1 &&
                           (v_heads == 2 || v_heads == 3) && key_dim == 128 && value_dim == 128 &&
                           column_grain == 32 && gdn_sme_vl512();
    if (use_sme16)
        column_grain = 16; // same total ABI scratch; independent value columns
    if (column_grain <= 0) {
        const int64_t workers = std::max<int64_t>(1, kutacc::get_thread_num());
        const int64_t slices = std::max<int64_t>(1, (workers + num_sequences * v_heads - 1) /
                                                        (num_sequences * v_heads));
        column_grain = std::max<int64_t>(16, ((value_dim + slices * 16 - 1) / (slices * 16)) * 16);
    }
    const int64_t slices = (value_dim + column_grain - 1) / column_grain;
    const int64_t tasks = num_sequences * v_heads * slices;
    const int64_t scales_size = total_tokens * q_heads;
    static const bool c2 = [] {
        const auto *p = std::getenv("SGLANG_KUNPENG_QWEN_C2_INTEGRATED");
        return p && !std::strcmp(p, "1");
    }();
    // Known-token complete sequence only. Tracking preserves the original
    // exact checkpoint boundaries and private preparation; no snapshot is lost.
    const bool shared = c2 && use_sme16 && num_sequences == 1 &&
                        cu_seqlens[0] == 0 && cu_seqlens[1] == total_tokens &&
                        !multi_track && track_states == nullptr;
    const auto common_blocks = (total_tokens + 15) / 16;
    const int64_t original_required = 2 * scales_size + tasks * 3 * column_grain;
    const int64_t extra = shared ? common_blocks * 512 + total_tokens * v_heads : 0;
    const int64_t required = original_required + extra;
    if (!workspace || workspace_numel < required)
        return 3;
    float *qs = workspace;
    float *ks = qs + scales_size;
    auto prepare_scales = [&](int64_t begin, int64_t end) {
        for (int64_t row = begin; row < end; ++row) {
            float qsum = 0.0f, ksum = 0.0f;
            for (int64_t d = 0; d < key_dim; ++d) {
                float qv = bf16_to_float(q[row * key_dim + d]);
                float kv = bf16_to_float(k[row * key_dim + d]);
                qsum += qv * qv;
                ksum += kv * kv;
            }
            qs[row] = scale / std::sqrt(qsum + 1e-6f);
            ks[row] = 1.0f / std::sqrt(ksum + 1e-6f);
        }
    };
    // Independent token rows; keep the original per-row reduction order.
    // Reuse qs/ks and the existing worker pool, with no per-token barrier.
    if (use_sme16 && total_tokens >= 128)
        kutacc::parallel_for(0, scales_size, 1, prepare_scales);
    else
        prepare_scales(0, scales_size);
    float *common = shared ? workspace + original_required : nullptr;
    float *decays = shared ? common + common_blocks * 512 : nullptr;
    if (shared) {
        kutacc::parallel_for(0, common_blocks, 1, [&](int64_t begin, int64_t end) {
            for (auto block = begin; block < end; ++block) {
                const auto first = block * 16, count = std::min<int64_t>(16, total_tokens - first);
                for (int64_t i = 0; i < count; ++i)
                    for (int64_t h = 0; h < v_heads; ++h)
                        decays[(first + i) * v_heads + h] = std::exp(g[(first + i) * v_heads + h]);
                gdn_prepare_common_call(q, k, qs, ks, first, count, common + block * 512);
            }
        });
    }
    kutacc::parallel_for(0, tasks, 1, [&](int64_t begin, int64_t end) {
        for (int64_t task = begin; task < end; ++task) {
            float *memory = workspace + 2 * scales_size + task * 3 * column_grain;
            float *delta = memory + column_grain;
            float *acc = delta + column_grain;
            const int64_t seq = task / (v_heads * slices);
            const int64_t vh = (task / slices) % v_heads;
            const int64_t qh = vh / groups;
            const int64_t first = (task % slices) * column_grain;
            const int64_t width = std::min(column_grain, value_dim - first);
            float *head_state = state + (seq * v_heads + vh) * key_dim * value_dim;
            TrackCursor track{nullptr, nullptr, 0, -1, cu_seqlens[seq],
                              v_heads * key_dim * value_dim};
            if (multi_track) {
                const int64_t track_begin = track_offsets[seq];
                const int64_t track_end = track_offsets[seq + 1];
                if (track_begin != track_end) {
                    track.head = track_states +
                                 (track_begin * v_heads + vh) * key_dim * value_dim;
                    track.tokens = track_tokens + track_begin;
                    track.remaining = track_end - track_begin;
                }
            } else {
                const int32_t track_chunk_idx = track_chunks == nullptr ? -1 : track_chunks[seq];
                if (track_chunk_idx >= 0 && track_states != nullptr) {
                    track.head =
                        track_states + (seq * v_heads + vh) * key_dim * value_dim;
                    track.remaining = 1;
                    track.single_token = static_cast<int64_t>(cu_seqlens[seq]) +
                                         static_cast<int64_t>(track_chunk_idx) * track_chunk;
                }
            }
            if (use_sme16) {
                gdn_prefill_columns16_sme(q, k, v, g, beta, head_state, output, qs, ks,
                                         cu_seqlens[seq], cu_seqlens[seq + 1], q_heads,
                                         v_heads, value_dim, qh, vh, first, track, common, decays, c2);
                continue;
            }
            if (total_tokens > 32 && total_tokens <= 4096 && q_heads == 1 && (v_heads == 2 || v_heads == 3) &&
                key_dim == 128 && value_dim == 128 && column_grain == 32 && width == 32 &&
                svcntw() == 16) {
                gdn_prefill_columns32_register(q, k, v, g, beta, head_state, output, qs, ks,
                                               cu_seqlens[seq], cu_seqlens[seq + 1], q_heads,
                                               v_heads, key_dim, value_dim, qh, vh, first, memory,
                                               delta, acc, track);
                continue;
            }
            for (int64_t token = cu_seqlens[seq]; token < cu_seqlens[seq + 1]; ++token) {
                snapshot_tracked_state(track, token, head_state, key_dim, value_dim, first, width);
                std::fill_n(memory, column_grain, 0.0f);
                std::fill_n(acc, column_grain, 0.0f);
                const int64_t qb = (token * q_heads + qh) * key_dim;
                const int64_t vb = (token * v_heads + vh) * value_dim + first;
                const float decay = std::exp(g[token * v_heads + vh]);
                for (int64_t kd = 0; kd < key_dim; ++kd) {
                    const float kv = bf16_to_float(k[qb + kd]) * ks[token * q_heads + qh];
                    const float *sr = head_state + kd * value_dim + first;
#pragma clang loop vectorize(enable)
                    for (int64_t d = 0; d < width; ++d)
                        memory[d] += sr[d] * decay * kv;
                }
#pragma clang loop vectorize(enable)
                for (int64_t d = 0; d < width; ++d)
                    delta[d] = (bf16_to_float(v[vb + d]) - memory[d]) * beta[token * v_heads + vh];
                for (int64_t kd = 0; kd < key_dim; ++kd) {
                    const float kv = bf16_to_float(k[qb + kd]) * ks[token * q_heads + qh];
                    const float qv = bf16_to_float(q[qb + kd]) * qs[token * q_heads + qh];
                    float *sr = head_state + kd * value_dim + first;
#pragma clang loop vectorize(enable)
                    for (int64_t d = 0; d < width; ++d) {
                        const float updated = sr[d] * decay + kv * delta[d];
                        sr[d] = updated;
                        acc[d] += updated * qv;
                    }
                }
#pragma clang loop vectorize(enable)
                for (int64_t d = 0; d < width; ++d)
                    output[vb + d] = float_to_bf16(acc[d]);
            }
        }
    });
    return 0;
}

} // namespace

extern "C" int qwen36_gdn_prefill_parallel_with_track_workspace(
    const uint16_t *q, const uint16_t *k, const uint16_t *v, const float *g, const float *beta,
    float *state, const int32_t *cu_seqlens, uint16_t *output, int64_t num_sequences,
    int64_t total_tokens, int64_t q_heads, int64_t v_heads, int64_t key_dim, int64_t value_dim,
    int64_t column_grain, float *track_states, const int32_t *track_chunks, int64_t track_chunk,
    float *workspace, int64_t workspace_numel) {
    return qwen36_gdn_prefill_parallel_track_impl(
        q, k, v, g, beta, state, cu_seqlens, output, num_sequences, total_tokens, q_heads, v_heads,
        key_dim, value_dim, column_grain, track_states, track_chunks, track_chunk, nullptr, nullptr,
        false, workspace, workspace_numel);
}

extern "C" int qwen36_gdn_prefill_parallel_with_multi_track_workspace(
    const uint16_t *q, const uint16_t *k, const uint16_t *v, const float *g, const float *beta,
    float *state, const int32_t *cu_seqlens, uint16_t *output, int64_t num_sequences,
    int64_t total_tokens, int64_t q_heads, int64_t v_heads, int64_t key_dim, int64_t value_dim,
    int64_t column_grain, float *track_states, const int32_t *track_offsets,
    const int32_t *track_tokens, float *workspace, int64_t workspace_numel) {
    return qwen36_gdn_prefill_parallel_track_impl(
        q, k, v, g, beta, state, cu_seqlens, output, num_sequences, total_tokens, q_heads, v_heads,
        key_dim, value_dim, column_grain, track_states, nullptr, 1, track_offsets, track_tokens,
        true, workspace, workspace_numel);
}

extern "C" int qwen36_gdn_prefill_parallel_with_workspace(
    const uint16_t *q, const uint16_t *k, const uint16_t *v, const float *g, const float *beta,
    float *state, const int32_t *cu_seqlens, uint16_t *output, int64_t num_sequences,
    int64_t total_tokens, int64_t q_heads, int64_t v_heads, int64_t key_dim, int64_t value_dim,
    int64_t column_grain, float *workspace, int64_t workspace_numel) {
    return qwen36_gdn_prefill_parallel_with_track_workspace(
        q, k, v, g, beta, state, cu_seqlens, output, num_sequences, total_tokens, q_heads, v_heads,
        key_dim, value_dim, column_grain, nullptr, nullptr, 1, workspace, workspace_numel);
}

// Compatibility entry points share the same arithmetic implementation.
extern "C" int qwen36_gdn_decode_serial(const float *A_log, const uint16_t *dt_bias,
                                        const uint16_t *q, const uint16_t *k, const uint16_t *v,
                                        const uint16_t *a, const uint16_t *b, float *state,
                                        const int32_t *state_indices, uint16_t *output,
                                        int64_t state_slots, int64_t batch_size, int64_t q_heads,
                                        int64_t v_heads, int64_t key_dim, int64_t value_dim) {
    if (!(batch_size > 0 && q_heads > 0 && v_heads > 0 && key_dim > 0 && value_dim > 0 &&
          v_heads % q_heads == 0))
        return 1;
    // Legacy ABI: the service uses the explicit-workspace entry point below.
    std::vector<float> scratch(std::max<int64_t>(0, 2 * q_heads + 3 * value_dim));
    return qwen36_gdn_decode_serial_with_workspace(
        A_log, dt_bias, q, k, v, a, b, state, state_indices, output, state_slots, batch_size,
        q_heads, v_heads, key_dim, value_dim, scratch.data(), scratch.size());
}

extern "C" int qwen36_gdn_decode(const float *A_log, const uint16_t *dt_bias, const uint16_t *q,
                                 const uint16_t *k, const uint16_t *v, const uint16_t *a,
                                 const uint16_t *b, float *state, const int32_t *state_indices,
                                 uint16_t *output, int64_t state_slots, int64_t batch_size,
                                 int64_t q_heads, int64_t v_heads, int64_t key_dim,
                                 int64_t value_dim) {
    if (!(batch_size > 0 && q_heads > 0 && v_heads > 0 && key_dim > 0 && value_dim > 0 &&
          v_heads % q_heads == 0))
        return 1;
    // Legacy ABI: the service uses the explicit-workspace entry point below.
    std::vector<float> scratch(std::max<int64_t>(0, batch_size * (2 * q_heads + 3 * value_dim)));
    return qwen36_gdn_decode_with_workspace(A_log, dt_bias, q, k, v, a, b, state, state_indices,
                                            output, state_slots, batch_size, q_heads, v_heads,
                                            key_dim, value_dim, scratch.data(), scratch.size());
}

extern "C" int qwen36_gdn_prefill(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                                  const float *g, const float *beta, float *state,
                                  const int32_t *cu_seqlens, uint16_t *output,
                                  int64_t num_sequences, int64_t total_tokens, int64_t q_heads,
                                  int64_t v_heads, int64_t key_dim, int64_t value_dim) {
    if (!(num_sequences > 0 && total_tokens > 0 && q_heads > 0 && v_heads > 0 && key_dim > 0 &&
          value_dim > 0 && v_heads % q_heads == 0))
        return 1;
    // Legacy ABI: the service uses the explicit-workspace entry point below.
    std::vector<float> scratch(std::max<int64_t>(0, 2 * q_heads + 3 * value_dim));
    return qwen36_gdn_prefill_with_workspace(q, k, v, g, beta, state, cu_seqlens, output,
                                             num_sequences, total_tokens, q_heads, v_heads, key_dim,
                                             value_dim, scratch.data(), scratch.size());
}

extern "C" int qwen36_gdn_prefill_parallel(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                                           const float *g, const float *beta, float *state,
                                           const int32_t *cu_seqlens, uint16_t *output,
                                           int64_t num_sequences, int64_t total_tokens,
                                           int64_t q_heads, int64_t v_heads, int64_t key_dim,
                                           int64_t value_dim, int64_t column_grain) {
    if (!(num_sequences > 0 && total_tokens > 0 && q_heads > 0 && v_heads > 0 && key_dim > 0 &&
          value_dim > 0 && v_heads % q_heads == 0))
        return 1;
    // Legacy ABI: the service uses the explicit-workspace entry point below.
    if (column_grain <= 0) {
        const int64_t workers = std::max<int64_t>(1, kutacc::get_thread_num());
        const int64_t slices = std::max<int64_t>(1, (workers + num_sequences * v_heads - 1) /
                                                        (num_sequences * v_heads));
        column_grain = std::max<int64_t>(16, ((value_dim + slices * 16 - 1) / (slices * 16)) * 16);
    }
    std::vector<float> scratch(std::max<int64_t>(
        0, 2 * total_tokens * q_heads + num_sequences * v_heads *
                                            ((value_dim + column_grain - 1) / column_grain) * 3 *
                                            column_grain));
    return qwen36_gdn_prefill_parallel_with_workspace(
        q, k, v, g, beta, state, cu_seqlens, output, num_sequences, total_tokens, q_heads, v_heads,
        key_dim, value_dim, column_grain, scratch.data(), scratch.size());
}
