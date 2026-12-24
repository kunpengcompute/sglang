// Qwen4 CPU metadata. Eager only, immediately before graph input binding.
// Every mutable result has its own storage. No pointer or slot is cached.
#pragma once
#include <ATen/ATen.h>
#include <torch/library.h>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>

namespace qwen4_layout {
using at::Tensor;
using Opt = std::optional<Tensor>;

inline bool integer(const Tensor& x) {
    return x.device().is_cpu() && (x.scalar_type() == at::kInt || x.scalar_type() == at::kLong) &&
           x.layout() == at::kStrided && !x.is_neg();
}
inline int64_t get(const Tensor& x, int64_t offset) {
    if (x.scalar_type() == at::kInt) return x.data_ptr<int32_t>()[offset];
    return x.data_ptr<int64_t>()[offset];
}
inline int32_t prefix_value(int64_t p) {
    TORCH_CHECK(p >= std::numeric_limits<int32_t>::min() && p <= std::numeric_limits<int32_t>::max(),
                "Qwen4 layout position exceeds int32");
    return static_cast<int32_t>(p);
}

// Input coordinates can be [R] or [3,R] with arbitrary positive strides.
// Output RoPE is [R,3], not a view of positions, including a single row.
std::tuple<Tensor, Tensor, Tensor> build(Tensor pos, Opt seq, Opt starts, int64_t rows, int64_t batch) {
    TORCH_CHECK(batch > 0 && batch <= rows && integer(pos) &&
                ((pos.dim() == 1 && pos.size(0) == rows) ||
                 (pos.dim() == 2 && pos.size(0) == 3 && pos.size(1) == rows)));
    TORCH_CHECK(!seq || (integer(*seq) && seq->dim() == 1 && seq->numel() >= batch));
    TORCH_CHECK(!starts || (integer(*starts) && starts->dim() == 1 && starts->numel() == batch));
    TORCH_CHECK(rows <= std::numeric_limits<int32_t>::max() && (starts || rows % batch == 0));
    auto qsl = at::empty({batch + 1}, pos.options().dtype(at::kInt));
    auto prefix = at::empty({batch}, pos.options().dtype(at::kInt));
    auto rope = at::empty({rows, 3}, pos.options());
    auto* offsets = qsl.data_ptr<int32_t>();
    auto* pre = prefix.data_ptr<int32_t>();
    const auto rs = pos.stride(pos.dim() - 1);
    const auto cs = pos.dim() == 1 ? int64_t(0) : pos.stride(0);
    for (int64_t i = 0; i < batch; ++i) {
        const auto start = starts ? get(*starts, i * starts->stride(0)) : i * (rows / batch);
        TORCH_CHECK(start >= 0 && start < rows && (i == 0 ? start == 0 : start >= offsets[i - 1]));
        offsets[i] = static_cast<int32_t>(start);
        const bool masked = seq && get(*seq, i * seq->stride(0)) <= 0;
        pre[i] = masked ? -1 : prefix_value(get(pos, start * rs));
    }
    offsets[batch] = static_cast<int32_t>(rows);
    auto fill = [&](auto* dst, auto* src) {
        for (int64_t i = 0; i < batch; ++i)
            for (int64_t r = offsets[i]; r < offsets[i + 1]; ++r)
                for (int64_t c = 0; c < 3; ++c)
                    dst[r * 3 + c] = pre[i] < 0 ? 0 : src[r * rs + c * cs];
    };
    if (pos.scalar_type() == at::kInt) fill(rope.data_ptr<int32_t>(), pos.data_ptr<int32_t>());
    else fill(rope.data_ptr<int64_t>(), pos.data_ptr<int64_t>());
    return {qsl, prefix, rope};
}

// Consume the independent base snapshots, never the mutable current position.
// Both length tensors remain distinct, even if both input views are identical.
std::tuple<Tensor, Tensor, Tensor, int64_t> step(Tensor seq, Tensor cpu, int64_t index) {
    TORCH_CHECK(integer(seq) && integer(cpu) && seq.dim() == 1 && cpu.dim() == 1 && index >= 0);
    const auto n = seq.numel();
    TORCH_CHECK(n == cpu.numel() && index < std::numeric_limits<int32_t>::max());
    auto pos = at::empty({n}, seq.options().dtype(at::kLong));
    auto next = at::empty({n}, seq.options());
    auto next_cpu = at::empty({n}, cpu.options());
    auto* pp = pos.data_ptr<int64_t>();
    int64_t total = 0;
    auto fill = [&](const Tensor& src, auto* out, bool count) {
        using T = std::remove_pointer_t<decltype(out)>;
        for (int64_t i = 0; i < n; ++i) {
            const auto value = get(src, i * src.stride(0));
            TORCH_CHECK(value < std::numeric_limits<T>::max() - index);
            out[i] = static_cast<T>(value + index + 1);
            if (count) {
                TORCH_CHECK(!__builtin_add_overflow(total, int64_t(out[i]), &total));
            } else {
                pp[i] = value + index;
            }
        }
    };
    auto advance = [&](const Tensor& src, Tensor& out, bool count) {
        if (src.scalar_type() == at::kInt) fill(src, out.data_ptr<int32_t>(), count);
        else fill(src, out.data_ptr<int64_t>(), count);
    };
    advance(seq, next, false);
    advance(cpu, next_cpu, true);
    return {pos, next, next_cpu, total};
}

// The Qwen4 CPU text path requires an independent three-axis snapshot.
// Neither the scheduler's contiguous int32 request nor the position view can
// be published as the returned RoPE storage.
Tensor text_axes(Tensor pos) {
    TORCH_CHECK(integer(pos) && pos.dim() == 1);
    const auto n = pos.numel();
    auto axes = at::empty({3,n}, pos.options().dtype(at::kLong));
    auto* dst = axes.data_ptr<int64_t>();
    for (int64_t r = 0; r < n; ++r) {
        const auto p = get(pos, r * pos.stride(0));
        dst[r] = dst[n+r] = dst[2*n+r] = p;
    }
    return axes;
}

std::tuple<Tensor,Tensor,Tensor,Tensor> layout_req(
        Tensor pos, Opt seq, Opt starts, int64_t rows, Tensor slots) {
    TORCH_CHECK(integer(slots) && slots.dim() == 1);
    const auto batch = slots.numel();
    auto [qsl, prefix, rope] = build(pos,seq,starts,rows,batch);
    auto req = slots;
    if (slots.scalar_type() != at::kInt || !slots.is_contiguous()) {
        req = at::empty({batch}, slots.options().dtype(at::kInt));
        auto* dst = req.data_ptr<int32_t>();
        for (int64_t r = 0; r < batch; ++r)
            dst[r] = prefix_value(get(slots, r*slots.stride(0)));
    }
    return {qsl,prefix,rope,req};
}

std::tuple<Tensor,Tensor,Tensor,int64_t,Tensor> step_axes(
        Tensor seq, Tensor cpu, int64_t index, Tensor axes) {
    auto [pos, next, next_cpu, sum] = step(seq,cpu,index);
    TORCH_CHECK(integer(axes) && axes.scalar_type() == at::kLong &&
                axes.dim()==2 && axes.size(0)==3 && axes.size(1)==seq.numel());
    auto next_axes = at::empty(axes.sizes(),axes.options());
    auto* dst = next_axes.data_ptr<int64_t>();
    for (int64_t c=0; c<3; ++c)
        for (int64_t i=0; i<axes.size(1); ++i) {
            const auto v=get(axes,c*axes.stride(0)+i*axes.stride(1));
            TORCH_CHECK(v < std::numeric_limits<int64_t>::max()-index);
            *dst++ = v + (index+1);
        }
    return {pos,next,next_cpu,sum,next_axes};
}
} // namespace qwen4_layout

TORCH_LIBRARY_FRAGMENT(sgl_kernel, m) {
    m.def("qwen4_build_layout(Tensor pos, Tensor? seq, Tensor? starts, int rows, int batch) -> "
          "(Tensor, Tensor, Tensor)", &qwen4_layout::build);
    m.def("qwen4_step_layout(Tensor seq, Tensor cpu, int index) -> (Tensor, Tensor, Tensor, int)",
          &qwen4_layout::step);
    m.def("qwen4_text_axes(Tensor pos) -> Tensor", &qwen4_layout::text_axes);
    m.def("qwen4_layout_req(Tensor pos, Tensor? seq, Tensor? starts, int rows, Tensor slots) -> "
          "(Tensor, Tensor, Tensor, Tensor)", &qwen4_layout::layout_req);
    m.def("qwen4_step_axes(Tensor seq, Tensor cpu, int index, Tensor axes) -> "
          "(Tensor, Tensor, Tensor, int, Tensor)", &qwen4_layout::step_axes);
}
