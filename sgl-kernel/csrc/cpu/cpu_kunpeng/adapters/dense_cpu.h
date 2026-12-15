#pragma once

#include <ATen/ATen.h>
#include <kutacc.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>

// Only for graph-owned CPU tensors on the dedicated inference thread pool.
// No broadcast, type conversion or aliasing is inferred from numel alone.
namespace dense_cpu {
inline bool enabled() {
    static const bool value = [] {
        const auto *flag = std::getenv("SGLANG_KUNPENG_QWEN_NATIVE_POINTWISE");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return value;
}
inline bool plain(const at::Tensor &t) {
    return t.device().is_cpu() && t.layout() == at::kStrided && !t.is_conj() && !t.is_neg() &&
           t.numel() > 0 && !t.requires_grad();
}
inline bool dense(const at::Tensor &t) { return plain(t) && t.is_contiguous(); }
inline bool separate(const at::Tensor &a, const at::Tensor &b) {
    const auto x = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto y = reinterpret_cast<uintptr_t>(b.data_ptr());
    return x <= y ? y - x >= a.nbytes() : x - y >= b.nbytes();
}
template<class F> inline void chunks(int64_t n, int64_t grain, F fn) {
    if (n < 4 * grain) return fn(0, n);
    kutacc::parallel_for(0, (n + grain - 1) / grain, 1, [&](int64_t i, int64_t j) {
        fn(i * grain, std::min(n, j * grain));
    });
}
inline void move_bytes(void *to, const void *from, int64_t bytes) {
    auto *dst = static_cast<char *>(to);
    auto *src = static_cast<const char *>(from);
    chunks(bytes, 16384, [&](int64_t i, int64_t j) { std::memcpy(dst + i, src + i, j - i); });
}
inline bool copy(const at::Tensor &dst, const at::Tensor &src) {
    if (!enabled() || !dense(dst) || !plain(src) || dst.sizes() != src.sizes()) return false;
    const auto type = src.scalar_type();
    if (src.is_contiguous() && separate(dst, src)) {
        if (type == dst.scalar_type() && (type == at::kBFloat16 || type == at::kFloat)) {
            move_bytes(dst.data_ptr(), src.data_ptr(), src.nbytes());
            return true;
        }
        if (type == at::kBFloat16 && dst.scalar_type() == at::kFloat) {
            auto *x = src.data_ptr<at::BFloat16>();
            auto *y = dst.data_ptr<float>();
            chunks(src.numel(), 2048, [&](int64_t i, int64_t j) {
                for (; i < j; ++i) y[i] = float(x[i]);
            });
            return true;
        }
        if (type == at::kInt && dst.scalar_type() == at::kLong && src.numel() < 128) {
            std::copy_n(src.data_ptr<int>(), src.numel(), dst.data_ptr<int64_t>());
            return true;
        }
    }
    if (type != at::kBFloat16 || dst.scalar_type() != type || src.dim() < 2 ||
        src.is_contiguous() || !src.select(0, 0).is_contiguous()) return false;
    const auto rows = src.size(0), cols = src.numel() / rows, step = src.stride(0);
    if (step < cols) return false;
    auto *x = src.data_ptr<at::BFloat16>();
    auto *y = dst.data_ptr<at::BFloat16>();
    if (reinterpret_cast<uintptr_t>(x + (rows-1)*step + cols) > reinterpret_cast<uintptr_t>(y) &&
        reinterpret_cast<uintptr_t>(y + dst.numel()) > reinterpret_cast<uintptr_t>(x)) return false;
    chunks(rows, std::max<int64_t>(1, 8192 / cols), [&](int64_t i, int64_t j) {
        for (; i < j; ++i) std::memcpy(y + i*cols, x + i*step, cols * sizeof(*x));
    });
    return true;
}
inline bool cat(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out, int64_t dim) {
    if (!enabled() || (dim != -1 && dim != 1) || a.dim()!=2 || b.dim()!=2 || out.dim()!=2 ||
        !dense(a) || !dense(b) || !dense(out) || a.scalar_type()!=at::kBFloat16 ||
        b.scalar_type()!=a.scalar_type() || out.scalar_type()!=a.scalar_type() ||
        a.size(0)!=b.size(0) || out.size(0)!=a.size(0) || out.size(1)!=a.size(1)+b.size(1) ||
        !separate(out,a) || !separate(out,b)) return false;
    const auto left=a.size(1), right=b.size(1);
    auto *x=a.data_ptr<at::BFloat16>(), *y=b.data_ptr<at::BFloat16>(), *z=out.data_ptr<at::BFloat16>();
    chunks(a.size(0), std::max<int64_t>(1, 8192/(left+right)), [&](int64_t i, int64_t j) {
        for (; i<j; ++i) {
            auto *dst=z+i*(left+right);
            std::memcpy(dst,x+i*left,left*sizeof(*x));
            std::memcpy(dst+left,y+i*right,right*sizeof(*y));
        }
    });
    return true;
}
inline bool state(const at::Tensor &pool, const at::Tensor &index, const at::Tensor &row, bool store) {
    if (!enabled() || !dense(pool) || !dense(row) || !dense(index) || pool.dim()!=4 ||
        row.dim()!=4 || row.size(0)!=1 || pool.sizes().slice(1)!=row.sizes().slice(1) ||
        pool.scalar_type()!=at::kFloat || row.scalar_type()!=at::kFloat || index.dim()!=1 ||
        index.numel()!=1 || (index.scalar_type()!=at::kLong && index.scalar_type()!=at::kInt) ||
        !separate(pool,row)) return false;
    const int64_t slot = index.scalar_type()==at::kInt ? *index.data_ptr<int>() : *index.data_ptr<int64_t>();
    TORCH_CHECK(slot>=0 && slot<pool.size(0), "invalid state row");
    auto *a=pool.data_ptr<float>() + slot*row.numel(), *b=row.data_ptr<float>();
    move_bytes(store ? a : b, store ? b : a, row.nbytes());
    return true;
}
} // namespace dense_cpu
