// Invocation-local outputs; never retain a pointer to the graph or bridge.
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <torch/library.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <kutacc.h>

namespace {
using BF = at::BFloat16;
using at::Tensor;
#include "probability_decode.inc"

std::tuple<Tensor,Tensor,Tensor> finish(const Tensor &msg,int64_t shard,int64_t ranks,
                                       const Tensor &hidden,int64_t direct_rows) {
    TORCH_CHECK(msg.is_cpu() && msg.is_contiguous() && msg.dim()==2 && msg.scalar_type()==at::kBFloat16 &&
                shard>0 && shard<=32640 && shard%32==0 && ranks>0 && ranks<=INT32_MAX/shard &&
                msg.size(1)==ranks*prob_pitch(shard));
    TORCH_CHECK(hidden.is_cpu() && hidden.layout()==at::kStrided && direct_rows>=0);
    const auto n=msg.size(0), width=msg.size(1);
    auto p=at::empty({n,1},msg.options().dtype(at::kFloat));
    auto i=at::empty({n,1},msg.options().dtype(at::kLong));
    const auto* src=msg.data_ptr<BF>();
    auto* prob=p.data_ptr<float>();
    auto* ids=i.data_ptr<int64_t>();
    const bool copy_rows=hidden.dim()==2 && hidden.size(0)==n && hidden.size(1)>0 &&
        hidden.is_contiguous() && hidden.stride(0)==hidden.size(1) && hidden.stride(1)==1 &&
        hidden.scalar_type()==at::kBFloat16 &&
        !hidden.is_conj() && !hidden.is_neg() && !hidden.requires_grad();
    auto h=copy_rows ? at::empty(hidden.sizes(),hidden.options()) : Tensor();
    auto *dst=copy_rows ? h.data_ptr<BF>() : nullptr;
    const auto *from=copy_rows ? hidden.data_ptr<BF>() : nullptr;
    const auto stride=copy_rows ? hidden.size(1) : 0;
    auto work=[&](int64_t a,int64_t b){
        for(int64_t r=a;r<b;++r) {
            ids[r]=prob_finish_row(src+r*width,shard,ranks,prob[r]);
            if(copy_rows) std::memcpy(dst+r*stride,from+r*stride,stride*sizeof(BF));
        }
    };
    if(n<=direct_rows) work(0,n);
    else kutacc::parallel_for(0,n,1,work);
    for(int64_t r=0;r<n;++r) TORCH_CHECK(ids[r]>=0,"Invalid Draft probability payload");
    if(!copy_rows) h=hidden.clone();
    return std::make_tuple(p,i,h);
}
TORCH_LIBRARY(qwen4_draft_finish,m) {
    m.def("finish(Tensor msg, int shard, int ranks, Tensor hidden, int direct_rows=1) -> (Tensor, Tensor, Tensor)",finish);
}
}
