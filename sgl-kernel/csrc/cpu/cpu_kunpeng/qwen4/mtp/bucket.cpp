// Real, warmed Qwen4 DRAFT_EXTEND only. A miss returns {} before any writes.
// The caller passes the live tensors, never pointers remembered across replays.
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <torch/library.h>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {
using at::Tensor;
using I = int64_t;
bool integer(const Tensor& t) { return t.scalar_type()==at::kLong || t.scalar_type()==at::kInt; }
I read(const Tensor& t,I k) {
    return t.scalar_type()==at::kLong ? t.data_ptr<int64_t>()[k] : t.data_ptr<int32_t>()[k];
}
Tensor pad(const Tensor& src, I n, int fill=0) {
    if(src.size(0)==n) return src;
    auto dims=src.sizes().vec();
    dims[0]=n;
    auto dst=at::empty(dims,src.options());
    const auto used=src.nbytes();
    TORCH_CHECK(used<=dst.nbytes());
    std::memcpy(dst.data_ptr(),src.data_ptr(),used);
    std::memset(static_cast<uint8_t*>(dst.data_ptr())+used,fill,dst.nbytes()-used);
    return dst;
}
std::vector<Tensor> pack(at::TensorList a, I rows, I count, at::IntArrayRef lens) {
    if(a.size()!=10 || lens.empty() || count<1 || count>128 || rows<1 || rows>128) return {};
    for(const auto& t:a)
        if(!t.is_cpu() || t.layout()!=at::kStrided || !t.is_contiguous() ||
           t.is_neg() || t.is_conj() || t.is_quantized()) return {};
    const auto &ids=a[0], &pos=a[1], &loc=a[2], &h=a[3], &seq=a[4], &start=a[5],
               &slots=a[6], &lengths=a[7], &owner=a[8], &axes=a[9];
    const I b=lens.size(), m=ids.numel();
    if(b>count || b>m || m>rows || ids.dim()!=1 || ids.scalar_type()!=at::kLong ||
       pos.dim()!=1 || !integer(pos) || pos.numel()!=m ||
       loc.dim()!=1 || !integer(loc) || loc.numel()!=m ||
       h.dim()!=2 || h.scalar_type()!=at::kBFloat16 || h.size(0)!=m || h.size(1)<1 ||
       owner.dim()!=2 || owner.scalar_type()!=h.scalar_type() || owner.size(1)!=h.size(1) ||
       owner.data_ptr()!=h.data_ptr() || (owner.size(0)!=m && owner.size(0)!=rows) ||
       !integer(axes) || !( (axes.dim()==1 && axes.numel()==m) ||
                           (axes.dim()==2 && axes.size(0)==3 && axes.size(1)==m) )) return {};
    for(I j=4;j<=7;++j) if(!integer(a[j]) || a[j].dim()!=1 || a[j].numel()!=b) return {};
    I off=0;
    for(I r=0;r<b;++r){
        if(lens[r]<1 || lens[r]>m-off || read(start,r)!=off || read(lengths,r)!=lens[r]) return {};
        const I slot=read(slots,r), p=read(axes,off);
        if(slot<INT32_MIN || slot>INT32_MAX || p<INT32_MIN || p>INT32_MAX) return {};
        off+=lens[r];
    }
    if(off!=m) return {};
    auto i32=axes.options().dtype(at::kInt);
    auto qsl=at::empty({count+2},i32), prefix=at::empty({count+1},i32), req=at::empty({count+1},i32);
    auto rope=at::empty({rows,3},axes.options()), lengths_out=at::empty({count},lengths.options());
    auto *q=qsl.data_ptr<int32_t>(), *pre=prefix.data_ptr<int32_t>(), *ix=req.data_ptr<int32_t>();
    std::memset(rope.data_ptr(),0,rope.nbytes());
    const I cs=axes.dim()==1 ? 0 : axes.stride(0);
    q[0]=0;
    for(I r=0;r<count;++r){
        const I len=r<b ? lens[r] : 0;
        q[r+1]=q[r]+len;
        ix[r]=r<b ? read(slots,r) : 0;
        pre[r]=(r<b && read(seq,r)>0) ? read(axes,q[r]) : -1;
        if(lengths.scalar_type()==at::kInt) lengths_out.data_ptr<int32_t>()[r]=len;
        else lengths_out.data_ptr<int64_t>()[r]=len;
        if(pre[r]>=0){
            for(I i=q[r];i<q[r+1];++i) for(I c=0;c<3;++c){
                const I v=read(axes,i+c*cs);
                if(axes.scalar_type()==at::kInt) rope.data_ptr<int32_t>()[3*i+c]=v;
                else rope.data_ptr<int64_t>()[3*i+c]=v;
            }
        }
    }
    ix[count]=0; pre[count]=-1; q[count+1]=rows;
    return {pad(ids,rows),pad(pos,rows),pad(loc,rows,0xff),pad(owner,rows),
            rope,req,prefix,qsl,lengths_out};
}
TORCH_LIBRARY(qwen4_draft_bucket,m){
    m.def("pack(Tensor(a)[] args, int rows, int count, int[] lens) -> Tensor(a)[]",&pack);
}
}
