#include <ATen/ATen.h>
#include <torch/library.h>
#include <limits>
namespace {
using at::Tensor;
// A speculative append that needs no new page. Validate the entire batch
// before writing any slot. Caller owns the scheduler and request table.
std::vector<Tensor> append(const Tensor& table, const Tensor& req, const Tensor& seq, int64_t width, int64_t page, bool draft){
    if(!table.is_cpu() || !req.is_cpu() || !seq.is_cpu() || !table.is_contiguous()
        || !seq.is_contiguous() || !req.is_contiguous() || table.dim()!=2
        || req.dim()!=1 || seq.dim()!=1 || req.numel()!=seq.numel() || !req.numel()
        || table.scalar_type()!=at::kInt || seq.scalar_type()!=at::kLong
        || req.scalar_type()!=at::kLong || width<=0 || width>=page || width>table.size(1))return {};
    auto b=seq.numel(), n=table.size(1);
    auto s=seq.data_ptr<int64_t>(), r=req.data_ptr<int64_t>();
    auto t=table.data_ptr<int32_t>();
    auto last=at::empty_like(seq);
    auto l=last.data_ptr<int64_t>();
    for(int64_t i=0;i<b;++i){
        if(r[i]<0 || r[i]>=table.size(0) || s[i]<=0 || s[i]>n-width || s[i]%page==0 || s[i]%page>page-width)return {};
        l[i]=t[r[i]*n+s[i]-1];
        if(l[i]<0 || l[i]>INT32_MAX-width || (l[i]+1)%page!=s[i]%page)return {};
    }
    auto loc=at::empty({b*width},seq.options());
    auto x=loc.data_ptr<int64_t>();
    auto pos=draft?at::empty_like(seq):last;
    auto p=pos.data_ptr<int64_t>();
    for(int64_t i=0;i<b;++i){
        if(draft)p[i]=s[i]-1;
        for(int64_t j=0;j<width;++j)t[r[i]*n+s[i]+j]=x[i*width+j]=l[i]+1+j;
    }
    return {loc,pos};
}
}
TORCH_LIBRARY(qwen4_mtp_pages,m){
 m.def("append(Tensor(a!) table, Tensor req, Tensor seq, int width, int page, bool draft) -> Tensor[]");
 m.impl("append",torch::dispatch(c10::DispatchKey::CPU,TORCH_FN(append)));
}

namespace {
// Convert the live compact stream to draft metadata. No padded offsets,
// shared scratch, or cross-step references to graph pool storage.
bool dense_index(const Tensor& x){
    return x.is_cpu() && x.layout()==at::kStrided && x.is_contiguous()
        && !x.is_neg() && (x.scalar_type()==at::kInt || x.scalar_type()==at::kLong);
}
int64_t at_index(const Tensor& x, int64_t i){
    return x.scalar_type()==at::kLong ? x.data_ptr<int64_t>()[i] : x.data_ptr<int32_t>()[i];
}
std::vector<Tensor> extend_meta(const Tensor& ids, const Tensor& lengths, const Tensor& count,
                               at::IntArrayRef prefixes) {
    const int64_t b=count.numel();
    if(!dense_index(ids)||!dense_index(lengths)||!dense_index(count)||!b||
       ids.dim()!=1||lengths.dim()!=1||count.dim()!=1||lengths.numel()!=b||
       lengths.scalar_type()!=at::kLong||count.scalar_type()!=at::kInt||
       ids.numel()>INT32_MAX)return {};
    auto n=count.data_ptr<int32_t>();
    auto s=lengths.data_ptr<int64_t>();
    int64_t total=0;
    for(int64_t i=0;i<b;++i){
        if(n[i]<=0||n[i]>s[i])return {};
        total+=n[i];
    }
    if(total!=ids.numel())return {};
    // Preserve even an empty or stale prefix list exactly as ForwardBatch did.
    auto prefix=at::empty({int64_t(prefixes.size())},count.options());
    for(size_t i=0;i<prefixes.size();++i){
        if(prefixes[i]<INT32_MIN||prefixes[i]>INT32_MAX)return {};
        prefix.data_ptr<int32_t>()[i]=int32_t(prefixes[i]);
    }
    auto input=at::empty({total},lengths.options()),pos=at::empty_like(input);
    auto last=at::empty_like(count),start=at::empty_like(count),lens=at::empty_like(count);
    auto x=input.data_ptr<int64_t>(),p=pos.data_ptr<int64_t>();
    int64_t k=0;
    for(int64_t i=0;i<b;++i){
        start.data_ptr<int32_t>()[i]=int32_t(k);
        lens.data_ptr<int32_t>()[i]=n[i];
        for(int j=0;j<n[i];++j,++k){
            x[k]=at_index(ids,k);
            p[k]=s[i]-n[i]+j;
        }
        if(x[k-1]<INT32_MIN||x[k-1]>INT32_MAX)return {};
        last.data_ptr<int32_t>()[i]=int32_t(x[k-1]);
    }
    return {input,pos,last,lens,prefix,start};
}
// Materialize while still inside the draft scope. The verify chain here has
// top-k 1 and the first column is the accepted root. Match torch.cat dtype.
std::vector<Tensor> chain_meta(const Tensor& root, const c10::List<Tensor>& steps,const Tensor& seq){
    const auto b=root.numel(), n=int64_t(steps.size())+1;
    if(!dense_index(root)||root.dim()!=1||!b||n<=1||!dense_index(seq)||
       seq.dim()!=1||seq.numel()!=b||seq.scalar_type()!=at::kLong||b>INT64_MAX/n)return {};
    bool wide=root.scalar_type()==at::kLong;
    for(size_t t=0;t<steps.size();++t){
        auto v=steps.get(t);
        if(!dense_index(v)||v.dim()!=2||v.size(0)!=b||v.size(1)!=1)return {};
        wide|=v.scalar_type()==at::kLong;
    }
    auto out=at::empty({b*n},wide?seq.options():root.options());
    auto pos=at::empty({b*n},seq.options());
    for(int64_t j=0;j<n;++j){
        auto v=j?steps.get(j-1):root;
        for(int64_t i=0;i<b;++i){
            const int64_t k=i*n+j, x=at_index(v,i), s=seq.data_ptr<int64_t>()[i];
            if(s<0||s>INT64_MAX-n)return {};
            pos.data_ptr<int64_t>()[k]=s+j;
            if(wide)out.data_ptr<int64_t>()[k]=x;else out.data_ptr<int32_t>()[k]=int32_t(x);
        }
    }
    return {out,pos};
}
}
TORCH_LIBRARY_FRAGMENT(qwen4_mtp_pages,m){
    m.def("extend_meta(Tensor ids, Tensor lengths, Tensor count, int[] prefixes) -> Tensor[]");
    m.impl("extend_meta",torch::dispatch(c10::DispatchKey::CPU,TORCH_FN(extend_meta)));
    m.def("chain_meta(Tensor root, Tensor[] steps, Tensor seq) -> Tensor[]");
    m.impl("chain_meta",torch::dispatch(c10::DispatchKey::CPU,TORCH_FN(chain_meta)));
}
