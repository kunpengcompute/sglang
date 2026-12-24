// Post-verify only. Every pointer is resolved from this call's tensors.
// GDN work partition follows the the selected-state commit.
#include <ATen/core/Tensor.h>
#include <torch/library.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>
#include <kutacc.h>

namespace {
using at::Tensor;
using I = std::int64_t;
using Byte = unsigned char;
using Opt = std::optional<Tensor>;
struct Sel { I slot, row, step; };
struct Fragment { Byte* to; const Byte* from; I bytes; };
constexpr I tile = 16384;
bool cpu(const Tensor& t) {
    return t.device().is_cpu() && t.layout()==at::kStrided && !t.is_neg() && !t.is_conj();
}
bool index_tensor(const Tensor &v) {
    return cpu(v) && v.dim()==1 && (v.scalar_type()==at::kInt || v.scalar_type()==at::kLong);
}
I item(const Tensor &v, I i) {
    const I p=i*v.stride(0);
    return v.scalar_type()==at::kInt ? v.data_ptr<int32_t>()[p] : v.data_ptr<int64_t>()[p];
}
bool dense(const Tensor &v) {
    return cpu(v) && v.is_contiguous() && v.numel()>0;
}
bool matches(const Tensor &live,const Tensor &snap) {
    return dense(live) && dense(snap) && live.dim()>=3 && live.dim()+1==snap.dim() &&
           live.size(0)==snap.size(0) && live.sizes().slice(2)==snap.sizes().slice(3) &&
           live.scalar_type()==snap.scalar_type();
}
// Distinct writes only. Later rows and optional tracking override earlier
// destinations. QSA and PLE use different selection lists for step zero.
void put(std::vector<Sel>& work,I slot,I row,I step) {
    for (auto &w:work) if (w.slot==slot) {w={slot,row,step}; return;}
    work.push_back({slot,row,step});
}
bool joint(Tensor ssm,Tensor conv,const Tensor& ss,const Tensor& cc,
           const Tensor& slots,const Tensor& steps,const Opt& tracks,const Opt& tsteps,
           const Tensor& req,at::TensorList live,at::TensorList snaps,I triples) {
    // All declines happen before the first write: the caller runs both original
    // commits on decline (including their bounds and error behaviour).
    if (!matches(ssm,ss) || !matches(conv,cc) ||
        ssm.sizes().slice(0,2)!=conv.sizes().slice(0,2) ||
        ss.sizes().slice(0,3)!=cc.sizes().slice(0,3) ||
        !index_tensor(slots) || !index_tensor(steps) || !index_tensor(req) ||
        bool(tracks)!=bool(tsteps) || (tracks && (!index_tensor(*tracks)||!index_tensor(*tsteps))) ||
        steps.numel()==0 || req.numel()!=steps.numel() || live.size()!=snaps.size() ||
        triples<=0 || size_t(triples)>live.size()/3 || (live.size()-3*triples)%2) return false;
    const I layers=ssm.size(0),capacity=ssm.size(1),rows=ss.size(1),depth=ss.size(2);
    std::vector<Sel> gdn;
    auto append=[&](const Tensor& dest,const Tensor& accepted) {
        if(dest.numel()<accepted.numel()) return false;
        for (I row=0;row<accepted.numel();++row) {
            I step=item(accepted,row);
            if (step<0) continue;
            I slot=item(dest,row);
            if (slot<0) slot+=capacity;
            if (slot<0 || slot>=capacity || row>=rows || step>=depth) return false;
            put(gdn,slot,row,step);
        }
        return true;
    };
    if (!append(slots,steps) || (tracks&&!append(*tracks,*tsteps)) || gdn.empty()) return false;
    const I count=I(gdn.size());
    std::vector<Sel> qsa,ple;
    for (I row=0;row<req.numel();++row) {
        I slot=item(req,row), step=item(steps,row);
        if(slot<0 || slot>INT32_MAX || step< -1 || step>=INT32_MAX) return false;
        put(qsa,slot,row,step+1);
        if(step>=0) put(ple,slot,row,step+1);
    }
    // Include cross-family aliases; the two old commits ran in sequence.
    // Adjacent slices of the same backing arena are allowed.
    std::vector<std::pair<uintptr_t,uintptr_t>> ranges;
    ranges.reserve(4+2*live.size());
    auto span=[&](const Tensor& t) {
        auto start=reinterpret_cast<uintptr_t>(t.data_ptr());
        ranges.emplace_back(start,start+t.nbytes());
    };
    span(ssm);span(conv);span(ss);span(cc);
    std::vector<Fragment> narrow,wide;
    narrow.reserve(live.size()*req.numel());
    wide.reserve(9*req.numel());
    for(size_t k=0;k<live.size();++k) {
        const auto& dst=live[k];const auto& src=snaps[k];
        if(!dense(dst)||!dense(src)||dst.scalar_type()!=src.scalar_type()||
           dst.dim()<1||src.dim()!=dst.dim()+1||dst.size(0)!=src.size(0)||
           dst.sizes().slice(1)!=src.sizes().slice(2)||dst.is_alias_of(src)) return false;
        span(dst);span(src);
        const bool is_qsa=k<size_t(3*triples),length=is_qsa && k%3==2;
        if(length && (src.dim()!=2 || src.scalar_type()!=at::kInt)) return false;
        const I cap=dst.size(0),n=src.size(1),bytes=dst.nbytes()/cap;
        // Validate even superseded rows, including every QSA marker.
        for(I row=0;row<req.numel();++row) {
            const I slot=item(req,row),which=item(steps,row)+1;
            if(!is_qsa && !which) continue;
            if(slot>=cap || which>=n ||
               (length && src.data_ptr<int32_t>()[slot*n+which]<0)) return false;
        }
        auto* to=static_cast<Byte*>(dst.data_ptr());
        auto* from=static_cast<const Byte*>(src.data_ptr());
        auto& extra=bytes>tile?wide:narrow;
        for(const auto& w:(is_qsa?qsa:ple)) {
            const I di=w.slot*bytes,si=(w.slot*n+w.step)*bytes;
            for(I off=0;off<bytes;off+=tile)
                extra.push_back({to+di+off,from+si+off,std::min(tile,bytes-off)});
        }
    }
    std::sort(ranges.begin(),ranges.end());
    for(size_t i=1;i<ranges.size();++i)
        if(ranges[i-1].second>ranges[i].first) return false;
    const I sb=ssm.nbytes()/(layers*capacity),cb=conv.nbytes()/(layers*capacity);
    const I slices=1+(sb-1)/tile,total=layers*count*slices,num=I(std::max(narrow.size(),wide.size()));
    if(num && total>std::numeric_limits<I>::max()/num) return false;
    auto* s=static_cast<Byte*>(ssm.data_ptr());auto* c=static_cast<Byte*>(conv.data_ptr());
    auto* ps=static_cast<const Byte*>(ss.data_ptr());auto* pc=static_cast<const Byte*>(cc.data_ptr());
    auto copy=[&](I begin,I end) {
        // The same [begin,end) partition maps to disjoint extra fragments.
        const I start=begin;
        while(begin<end) {
            I block=begin/slices,layer=block/count;
            const auto& w=gdn[block%count];
            I src=(layer*rows+w.row)*depth+w.step,dst=layer*capacity+w.slot;
            I next=std::min(end,(block+1)*slices),off=(begin-block*slices)*tile;
            I stop=std::min(sb,(next-block*slices)*tile);
            std::memcpy(s+dst*sb+off,ps+src*sb+off,stop-off);
            if(!off)std::memcpy(c+dst*cb,pc+src*cb,cb);
            begin=next;
        }
        auto distribute=[&](const std::vector<Fragment>& extra) {
            const I n=I(extra.size()),first=start*n/total,limit=end*n/total;
            for(I j=first;j<limit;++j)std::memcpy(extra[j].to,extra[j].from,extra[j].bytes);
        };
        distribute(wide);
        distribute(narrow);
    };
    kutacc::parallel_for(0,total,1,copy);

    return true;
}
}
TORCH_LIBRARY(qwen4_verify_commit,m) {
    m.def("selected(Tensor(a!) ssm, Tensor(b!) conv, Tensor ss, Tensor cc, Tensor slots, Tensor steps, "
          "Tensor? tracks, Tensor? tsteps, Tensor req, Tensor(c!)[] live, Tensor[] snaps, int triples) -> bool");
    m.impl("selected",c10::DispatchKey::CPU,TORCH_FN(joint));
}
