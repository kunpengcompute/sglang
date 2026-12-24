// Single post-verify commit. No captured pointers or additional persistent state.
#include <ATen/core/Tensor.h>
#include <torch/library.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>
#include <kutacc.h>


namespace {
using at::Tensor;
using Index = std::int64_t;
using Byte = unsigned char;
struct Selection { Index slot, row, step; };

bool index_tensor(const Tensor &v) {
    return v.device().is_cpu() && v.layout()==at::kStrided && v.dim()==1 &&
        (v.scalar_type()==at::kInt || v.scalar_type()==at::kLong);
}
Index item(const Tensor &v, Index i) {
    const Index p=i*v.stride(0);
    return v.scalar_type()==at::kInt ? v.data_ptr<int32_t>()[p] : v.data_ptr<int64_t>()[p];
}
bool dense(const Tensor &v) {
    return v.device().is_cpu() && v.layout()==at::kStrided && v.is_contiguous() &&
           !v.is_neg() && !v.is_conj() && v.numel()>0;
}
bool matches(const Tensor &live, const Tensor &snap) {
    return dense(live) && dense(snap) && live.dim()>=3 && live.dim()+1==snap.dim() &&
           live.size(0)==snap.size(0) && live.sizes().slice(2)==snap.sizes().slice(3) &&
           live.scalar_type()==snap.scalar_type();
}
bool overlap(const Tensor &a,const Tensor &b) {
    auto x=reinterpret_cast<uintptr_t>(a.data_ptr()), y=reinterpret_cast<uintptr_t>(b.data_ptr());
    return x<=y ? y-x<a.nbytes() : x-y<b.nbytes();
}
bool commit(Tensor ssm, Tensor conv, const Tensor &state_checkpoints, const Tensor &conv_checkpoints,
            const Tensor &slots, const Tensor &steps, const std::optional<Tensor> &track_slots,
            const std::optional<Tensor> &track_steps) {
    // Retain the regular Python path for unsupported tensor layouts.
    if (!matches(ssm,state_checkpoints) || !matches(conv,conv_checkpoints) ||
        ssm.sizes().slice(0,2)!=conv.sizes().slice(0,2) ||
        state_checkpoints.sizes().slice(0,3)!=conv_checkpoints.sizes().slice(0,3) ||
        !index_tensor(slots) || !index_tensor(steps) ||
        bool(track_slots)!=bool(track_steps) ||
        (track_slots && (!index_tensor(*track_slots)||!index_tensor(*track_steps)))) return false;
    if (overlap(ssm,conv) || overlap(ssm,state_checkpoints) || overlap(ssm,conv_checkpoints) ||
        overlap(conv,state_checkpoints) || overlap(conv,conv_checkpoints)) return false;

    Index layers=ssm.size(0), capacity=ssm.size(1), rows=state_checkpoints.size(1);
    Index depth=state_checkpoints.size(2);
    std::vector<Selection> work;
    work.reserve(steps.numel()+(track_steps ? track_steps->numel() : 0));
    auto append=[&](const Tensor &dest,const Tensor &accepted) {
        TORCH_CHECK(dest.numel()>=accepted.numel(), "GDN missing destination indices");
        for (Index row=0;row<accepted.numel();++row) {
            Index step=item(accepted,row);
            if (step<0) continue;
            Index slot=item(dest,row);
            if (slot<0) slot+=capacity; // same negative indexing as Python
            TORCH_CHECK(slot>=0 && slot<capacity && row<rows && step<depth,
                        "GDN commit index out of range: ",slot,",",row,",",step);
            // Preserve the Python loop's last-writer rule, including track overrides.
            auto prev=std::find_if(work.begin(),work.end(),[&](auto &a){return a.slot==slot;});
            if (prev==work.end()) work.push_back({slot,row,step});
            else *prev={slot,row,step};
        }
    };
    append(slots,steps);
    if (track_slots) append(*track_slots,*track_steps);
    if (work.empty()) return true;
    const auto count=Index(work.size());
    auto *s=static_cast<Byte*>(ssm.data_ptr()), *c=static_cast<Byte*>(conv.data_ptr());
    auto *ps=static_cast<const Byte*>(state_checkpoints.data_ptr());
    auto *pc=static_cast<const Byte*>(conv_checkpoints.data_ptr());
    const Index sb=ssm.nbytes()/(layers*capacity), cb=conv.nbytes()/(layers*capacity);
    constexpr Index tile=16384;
    const Index slices=1+(sb-1)/tile, total=layers*count*slices;
    auto copy=[&](Index begin,Index end){
        while (begin<end) {
            Index block=begin/slices, layer=block/count;
            const auto &w=work[block%count];
            Index src=(layer*rows+w.row)*depth+w.step, dst=layer*capacity+w.slot;
            Index next=std::min(end,(block+1)*slices), off=(begin-block*slices)*tile;
            Index stop=std::min(sb,(next-block*slices)*tile);
            std::memcpy(s+dst*sb+off,ps+src*sb+off,stop-off);
            if (!off) std::memcpy(c+dst*cb,pc+src*cb,cb);
            begin=next;
        }
    };
    kutacc::parallel_for(0,total,1,copy);

    return true;
}
} // namespace

TORCH_LIBRARY(q4_gcommit,m) {
    m.def("selected(Tensor(a!) ssm, Tensor(b!) conv, Tensor state_checkpoints, Tensor conv_checkpoints, "
          "Tensor slots, Tensor steps, Tensor? track_slots, Tensor? track_steps) -> bool");
    m.impl("selected",c10::DispatchKey::CPU,TORCH_FN(commit));
}
