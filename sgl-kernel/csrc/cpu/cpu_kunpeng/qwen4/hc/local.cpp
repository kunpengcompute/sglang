#include "hc_local.h"
#include "hc16_kernel.h"

extern "C" __attribute__((visibility("default")))
void q4_hc_local_dispatch(hc10::T& t,const hc10::S& s){
    using namespace q4hc16;
    TORCH_CHECK(s.size()==3 && svcntw()==16 && kutacc::get_thread_num()==32);
    const bool pre=std::get<bool>(s[0]);
    const float eps=std::get<double>(s[1]);
    const auto rank=std::get<int64_t>(s[2]);
    const int idx=pre?3:4;
    TORCH_CHECK(t.size()==idx+7);
    for(const auto& a:t)bf(a);
    const auto m=t[0].size(0);
    TORCH_CHECK(m>=1 && m<=4 && t[0].dim()==2 && t[0].size(1)==H);
    TORCH_CHECK(t[1].dim()==2 && t[1].size(0)==m && t[1].size(1)==(pre?4:H));
    TORCH_CHECK(t[2].dim()==2 && t[2].size(1)==TK && t[2].size(0)%m==0);
    const auto step=t[2].size(0)/m;
    // In local HC the unprepared gate can consume the same rank-strided
    // branch as the prepared path. Both use data(2) + rank*TK and row*step.
    TORCH_CHECK(step<=1024 && rank>=0 && rank<step && (pre || step==1 || step==16));
    TORCH_CHECK(pre || (t[3].dim()==2 && t[3].size(0)==4 && t[3].size(1)==H));
    TORCH_CHECK(t[idx].numel()==H);
    TORCH_CHECK(t[idx+1].dim()==2 && t[idx+1].size(0)==N && t[idx+1].size(1)==H);
    TORCH_CHECK(t[idx+2].dim()==2 && t[idx+2].size(0)==H && t[idx+2].size(1)==N);
    TORCH_CHECK(t[idx+3].numel()>=m*(8*H+5*N));
    TORCH_CHECK(t[idx+4].sizes()==t[0].sizes() && t[idx+5].sizes()==t[0].sizes());
    TORCH_CHECK(t[idx+6].dim()==2 && t[idx+6].size(0)==m && t[idx+6].size(1)==TK);
    auto data=[&](int j){return t[j].data_ptr<BF>();};
    auto raw=[&](int j){return reinterpret_cast<B*>(data(j));};
    Input job{int(m),int(step),pre,data(0),data(1),data(2)+rank*TK,pre?nullptr:data(3),data(idx),eps,
        data(idx+4),data(idx+5),raw(idx+1),raw(idx+2),raw(idx+3),raw(idx+6),
        reinterpret_cast<const B*>(silu_bf16_table()),reinterpret_cast<const B*>(sigmoid_bf16_table())};
    q4hc20::run_local<false>(job,{},nullptr);
}
