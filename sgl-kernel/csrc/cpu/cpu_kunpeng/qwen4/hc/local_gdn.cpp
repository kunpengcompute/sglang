#include "hc_local.h"
#include "hc18_kernel.h"

extern "C" __attribute__((visibility("default")))
void q4_hc_gdn_dispatch(hc10::T& t,const hc10::S& s){
    using namespace q4hc18;
    TORCH_CHECK(t.size()==17 && s.size()==1 && svcntw()==16 && kutacc::get_thread_num()==32);
    const float eps=std::get<double>(s[0]);
    for(const auto& v:t)TORCH_CHECK(v.device().is_cpu() && v.is_contiguous());
    for(int i=0;i<17;i++)if(i<7 || i>=12)bf(t[i]);
    const auto m=t[0].size(0);
    TORCH_CHECK(m>=1 && m<=4 && t[0].sizes()==at::IntArrayRef({m,H}));
    TORCH_CHECK(t[1].sizes()==t[0].sizes() && t[2].sizes()==at::IntArrayRef({m,TK}));
    TORCH_CHECK(t[3].sizes()==at::IntArrayRef({4,H}) && t[4].numel()==H);
    TORCH_CHECK(t[5].sizes()==at::IntArrayRef({N,H}) && t[6].sizes()==at::IntArrayRef({H,N}));
    static_assert(TK==ba4::H);
    TORCH_CHECK(t[7].sizes()==at::IntArrayRef({ba4::N,TK}) && t[8].sizes()==at::IntArrayRef({32,TK}));
    TORCH_CHECK(t[9].numel()==ba4::N && t[10].numel()==32);
    const auto hc_words=(m*(8*H+5*N)+1024)/2;
    TORCH_CHECK(t[11].numel()>=hc_words+m*(TK/2+1)+ba4::workspace(m)/2);
    TORCH_CHECK(t[12].sizes()==t[0].sizes() && t[13].sizes()==t[0].sizes());
    TORCH_CHECK(t[14].sizes()==t[2].sizes() && t[15].sizes()==at::IntArrayRef({m,ba4::N}));
    TORCH_CHECK(t[16].sizes()==at::IntArrayRef({m,4}));
    auto data=[&](int j){return t[j].data_ptr<BF>();};
    auto raw=[&](int j){return reinterpret_cast<B*>(data(j));};
    auto work=t[11].data_ptr<float>();
    auto gw=work+hc_words;
    auto q=reinterpret_cast<int8_t*>(gw);
    auto tmp=reinterpret_cast<B*>(gw+m*TK/2);
    auto sx=gw+m*TK/2+ba4::workspace(m)/2;
    q4hc16::Input job{int(m),1,false,data(0),data(1),data(2),data(3),data(4),eps,
        data(12),data(13),raw(5),raw(6),reinterpret_cast<B*>(work),raw(14),
        reinterpret_cast<const B*>(silu_bf16_table()),reinterpret_cast<const B*>(sigmoid_bf16_table())};
    ba4::Input g{int(m),job.out,t[7].data_ptr<int8_t>(),t[8].data_ptr<int8_t>(),
        t[9].data_ptr<float>(),t[10].data_ptr<float>(),q,q+m*TK,sx,raw(15),raw(16)};
    q4hc20::run_local<true>(job,g,tmp);
}
