// Fused Up and four-way mixture on the existing packed activation.
#include <ATen/ATen.h>
#include <string>
#include <variant>
#include <array>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <arm_sve.h>
#include <kutacc.h>
namespace hc14 { using B=bfloat16_t; constexpr int H=8192,N=256,D=2048; inline size_t space(){return 32*64*4*128;} __attribute__((visibility("default"))) void project_up(int m,B* x,B* w,B* residual,B* scratch,B* y,const B* lut); }
namespace hc14 {
const B* table(){
    alignas(64) static const auto lut=[](){
        std::array<at::BFloat16,65536> result{};
        for(int i=0;i<65536;i++){
            at::BFloat16 x;x.x=i;
            float v=float(x);
            result[i]=at::BFloat16(1.f/(1.f+std::exp(-v)));
        }
        return result;
    }();
    return reinterpret_cast<const B*>(lut.data());
}
using T=std::vector<at::Tensor>;
using S=std::vector<std::variant<bool,int64_t,double,std::string>>;
}
extern "C" __attribute__((visibility("default"))) void q4_hc_up_dispatch(hc14::T& t,const hc14::S& s){
    TORCH_CHECK(t.size()==5&&s.size()==1);
    auto mode=std::get<int64_t>(s[0]);
    TORCH_CHECK(mode==3);
    auto m=t[0].size(0);
    TORCH_CHECK(m>=256&&m<=512&&t[0].sizes()==at::IntArrayRef({m,hc14::H}));
    TORCH_CHECK(t[1].sizes()==at::IntArrayRef({m,hc14::N})&&t[2].numel()==hc14::N*hc14::H);
    TORCH_CHECK(t[3].numel()>=hc14::space()&&t[4].sizes()==at::IntArrayRef({m,hc14::D}));
    TORCH_CHECK(kutacc::get_thread_num()==32&&svcntw()==16);
    for(auto &x:t)TORCH_CHECK(x.device().is_cpu()&&x.is_contiguous()&&x.scalar_type()==at::kBFloat16);
    auto a=[&](int i){return static_cast<hc14::B*>(t[i].data_ptr());};
    hc14::project_up(m,a(1),a(2),a(0),a(3),a(4),hc14::table());
}
