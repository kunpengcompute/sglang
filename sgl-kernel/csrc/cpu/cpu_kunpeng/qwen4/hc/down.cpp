// Packed output feeds the ordinary HC Up projection with its original tiling.
#include <ATen/ATen.h>
#include <string>
#include <variant>
#include <array>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <arm_sve.h>
#include <kutacc.h>
namespace hc13 { using B=bfloat16_t; constexpr int H=8192,N=256,D=2048; inline size_t space(int m){return size_t(m)*(2*H+4*N);} __attribute__((visibility("default"))) void project_down(int m,B* x,B* w,B* scratch,B* y,const B* lut); }
namespace hc13 {
const B* table(){
    alignas(64) static const auto lut=[](){
        std::array<at::BFloat16,65536> result{};
        for(int i=0;i<65536;i++){
            at::BFloat16 x;x.x=i;
            float v=float(x);
            result[i]=at::BFloat16(v*(1.f/(1.f+std::exp(-v))));
        }
        return result;
    }();
    return reinterpret_cast<const B*>(lut.data());
}
using T=std::vector<at::Tensor>;
using S=std::vector<std::variant<bool,int64_t,double,std::string>>;
}
extern "C" __attribute__((visibility("default"))) void q4_hc_down_dispatch(hc13::T& t,const hc13::S& s){
    TORCH_CHECK(t.size()==4&&s.size()==1);
    auto mode=std::get<int64_t>(s[0]);
    TORCH_CHECK(mode==4);
    auto m=t[0].size(0);
    TORCH_CHECK(m>=64&&m<=512&&t[0].sizes()==at::IntArrayRef({m,hc13::H}));
    TORCH_CHECK(t[1].numel()==hc13::N*hc13::H&&t[2].numel()>=hc13::space(m));
    TORCH_CHECK(t[3].sizes()==at::IntArrayRef({m,hc13::N}));
    TORCH_CHECK(kutacc::get_thread_num()==32&&svcntw()==16);
    for(auto &x:t)TORCH_CHECK(x.device().is_cpu()&&x.is_contiguous()&&x.scalar_type()==at::kBFloat16);
    auto a=[&](int i){return static_cast<hc13::B*>(t[i].data_ptr());};
    hc13::project_down(m,a(0),a(1),a(2),a(3),hc13::table());
}
