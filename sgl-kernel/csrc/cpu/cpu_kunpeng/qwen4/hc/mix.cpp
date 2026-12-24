#include <ATen/ATen.h>
#include <kutacc.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <variant>
#include <vector>
#include <string>
using ScalarArg=std::variant<bool,int64_t,double,std::string>;
using B=at::BFloat16;
extern "C" void hc3_impl(int,void*,void*,void*,void*,void*,const void*,const void*,int);
struct Tables {
    alignas(64) std::array<B,65536> silu;
    alignas(64) std::array<B,65536> sigmoid;
    Tables(){
        for(int i=0;i<65536;++i){
            auto bits=static_cast<uint16_t>(i);
            B a;
            std::memcpy(&a,&bits,2);
            const float x=float(a);
            const float value=1.f/(1.f+std::exp(-x));
            sigmoid[i]=B(value);
            silu[i]=B(x*value);
        }
    }
};
extern "C" __attribute__((visibility("default"))) void q4_hc_mix_dispatch(
    std::vector<at::Tensor>& t,const std::vector<ScalarArg>& s){
    TORCH_CHECK(t.size()==5&&s.size()==1,"HC3 dispatch tensor count");
    const auto mode=std::get<int64_t>(s[0]);
    TORCH_CHECK(mode==17,"HC mix mode");
    for(const auto& v:t)TORCH_CHECK(v.device().is_cpu()&&v.is_contiguous()&&v.scalar_type()==at::kBFloat16);
    TORCH_CHECK(t[0].dim()==2&&t[0].size(1)==8192&&kutacc::get_thread_num()==32);
    auto m=t[0].size(0);
    TORCH_CHECK(m>0&&m<=32&&t[1].dim()==2&&t[1].size(0)==256&&t[1].size(1)==8192);
    TORCH_CHECK(t[2].dim()==2&&t[2].size(0)==8192&&t[2].size(1)==256);
    TORCH_CHECK(t[4].dim()==2&&t[4].size(0)==m&&t[4].size(1)==2048);
    TORCH_CHECK(t[3].numel()>=m*(8*8192+5*256)+1024,"HC3 scratch");
    static const Tables lut;
    hc3_impl(int(m),t[0].data_ptr(),t[1].data_ptr(),t[2].data_ptr(),t[3].data_ptr(),
             t[4].data_ptr(),lut.silu.data(),lut.sigmoid.data(),int(mode));
}
