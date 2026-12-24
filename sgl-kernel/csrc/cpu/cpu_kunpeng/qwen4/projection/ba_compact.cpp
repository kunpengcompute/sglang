#include <ATen/ATen.h>
#include <kutacc.h>
#include <variant>
#include <vector>
#include <string>
#include <cstdint>
#include <cstring>
#include "ba.h"
using ScalarArg=std::variant<bool,int64_t,double,std::string>;
extern "C" __attribute__((visibility("default"))) void q4_ba_dispatch(
    std::vector<at::Tensor>& t,const std::vector<ScalarArg>& s){
    TORCH_CHECK(t.size()==6&&s.size()==1,"compact BA ABI");
    auto mode=std::get<int64_t>(s[0]);
    TORCH_CHECK(mode>=0&&mode<=4&&kutacc::get_thread_num()==32);
    for(auto& x:t)TORCH_CHECK(x.is_contiguous()&&x.device().is_cpu());
    TORCH_CHECK(t[0].dim()==2&&t[1].dim()==2&&t[5].dim()==2);
    const auto m=t[0].size(0);
    TORCH_CHECK(m>=1&&m<=4096&&t[0].size(1)==2048&&t[1].size(0)==32&&t[1].size(1)==2048);
    TORCH_CHECK(t[2].numel()==m&&t[3].numel()==32&&t[5].size(0)==m&&t[5].size(1)==4);
    TORCH_CHECK(t[4].scalar_type()==at::kBFloat16&&t[5].scalar_type()==at::kBFloat16);
    auto *a=t[0].data_ptr<int8_t>(),*w=t[1].data_ptr<int8_t>();
    auto *sx=t[2].data_ptr<float>(),*sw=t[3].data_ptr<float>();
    auto *tmp=static_cast<bfloat16_t*>(t[4].data_ptr()),*out=static_cast<bfloat16_t*>(t[5].data_ptr());
    if(mode){
        TORCH_CHECK(t[4].numel()>=(mode==1?1:m*32*4));
        ba::run(int(mode),int(m),a,w,sx,sw,out,tmp);
        return;
    }
    // Same full GEMM, compact result without a separate graph copy operator.
    TORCH_CHECK(t[4].numel()>=m*(1024+32+1024)+1024);
    auto *full=tmp+1024*m;
    kutacc::s8_s8_gemm_bf16_dq(m,32,2048,{m,32,64},a,reinterpret_cast<int8_t*>(tmp),w,
                              sx,sw,full,full+32*m);
    if(m<128){
        for(int i=0;i<m;i++)std::memcpy(out+i*4,full+i*32,8);
    }else{
        kutacc::parallel_for(0,m,16,[&](int64_t lo,int64_t hi){
            for(int i=lo;i<hi;i++)std::memcpy(out+i*4,full+i*32,8);
        });
    }
}
