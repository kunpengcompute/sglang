// One packed input, two projections with independent BF16 partial boundaries.
#include <ATen/ATen.h>
#include <kutacc.h>
#include <variant>
#include <string>
#include <vector>
#include <cstdint>
#include "ba2_kernel.h"
using ScalarArg=std::variant<bool,int64_t,double,std::string>;
extern "C" __attribute__((visibility("default"))) void q4_ba2_split_dispatch(
    std::vector<at::Tensor>& t,const std::vector<ScalarArg>& s){
    TORCH_CHECK(t.size()==11 && s.size()==1 && std::get<int64_t>(s[0])==3);
    TORCH_CHECK(kutacc::get_thread_num()==32 && svcntw()==16);
    for(auto& v:t)TORCH_CHECK(v.is_contiguous() && v.device().is_cpu());
    const auto m=t[0].size(0);
    TORCH_CHECK(2048<=m && m<=4096 && t[0].sizes()==at::IntArrayRef({m,2048}));
    TORCH_CHECK(t[1].sizes()==at::IntArrayRef({768,2048}) && t[2].sizes()==at::IntArrayRef({32,2048}));
    TORCH_CHECK(t[3].numel()==m && t[4].numel()==768 && t[5].numel()==32);
    TORCH_CHECK(t[6].numel()>=m*2048);
    TORCH_CHECK(t[7].sizes()==at::IntArrayRef({m,512}) && t[8].sizes()==at::IntArrayRef({m,2,128}));
    TORCH_CHECK(t[9].sizes()==at::IntArrayRef({m,2}) && t[10].sizes()==at::IntArrayRef({m,2}));
    for(int i=7;i<11;i++) TORCH_CHECK(t[i].scalar_type()==at::kBFloat16);
    ba2::run(int(m),t[0].data_ptr<int8_t>(),t[1].data_ptr<int8_t>(),t[2].data_ptr<int8_t>(),
             t[3].data_ptr<float>(),t[4].data_ptr<float>(),t[5].data_ptr<float>(),
             t[6].data_ptr<int8_t>(),static_cast<bfloat16_t*>(t[7].data_ptr()),
             static_cast<bfloat16_t*>(t[8].data_ptr()),
             static_cast<bfloat16_t*>(t[9].data_ptr()),static_cast<bfloat16_t*>(t[10].data_ptr()));
}
