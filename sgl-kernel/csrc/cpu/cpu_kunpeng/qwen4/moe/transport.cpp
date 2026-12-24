#include <ATen/ATen.h>
#include <string>
#include <variant>
#include <vector>
#include "mmsg.h"
using Args=std::vector<at::Tensor>;
using Scalars=std::vector<std::variant<bool,int64_t,double,std::string>>;
extern "C" __attribute__((visibility("default"))) void q4_mmsg_send_dispatch(Args& t,const Scalars& s){
    TORCH_CHECK(t.size()==4 && s.empty());
    for(auto& v:t) TORCH_CHECK(v.is_contiguous() && v.device().is_cpu());
    auto m=t[0].size(0);
    TORCH_CHECK(m>=64 && m<=4096 && t[0].sizes()==at::IntArrayRef({m,16}));
    TORCH_CHECK(t[0].scalar_type()==at::kInt && t[1].scalar_type()==at::kFloat);
    TORCH_CHECK(t[1].numel()==m && t[2].numel()==m && t[2].scalar_type()==at::kBFloat16);
    TORCH_CHECK(t[3].sizes()==at::IntArrayRef({m,36}) && t[3].scalar_type()==at::kBFloat16);
    mmsg::send(m,t[0].data_ptr(),t[1].data_ptr(),t[2].data_ptr(),t[3].data_ptr());
}
extern "C" __attribute__((visibility("default"))) void q4_mmsg_recv_dispatch(Args& t,const Scalars& s){
    TORCH_CHECK(t.size()==5 && s.empty());
    for(auto& v:t) TORCH_CHECK(v.is_contiguous() && v.device().is_cpu());
    auto m=t[0].size(0);
    TORCH_CHECK(m>=1024 && m<=65536 && m%16==0 && t[0].sizes()==at::IntArrayRef({m,36}));
    TORCH_CHECK(t[0].scalar_type()==at::kBFloat16 && t[1].scalar_type()==at::kInt);
    TORCH_CHECK(t[1].sizes()==at::IntArrayRef({m,8}) && t[2].sizes()==at::IntArrayRef({m,8}));
    TORCH_CHECK(t[2].scalar_type()==at::kFloat && t[3].scalar_type()==at::kFloat);
    TORCH_CHECK(t[3].numel()==m && t[4].sizes()==at::IntArrayRef({m,1}) && t[4].scalar_type()==at::kBFloat16);
    TORCH_CHECK(m%16==0);
    mmsg::receive(m,t[0].data_ptr(),t[1].data_ptr(),t[2].data_ptr(),t[3].data_ptr(),t[4].data_ptr());
}
