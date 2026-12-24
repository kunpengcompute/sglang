#include <ATen/ATen.h>
#include <variant>
#include <string>
#include <vector>
#include "ba4_kernel.h"
using ScalarArg=std::variant<bool,int64_t,double,std::string>;
extern "C" __attribute__((visibility("default"))) void q4_ba4_dispatch(
    std::vector<at::Tensor>& t,const std::vector<ScalarArg>& s){
    using namespace ba4;
    TORCH_CHECK(t.size()==8 && s.empty());
    TORCH_CHECK(kutacc::get_thread_num()==32 && svcntw()==16);
    for(const auto& v:t)TORCH_CHECK(v.is_contiguous() && v.device().is_cpu());
    const auto m=t[0].size(0);
    TORCH_CHECK(1<=m && m<=32 && t[0].sizes()==at::IntArrayRef({m,H}));
    TORCH_CHECK(t[1].sizes()==at::IntArrayRef({N,H}) && t[2].sizes()==at::IntArrayRef({32,H}));
    TORCH_CHECK(t[3].numel()==N && t[4].numel()==32);
    TORCH_CHECK(t[5].numel()>=m*(H/2+1)+workspace(m)/2);
    TORCH_CHECK(t[6].sizes()==at::IntArrayRef({m,N}) && t[7].sizes()==at::IntArrayRef({m,4}));
    TORCH_CHECK(t[0].scalar_type()==at::kBFloat16 && t[6].scalar_type()==at::kBFloat16
                && t[7].scalar_type()==at::kBFloat16);
    auto work=t[5].data_ptr<float>();
    auto q=reinterpret_cast<int8_t*>(work);
    auto tmp=reinterpret_cast<B*>(work+m*H/2);
    auto sx=work+m*H/2+workspace(m)/2;
    Input job{int(m),static_cast<const B*>(t[0].data_ptr()),t[1].data_ptr<int8_t>(),t[2].data_ptr<int8_t>(),
        t[3].data_ptr<float>(),t[4].data_ptr<float>(),q,q+m*H,sx,
        static_cast<B*>(t[6].data_ptr()),static_cast<B*>(t[7].data_ptr())};
    project(job,tmp);
}
