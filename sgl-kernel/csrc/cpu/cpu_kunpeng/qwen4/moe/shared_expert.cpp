#include <ATen/ATen.h>
#include <torch/library.h>
#include <variant>
#include <string>
#include <vector>
#include <kutacc_shared_expert.h>
namespace {
using T=std::vector<at::Tensor>;
using S=std::vector<std::variant<bool, int64_t, double, std::string>>;
}
extern "C" __attribute__((visibility("default"))) void q4_shared_expert_dispatch(T& t,const S& s){
    TORCH_CHECK(t.size()==8 && s.size()==3,"Shared expert input signature changed");
    for(const auto& a:t)TORCH_CHECK(a.device().is_cpu() && a.is_contiguous(),"Shared expert non-contiguous input");
    auto m=t[0].size(0),k=t[0].size(1),n=t[1].size(0),on=t[2].size(0);
    auto tn=std::get<int64_t>(s[0]),tk=std::get<int64_t>(s[1]),otn=std::get<int64_t>(s[2]);
    TORCH_CHECK(t[0].dim()==2 && t[1].sizes()==at::IntArrayRef({n,k}) &&
                t[2].sizes()==at::IntArrayRef({on,n/2}) && t[3].numel()==m &&
                t[4].numel()>=n && t[5].numel()>=on && t[7].sizes()==at::IntArrayRef({m,on}),
                "Shared expert shape mismatch");
    SharedExpertInput args{int(m),int(n),int(k),int(tn),int(tk),int(on),int(otn),
                  t[0].data_ptr<int8_t>(),t[1].data_ptr<int8_t>(),t[2].data_ptr<int8_t>(),
                  t[3].data_ptr<float>(),t[4].data_ptr<float>(),t[5].data_ptr<float>(),
                  t[6].data_ptr<float>(),4*t[6].numel(),t[7].data_ptr<at::BFloat16>()};
    TORCH_CHECK(run_shared_expert(args),"Shared expert invalid worker, plan or scratch size");
}
