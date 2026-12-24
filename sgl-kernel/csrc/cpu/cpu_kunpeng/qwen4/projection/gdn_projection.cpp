#include <ATen/ATen.h>
#include <cstdint>
#include <vector>
#include <string>
#include <variant>
extern "C" int q4_gout_run(int,const void*,const void*,void*,void*,int);
using Arg=std::variant<bool,int64_t,double,std::string>;
extern "C" __attribute__((visibility("default")))
void q4_gout_dispatch(std::vector<at::Tensor>& t,const std::vector<Arg>& s){
    TORCH_CHECK(t.size()==4 && s.size()==1,"gout ABI");
    auto mode=std::get<int64_t>(s[0]);
    for(auto& a:t)TORCH_CHECK(a.device().is_cpu() && a.is_contiguous() && a.scalar_type()==at::kBFloat16,"gout layout");
    auto m=t[0].size(0);
    TORCH_CHECK(mode>=1 && mode<=3 && m>0 && m<=32 && t[0].sizes()==at::IntArrayRef({m,256}),"gout inputs");
    TORCH_CHECK(t[1].sizes()==at::IntArrayRef({2048,256}) && t[3].sizes()==at::IntArrayRef({m,2048}),"gout weight/output");
    TORCH_CHECK(t[2].numel()>=(mode==1?1:32*m*256),"gout scratch");
    TORCH_CHECK(!q4_gout_run(m,t[0].data_ptr(),t[1].data_ptr(),t[2].data_ptr(),t[3].data_ptr(),mode),"gout requires 32 workers and VL512");
}
