#include <ATen/ATen.h>
#include <cstdint>
#include <vector>
#include <string>
#include <variant>
extern "C" int q4_dmoe_run(int,int,int,const void*,const void*,const void*,const int32_t*,const int32_t*,void*,void*,int);
using Arg=std::variant<bool,int64_t,double,std::string>;
extern "C" __attribute__((visibility("default")))
void q4_dmoe_dispatch(std::vector<at::Tensor>& t,const std::vector<Arg>& s){
    TORCH_CHECK(t.size()==7&&s.size()==1,"Dmoe ABI");
    for(int i=0;i<7;++i)TORCH_CHECK(t[i].device().is_cpu()&&t[i].is_contiguous()&&
        t[i].scalar_type()==(i==3||i==4?at::kInt:at::kBFloat16),"Dmoe layout");
    auto m=t[0].size(0),ne=t[1].size(0),cap=t[3].numel(),mode=std::get<int64_t>(s[0]);
    TORCH_CHECK(mode>=1&&mode<=2&&m>0&&m<=32&&ne>0&&ne<=18&&cap>0&&cap<=m*8&&
        t[0].sizes()==at::IntArrayRef({m,2048})&&t[1].sizes()==at::IntArrayRef({ne,1024,2048})&&
        t[2].sizes()==at::IntArrayRef({ne,2048,512})&&t[4].numel()==ne+1&&
        t[5].sizes()==at::IntArrayRef({cap,2048})&&t[6].numel()==cap*512,"Dmoe geometry");
    int rc=q4_dmoe_run(m,ne,cap,t[0].data_ptr(),t[1].data_ptr(),t[2].data_ptr(),t[3].data_ptr<int32_t>(),
        t[4].data_ptr<int32_t>(),t[5].data_ptr(),t[6].data_ptr(),mode);
    TORCH_CHECK(!rc,"Dmoe failure ",rc);
}
