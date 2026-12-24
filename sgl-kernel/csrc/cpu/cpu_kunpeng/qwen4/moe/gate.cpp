// Pointwise functions over the BF16 domain. Build-time Torch CPU tables
// are immutable constants. The graph declares every model tensor and output.
#include <ATen/ATen.h>
#include <cstdint>
#include <cstring>
#include <variant>
#include <string>
#include <vector>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif
#include <kutacc.h>
using Arg=std::variant<bool,int64_t,double,std::string>;
namespace {
#include "bf.inc"
using BF=at::BFloat16;
inline bool special(uint16_t x){return (x & 0x7f80u)==0x7f80u;}
inline bool table_bf(const BF* x,BF* y,int64_t n){
    for(int64_t i=0;i<n;++i){
        if(special(x[i].x))return false;
        y[i].x=lut_uint16_t[x[i].x];
    }
    return true;
}
}
#define EXPORTED extern "C" __attribute__((visibility("default")))
EXPORTED void q4_moe_sigmoid_dispatch(std::vector<at::Tensor>& t,const std::vector<Arg>& s){
    TORCH_CHECK(t.size()==2 && s.empty(),"gate ABI");
    auto& x=t[0];auto& out=t[1];
    TORCH_CHECK(x.device().is_cpu() && out.device().is_cpu() && x.dim()==2 && x.size(1)==1
        && x.size(0)>0 && x.size(0)<=128 && x.sizes()==out.sizes() && x.is_contiguous() && out.is_contiguous(),
        "gate layout");
    if(!table_bf(x.data_ptr<BF>(),out.data_ptr<BF>(),x.numel()))at::sigmoid_out(out,x);
}
