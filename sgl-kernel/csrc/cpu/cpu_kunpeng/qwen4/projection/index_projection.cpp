#include <ATen/ATen.h>
#include <kutacc.h>
#include <variant>
#include <vector>
#include <string>
using ScalarArg=std::variant<bool,int64_t,double,std::string>;
extern "C" void window_impl(int,int,int,int8_t*,int8_t*,float*,float*,void*,void*);
extern "C" __attribute__((visibility("default"))) void q4_qsa_project_dispatch(
    std::vector<at::Tensor>& t,const std::vector<ScalarArg>& s){
    TORCH_CHECK(t.size()==7&&s.size()==2&&kutacc::get_thread_num()==32);
    auto first=std::get<int64_t>(s[0]),mode=std::get<int64_t>(s[1]);
    for(auto &v:t)TORCH_CHECK(v.is_contiguous()&&v.device().is_cpu());
    TORCH_CHECK(t[0].numel()%2048==0&&t[1].dim()==2&&t[1].size(0)==640&&t[1].size(1)==2048);
    auto m=t[0].numel()/2048;
    TORCH_CHECK(m>0&&m<=65536&&m%2048==0&&first>=0&&first<m&&first%(m/16)==0&&mode>=1&&mode<=6);
    TORCH_CHECK(t[2].numel()==640&&t[3].numel()==m&&t[4].numel()==1);
    TORCH_CHECK(t[5].scalar_type()==at::kBFloat16&&t[5].dim()==2&&t[5].size(0)==m&&t[5].size(1)==640);
    TORCH_CHECK(t[6].scalar_type()==at::kBFloat16&&t[6].numel()>=2*m*640+1024);
    auto* a=t[0].data_ptr<int8_t>();
    auto* w=t[1].data_ptr<int8_t>();
    auto* sx=t[3].data_ptr<float>();
    auto* sw=t[2].data_ptr<float>();
    auto* y=static_cast<bfloat16_t*>(t[5].data_ptr());
    auto* tmp=static_cast<bfloat16_t*>(t[6].data_ptr());
    if(t[4].data_ptr<int32_t>()[0]<0){
        kutacc::s8_s8_packed_gemm_bf16_dq(m,640,2048,{m,40,1024},a,w,sx,sw,y,tmp);
        return;
    }
    window_impl(int(mode),int(m),int(first),a,w,sx,sw,y,tmp);
}
