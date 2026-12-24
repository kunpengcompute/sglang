// Padded inputs never reach this graph op. Dense BF16 W4 output is token-major.
// Keep four FMULs and five FADDs, including both signed-zero additions.
// Build with -ffp-contract=off; SiLU and checkpoint writes use existing nodes.
#include <ATen/ATen.h>
#include <algorithm>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>
#include <kutacc.h>
#include <arm_sve.h>
namespace {
using BF=at::BFloat16;
using Arg=std::variant<bool,int64_t,double,std::string>;
inline svfloat32_t widen(svbool_t pg,svuint32_t x) {
    return svreinterpret_f32_u32(svlsl_n_u32_x(pg,x,16));
}
inline svuint32_t rounded(svbool_t pg,svfloat32_t x) {
    const auto bits=svreinterpret_u32_f32(x);
    const auto odd=svand_n_u32_x(pg,svlsr_n_u32_x(pg,bits,16),1);
    const auto round=svadd_u32_x(pg,bits,svadd_n_u32_x(pg,odd,0x7fffu));
    return svsel_u32(svcmpuo_f32(pg,x,x),svdup_n_u32(0x7fc0u),svlsr_n_u32_x(pg,round,16));
}
void rows(const BF* input,const BF* hist,const float* w,BF* target,
          int64_t channels,int64_t stride,int64_t begin,int64_t end) {
    const auto* x=reinterpret_cast<const uint16_t*>(input);
    const auto* h=reinterpret_cast<const uint16_t*>(hist);
    auto* out=reinterpret_cast<uint16_t*>(target);
    for(int64_t i=0;i<channels;i+=svcntw()) {
        auto pg=svwhilelt_b32(i,channels);
        const auto weights=svld4_f32(pg,w+i*4);
        const auto w0=svget4_f32(weights,0),w1=svget4_f32(weights,1);
        const auto w2=svget4_f32(weights,2),w3=svget4_f32(weights,3);
        svfloat32_t a,b,c;
        if(begin==0){
            auto idx=svindex_u32(0,3);
            a=widen(pg,svld1uh_gather_u32index_u32(pg,h+i*3,idx));
            b=widen(pg,svld1uh_gather_u32index_u32(pg,h+i*3+1,idx));
            c=widen(pg,svld1uh_gather_u32index_u32(pg,h+i*3+2,idx));
        } else {
            a=widen(pg,svld1uh_u32(pg,x+(begin-3)*stride+i));
            b=widen(pg,svld1uh_u32(pg,x+(begin-2)*stride+i));
            c=widen(pg,svld1uh_u32(pg,x+(begin-1)*stride+i));
        }
        for(auto j=begin;j<end;++j) {
            const auto d=widen(pg,svld1uh_u32(pg,x+j*stride+i));
            auto sum=svadd_f32_x(pg,svdup_f32(0.f),svmul_f32_x(pg,a,w0));
            sum=svadd_f32_x(pg,sum,svmul_f32_x(pg,b,w1));
            sum=svadd_f32_x(pg,sum,svmul_f32_x(pg,c,w2));
            sum=svadd_f32_x(pg,sum,svmul_f32_x(pg,d,w3));
            sum=svadd_f32_x(pg,svdup_f32(0.f),sum);
            svst1h_u32(pg,out+j*channels+i,rounded(pg,sum));
            a=b;b=c;c=d;
        }
    }
}
constexpr int64_t block=32;
}
#define EXPORT extern "C" __attribute__((visibility("default")))
EXPORT void q4_window_dispatch(std::vector<at::Tensor>& t,const std::vector<Arg>& s){
    TORCH_CHECK(t.size()==4 && s.empty(),"W4 ABI");
    auto& x=t[0];auto& h=t[1];auto& w=t[2];auto& out=t[3];
    for(auto& z:t)TORCH_CHECK(z.device().is_cpu(),"W4 CPU");
    TORCH_CHECK(x.dim()==2,"W4 rank");
    const auto c=x.size(0),m=x.size(1),stride=x.stride(1);
    TORCH_CHECK(c>0 && m>128 && m<=4096 && x.stride(0)==1 && stride>=c,"W4 input");
    TORCH_CHECK(h.is_contiguous() && h.sizes()==at::IntArrayRef({1,c,3}),"W4 history");
    TORCH_CHECK(w.is_contiguous() && w.sizes()==at::IntArrayRef({c,4}),"W4 weight");
    TORCH_CHECK(out.is_contiguous() && out.sizes()==at::IntArrayRef({m,c}),"W4 output");
    auto* input=x.data_ptr<BF>();auto* hist=h.data_ptr<BF>();auto* weight=w.data_ptr<float>();
    auto* y=out.data_ptr<BF>();
    kutacc::parallel_for(0,(m+block-1)/block,1,[&](int64_t first,int64_t last){
        for(auto i=first;i<last;++i) rows(input,hist,weight,y,c,stride,i*block,std::min((i+1)*block,m));
    });
}
