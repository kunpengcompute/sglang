// Fused BF16 Q4 GDN output. Flags require -ffp-contract=off and no fast-math.
// Preserve the installed CPU Torch's D128 sum tree and its FP32 sigmoid bits.
#include <ATen/ATen.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <variant>
#include <vector>
#include <kutacc.h>
#include <arm_sve.h>
namespace {
#include "tree.inc"
#include "fp.inc"
static_assert(fp_ok && (width==4 || width==8 || width==16));
using BF=at::BFloat16;
using Arg=std::variant<bool,int64_t,double,std::string>;
inline float gate_lookup(uint16_t z){
    float g;
    std::memcpy(&g,lut_uint32_t+z,4);return g;
}
inline float scalar(const BF* x){
    float p[4*width]={};
    for(int i=0;i<128;i+=4*width)
        for(int j=0;j<4*width;++j){
            float v=float(x[i+j]);p[j]+=v*v;
        }
    float total=0;
    for(int j=0;j<width;++j)total+=((p[j]+p[j+width])+p[j+width*2])+p[j+width*3];
    return total;
}
inline svfloat32_t load(const BF* x){
    auto pg=svptrue_b32();
    return svreinterpret_f32(svlsl_n_u32_x(pg,svld1uh_u32(pg,reinterpret_cast<const uint16_t*>(x)),16));
}
inline svuint32_t rounded(svfloat32_t x){
    auto pg=svptrue_b32();const auto bits=svreinterpret_u32(x);
    const auto parity=svand_n_u32_x(pg,svlsr_n_u32_x(pg,bits,16),1);
    const auto r=svlsr_n_u32_x(pg,svadd_u32_x(pg,bits,svadd_n_u32_x(pg,parity,0x7fff)),16);
    return svsel_u32(svcmpuo_f32(pg,x,x),svdup_u32(0x7fc0),r);
}
inline svfloat32_t square(const BF* x){auto v=load(x);return svmul_f32_x(svptrue_b32(),v,v);}
inline float ordered(const BF* x){
    auto pg=svptrue_b32();
    auto a=svdup_f32(0),b=a,c=a,d=a;
#pragma clang loop unroll(full)
    for(int i=0;i<128;i+=4*width){
        a=svadd_f32_x(pg,a,square(x+i));
        if constexpr(width>=8)b=svadd_f32_x(pg,b,square(x+i+16));
        if constexpr(width==16){
            c=svadd_f32_x(pg,c,square(x+i+32));
            d=svadd_f32_x(pg,d,square(x+i+48));
        }
    }
    if constexpr(width==4){
        b=svext_f32(a,a,4);c=svext_f32(a,a,8);d=svext_f32(a,a,12);
    }else if constexpr(width==8){
        d=svext_f32(b,b,8);c=b;b=svext_f32(a,a,8);
    }
    const auto mask=svwhilelt_b32(int32_t(0),int32_t(width));
    a=svadd_f32_x(mask,a,b);
    a=svadd_f32_x(mask,a,c);
    a=svadd_f32_x(mask,a,d);
    return svadda_f32(mask,0.f,a);
}
template<bool check> void body(const BF* x,const BF* z,const BF* w,BF* out,int64_t n,float eps,float* sums,float* gates){
    for(int64_t i=0;i<n;++i){
        const auto row=i*128;
        if(svcntw()==16){
            auto p=svptrue_b32();
            float sum=ordered(x+row);
            if constexpr(check)sums[i]=sum;
            float inv=1.f/std::sqrt(sum*(1.f/128.f)+eps);
#pragma clang loop unroll_count(4)
            for(int j=0;j<128;j+=16){
                auto a=load(x+row+j);
                auto idx=svld1uh_u32(p,reinterpret_cast<const uint16_t*>(z+row+j));
                auto g=svreinterpret_f32(svld1_gather_u32index_u32(p,lut_uint32_t,idx));
                if constexpr(check)svst1_f32(p,gates+row+j,g);
                auto tmp=svmul_f32_x(p,svmul_n_f32_x(p,a,inv),load(w+j));
                svst1h_u32(p,reinterpret_cast<uint16_t*>(out+row+j),rounded(svmul_f32_x(p,tmp,g)));
            }
            continue;
        }
        float sum=scalar(x+row);
        if constexpr(check)sums[i]=sum;
        float inv=1.f/std::sqrt(sum*(1.f/128.f)+eps);
        for(int j=0;j<128;++j){
            float g=gate_lookup(z[row+j].x);
            if constexpr(check)gates[row+j]=g;
            out[row+j]=BF(((float(x[row+j])*inv)*float(w[j]))*g);
        }
    }
}
}
#define EXPORT extern "C" __attribute__((visibility("default")))
EXPORT const char* q4_post_version(){return version;}
EXPORT void q4_post_dispatch(std::vector<at::Tensor>& t,const std::vector<Arg>& s){
    TORCH_CHECK(t.size()==4 && s.size()==1,"post ABI");
    for(auto& a:t)TORCH_CHECK(a.is_contiguous()&&a.device().is_cpu()&&a.scalar_type()==at::kBFloat16,"post input");
    auto n=t[0].size(0);float eps=static_cast<float>(std::get<double>(s[0]));
    TORCH_CHECK(n>0 && n<=12288 && t[0].dim()==2 && t[0].size(1)==128 && t[0].sizes()==t[1].sizes() &&
        t[2].numel()==128 && t[3].sizes()==t[0].sizes(),"post shape");
    auto*x=t[0].data_ptr<BF>();auto*z=t[1].data_ptr<BF>();auto*w=t[2].data_ptr<BF>();auto*y=t[3].data_ptr<BF>();
    auto run=[&](int64_t l,int64_t r){body<false>(x+l*128,z+l*128,w,y+l*128,r-l,eps,nullptr,nullptr);};
    if(n>16){kutacc::parallel_for(0,n,1,run);return;}
    run(0,n);
}
