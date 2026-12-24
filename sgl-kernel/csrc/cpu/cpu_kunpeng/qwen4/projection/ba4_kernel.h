// GDN Verify. KuTACC QKVZ and BA pack plans are (48,1024) and (32,64).
// Preserve the original two and 32 BF16 partial results respectively.
#pragma once
#include <kutacc.h>
#include <algorithm>
#include <atomic>
#include <arm_sme.h>
#include <arm_sve.h>
#include <cstdint>
#include <cstring>
#include <limits>
namespace ba {
// Exactly four logical columns from 32-row packed BA. The loaded plan is
// TN=32, TK=64. The first four columns occupy 16 bytes per 64-byte K group.
inline svfloat32_t segment(const int8_t* a,const int8_t* b,svuint32_t pos,
    svbool_t mask,svfloat32_t scale){
    auto d=svdup_s32(0);
#pragma unroll(4)
    for(int j=0;j<4;j++){
        auto av=svreinterpret_s8(svld1_gather_u32index_u32(mask,
            reinterpret_cast<const uint32_t*>(a+j*16),pos));
        const auto* w=b+j*256;
        d=svdot_lane_s32(d,svld1rq_s8(svptrue_b8(),w),av,0);
        d=svdot_lane_s32(d,svld1rq_s8(svptrue_b8(),w+64),av,1);
        d=svdot_lane_s32(d,svld1rq_s8(svptrue_b8(),w+128),av,2);
        d=svdot_lane_s32(d,svld1rq_s8(svptrue_b8(),w+192),av,3);
    }
    return svmul_x(mask,svcvt_f32_s32_x(mask,d),scale);
}
inline void save(svfloat32_t value,int live,bfloat16_t* out){
    auto v=svcvt_bf16_x(svptrue_b32(),value);
    svst1(svwhilelt_b16(0,live*4),out,svuzp1(v,v));
}
}
namespace ba3 {
using B=bfloat16_t;
constexpr int H=2048,N=768,TN=48,TK=1024;
struct Input{
    int m;
    const B* x;
    int8_t *w,*bw;
    float *sw,*bsw;
    int8_t *q,*packed;
    float* sx;
    B *y,*by;
};
template<int Z> inline svfloat32_t partial(int row,svfloat32_t scale) __arm_streaming __arm_inout("za"){
    auto p=svptrue_b32();
    auto v=svread_hor_za32_s32_m({},p,Z,row);
    auto b=svcvt_bf16_x(p,svmul_x(p,svcvt_f32_s32_x(p,v),scale));
    return svreinterpret_f32(svlsl_x(p,svreinterpret_u32(b),16));
}
inline uint16_t maximum(const B* input){
    auto x=reinterpret_cast<const uint16_t*>(input);
    auto p=svptrue_b16();
    auto a=svdup_u16(0),b=a,c=a,d=a;
    for(int i=0;i<H;i+=128){
        a=svmax_x(p,a,svand_x(p,svld1(p,x+i),0x7fff));
        b=svmax_x(p,b,svand_x(p,svld1(p,x+i+32),0x7fff));
        c=svmax_x(p,c,svand_x(p,svld1(p,x+i+64),0x7fff));
        d=svmax_x(p,d,svand_x(p,svld1(p,x+i+96),0x7fff));
    }
    return svmaxv_u16(p,svmax_x(p,svmax_x(p,a,b),svmax_x(p,c,d)));
}
inline bool row_quant(const B* src,int8_t* q,float* scale){
    uint16_t peak=maximum(src);
    uint32_t raw=uint32_t(peak)<<16;float high;
    std::memcpy(&high,&raw,4);
    if(peak==0){*scale=1.f;std::memset(q,0,H);return true;}
    if(peak>=0x7f80||peak<0x80)return false;
    *scale=high/127.f;
    if(*scale<std::numeric_limits<float>::min())return false;
    auto inv=1.f/(*scale);
    auto x=reinterpret_cast<const uint16_t*>(src);
    auto p=svptrue_b16(),f=svptrue_b32();
    auto zero=svdup_u16(0);
#pragma unroll(4)
    for(int i=0;i<H;i+=64){
        auto u=svld1(p,x+i),v=svld1(p,x+i+32);
        auto a=svmul_x(f,svreinterpret_f32(svzip1(zero,u)),inv);
        auto b=svmul_x(f,svreinterpret_f32(svzip2(zero,u)),inv);
        auto c=svmul_x(f,svreinterpret_f32(svzip1(zero,v)),inv);
        auto e=svmul_x(f,svreinterpret_f32(svzip2(zero,v)),inv);
        auto lo=svuzp1(svcvt_f16_x(f,a),svcvt_f16_x(f,b));
        auto hi=svuzp1(svcvt_f16_x(f,c),svcvt_f16_x(f,e));
        auto l=svqxtnb_s16(svcvt_s16_x(p,svrintn_x(p,lo)));
        auto h=svqxtnb_s16(svcvt_s16_x(p,svrintn_x(p,hi)));
        svst1(svptrue_b8(),q+i,svuzp1(l,h));
    }
    return true;
}
inline void transpose(int tid,const Input& d){
    auto p=svptrue_b32();
    int k=tid*64;
    for(int r=0;r<d.m;r+=16){
        int n=std::min(16,d.m-r);
        auto x=reinterpret_cast<uint32_t*>(d.q+r*H+k);
        auto out=reinterpret_cast<uint32_t*>(d.packed+r*H+k*n);
        auto v=svindex_u32(0,n);
        if(n==4){
            auto a=svld1(p,x),b=svld1(p,x+H/4),c=svld1(p,x+H/2),e=svld1(p,x+3*H/4);
            svst4(p,out,svcreate4(a,b,c,e));
        }else for(int i=0;i<n;i++)svst1_scatter_u32index_u32(p,out+i,v,svld1(p,x+i*H/4));
    }
}
}
namespace ba4 {
using namespace ba3;
inline int workspace(int m){return 32*m*64+32*((m*4+31)/32)*32;}
inline void ba_partial(int tid,const Input& d,B* tmp){
    for(int i=0;i<d.m;i+=4){
        int live=std::min(4,d.m-i);
        auto p=svptrue_b32(),mask=svwhilelt_b32(0,live*4);
        auto ix=svindex_u32(0,1),row=svlsr_x(p,ix,2);
        auto pos=svmla_x(p,ix,row,uint32_t(H/4-4));
        auto scale=svmul_x(mask,svld1rq_f32(p,d.bsw),svld1_gather_u32index_f32(mask,d.sx+i,row));
        auto val=ba::segment(d.q+i*H+tid*64,d.bw+tid*32*64,pos,mask,scale);
        ba::save(val,live,tmp+i*4);
    }
}
inline void ba_finish(int tid,const Input& d,B* tmp,int stride){
    int i=tid*4;
    if(i>=d.m)return;
    int live=std::min(4,d.m-i);
    auto mask=svwhilelt_b32(0,live*4);
    auto sum=svdup_f32(0);
#pragma unroll(4)
    for(int z=0;z<32;z++){
        auto v=svld1uh_u32(mask,reinterpret_cast<const uint16_t*>(tmp+z*stride+i*4));
        auto f=svreinterpret_f32(svlsl_x(mask,v,16));
        sum=z?svadd_x(mask,sum,f):f;
    }
    ba::save(sum,live,d.by+i*4);
}
template<bool Ahead> __arm_new("za") inline void half_gemm(int n,const int8_t* x,
    const int8_t* w,const float* sx,const float* sw,B* y) __arm_streaming {
    auto p=svptrue_b8(),pm=svwhilelt_b8(0,n*4),f=svptrue_b32();
    auto s0=svld1(f,sw),s1=svld1(f,sw+16),s2=svld1(f,sw+32);
    svzero_za();
#pragma unroll(4)
    for(int k=0;k<TK;k+=4){
        auto q=w+k*16;
        if constexpr(Ahead){
            if(k+64<TK){
                svprfb(p,q+64*16,SV_PLDL1KEEP);
                svprfb(p,q+64*16+16*TK,SV_PLDL1KEEP);
                svprfb(p,q+64*16+32*TK,SV_PLDL1KEEP);
            }
        }
        auto a=svld1(pm,x+k*n);
        svmopa_za32_s8_m(0,pm,p,a,svld1(p,q));
        svmopa_za32_s8_m(1,pm,p,a,svld1(p,q+16*TK));
        svmopa_za32_s8_m(2,pm,p,a,svld1(p,q+32*TK));
    }
    for(int r=0;r<n;++r){
        auto a=partial<0>(r,svmul_x(f,s0,sx[r]));
        auto b=partial<1>(r,svmul_x(f,s1,sx[r]));
        auto c=partial<2>(r,svmul_x(f,s2,sx[r]));
        svst1(svptrue_b16(),y+r*64,svuzp1(svcvt_bf16_x(f,a),svcvt_bf16_x(f,b)));
        svst1h_u32(f,reinterpret_cast<uint16_t*>(y+r*64+32),svlsr_x(f,svreinterpret_u32(c),16));
    }
}
inline void halves(bool shared,int tid,const Input& d,B* tmp){
    int part=tid%2,col=tid/2*TN;
    auto w=d.w+tid*TK*TN;
    alignas(64) int8_t scratch[4*TK];
    for(int base=0;base<d.m;base+=16){
        int n=std::min(16,d.m-base);
        auto a=d.packed+base*H+part*TK*n;
        if(!shared){
            auto l=d;l.m=n;l.q=d.q+base*H+part*TK;l.packed=scratch;
            for(int k=0;k<16;k++)transpose(k,l);
            a=scratch;
        }
        half_gemm<true>(n,a,w,d.sx+base,d.sw+col,tmp+base*64);
    }
}
inline void merge(int tid,const Input& d,B* tmp){
    auto p=svptrue_b32();
    for(int i=tid/8;i<d.m;i+=4){
        int group=(tid%8)*2;
        for(int j=group;j<group+2;j++){
            auto w=reinterpret_cast<const uint16_t*>(tmp+(2*j*d.m+i)*64);
            auto dst=reinterpret_cast<uint16_t*>(d.y+i*N+j*TN);
#pragma unroll
            for(int c=0;c<TN;c+=16){
                auto a=svreinterpret_f32(svlsl_x(p,svld1uh_u32(p,w+c),16));
                auto b=svreinterpret_f32(svlsl_x(p,svld1uh_u32(p,w+d.m*64+c),16));
                svst1h_u32(p,dst+c,svreinterpret_u32(svcvt_bf16_x(p,svadd_x(p,a,b))));
            }
        }
    }
}

inline void project(const Input& d,B* tmp){
    std::atomic<bool> bad{false};
    // Up to four packed rows fit the 4 KiB private buffer. Larger row
    // groups reuse a single packed copy partitioned in 64-byte K strips.
    const bool shared=d.m>4;
    auto launch=[&](bool quantize){
        kutacc::parallel_for(0,32,1,[&](int64_t,int64_t){
            int tid=kutacc::get_thread_id();
            if(quantize){
                if(tid<d.m){
                    if(!row_quant(d.x+tid*H,d.q+tid*H,d.sx+tid))
                        bad.store(true,std::memory_order_release);
                }else{
                    auto w=d.w+tid*TK*TN;
                    for(int i=0;i<4096;i+=64){
                        __builtin_prefetch(w+i,0,3);
                        __builtin_prefetch(w+i+16*TK,0,3);
                        __builtin_prefetch(w+i+32*TK,0,3);
                    }
                }
                kutacc::parallel_barrier();
                if(bad.load(std::memory_order_acquire))return;
            }
            if(shared){
                transpose(tid,d);
                kutacc::parallel_barrier();
            }
            int stride=((4*d.m+31)/32)*32;
            auto b=tmp+32*d.m*64;
            ba_partial(tid,d,b+tid*stride);
            halves(shared,tid,d,tmp+tid*d.m*64);
            kutacc::parallel_barrier();
            merge(tid,d,tmp);
            ba_finish(tid,d,b,stride);
        });
    };
    launch(true);
    if(bad.load(std::memory_order_acquire)){
        // Preserve the SDK handling of tiny or non-finite rows.
        kutacc::quant(d.m,H,d.x,H,d.q,H,d.sx);
        launch(false);
    }
}
}
