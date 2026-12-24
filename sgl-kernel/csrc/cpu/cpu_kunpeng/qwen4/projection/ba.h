#pragma once
#include <arm_sve.h>
#include <algorithm>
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
inline void run(int mode,int m,const int8_t* x,const int8_t* weight,const float* sx,
                const float* sw,bfloat16_t *out,bfloat16_t *tmp){
    constexpr int k=2048,parts=32,tk=64,n=4;
    const int groups=mode==1?1:mode==2?32:mode==3?4:8;
    kutacc::parallel_for(0,32,1,[&](int64_t,int64_t){
        int tid=kutacc::get_thread_id();
        auto p=svptrue_b32();
        auto ix=svindex_u32(0,1),row=svlsr_x(p,ix,2);
        auto pos=svmla_x(p,ix,row,uint32_t(k/4-4));
        auto w=svld1rq_f32(p,sw);
        for(int i=tid/groups*4;i<m;i+=4*(32/groups)){
            int live=std::min(4,m-i);
            auto mask=svwhilelt_b32(0,live*4);
            auto scale=svmul_x(mask,w,svld1_gather_u32index_f32(mask,sx+i,row));
            auto sum=svdup_f32(0);
            for(int z=tid%groups;z<parts;z+=groups){
                auto value=segment(x+i*k+z*tk,weight+z*32*tk,pos,mask,scale);
                if(groups==1){
                    auto rounded=svcvt_bf16_x(p,value);
                    auto back=svreinterpret_f32(svlsl_x(p,svreinterpret_u32(rounded),16));
                    sum=z?svadd_x(mask,sum,back):back;
                }else save(value,live,tmp+(z*m+i)*n);
            }
            if(groups==1)save(sum,live,out+i*n);
        }
        if(groups==1)return;
        kutacc::parallel_barrier();
        for(int i=tid*4;i<m;i+=32*4){
            int live=std::min(4,m-i);
            auto mask=svwhilelt_b32(0,live*4);
            auto sum=svdup_f32(0);
#pragma unroll(4)
            for(int z=0;z<parts;z++){
                auto v=svld1uh_u32(mask,reinterpret_cast<const uint16_t*>(tmp+(z*m+i)*n));
                auto back=svreinterpret_f32(svlsl_x(p,v,16));
                sum=z?svadd_x(mask,sum,back):back;
            }
            save(sum,live,out+i*n);
        }
    });
}
} // namespace ba
