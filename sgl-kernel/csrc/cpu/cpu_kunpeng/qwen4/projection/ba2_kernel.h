#pragma once
#include <algorithm>
#include <arm_sve.h>
#include <arm_sme.h>
#include <cstring>
#include <cstdlib>
#include <cstdint>
namespace ba2 {
struct OwnerGrid {
    int x0, x1, y0, y1;
    bool prefetch, rows_first;
};
template<bool BF, bool PRF, bool FULL, typename T>
inline void owner_dot(const T* a0, const T* a1, const T* b0, const T* b1,
    int rows0, int rows1, int len) __arm_inout("za") __arm_streaming
{
    constexpr int stride = BF ? 2 : 4;
    const int step0 = FULL ? 16 * stride : rows0 * stride;
    const int step1 = FULL ? 16 * stride : rows1 * stride;
    const auto all = svptrue_b8();
    const auto p0 = FULL ? all : svwhilelt_b8(0, rows0 * 4);
    const auto p1 = FULL ? all : svwhilelt_b8(0, rows1 * 4);
    svzero_za();
#pragma unroll(4)
    for (int j = 0; j < len / stride; ++j) {
        if constexpr (PRF && FULL) {
            if (j + 16 < len / stride) {
                svprfb(all, a0 + (j + 16) * step0, SV_PLDL1KEEP);
                svprfb(all, a1 + (j + 16) * step1, SV_PLDL1KEEP);
                svprfb(all, b0 + (j + 16) * stride * 16, SV_PLDL1KEEP);
                svprfb(all, b1 + (j + 16) * stride * 16, SV_PLDL1KEEP);
            }
        }
        const auto av0 = svld1(p0, a0 + j * step0);
        const auto bv0 = svld1(all, b0 + j * stride * 16);
        const auto av1 = svld1(p1, a1 + j * step1);
        const auto bv1 = svld1(all, b1 + j * stride * 16);
        if constexpr (BF) {
            svmopa_za32_bf16_m(0, p0, all, av0, bv0);
            svmopa_za32_bf16_m(1, p0, all, av0, bv1);
            svmopa_za32_bf16_m(2, p1, all, av1, bv0);
            svmopa_za32_bf16_m(3, p1, all, av1, bv1);
        } else {
            svmopa_za32_s8_m(0, p0, all, av0, bv0);
            svmopa_za32_s8_m(1, p0, all, av0, bv1);
            svmopa_za32_s8_m(2, p1, all, av1, bv0);
            svmopa_za32_s8_m(3, p1, all, av1, bv1);
        }
    }
}

__arm_new("za") void q4_stream_pack(int policy, OwnerGrid g, int m, int k, int tk,
    const int8_t *x, int8_t *packed) __arm_streaming
{
    const int parts=k/tk;
    const int blocks=(g.x1-g.x0+15)/16;
    const auto all=svptrue_b32();
    const int rotation=policy==4?((g.x0*32/m))%parts:0;
    const bool by_part=policy>=3;
    for (int u=0;u<(by_part?parts:blocks);++u) {
        for (int v=0;v<(by_part?blocks:parts);++v) {
            const int a=g.x0+16*(by_part?v:u);
            int part=by_part?u+rotation:v;
            if (part>=parts) part-=parts;
            const int z=part*tk;
            const auto *src=x+int64_t(a)*k+z;
            auto *dst=packed+int64_t(z)*m+int64_t(a)*tk;
            const int live=std::min(16,g.x1-a);
            auto used=svwhilelt_b32(0,live);
            for (int j=0;j<tk;j+=64) {
                // Visit only complete K vectors. Unwritten ZA lanes are masked.
                if (policy!=1 && z+j+192<k) {
#pragma unroll(8)
                    for (int i=0;i<live;++i) svprfb(svptrue_b8(),src+i*k+j+192,SV_PLDL1KEEP);
                }
                if (live==16) {
#pragma unroll(16)
                    for(int i=0;i<16;++i) svld1_hor_za32(0,i,all,src+i*k+j);
#pragma unroll(16)
                    for(int c=0;c<16;++c) svst1_ver_za32(0,c,all,dst+(j+4*c)*16);
                } else {
                    for(int i=0;i<live;++i) svld1_hor_za32(0,i,all,src+i*k+j);
#pragma unroll(16)
                    for(int c=0;c<16;++c) svst1_ver_za32(0,c,used,dst+(j+4*c)*live);
                }
            }
        }
    }
}

// Round each partial to BF16 before adding it to the FP32 running sum.
// Two-part products can keep the first partial directly in BF16.
template<int Z, bool TWO>
inline void q4_stream_store(int rows, int n, const float *sx, const float *sw, int z, bool last,
    bfloat16_t *out, bfloat16_t *partial, float *sum) __arm_inout("za") __arm_streaming
{
    const auto p=svptrue_b32();
    const auto u=svdup_bf16(0);
    const auto w0=svld1(p,sw),w1=svld1(p,sw+16);
#pragma unroll(4)
    for(int i=0;i<rows;++i){
        const int r=Z*8+i;
        const auto x=svdup_f32(sx[r]);
        const auto i0=svread_hor_za32_s32_m({},p,Z,i);
        const auto i1=svread_hor_za32_s32_m({},p,Z+1,i);
        const auto b0=svcvt_bf16_x(p,svmul_x(p,svcvt_f32_s32_x(p,i0),svmul_x(p,w0,x)));
        const auto b1=svcvt_bf16_x(p,svmul_x(p,svcvt_f32_s32_x(p,i1),svmul_x(p,w1,x)));
        if constexpr(TWO){
            if(!z){
                svst1(svptrue_b16(),partial+r*32,svuzp1(b0,b1));
                continue;
            }
        }
        auto s0=svreinterpret_f32(svlsl_x(p,svreinterpret_u32(b0),16));
        auto s1=svreinterpret_f32(svlsl_x(p,svreinterpret_u32(b1),16));
        if constexpr(TWO){
            auto temp=svld1(svptrue_b16(),partial+r*32);
            s0=svadd_x(p,svreinterpret_f32(svzip1(u,temp)),s0);
            s1=svadd_x(p,svreinterpret_f32(svzip2(u,temp)),s1);
        } else {
            if(z){
                s0=svadd_x(p,svld1(p,sum+r*32),s0);
                s1=svadd_x(p,svld1(p,sum+r*32+16),s1);
            }
            if(!last){
                svst1(p,sum+r*32,s0);
                svst1(p,sum+r*32+16,s1);
                continue;
            }
        }
        svst1(svptrue_b16(),out+r*n,svuzp1(svcvt_bf16_x(p,s0),svcvt_bf16_x(p,s1)));
    }
}

template<bool TWO>
__arm_new("za") void q4_stream_compute(OwnerGrid g, int m, int n, int k, int tn, int tk,
    const int8_t *a, const int8_t *b, const float *sx, const float *sw,
    bfloat16_t *out, bfloat16_t *gate, bool stripe) __arm_streaming
{
    alignas(64) bfloat16_t partial[32*32];
    alignas(64) float sum[32*32];
    const int rot=stripe?((g.x0*32/m))%(n/32):0;
    for(int c=0;c<n/32;++c){
        int y=(c+rot)*32;
        if(y>=n)y-=n;
        // QKV and Z start on 32-column tile boundaries. Change only C layout.
        const int width = y < 512 ? 512 : 256;
        auto *base = y < 512 ? out + y : gate + (y - 512);
        const int left=y/tn*tn, right=(y+16)/tn*tn;
        const int8_t *b0=b+left*k+(y-left)*tk;
        const int8_t *b1=b+right*k+(y+16-right)*tk;
        for(int x=g.x0;x<g.x1;x+=32){
            const int r0=std::min(16,g.x1-x);
            const int r1=std::max(0,std::min(16,g.x1-x-16));
            for(int z=0;z<k;z+=tk){
                const auto *a0=a+int64_t(z)*m+x*tk;
                const auto *a1=r1?a0+16*tk:a0;
                if(r1==16)owner_dot<false,true,true>(a0,a1,b0+z*tn,b1+z*tn,16,16,tk);
                else owner_dot<false,true,false>(a0,a1,b0+z*tn,b1+z*tn,r0,r1,tk);
                auto *dst=base+int64_t(x)*width;
                q4_stream_store<0,TWO>(r0,width,sx+x,sw+y,z,z+tk==k,dst,partial,sum);
                if(r1)q4_stream_store<2,TWO>(r1,width,sx+x,sw+y,z,z+tk==k,dst,partial,sum);
            }
        }
    }
}
using B=bfloat16_t;
constexpr int H=2048,N=768,TN=48,TK=1024,BN=32,BK=64;
inline svfloat32_t accumulate(int z,svint32_t dot,svfloat32_t scale,svfloat32_t acc) {
    auto p=svptrue_b32();
    auto r=svcvt_bf16_x(p,svmul_x(p,svcvt_f32_s32_x(p,dot),scale));
    auto u=svreinterpret_f32(svlsl_x(p,svreinterpret_u32(r),16));
    return z?svadd_x(p,acc,u):u;
}
// Each 16-token packed tile contains 16 adjacent groups of 4 activation
// bytes at a fixed K. One replicated BA weight line supplies four outputs.
inline void ba(OwnerGrid g,int m,const int8_t* a,const int8_t* w,const float* sx,const float* sw,B* b_out,B* a_out){
    auto p=svptrue_b32(),all=svptrue_b8();
    for(int i=g.x0;i<g.x1;i+=16){
        int live=std::min(16,g.x1-i);
        auto pg=svwhilelt_b8(0,4*live);
        auto x=svld1(svwhilelt_b32(0,live),sx+i);
        auto s0=svmul_x(p,x,sw[0]),s1=svmul_x(p,x,sw[1]),s2=svmul_x(p,x,sw[2]),s3=svmul_x(p,x,sw[3]);
        auto v0=svdup_f32(0),v1=v0,v2=v0,v3=v0;
        for(int z=0;z<H;z+=BK){
            int base=(z/TK)*TK;
            auto aa=a+base*m+i*TK+(z-base)*live;
            auto ww=w+z*BN;
            auto b0=svdup_s32(0),b1=b0,b2=b0,b3=b0;
#pragma unroll(4)
            for(int j=0;j<BK;j+=4){
                auto av=svld1(pg,aa+j*live);
                auto bv=svld1rq_s8(all,ww+j*16);
                b0=svdot_lane_s32(b0,av,bv,0);b1=svdot_lane_s32(b1,av,bv,1);
                b2=svdot_lane_s32(b2,av,bv,2);b3=svdot_lane_s32(b3,av,bv,3);
            }
            v0=accumulate(z,b0,s0,v0);v1=accumulate(z,b1,s1,v1);
            v2=accumulate(z,b2,s2,v2);v3=accumulate(z,b3,s3,v3);
        }
        auto f0=svcvt_bf16_x(p,v0),f1=svcvt_bf16_x(p,v1);
        auto f2=svcvt_bf16_x(p,v2),f3=svcvt_bf16_x(p,v3);
        auto q01=svuzp1(f0,f1),q23=svuzp1(f2,f3);
        auto u01=svzip1(q01,svext_bf16(q01,q01,16));
        auto u23=svzip1(q23,svext_bf16(q23,q23,16));
        const auto valid = svwhilelt_b32(0,live);
        svst1(valid,reinterpret_cast<uint32_t*>(b_out+2*i),svreinterpret_u32(u01));
        svst1(valid,reinterpret_cast<uint32_t*>(a_out+2*i),svreinterpret_u32(u23));
    }
}
inline void run(int m,const int8_t* x,const int8_t* w,const int8_t* bw,
                const float* sx,const float* sw,const float* bsw,int8_t* a,B* out,B* gate,B* b_out,B* a_out){
    kutacc::parallel_for(0,32,1,[&](int64_t,int64_t){
        int tid=kutacc::get_thread_id();
        int panels=(m+31)/32;
        OwnerGrid g{32*(tid*panels/32),std::min(m,32*((tid+1)*panels/32)),0,N,true,false};
        q4_stream_pack(2,g,m,H,TK,x,a);
        q4_stream_compute<true>(g,m,N,H,TN,TK,a,w,sx,sw,out,gate,true);
        ba(g,m,a,bw,sx,bsw,b_out,a_out);
    });
}
}
