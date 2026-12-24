// HC16. 32 workers, fixed SVE/SME 512, original KuTACC prepacked weights.
// Each idle injection worker primes the first 16 KiB of both Down streams.
// Keep the residual and normalized output for the next skip and injection.
#pragma once
#include "norm_kernel.h"
using q4_hc_math::bf;
using q4_hc_math::hc_inject_dot;
using q4_hc_math::rounded;
using q4_hc_math::sigmoid_bf16_table;
using q4_hc_math::silu_bf16_table;
#include <kutacc_hc_tiles.h>
namespace q4hc3 = kutacc::tiles::hc::panel;
namespace q4hc8 = kutacc::tiles::hc::activation;
namespace q4hc9 = kutacc::tiles::hc::projection;
namespace q4hc15 = kutacc::tiles::hc::down;
namespace q4hc16 {
using namespace q4hc3;
struct Input {
    int m,step;
    bool pre;
    const BF *old,*inject_x,*block,*inject,*gamma;
    float eps;
    BF *r,*z;
    B *d,*u,*work,*out;
    const B *silu,*sigmoid;
};
inline void prepare(const Input& job,int j){
    const int row=j/4,b=j%4;
    float gate;
    if(job.pre)gate=float(job.inject_x[j]);
    else{
        auto dot=hc_inject_dot(job.inject_x+row*H,job.inject+b*H,H);
        BF arg(rounded(dot)*.25f);
        gate=rounded(2.f*float(job.sigmoid[arg.x]));
    }
    hc10::branch(job.old+j*TK,job.block+row*job.step*TK,job.gamma+b*TK,gate,job.eps,job.r+j*TK,job.z+j*TK);
}
inline void run(const Input& job){
    const int m=job.m;
    B* x=reinterpret_cast<B*>(job.z);
    auto part=job.work+m*H*8;
    auto act=part+4*m*N;
    kutacc::parallel_for(0,32,1,[&](int64_t,int64_t){
        const int tid=kutacc::get_thread_id();
        auto w=job.d+tid*TK*TN;
        auto a=job.work+tid*m*TK;
        auto local=part+(tid%4)*m*N+(tid/4)*TN;
        auto b=job.u+tid*64*N;
        if(tid<m*4)prepare(job,tid);
        else {
            q4hc15::prime<3>(w,256);
            q4hc15::prime<3>(w+16*TK,256);
        }
        kutacc::parallel_barrier();
        auto src=q4hc15::pack_small(m,x+(tid%4)*TK,a);
        q4hc15::down<48>(m,src,w,local);
        for(int t=0;t<48;t+=2)for(int j=0;j<4;j++)__builtin_prefetch(b+t*16+j*16*N,0,3);
        kutacc::parallel_barrier();
        if(tid<N/32)q4hc15::activate(m,tid*32,tid*32+32,part,job.silu,act);
        kutacc::parallel_barrier();
        q4hc9::linear<32,true>(m,tid,act,job.u,a);
        q4hc9::reduce(m,tid,x,a,job.sigmoid,job.out);
    });
}
}
