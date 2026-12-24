#pragma once
#include "hc16_kernel.h"
#include "../projection/ba4_kernel.h"
namespace q4hc18 {
using namespace q4hc16;
inline void prime(const ba4::Input& g,int tid,int length){
    auto w=g.w+tid*48*1024;
    for(int i=0;i<length;i+=64){
        __builtin_prefetch(w+i,0,2);
        __builtin_prefetch(w+i+16*1024,0,2);
        __builtin_prefetch(w+i+32*1024,0,2);
    }
}
// Only contiguous, non-sharded rows. Bind both GDN projections to this HC output.
inline void project18(const Input& job,ba4::Input g,B* tmp){
    g.x=job.out;
    std::atomic<bool> bad{false};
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
        prime(g,tid,2048);
        kutacc::parallel_barrier();
        if(tid<m){
            if(!ba4::row_quant(g.x+tid*TK,g.q+tid*TK,g.sx+tid))bad.store(true,std::memory_order_release);
        }
        kutacc::parallel_barrier();
        if(bad.load(std::memory_order_acquire))return;
        int stride=((4*m+31)/32)*32;
        auto ba_partial=tmp+32*m*64;
        ba4::ba_partial(tid,g,ba_partial+tid*stride);
        ba4::halves(false,tid,g,tmp+tid*m*64);
        kutacc::parallel_barrier();
        ba4::merge(tid,g,tmp);
        ba4::ba_finish(tid,g,ba_partial,stride);
    });
    if(bad.load(std::memory_order_acquire))ba4::project(g,tmp);
}
}
