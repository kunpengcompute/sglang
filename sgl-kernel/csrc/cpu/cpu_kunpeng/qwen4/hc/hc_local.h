#pragma once
#include <atomic>
#include "hc18_kernel.h"
namespace q4hc20 {
using namespace q4hc16; using q4hc18::prime;
struct alignas(128) Stage {std::atomic<int> done{0};};
// One signal per logical worker, owned by one parallel region only.
// Per-worker stages increase monotonically. Reading a later stage also
// observes that worker's prior writes. All waits point to earlier phases.
struct Signals {
    Stage s[32];
    void publish(int id,int step){s[id].done.store(step,std::memory_order_release);}
    void await(int id,int step){
        while (s[id].done.load(std::memory_order_acquire)<step) {}
    }
};
template<bool gdn> inline void run_local(const Input& job,ba4::Input g,B* tmp){
    Signals ready;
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
        {
        if(tid<m*4)ready.publish(tid,1);
            for(int k=tid%4;k<4*m;k+=4)ready.await(k,1);
        }
        auto src=q4hc15::pack_small(m,x+(tid%4)*TK,a);
        q4hc15::down<48>(m,src,w,local);
        for(int t=0;t<48;t+=2)for(int j=0;j<4;j++)__builtin_prefetch(b+t*16+j*16*N,0,3);
        {
        ready.publish(tid,2);
        }
        // Each group has four K splits for a single 32-column panel.
        // Let its first producer finish that panel in ascending split order.
        if(tid%4==0){
            for(int k=0;k<4;k++)ready.await(tid+k,2);
            q4hc15::activate(m,tid*8,tid*8+32,part,job.silu,act);
            ready.publish(tid,3);
        }
        for(int k=0;k<N/32;k++)ready.await(k*4,3);
        q4hc9::linear<32,true>(m,tid,act,job.u,a);
        q4hc9::reduce(m,tid,x,a,job.sigmoid,job.out);
        if constexpr(gdn){
        ready.publish(tid,4);
        prime(g,tid,2048);
        {
            // Each row consumes all 32 column slices, only M readers need them.
            if(tid<m)for(int j=0;j<32;j++)ready.await(j,4);
        }
        if(tid<m){
            if(!ba4::row_quant(g.x+tid*TK,g.q+tid*TK,g.sx+tid))bad.store(true,std::memory_order_release);
        }
        {
            if(tid<m)ready.publish(tid,5);
            for(int k=0;k<m;k++)ready.await(k,5);
        }
        if(bad.load(std::memory_order_acquire))return;
        int stride=((4*m+31)/32)*32;
        auto ba_partial=tmp+32*m*64;
        ba4::ba_partial(tid,g,ba_partial+tid*stride);
        ready.publish(tid,6);
        ba4::halves(false,tid,g,tmp+tid*m*64);
        {
            ready.publish(tid,7);
            // merge reads two output panels each decomposed into two halves.
            if(tid/8<m)for(int k=0;k<4;k++)ready.await((tid%8)*4+k,7);
            if(tid*4<m)for(int k=0;k<32;k++)ready.await(k,6);
        }
        ba4::merge(tid,g,tmp);
        ba4::ba_finish(tid,g,ba_partial,stride);
        }
    });
    if constexpr(gdn)if(bad.load(std::memory_order_acquire))ba4::project(g,tmp);
}
}
