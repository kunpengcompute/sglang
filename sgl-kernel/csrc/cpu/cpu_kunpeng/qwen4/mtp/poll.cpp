/* One host. One 4096-byte shared mapping for one TP team. Each logical slot
   owns a separate cache line. No tensor payload is ever published here. */
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <atomic>
using namespace std;
static int wait_seq(std::atomic<uint64_t> *w, uint64_t want, uint64_t *actual) {
    struct timespec a,b;
    for (unsigned i=0;;i++){
        uint64_t got=atomic_load_explicit(w,memory_order_acquire);
        if ((got>>1)==want) { *actual=got;return 0; }
        if ((got>>1)>want)return -1;
        if((i & 127)==127){
            if (i==127) clock_gettime(CLOCK_MONOTONIC,&a);
            if (i>=2047) {
                clock_gettime(CLOCK_MONOTONIC,&b);
                if (b.tv_sec-a.tv_sec>360) return -2;
                usleep(25);
            }
        }
    }
}
extern "C" __attribute__((visibility("default"))) int qwen4_poll_work(std::atomic<uint64_t> *base,int rank,int n,uint64_t seq,int work){
    if (!base || n<2 || n>32 || rank<0 || rank>=n || !seq || !atomic_is_lock_free(base)) return -3;
    uint64_t val;
    if(rank==0) {
        for(int i=1;i<n;++i) {
            int rc=wait_seq(base+8*i,seq-1,&val);
            if(rc)return rc;
        }
        val=(seq<<1)|(work!=0);
        atomic_store_explicit(base,val,memory_order_release);
    } else {
        int rc=wait_seq(base,seq,&val);
        if (rc) return rc;
        atomic_store_explicit(base+8*rank,val,memory_order_release);
    }
    return val&1;
}
