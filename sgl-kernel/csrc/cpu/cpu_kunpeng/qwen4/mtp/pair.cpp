// Qwen4 MTP model: add one BF16 embedding row to every HC channel.
// Input projections and subsequent normalization are unchanged.
#include <ATen/ATen.h>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <variant>
#include <kutacc.h>
namespace pair_add {
using I=uint32_t __attribute__((vector_size(64)));
using B=uint16_t __attribute__((vector_size(32)));
using F=float __attribute__((vector_size(64)));
using T=std::vector<at::Tensor>;
using S=std::vector<std::variant<bool,int64_t,double,std::string>>;
using BF=at::BFloat16;
inline I widen(const BF* x) {
    B a;std::memcpy(&a,x,sizeof(a));
    return __builtin_convertvector(a,I)<<16;
}
inline void add(const BF* h,const BF* e, BF* out,I& invalid){
    const I a=widen(h),b=widen(e);
    const F f=__builtin_bit_cast(F,a)+__builtin_bit_cast(F,b);
    const I bits=__builtin_bit_cast(I,f);
    invalid|=__builtin_bit_cast(I,(bits&0x7fffffffU)>0x7f800000U);
    const B sum=__builtin_convertvector((bits+0x7fffU+((bits>>16)&1U))>>16,B);
    std::memcpy(out,&sum,sizeof(sum));
}
inline bool disjoint(const at::Tensor& x,const at::Tensor& y) {
    auto a=(uintptr_t)x.data_ptr(),b=(uintptr_t)y.data_ptr();
    return a<=b ? b-a>=x.nbytes() : a-b>=y.nbytes();
}
template<int tile>
void apply(int64_t m,const BF* h,const BF* e,BF* out,std::atomic<bool>& redo) {
    constexpr int dim=2048,channels=4;
    static_assert(dim%tile==0&&tile%64==0);
    const int64_t count=m*channels*(dim/tile);
    const auto work=[&](int64_t lo,int64_t hi) {
        I invalid{};
        for(int64_t i=lo;i<hi;++i) {
            const int64_t a=i*tile;
            const int64_t b=(i/(channels*(dim/tile)))*dim+(i%(dim/tile))*tile;
#pragma clang loop unroll_count(4)
            for(int j=0;j<tile;j+=16)add(h+a+j,e+b+j,out+a+j,invalid);
        }
        if(__builtin_reduce_or(invalid))redo.store(true,std::memory_order_relaxed);
    };
    kutacc::parallel_for(0,count,1,work);

}
}
extern "C" __attribute__((visibility("default")))
void q4_mtp_pair_dispatch(pair_add::T& t,const pair_add::S& s) {
    using namespace pair_add;
    TORCH_CHECK(t.size()==3 && s.size()==1 && t[0].dim()==3,"MTP pair ABI");
    const int64_t m=t[0].size(0);
    TORCH_CHECK(m>0 && t[0].sizes()==at::IntArrayRef({m,4,2048}) &&
                t[1].sizes()==at::IntArrayRef({m,1,2048}) && t[2].sizes()==t[0].sizes(),"MTP pair shape");
    for(auto& v:t)TORCH_CHECK(v.device().is_cpu()&&v.scalar_type()==at::kBFloat16&&v.is_contiguous()&&
            !v.is_neg()&&v.layout()==at::kStrided,"MTP pair layout");
    TORCH_CHECK(disjoint(t[0],t[2])&&disjoint(t[1],t[2]),"MTP pair output alias");
    auto h=t[0].data_ptr<BF>(),e=t[1].data_ptr<BF>(),out=t[2].data_ptr<BF>();
    std::atomic<bool> redo{false};
    switch(std::get<int64_t>(s[0])){
        case 256:apply<256>(m,h,e,out,redo);break;
        case 512:apply<512>(m,h,e,out,redo);break;
        case 1024:apply<1024>(m,h,e,out,redo);break;
        default:TORCH_CHECK(false,"MTP pair tile");
    }
    // Preserve the installed ATen build's NaN payload and quieting behavior.
    if(redo.load(std::memory_order_relaxed))at::add_out(t[2],t[0],t[1]);
}
