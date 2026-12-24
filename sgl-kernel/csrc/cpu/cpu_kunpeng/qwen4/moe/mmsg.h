#pragma once
#include <kutacc.h>
#include <cstdint>
#include <cstring>
// [int32 IDs x8, FP32 weights x8, FP32 scale, BF16 gate twice].
namespace mmsg {
inline void send(int rows,const void* payload,const void* scale,const void* gate,void* out){
    auto a=static_cast<const uint8_t*>(payload),s=static_cast<const uint8_t*>(scale),g=static_cast<const uint8_t*>(gate);
    auto y=static_cast<uint8_t*>(out);
    kutacc::parallel_for(0,rows,8,[&](int64_t lo,int64_t hi){
        for(int64_t i=lo;i<hi;i++){
            auto dst=y+72*i;
            std::memcpy(dst,a+i*64,64);
            std::memcpy(dst+64,s+i*4,4);
            std::memcpy(dst+68,g+i*2,2);
            std::memcpy(dst+70,g+i*2,2);
        }
    });
}
inline void receive(int rows,const void* data,void* ids,void* weights,void* scale,void* gate){
    auto a=static_cast<const uint8_t*>(data);
    auto v=static_cast<uint8_t*>(ids),w=static_cast<uint8_t*>(weights);
    auto s=static_cast<uint8_t*>(scale),g=static_cast<uint8_t*>(gate);
    kutacc::parallel_for(0,rows,32,[&](int64_t lo,int64_t hi){
        for(int64_t i=lo;i<hi;i++){
            // One contiguous payload per rank. Each local row r from
            // source tp corresponds to logical input token r * 16 + tp.
            const int64_t from=(i%16)*(rows/16)+(i/16);
            auto src=a+from*72;
            std::memcpy(v+i*32,src,32);
            std::memcpy(w+i*32,src+32,32);
            std::memcpy(s+i*4,src+64,4);
            std::memcpy(g+i*2,src+68,2);
        }
    });
}
}
