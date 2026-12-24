#pragma once

#include <ATen/Tensor.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace qwen4 {
inline int64_t merge_lanes(const at::BFloat16* data, int64_t words, int64_t shard) {
    // Shards are consecutive, aligned to 32 BF16 elements. Across shards
    // retain the first occurrence per lane. The original SVE path favours
    // the low half of each pair before taking the minimum surviving ID.
    float value[32]; int64_t id[32];
    std::fill_n(value,32,-INFINITY);
    std::fill_n(id,32,0);
    for (int64_t rank=0;rank<words/64;++rank) {
        auto p=data+rank*64;
        for (int l=0;l<32;++l) {
            uint16_t j;
            std::memcpy(&j,p+32+l,2);
            float x=float(p[l]);
            if (!std::isfinite(x) || j>=shard || (j%32)!=l) return -1;
            if (x>value[l]) {value[l]=x;id[l]=rank*shard+j;}
        }
    }
    float best=-INFINITY; int64_t token=0;
    for(int l=0;l<16;++l) {
        int w=value[l]>=value[l+16] ? l : l+16;
        if(value[w]>best || (value[w]==best && id[w]<token)) {
            best=value[w]; token=id[w];
        }
    }
    return token;
}
}  // namespace qwen4
