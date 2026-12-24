// qwen4_hc_ple.cpp 2d0ac49d. Unmodified payload decoder and reference.
inline uint32_t get_word(const BF* src) {
    uint16_t bits[2];
    std::memcpy(bits,src,4);
    for (auto& b : bits) if (b >= 0x8000) b -= 0x80;
    return (uint32_t(bits[1])<<15) | uint32_t(bits[0]);
}
inline int64_t prob_pitch(int64_t shard) {
    return ((shard/32+1)*2+31)/32*32;
}
inline int64_t prob_finish_row(const BF* src,int64_t shard,int64_t ranks,float& probability) {
    const uint32_t id=get_word(src);
    if (id>=shard*ranks) return -1;
    double sum=0;
    for(int64_t k=0;k<ranks;++k) {
        const auto* row=src+k*prob_pitch(shard);
        if (get_word(row)!=id) return -1;
        for(int64_t j=1;j<=shard/32;++j) {
            auto bits=get_word(row+2*j);
            float term;
            std::memcpy(&term,&bits,4);
            sum+=term;
        }
    }
    if (!(sum>0 && std::isfinite(sum))) return -1;
    probability=float(1.0/sum);
    return id;
}
TORCH_LIBRARY(q4_finish_reference, m) {
    m.def("qwen4_draft_finish(Tensor msg, int shard, int ranks) -> (Tensor, Tensor)",
          [](at::Tensor msg,int64_t shard,int64_t ranks) {
        TORCH_CHECK(msg.is_cpu() && msg.is_contiguous() && msg.dim()==2 && msg.scalar_type()==at::kBFloat16 &&
                    shard>0 && shard<=32640 && shard%32==0 && ranks>0 && ranks<=INT32_MAX/shard &&
                    msg.size(1)==ranks*prob_pitch(shard));
        auto p=at::empty({msg.size(0),1},msg.options().dtype(at::kFloat));
        auto i=at::empty({msg.size(0),1},msg.options().dtype(at::kLong));
        const auto* src=msg.data_ptr<BF>();
        auto* prob=p.data_ptr<float>();
        auto* ids=i.data_ptr<int64_t>();
        auto width=msg.size(1);
        kutacc::parallel_for(0,msg.size(0),1,[&](int64_t a,int64_t b){
            for(int64_t r=a;r<b;++r)ids[r]=prob_finish_row(src+r*width,shard,ranks,prob[r]);
        });
        for(int64_t r=0;r<msg.size(0);++r)TORCH_CHECK(ids[r]>=0,"Invalid Draft probability payload");
        return std::make_tuple(p,i);
    });
}
