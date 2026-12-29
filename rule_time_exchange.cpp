// Included in a private copy of the ordinary deliberation runner.
#include "gguf.h"
#include <fstream>

static void load_gate(Gain & gain, const char * path) {
    const char * name="blk.25.ffn_gate.weight";
    auto * meta=gguf_init_from_file(path,gguf_init_params{true,nullptr});
    require(meta,"Missing alternate file");
    auto i=gguf_find_tensor(meta,name);
    require(i>=0 && gguf_get_tensor_type(meta,i)==GGML_TYPE_Q4_K &&
            gguf_get_tensor_size(meta,i)==size_t(4864)*Stride &&
            gguf_get_tensor_ne(meta,i)[0]==Width &&
            gguf_get_tensor_ne(meta,i)[1]==4864,"Wrong gate layout");
    auto start=gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,i);
    gguf_free(meta);
    std::ifstream src(path,std::ios::binary);
    for(int j=0;j<Count;++j) {
        Row & v=gain.amplified[j];
        src.seekg(start+size_t(gain.ids[j])*Stride);
        src.read(reinterpret_cast<char *>(v.data()),Stride);
        require(bool(src),"Missing packed row");
        for(int b=0;b<Stride;b+=144) {
            require(!std::memcmp(v.data()+b,gain.original[j].data()+b,16),
                    "Scale or offset changed");
        }
    }
    require(gain.amplified!=gain.original,"Identical gate");
}
