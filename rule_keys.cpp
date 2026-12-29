// One pass per prompt. The three saved arrays contain only attention inputs.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

static void require(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}

struct Reader {
    int length=0;
    int stage=0;
    bool enabled=false;
    std::array<std::vector<float>,3> rows;
};

static bool observe(ggml_tensor * t, bool ask, void * user) {
    auto & r=*static_cast<Reader*>(user);
    static const char * names[]={"attn_norm-5","attn_norm-13","attn_norm-25"};
    bool ready=r.enabled && r.stage<3 && !std::strcmp(t->name,names[r.stage]);
    if(ask) return ready;
    require(ready && ggml_is_contiguous(t) && t->ne[0]==3072 && t->ne[1]==r.length &&
            ggml_nelements(t)==3072*r.length && t->type==GGML_TYPE_F32,"Unexpected attention layout");
    auto & x=r.rows[r.stage++];
    x.resize(3072*r.length);
    ggml_backend_tensor_get(t,x.data(),0,x.size()*sizeof(float));
    for(float v:x) require(std::isfinite(v),"Bad attention input");
    return true;
}

int main(int argc, char ** argv) try {
    require(argc==3,"Expected checkpoint and private states");
    std::ofstream out(argv[2],std::ios::binary|std::ios::trunc);
    require(bool(out),"Cannot write states");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;
    auto * model=llama_model_load_from_file(argv[1],mp);
    require(model && llama_model_n_params(model)==2386197504ULL,"Wrong deployment");
    auto * vocab=llama_model_get_vocab(model);
    int size=llama_vocab_n_tokens(vocab);
    Reader r;
    auto cp=llama_context_default_params();
    cp.n_ctx=512;
    cp.n_ubatch=cp.n_batch=512;
    cp.n_seq_max=1;
    cp.n_threads=cp.n_threads_batch=4;
    cp.cb_eval=observe;
    cp.cb_eval_user_data=&r;
    auto * ctx=llama_init_from_model(model,cp);
    require(ctx,"No context");
    auto * batch=llama_batch_ext_init(ctx);
    require(ctx && batch,"Missing context");
    int count;
    require(bool(std::cin>>count) && count>0 && count<=144,"Bad count");
    for(int i=0;i<count;++i) {
        llama_batch_ext_clear(batch);
        require(bool(std::cin>>r.length) && r.length>0 && r.length<=256,"Bad sequence length");
        for(int j=0;j<r.length;++j) {
            int token;
            require(bool(std::cin>>token) && token>=0 && token<size,"Bad token");
            int idx=llama_batch_ext_add_token(batch,0,token);
            llama_pos pos=j;
            require(idx>=0 && llama_batch_ext_set_pos(batch,idx,&pos) &&
                    llama_batch_ext_set_output_logits(batch,idx,j+1==r.length),"Bad batch");
        }
        auto predict=[&](bool enable) {
            r.enabled=enable;
            r.stage=0;
            llama_memory_clear(llama_get_memory(ctx),true);
            require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Forward failed");
            require(r.stage==(enable ? 3 : 0),"Missing layer");
            auto * logits=llama_get_logits_ith(ctx,-1);
            require(logits,"Missing prediction");
            return int(std::max_element(logits,logits+size)-logits);
        };
        int first=predict(true);
        for(auto & a:r.rows) out.write(reinterpret_cast<const char*>(a.data()),a.size()*sizeof(float));
        require(bool(out) && predict(false)==first,"Capture changed first decision");
        if(i%12==0) {
            auto copy=r.rows;
            require(predict(true)==first && copy==r.rows,"Unstable attention inputs");
        }
    }
    std::string extra;
    out.close();
    require(!(std::cin>>extra) && bool(out),"Unexpected data");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::cout<<"verified "<<count<<'\n';
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
