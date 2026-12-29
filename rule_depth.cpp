// One pass per prompt. Save selected MLP inputs and residuals for three candidate cuts.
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
    std::vector<int> positions;
    std::array<std::vector<float>,9> rows;
};

static bool observe(ggml_tensor * t, bool ask, void * user) {
    auto & r=*static_cast<Reader*>(user);
    static const char * names[]={"ffn_swiglu-5","l_out-5","ffn_swiglu-10","l_out-10",
                                "ffn_swiglu-14","l_out-14","l_out-15","l_out-20","l_out-24"};
    bool ready=r.enabled && r.stage<9 && !std::strcmp(t->name,names[r.stage]);
    if(ask) return ready;
    int width=r.stage<6 && r.stage%2==0 ? 4864 : 3072;
    require(ready && ggml_is_contiguous(t) && t->ne[0]==width && t->ne[1]==r.length &&
            ggml_nelements(t)==width*r.length && t->type==GGML_TYPE_F32,"Unexpected trace layout");
    auto & x=r.rows[r.stage++];
    x.resize(width*r.positions.size());
    for(size_t j=0;j<r.positions.size();++j) {
        ggml_backend_tensor_get(t,x.data()+j*width,r.positions[j]*width*sizeof(float),width*sizeof(float));
    }
    for(float v:x) require(std::isfinite(v),"Bad trace");
    return true;
}

int main(int argc, char ** argv) try {
    require(argc==3,"Expected checkpoint and private states");
    std::ofstream out(argv[2],std::ios::binary|std::ios::trunc);
    require(bool(out),"Cannot write states");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;
    auto * model=llama_model_load_from_file(argv[1],mp);
    require(model && llama_model_n_params(model)==2386197504ULL,"Wrong deployment");
    auto * vocab=llama_model_get_vocab(model);
    int size=llama_vocab_n_tokens(vocab);
    Reader r;
    auto cp=llama_context_default_params();
    cp.offload_kqv=false;
    cp.op_offload=false;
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
        require(bool(std::cin>>r.length) && r.length>0 && r.length<=512,"Bad sequence length");
        for(int j=0;j<r.length;++j) {
            int token;
            require(bool(std::cin>>token) && token>=0 && token<size,"Bad token");
            int idx=llama_batch_ext_add_token(batch,0,token);
            llama_pos pos=j;
            require(idx>=0 && llama_batch_ext_set_pos(batch,idx,&pos) &&
                    llama_batch_ext_set_output_logits(batch,idx,j+1==r.length),"Bad batch");
        }
        int n;
        require(bool(std::cin>>n) && n>0 && n<=r.length,"Bad sample size");
        r.positions.resize(n);
        for(int j=0;j<n;++j) {
            int p;
            require(bool(std::cin>>p) && p>=0 && p<r.length &&
                    (!j || p>r.positions[j-1]),"Bad sample position");
            r.positions[j]=p;
        }
        auto predict=[&](bool enable) {
            r.enabled=enable;
            r.stage=0;
            llama_memory_clear(llama_get_memory(ctx),true);
            require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Forward failed");
            require(r.stage==(enable ? 9 : 0),"Missing layer");
            auto * logits=llama_get_logits_ith(ctx,-1);
            require(logits,"Missing prediction");
            return int(std::max_element(logits,logits+size)-logits);
        };
        int first=predict(true);
        for(auto & a:r.rows) out.write(reinterpret_cast<const char*>(a.data()),a.size()*sizeof(float));
        require(bool(out),"Write failed");
        if(i%12==0) {
            require(predict(false)==first,"Capture changed first decision");
            auto copy=r.rows;
            require(predict(true)==first && copy==r.rows,"Unstable trace");
        }
        std::cerr<<"Processed "<<i+1<<"/"<<count<<std::endl;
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
