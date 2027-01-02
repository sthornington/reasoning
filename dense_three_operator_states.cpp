#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int width=2816, depth=14, window=5;

static void check(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Reader {
    std::ofstream raw;
    int n=0, seen=0;
    std::array<std::string,depth> names;
    explicit Reader(const char *path): raw(path,std::ios::binary | std::ios::trunc) {
        check(bool(raw),"Cannot open state file");
        for(int i=0;i<depth;++i) names[i]="l_out-"+std::to_string(i);
    }
};

static bool tap(ggml_tensor *t, bool ask, void *ptr) {
    auto &r=*static_cast<Reader*>(ptr);
    if (ask) return r.n>0 && std::find(r.names.begin(),r.names.end(),t->name)!=r.names.end();
    check(r.n>=window && r.seen<depth && r.names[r.seen++]==t->name,"Changed layer order");
    check(t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
          t->ne[0]==width && ggml_nelements(t)==r.n*width,"Invalid residual tensor");
    std::array<float,width*window> values;
    ggml_backend_tensor_get(t,values.data(),(r.n-window)*width*sizeof(float),sizeof(values));
    for(float x:values) check(std::isfinite(x),"Bad state");
    r.raw.write(reinterpret_cast<const char*>(values.data()),sizeof(values));
    return true;
}

int main(int argc,char **argv) try {
    check(argc==4,"Expected model, adapter and private output");
    Reader r(argv[3]);
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.use_extra_bufts=false;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    auto *model=llama_model_load_from_file(argv[1],mp);
    check(model && llama_model_n_layer(model)==15,"Wrong student");
    auto cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=cp.n_ubatch=512;
    cp.n_seq_max=1;
    cp.n_threads=cp.n_threads_batch=4;
    cp.offload_kqv=cp.op_offload=false;
    cp.cb_eval=tap;
    cp.cb_eval_user_data=&r;
    auto *ctx=llama_init_from_model(model,cp);
    check(ctx,"No CPU context");
    auto *batch=llama_batch_ext_init(ctx);
    auto *adapter=llama_adapter_lora_init(model,argv[2]);
    float scale=1;
    check(batch && adapter && llama_set_adapters_lora(ctx,&adapter,1,&scale)==0,"Adapter failed");
    auto mem=llama_get_memory(ctx);
    int count;
    check(bool(std::cin>>count) && count>0 && count<=512,"Wrong row count");
    std::vector<int> prior;
    for(int k=0;k<count;++k) {
        int n,p;
        check(bool(std::cin>>n>>p) && p>=0 && n>=p+window && n<512,"Invalid prefix");
        std::vector<int> seq(n);
        for(int &x:seq) check(bool(std::cin>>x) && x>=0 && x<131072,"Invalid token");
        auto process=[&](int from,int to,bool record) {
            r.n=record ? to-from : 0;
            r.seen=0;
            llama_batch_ext_clear(batch);
            for(int j=from;j<to;++j) {
                llama_pos pos=j;
                int i=llama_batch_ext_add_token(batch,0,seq[j]);
                check(i>=0 && llama_batch_ext_set_pos(batch,i,&pos) &&
                      llama_batch_ext_set_output_logits(batch,i,j==to-1),"Batch failed");
            }
            check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Decode failed");
            check(r.seen==(record ? depth : 0) && r.raw,"Missing layer output");
        };
        if(p && int(prior.size())>=p && std::equal(seq.begin(),seq.begin()+p,prior.begin())) {
            check(llama_memory_seq_rm(mem,0,p,-1),"Cannot truncate cache");
        } else {
            llama_memory_clear(mem,true);
            if(p) process(0,p,false);
        }
        process(p,n,true);
        prior=seq;
        if((k+1)%32==0) std::cout<<"Read "<<k+1<<" of "<<count<<std::endl;
    }
    std::string extra;
    r.raw.close();
    check(!(std::cin>>extra) && bool(r.raw),"Trailing data");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
