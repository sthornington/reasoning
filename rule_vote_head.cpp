// Offline paired generation, using only prompt tokens and two frozen projections.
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

constexpr int dim=3072, count=131072, yes=57445, no=14089, budget=24;
using Tokens=std::vector<llama_token>;
static void check(bool ok,const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}
struct Head {
    std::array<float,dim> weights;
    float bias;
    void load(const char *path) {
        std::ifstream h(path,std::ios::binary);
        check(h.read(reinterpret_cast<char *>(weights.data()),sizeof(weights))
            && h.read(reinterpret_cast<char *>(&bias),sizeof(bias)) && h.peek()==EOF,"Invalid readout");
    }
    int choose(const std::array<float,dim> &x,int ordinary) const {
        if(ordinary!=yes && ordinary!=no) return ordinary;
        double score=bias;
        for(int j=0;j<dim;++j) score+=double(x[j])*weights[j];
        check(std::isfinite(score),"Nonfinite readout");
        return score>0?yes:no;
    }
};
struct Capture {
    bool active=false;
    int seen=0;
    std::array<std::array<float,dim>,2> hidden;
};
static bool tap(ggml_tensor *t,bool ask,void *data) {
    auto &s=*static_cast<Capture *>(data);
    if(!s.active) return false;
    int k=!std::strcmp(t->name,"l_out-14")?0:!std::strcmp(t->name,"l_out-25")?1:-1;
    if(ask) return k>=0;
    check(k==s.seen && k>=0 && ggml_is_contiguous(t) && t->ne[0]==dim && t->type==GGML_TYPE_F32,"Wrong readout site");
    ggml_backend_tensor_get(t,s.hidden[k].data(),(ggml_nelements(t)-dim)*sizeof(float),dim*sizeof(float));
    ++s.seen;
    return true;
}
static int greedy(llama_context *ctx,llama_batch_ext *batch) {
    check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Decode failed");
    const auto *p=llama_get_logits_ith(ctx,-1);
    check(p,"Missing logits");
    int best=std::max_element(p,p+count)-p;
    check(std::isfinite(p[best]),"Nonfinite score");
    return best;
}
static void append(llama_batch_ext *batch,int token,llama_pos pos,bool last) {
    int i=llama_batch_ext_add_token(batch,0,token);
    check(i>=0 && llama_batch_ext_set_pos(batch,i,&pos) && llama_batch_ext_set_output_logits(batch,i,last),"Invalid batch");
}
static Tokens complete(llama_context *ctx,llama_batch_ext *batch,int length,int first) {
    Tokens response{first};
    while(response.size()<budget && response.back()!=2) {
        llama_batch_ext_clear(batch);
        append(batch,response.back(),length+int(response.size())-1,true);
        response.push_back(greedy(ctx,batch));
    }
    return response;
}
static void write(std::ofstream &out,const llama_vocab *v,const Tokens &reply) {
    char text[8192];
    const int n=int(reply.size());
    const int len=llama_detokenize(v,reply.data(),n-int(reply.back()==2),text,sizeof(text),true,false);
    check(len>=0 && len<=int(sizeof(text)),"Detokenize failed");
    const int32_t header[]={n,len};
    out.write(reinterpret_cast<const char *>(header),sizeof(header));
    out.write(reinterpret_cast<const char *>(reply.data()),n*sizeof(llama_token));
    out.write(text,len);
    check(bool(out),"Write failed");
}

int main(int argc,char **argv) try {
    check(argc==7,"Expected model, adapter, output, threads, middle and final heads");
    int threads=std::stoi(argv[4]);
    check(threads>0 && threads<=6,"Invalid threads");
    Head middle,final;
    middle.load(argv[5]); final.load(argv[6]);
    std::ofstream raw(argv[3],std::ios::binary|std::ios::trunc);
    check(bool(raw),"Private output unavailable");
    llama_backend_init();
    check(llama_supports_gpu_offload(),"GPU required");
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.use_extra_bufts=false;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    auto *model=llama_model_load_from_file(argv[1],mp);
    check(model && llama_model_n_layer(model)==26,"Wrong network");
    auto *vocab=llama_model_get_vocab(model);
    check(llama_vocab_n_tokens(vocab)==count && llama_vocab_eos(vocab)==2,"Wrong vocabulary");
    auto cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=cp.n_ubatch=512;
    cp.n_seq_max=1;
    cp.n_threads=cp.n_threads_batch=threads;
    cp.offload_kqv=cp.op_offload=true;
    Capture state;
    cp.cb_eval=tap;
    cp.cb_eval_user_data=&state;
    auto *ctx=llama_init_from_model(model,cp);
    check(ctx,"No context");
    auto *batch=llama_batch_ext_init(ctx);
    auto *adapter=llama_adapter_lora_init(model,argv[2]);
    float scale=1;
    check(batch && adapter && llama_set_adapters_lora(ctx,&adapter,1,&scale)==0,"No adapter");
    int size;
    check(bool(std::cin>>size) && size>0 && size<=1600,"Bad batch");
    int controls=0;
    for(int j=0;j<size;++j) {
        int n;
        check(bool(std::cin>>n) && n>4 && n+budget<512,"Bad input");
        llama_memory_clear(llama_get_memory(ctx),true);
        llama_batch_ext_clear(batch);
        Tokens prompt;
        for(int i=0;i<n;++i) {
            int token;
            check(bool(std::cin>>token) && token>=0 && token<count,"Token out of range");
            prompt.push_back(token);
            append(batch,token,i,i==n-1);
        }
        state.active=true; state.seen=0;
        int base=greedy(ctx,batch);
        check(state.seen==2,"No hidden state");
        state.active=false;
        int m=middle.choose(state.hidden[0],base), f=final.choose(state.hidden[1],base);
        auto original=complete(ctx,batch,n,base);
        Tokens alternate;
        if(m!=base || f!=base) {
            check(llama_memory_seq_rm(llama_get_memory(ctx),0,n,-1),"Prefix restore failed");
            alternate=complete(ctx,batch,n,base==yes?no:yes);
            if(controls<24) {
                llama_memory_clear(llama_get_memory(ctx),true);
                llama_batch_ext_clear(batch);
                for(int i=0;i<n;++i) append(batch,prompt[i],i,i==n-1);
                state.active=true; state.seen=0;
                check(greedy(ctx,batch)==base && state.seen==2,"Changed fresh prompt");
                state.active=false;
                check(complete(ctx,batch,n,alternate.front())==alternate,"Changed alternate branch");
                ++controls;
            }
        }
        write(raw,vocab,original);
        write(raw,vocab,m==base?original:alternate);
        write(raw,vocab,f==base?original:alternate);
        if(j==0 || (j+1)%24==0) std::cout<<"Generated "<<j+1<<std::endl;
    }
    std::cout<<"Alternate controls "<<controls<<std::endl;
    std::string extra;
    raw.close();
    check(!(std::cin>>extra) && bool(raw),"Trailing data");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
