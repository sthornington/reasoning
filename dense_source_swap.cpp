// Intervene on the hidden channels removed by the physical width cut.
// Changing only the gate rows also removes their contributions to down LoRA.
#include "llama.h"
#include "llama-model.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int depth=26, blocks=33, width=256, vocab=131072, stride=1320;
constexpr int bytes=blocks*width*stride, all=(1<<depth)-1;
using Buffer=std::vector<uint8_t>;
using Logits=std::vector<float>;
void check(bool ok,const char *msg) { if(!ok) throw std::runtime_error(msg); }

struct Gate {
    ggml_tensor *t=nullptr;
    Buffer full, cut;
    void init(llama_model *model,int layer) {
        const auto key="blk."+std::to_string(layer)+".ffn_gate.weight";
        t=const_cast<ggml_tensor *>(model->get_tensor(key.c_str()));
        check(t && t->type==GGML_TYPE_Q3_K && t->ne[0]==3072 && t->ne[1]==blocks*width &&
              t->nb[1]==stride && ggml_nbytes(t)==bytes && ggml_is_contiguous(t) &&
              t->buffer && !ggml_backend_buffer_is_host(t->buffer),"Not a private GPU gate");
        full.resize(bytes);
        ggml_backend_tensor_get(t,full.data(),0,bytes);
        cut=full;
        int prev=-1;
        for(int j=0;j<10;j++) {
            int b;
            check(bool(std::cin>>b) && b>prev && b<blocks,"Misplaced channel block");
            prev=b;
            // A zero Q3_K block has zero scale. This yields zero gate activations.
            std::fill_n(cut.begin()+b*width*stride,width*stride,uint8_t(0));
        }
        check(cut!=full,"Empty intervention");
    }
    void set(bool narrow,Buffer &tmp,bool write=true) const {
        const auto &data=narrow?cut:full;
        if(write) ggml_backend_tensor_set(t,data.data(),0,bytes);
        ggml_backend_tensor_get(t,tmp.data(),0,bytes);
        check(tmp==data,"Gate byte verification failed");
    }
};
void emit(const float *x) {
    int best=int(std::max_element(x,x+vocab)-x);
    double norm=0;
    for(int j=0;j<vocab;j++) norm+=std::exp(double(x[j])-x[best]);
    check(std::isfinite(norm) && norm>=1,"Nonfinite scores");
    std::cout<<' '<<best;
    // FACT, WEB, YES, NO. No solution or action targets are passed in.
    for(int token:{19267,1488,57445,14089})
        std::cout<<' '<<std::log(norm)+(double(x[best])-x[token]);
}
}

int main(int argc,char **argv) try {
    if(argc==1) {std::cout<<"Ready\n";return 0;}
    check(argc==3,"Expected model and adapter");
    int edit,n,runs;
    check(bool(std::cin>>edit>>n>>runs) && (edit==0||edit==1) && n>0 && n<=256 &&
          runs>=2 && runs<=64 && (edit||runs==2),"Bad dimensions");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;
    mp.use_extra_bufts=false;
    auto *model=llama_model_load_from_file(argv[1],mp);
    check(model && llama_model_n_layer(model)==depth &&
          llama_vocab_n_tokens(llama_model_get_vocab(model))==vocab,"Model mismatch");
    auto cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=cp.n_ubatch=512;
    cp.n_seq_max=1;
    cp.n_threads=cp.n_threads_batch=4;
    auto *ctx=llama_init_from_model(model,cp);
    check(ctx,"Missing context");
    auto *batch=llama_batch_ext_init(ctx);
    auto *adapter=llama_adapter_lora_init(model,argv[2]);
    float scale=1.f;
    check(batch && adapter && llama_set_adapters_lora(ctx,&adapter,1,&scale)==0,
          "Inactive adapter");
    std::array<Gate,depth> gates;
    if(edit) for(int i=0;i<depth;i++) gates[i].init(model,i);
    std::vector<std::vector<int>> inputs(n);
    for(auto &p:inputs) {
        int len;
        check(bool(std::cin>>len) && len>8 && len<=512,"Bad prompt length");
        p.resize(len);
        for(auto &x:p) check(bool(std::cin>>x) && x>=0 && x<vocab,"Bad input");
        check(p[0]==1 && p[len-4]==34 && p[len-3]==35 && p[len-2]==6566 &&
              p.back()==1058,"Not a direct decision");
    }
    std::vector<int> masks(runs);
    for(auto &k:masks)
        check(bool(std::cin>>k) && k>=0 && k<=all && (edit || !k),"Bad edit");
    std::string extra;
    check(!masks.front() && !masks.back() && !(std::cin>>extra),"Missing rollback");
    std::vector<Logits> original(n);
    Buffer tmp(bytes);
    int active=0;
    std::cout<<std::setprecision(14);
    for(int k=0;k<runs;k++) {
        int next=masks[k];
        llama_synchronize(ctx);
        for(int j=0;j<depth;j++)
            if((active^next)&(1<<j)) gates[j].set(next&(1<<j),tmp);
        active=next;
        std::cout<<next;
        for(int h=0;h<n;h++) {
            int i=k+1==runs?n-1-h:h;
            const auto &p=inputs[i];
            llama_memory_clear(llama_get_memory(ctx),true);
            llama_batch_ext_clear(batch);
            for(int j=0;j<int(p.size());j++) {
                auto ix=llama_batch_ext_add_token(batch,0,p[j]);
                llama_pos pos=j;
                check(ix>=0 && llama_batch_ext_set_pos(batch,ix,&pos) &&
                      llama_batch_ext_set_output_logits(batch,ix,j+1==int(p.size())),"Bad batch");
            }
            check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Decode failed");
            auto *x=llama_get_logits_ith(ctx,-1);
            check(x,"No logits");
            if(!k) original[i].assign(x,x+vocab);
            else if(!active) check(std::equal(x,x+vocab,original[i].begin()),"Unstable logits");
            emit(x);
        }
        std::cout<<std::endl;
        std::cerr<<"Verified intervention "<<k+1<<"/"<<runs<<"\n";
    }
    llama_synchronize(ctx);
    if(edit) for(const auto &gate:gates) gate.set(false,tmp,false);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::cout<<"VERIFIED\n";
    return 0;
} catch(const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
