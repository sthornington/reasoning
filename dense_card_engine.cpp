// One resident GGUF, one adapter and a reversible change to 40 gate blocks.
// The caller identifies the stage before presenting the first prompt in a batch.
#include "llama.h"
#include "llama-model.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int lanes=12, vocab_size=131072, capacity=1536, limit=24;
constexpr int block_bytes=256*1320;
using Tokens=std::vector<llama_token>;
using Bytes=std::vector<uint8_t>;

void require(bool ok,const char *error) {
    if(!ok) throw std::runtime_error(error);
}

int number() {
    int i;
    require(bool(std::cin>>i),"Missing number");
    return i;
}

struct Block {
    ggml_tensor *t;
    int mode,offset;
    Bytes saved;
};

struct Switch {
    std::vector<Block> blocks;
    Bytes scratch,zeros;
    int current=0;
    void init(llama_model *model) {
        int count=number();
        require(count==0 || count==4,"Unexpected layer count");
        if(!count) return;
        zeros.resize(block_bytes);
        scratch.resize(block_bytes);
        std::set<int> seen;
        for(int j=0;j<4;j++) {
            int layer=number();
            require(layer>=0 && layer<26 && seen.insert(layer).second,"Repeated gate");
            auto name="blk."+std::to_string(layer)+".ffn_gate.weight";
            auto *t=const_cast<ggml_tensor *>(model->get_tensor(name.c_str()));
            require(t && t->type==GGML_TYPE_Q3_K && t->ne[0]==3072 && t->ne[1]==8448 &&
                    t->nb[1]==1320 && ggml_is_contiguous(t) && ggml_nbytes(t)==33*block_bytes &&
                    t->buffer && !ggml_backend_buffer_is_host(t->buffer),"Wrong device block");
            int last=-1;
            for(int h=0;h<10;h++) {
                int ix=number();
                require(last<ix && ix<33,"Invalid block index");
                last=ix;
                Block part{t,1+j/2,ix*block_bytes,Bytes(block_bytes)};
                ggml_backend_tensor_get(t,part.saved.data(),part.offset,block_bytes);
                require(part.saved!=zeros,"Empty gate");
                blocks.push_back(std::move(part));
            }
        }
    }
    size_t host_bytes() const {
        return scratch.size()+zeros.size()+blocks.size()*block_bytes;
    }
    void set(llama_context *ctx,int target) {
        require(target>=0 && target<=2 && (!target || blocks.size()==40),"Unknown stage");
        llama_synchronize(ctx);
        for(const auto &part:blocks) {
            bool off=target==part.mode;
            const auto &wanted=off ? zeros : part.saved;
            if((part.mode==current)!=off)
                ggml_backend_tensor_set(part.t,wanted.data(),part.offset,block_bytes);
            ggml_backend_tensor_get(part.t,scratch.data(),part.offset,block_bytes);
            require(wanted==scratch,"Gate verification failed");
        }
        current=target;
    }
};

Tokens input(const llama_vocab *vocab) {
    std::string hex,text;
    require(bool(std::cin>>hex) && !hex.empty() && hex.size()%2==0 && hex.size()<65536,
            "Bad prompt encoding");
    auto digit=[](char c) {
        if('0'<=c && c<='9') return c-'0';
        require('a'<=c && c<='f',"Bad hex digit");
        return c-'a'+10;
    };
    for(size_t k=0;k<hex.size();k+=2)
        text.push_back(char(digit(hex[k])*16+digit(hex[k+1])));
    Tokens ids(capacity);
    int n=llama_tokenize(vocab,text.data(),int(text.size()),ids.data(),capacity,false,true);
    require(n>8 && n+limit<capacity && ids[0]==1 && ids[1]==17 && ids[n-4]==34 &&
            ids[n-3]==35 && ids[n-2]==6566 && ids[n-1]==1058,"Bad template");
    ids.resize(n);
    return ids;
}

struct Runner {
    llama_context *ctx;
    llama_batch_ext *batch;
    const llama_vocab *vocab;
    void add(int lane,int pos,int id,bool output) {
        int i=llama_batch_ext_add_token(batch,lane,id);
        llama_pos p=pos;
        require(i>=0 && llama_batch_ext_set_pos(batch,i,&p)
                && llama_batch_ext_set_output_logits(batch,i,output),"Failed to add input");
    }
    void decode() {
        require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Decode failed");
    }
    int next(int i) {
        auto *x=llama_get_logits_ith(ctx,i);
        require(x,"No logits");
        auto *y=std::max_element(x,x+vocab_size);
        require(std::isfinite(*y),"No winner");
        return int(y-x);
    }
    void generate(int n) {
        require(n>0 && n<=lanes,"Invalid lane count");
        std::array<Tokens,lanes> prompts,replies;
        llama_memory_clear(llama_get_memory(ctx),true);
        for(int i=0;i<lanes;i++) {
            auto &p=prompts[i];
            p=i<n ? input(vocab) : prompts[0];
            llama_batch_ext_clear(batch);
            for(int j=0;j<int(p.size());j++) add(i,j,p[j],j+1==int(p.size()));
            decode();
            if(i<n) replies[i].push_back(next(-1));
        }
        for(int j=1;j<limit;j++) {
            if(std::all_of(replies.begin(),replies.begin()+n,[](const auto &v){return v.back()==2;})) break;
            llama_batch_ext_clear(batch);
            for(int i=0;i<lanes;i++)
                add(i,int(prompts[i].size())+j-1,i<n ? replies[i].back() : 2,true);
            decode();
            for(int i=0;i<n;i++)
                if(replies[i].back()!=2) replies[i].push_back(next(i-lanes));
        }
        for(int i=0;i<n;i++) {
            const auto &out=replies[i];
            bool done=out.back()==2;
            std::array<char,65536> buf;
            int len=done && out.size()>1 ? llama_detokenize(vocab,out.data(),int(out.size())-1,
                buf.data(),int(buf.size()),false,false):0;
            require(len>=0,"Failed to decode action");
            std::cout<<"ACTION "<<out.size()<<' '<<int(done)<<' ';
            if(!len) std::cout<<'-';
            const char *hex="0123456789abcdef";
            for(int k=0;k<len;k++) {
                unsigned char c=buf[k];
                std::cout<<hex[c>>4]<<hex[c&15];
            }
            std::cout<<'\n';
        }
        std::cout<<std::flush;
    }
};
}

int main(int argc,char **argv) try {
    if(argc==1) {std::cout<<"Ready\n";return 0;}
    require(argc==3,"Expected model and adapter");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;
    mp.use_extra_bufts=false;
    auto *model=llama_model_load_from_file(argv[1],mp);
    require(model && llama_model_n_layer(model)==26,"Wrong deployment");
    auto *vocab=llama_model_get_vocab(model);
    require(llama_vocab_n_tokens(vocab)==vocab_size && llama_vocab_eos(vocab)==2,"Vocabulary");
    auto cp=llama_context_default_params();
    cp.n_ctx=capacity*lanes;
    cp.n_seq_max=lanes;
    cp.n_batch=4096;
    cp.n_ubatch=512;
    cp.n_threads=cp.n_threads_batch=4;
    cp.kv_unified=false;
    auto *ctx=llama_init_from_model(model,cp);
    require(ctx && llama_n_ctx_seq(ctx)>=capacity,"Wrong context");
    auto *adapter=llama_adapter_lora_init(model,argv[2]);
    float scale=1;
    auto *batch=llama_batch_ext_init(ctx);
    require(batch && adapter && llama_set_adapters_lora(ctx,&adapter,1,&scale)==0,"Adapter missing");
    Runner runner{ctx,batch,vocab};
    Switch gates;
    gates.init(model);
    std::cout<<"READY "<<gates.host_bytes()<<std::endl;
    for(;;) {
        char cmd;
        require(bool(std::cin>>cmd),"Missing shutdown");
        if(cmd=='T') {
            const auto ids=input(vocab);
            std::cout<<"TOKENS";
            for(int x:ids) std::cout<<' '<<x;
            std::cout<<std::endl;
        } else if(cmd=='M') {
            int target=number();
            auto begin=std::chrono::steady_clock::now();
            gates.set(ctx,target);
            auto elapsed=std::chrono::steady_clock::now()-begin;
            std::cout<<"MODE "<<target<<' '<<std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()<<std::endl;
        } else if(cmd=='G') {
            runner.generate(number());
        } else {
            require(cmd=='S',"Unknown command");
            break;
        }
    }
    gates.set(ctx,0);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::cout<<"VERIFIED"<<std::endl;
    return 0;
} catch(const std::exception &e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
