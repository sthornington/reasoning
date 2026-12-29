// One local llama.cpp model. Only the private, GPU-resident final MLP is switched.
// Each invocation runs the same prompts with both static gains, each timing and rollback.
#include "llama.h"
#include "llama-model.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

using Tokens = std::vector<llama_token>;
using Clock = std::chrono::steady_clock;
constexpr int Width = 3072, Count = 24, MaxLen = 384, Budget = 24, Slots = 12;
constexpr int Stride = Width/256*144;
using Row = std::array<unsigned char, Stride>;

static void require(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}

struct Gain {
    llama_context * ctx;
    ggml_tensor * up;
    std::array<int, Count> ids;
    std::array<Row, Count> original, amplified;
    bool high = false;
    double seconds = 0;
    Gain(llama_model * model, llama_context * context) : ctx(context) {
        up = const_cast<ggml_tensor *>(model->get_tensor("blk.25.ffn_up.weight"));
        require(up && up->type == GGML_TYPE_Q4_K && up->ne[0] == Width && up->ne[1] == 6144
                && up->nb[1] == Stride && ggml_is_contiguous(up) && up->buffer
                && !ggml_backend_buffer_is_host(up->buffer), "Unexpected device or Q4 layout");
        for (int j=0; j<Count; ++j) {
            int i;
            require(bool(std::cin >> i) && i>=0 && i<6144 && (!j || i>ids[j-1]), "Bad row");
            ids[j]=i;
            ggml_backend_tensor_get(up, original[j].data(), size_t(i)*Stride, Stride);
            amplified[j]=original[j];
            for (int b=0;b<Stride;b+=144) for(int h:{0,2}) {
                ggml_fp16_t a;
                auto field = amplified[j].data()+b+h;
                std::memcpy(&a,field,sizeof a);
                float v = 2*ggml_fp16_to_fp32(a);
                a=ggml_fp32_to_fp16(v);
                require(std::isfinite(v) && ggml_fp16_to_fp32(a)==v,"Inexact multiplier");
                std::memcpy(field,&a,sizeof a);
            }
        }
    }
    void set(bool next) {
        if(next==high) return;
        auto start=Clock::now();
        llama_synchronize(ctx);
        const auto & rows=next ? amplified : original;
        for(int j=0;j<Count;++j) {
            ggml_backend_tensor_set(up,rows[j].data(),size_t(ids[j])*Stride,Stride);
        }
        high=next;
        seconds+=std::chrono::duration<double>(Clock::now()-start).count();
    }
    void verify() const {
        llama_synchronize(ctx);
        Row buf;
        for(int j=0;j<Count;++j) {
            ggml_backend_tensor_get(up,buf.data(),size_t(ids[j])*Stride,Stride);
            require(buf==(high ? amplified : original)[j],"Row readback failed");
        }
    }
};

static void append(llama_batch_ext * b, llama_token tok, int seq, int pos, bool output) {
    int idx=llama_batch_ext_add_token(b, seq, tok);
    llama_pos at=pos;
    require(idx>=0 && llama_batch_ext_set_pos(b,idx,&at) &&
            llama_batch_ext_set_output_logits(b,idx,output), "Batch entry failed");
}

static std::vector<Tokens> generate(Gain & gain, llama_batch_ext * batch, int vocab,
                                    const std::vector<Tokens> & prompts, int start,
                                    bool first, bool rest) {
    int n=std::min(Slots,int(prompts.size())-start);
    std::vector<Tokens> answers(n);
    llama_memory_clear(llama_get_memory(gain.ctx),true);
    for(int t=0;t<Budget;++t) {
        llama_batch_ext_clear(batch);
        std::vector<int> active;
        for(int i=0;i<n;++i) {
            auto & p=prompts[start+i];
            if(t && answers[i].back()==2) continue;
            active.push_back(i);
            if(!t) {
                for(int j=0;j<int(p.size());++j) append(batch,p[j],i,j,j+1==int(p.size()));
            } else {
                append(batch,answers[i].back(),i,int(p.size())+t-1,true);
            }
        }
        if(active.empty()) break;
        gain.set(t ? rest : first);
        require(llama_process(gain.ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Decode failed");
        for(int j=0;j<int(active.size());++j) {
            const float * logits=llama_get_logits_ith(gain.ctx,j-int(active.size()));
            require(logits,"Missing logits");
            auto best=std::max_element(logits,logits+vocab);
            require(std::isfinite(*best),"No finite maximum");
            answers[active[j]].push_back(llama_token(best-logits));
        }
    }
    return answers;
}

static void emit(const llama_vocab * vocab, const Tokens & tokens) {
    bool done=tokens.back()==2;
    std::array<char,8192> buf;
    int n=done ? llama_detokenize(vocab,tokens.data(),int(tokens.size())-1,buf.data(),
                                int(buf.size()),false,false) : 0;
    require(n>=0,"Detokenization overflow");
    std::cout<<tokens.size()<<' '<<tokens.front()<<' '<<done<<' ';
    const char * hex="0123456789abcdef";
    if(!n) std::cout<<'-';
    for(int i=0;i<n;++i) {
        unsigned char x=buf[i];
        std::cout<<hex[x>>4]<<hex[x&15];
    }
    std::cout<<'\n';
}

int main(int argc, char ** argv) try {
    require(argc==2,"Expected one model path");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;
    auto * model=llama_model_load_from_file(argv[1],mp);
    require(model && llama_model_n_params(model)==2692905984ULL,"Unexpected parameter count");
    const auto * vocab=llama_model_get_vocab(model);
    require(llama_vocab_eos(vocab)==2,"Unexpected stop token");
    int size=llama_vocab_n_tokens(vocab);
    auto cp=llama_context_default_params();
    cp.n_ctx=Slots*MaxLen;
    cp.n_batch=Slots*MaxLen;
    cp.n_ubatch=512;
    cp.n_seq_max=Slots;
    cp.n_threads=cp.n_threads_batch=4;
    auto * ctx=llama_init_from_model(model,cp);
    require(ctx,"Missing context");
    Gain gain(model,ctx);
    gain.set(true); gain.verify();
    gain.set(false); gain.verify();
    auto * batch=llama_batch_ext_init(ctx);
    require(batch,"Missing batch");
    int count;
    require(bool(std::cin>>count) && count>0 && count<=4096,"Bad count");
    std::vector<Tokens> prompts(count);
    for(auto & p:prompts) {
        int n;
        require(bool(std::cin>>n) && n>0 && n+Budget<=MaxLen,"Bad length");
        p.resize(n);
        for(auto & token:p) require(bool(std::cin>>token)&&token>=0&&token<size,"Bad token");
    }
    generate(gain,batch,size,prompts,0,false,false);
    std::vector<Tokens> baseline;
    for(int mode:{0,3,2,1,0}) {
        gain.seconds=0;
        auto begin=Clock::now();
        std::vector<Tokens> all;
        for(int i=0;i<count;i+=Slots) {
            auto out=generate(gain,batch,size,prompts,i,mode&2,mode&1);
            all.insert(all.end(),out.begin(),out.end());
        }
        llama_synchronize(ctx);
        double time=std::chrono::duration<double>(Clock::now()-begin).count();
        gain.verify();
        if(mode==0 && !baseline.empty()) require(all==baseline,"Rollback changed tokens");
        if(mode==0) baseline=all;
        std::cout<<"MODE "<<mode<<" "<<time<<" "<<gain.seconds<<" "<<sizeof(Gain)<<'\n';
        for(const auto & v:all) emit(vocab,v);
        std::cout.flush();
    }
    gain.set(false);
    gain.verify();
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
