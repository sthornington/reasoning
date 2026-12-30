// Compare the same forced work positions under controlled prompt grouping.
// Tokens, vocabulary identities, and complete logits never leave this process.
#include "llama.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
constexpr int lanes=12, count=24, steps=96, vocab=131072;
using Clock=std::chrono::steady_clock;
using Prompt=std::vector<llama_token>;
using Order=std::array<int,count>;

void check(bool ok,const char *message) {
    if (!ok) throw std::runtime_error(message);
}

struct Pick {
    int token = -1;
    float top = -INFINITY, next = -INFINITY;
    bool operator==(const Pick &p) const {
        return token==p.token && top==p.top && next==p.next;
    }
};

using Trace=std::array<std::array<Pick,steps>,count>;

Pick pick(const float *scores) {
    check(scores,"Missing output");
    Pick p;
    for(int i=0;i<vocab;i++) {
        float x=scores[i];
        if (!std::isfinite(x)) throw std::runtime_error("Nonfinite score");
        if (x>p.top) { p.next=p.top; p.top=x; p.token=i; }
        else if (x>p.next) p.next=x;
    }
    return p;
}

void append(llama_batch_ext *batch,int lane,int token,llama_pos pos,bool last) {
    int i=llama_batch_ext_add_token(batch,lane,token);
    check(i>=0 && llama_batch_ext_set_pos(batch,i,&pos)
          && llama_batch_ext_set_output_logits(batch,i,last),"Batch entry failed");
}

struct Run {
    llama_context *ctx;
    llama_batch_ext *batch;
    std::array<Prompt,count> prompts;
    std::array<int,count> lengths{};

    void process() {
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Decode failed");
    }

    void run(int id,const Order &order,bool solo,Trace &current,const Trace &original) {
        double prefill=0,decode=0;
        for (int start=0;start<count;start+=lanes) {
            llama_memory_clear(llama_get_memory(ctx),true);
            llama_synchronize(ctx);
            auto begin=Clock::now();
            int width=solo?1:lanes;
            for(int offset=0;offset<lanes;offset+=width) {
                llama_batch_ext_clear(batch);
                for(int i=offset;i<offset+width;i++) {
                    auto &p=prompts[order[start+i]];
                    for (int j=0;j<int(p.size());j++) append(batch,i,p[j],j,j+1==int(p.size()));
                }
                process();
                for(int i=0;i<width;i++)
                    current[order[start+offset+i]][0]=pick(llama_get_logits_ith(ctx,i-width));
            }
            auto middle=Clock::now();
            for(int t=1;t<steps;t++) {
                llama_batch_ext_clear(batch);
                for(int i=0;i<lanes;i++) {
                    int j=order[start+i];
                    int token=original[j][t-1].token;
                    if(!id && (token==35 || token==2)) lengths[j]=std::min(lengths[j],t);
                    if(t>lengths[j]) token=2;
                    check(token>=0 && token<vocab,"Missing history");
                    append(batch,i,token,int(prompts[j].size())+t-1,true);
                }
                process();
                for(int i=0;i<lanes;i++) {
                    int j=order[start+i];
                    if(t<lengths[j]) current[j][t]=pick(llama_get_logits_ith(ctx,i-lanes));
                }
            }
            llama_synchronize(ctx);
            auto end=Clock::now();
            prefill+=std::chrono::duration<double>(middle-begin).count();
            decode+=std::chrono::duration<double>(end-middle).count();
        }
        std::cout<<"RUN "<<id<<" "<<prefill<<" "<<decode<<std::endl;
    }
};

void compare(int a,int b,const std::array<Trace,6> &m,const std::array<int,count> &lengths) {
    for(int j=0;j<count;j++) {
        int changed=0,first=0,moved=0;
        double gap=-1,peak=0,first_delta=0;
        for(int i=0;i<lengths[j];i++) {
            auto &x=m[a][j][i]; auto &y=m[b][j][i];
            check(x.token>=0 && y.token>=0,"Missing comparison");
            double delta=std::abs(double(x.top)-y.top);
            if(i==0) first_delta=delta;
            peak=std::max(peak,delta);
            if(!(x==y)) moved++;
            if(x.token!=y.token) {
                changed++;
                if(!first) { first=i+1; gap=double(x.top)-x.next; }
            }
        }
        std::cout<<"PAIR "<<a<<" "<<b<<" "<<j<<" "<<lengths[j]<<" "<<changed<<" "<<first
                 <<" "<<moved<<" "<<gap<<" "<<peak<<" "<<first_delta<<"\n";
    }
}
} // namespace

int main(int argc,char **argv) try {
    check(argc==3,"Expected model and adapter");
    llama_backend_init();
    auto mp=llama_model_default_params();
    check(llama_supports_gpu_offload(),"GPU unavailable");
    mp.n_gpu_layers=99;
    auto *model=llama_model_load_from_file(argv[1],mp);
    check(model && llama_model_n_layer(model)==26 && llama_vocab_n_tokens(llama_model_get_vocab(model))==vocab,"Wrong model");
    auto cp=llama_context_default_params();
    cp.n_ctx=lanes*1536;
    cp.n_seq_max=lanes;
    cp.n_batch=4096;
    cp.n_ubatch=512;
    cp.n_threads=cp.n_threads_batch=4;
    cp.kv_unified=false;
    auto *ctx=llama_init_from_model(model,cp);
    check(ctx && llama_n_ctx_seq(ctx)>=1536,"Invalid context");
    auto *batch=llama_batch_ext_init(ctx);
    auto *adapter=llama_adapter_lora_init(model,argv[2]);
    float scale=1;
    check(batch && adapter && llama_set_adapters_lora(ctx,&adapter,1,&scale)==0,"Missing adapter");
    Run engine{ctx,batch,{},{}};
    engine.lengths.fill(steps);
    std::array<Order,3> orders{};
    for(int i=0;i<count;i++) {
        orders[0][i]=i;
        orders[1][i]=(i/lanes)*lanes+lanes-1-i%lanes;
        check(bool(std::cin>>orders[2][i]),"Missing order");
    }
    auto sorted=orders[2];
    std::sort(sorted.begin(),sorted.end());
    check(sorted==orders[0],"Not a permutation");
    for(auto &prompt:engine.prompts) {
        int n;
        check(bool(std::cin>>n) && n>=4 && n<=300,"Unexpected prompt size");
        prompt.resize(n);
        for(auto &x:prompt) check(bool(std::cin>>x) && x>=0 && x<vocab,"Invalid id");
        check(prompt.back()==34,"Missing work field");
    }
    std::string extra;
    check(!(std::cin>>extra),"Excess input");
    std::cout<<std::setprecision(12);
    std::array<Trace,6> table{};
    for(int id=0;id<6;id++) engine.run(id,orders[id%3],id>=3,table[id],table[0]);
    for(int id:{3,0}) {
        Trace replay{};
        engine.run(id+6,orders[0],id==3,replay,table[0]);
        check(replay==table[id],"Reopened scores changed");
    }
    for(int b=1;b<6;b++) compare(0,b,table,engine.lengths);
    for(int b:{4,5}) compare(3,b,table,engine.lengths);
    std::cout<<"VERIFIED"<<std::endl;
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch(const std::exception &e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
