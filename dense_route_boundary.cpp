// Keep full activations in process. Write scalar displacements and first decisions only.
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
namespace {
using V=std::vector<float>;
constexpr int vocab=131072;
enum Arm {Joint, Search, Rest, Last, All, Fit, Center, Shuffle, Reset, Count};
constexpr std::array<int,Count> weights={0,1,0,0,0,2,3,4,0};
void check(bool condition,const char *why) {
    if(!condition) throw std::runtime_error(why);
}
double dist(const V &x,const V &y,size_t begin,size_t end) {
    check(begin<=end && end<=x.size() && x.size()==y.size(),"Wrong interval");
    double total=0;
    for(size_t k=begin;k<end;k++) {
        double difference=double(x[k])-y[k];
        total+=difference*difference;
    }
    check(std::isfinite(total),"Invalid distance");
    return total;
}
struct State {
    int dim=0,n=0,arm=0,seen=0;
    V pre,base,donor,now,norm;
    std::array<int,4> positions;
};
bool callback(ggml_tensor *t,bool ask,void *user) {
    auto &s=*static_cast<State *>(user);
    const char *names[]={"ffn_inp-2","l_out-2","result_norm"};
    bool match=s.seen<3 && !std::strcmp(t->name,names[s.seen]);
    if(ask) return match;
    size_t count=size_t(s.dim)*(s.seen==2?1:s.n);
    check(match && t->type==GGML_TYPE_F32 && t->ne[0]==s.dim &&
          size_t(ggml_nelements(t))==count && ggml_is_contiguous(t),"Wrong native boundary");
    auto &x=s.seen==2?s.norm:s.now;
    x.resize(count);
    ggml_backend_tensor_get(t,x.data(),0,count*sizeof(float));
    if(s.seen==0) {
        if(s.arm==Joint) s.pre=x;
        else check(x==s.pre,"Layer input changed");
    } else if(s.seen==1) {
        if(s.arm==Joint) s.base=x;
        if(s.arm==Search) s.donor=x;
        if(s.arm==Rest || s.arm==Last || s.arm==All) {
            check(x==s.base,"Recipient changed before exchange");
            size_t offset=s.arm==All?0:s.arm==Rest?size_t(s.dim):count-s.dim;
            std::copy(s.donor.begin()+offset,s.donor.end(),x.begin()+offset);
            ggml_backend_tensor_set(t,x.data()+offset,offset*sizeof(float),(count-offset)*sizeof(float));
        }
        if(s.arm==Reset) check(x==s.base,"Changed rollback layer");
    }
    ++s.seen;
    return true;
}
struct Reply { V norm, logits; };
std::array<double,4> local(const State &s,const V &anchor) {
    size_t d=s.dim,end=s.now.size();
    double first=dist(s.now,anchor,0,d),last=dist(s.now,anchor,end-d,end);
    double sampled=.5*last;
    for(int i:s.positions) sampled+=.125*dist(s.now,anchor,i*d,(i+1)*d);
    return {first,last,sampled,dist(s.now,anchor,d,end)/(s.n-1)};
}
void sample(State &s,llama_context *ctx,llama_batch_ext *batch,
            std::array<llama_adapter_lora *,5> &adapters,std::ofstream &raw) {
    int size;
    check(bool(std::cin>>size) && size>10 && size<=516,"Bad history");
    s.n=size-4;
    llama_batch_ext_clear(batch);
    for(int pos=0;pos<s.n;pos++) {
        int token;
        check(bool(std::cin>>token) && token>=0 && token<vocab,"Bad token");
        int i=llama_batch_ext_add_token(batch,0,token);
        llama_pos p=pos;
        check(i>=0 && llama_batch_ext_set_pos(batch,i,&p) &&
              llama_batch_ext_set_output_logits(batch,i,pos+1==s.n),"Bad batch");
    }
    int last=0;
    for(auto &idx:s.positions) {
        check(bool(std::cin>>idx) && idx>last && idx<s.n-1,"Bad sample");
        last=idx;
    }
    std::array<Reply,Count> result;
    std::array<std::array<double,4>,Count> left,right;
    for(int arm=0;arm<Count;arm++){
        auto *a=adapters[weights[arm]];
        float scale=1;
        if(!arm || weights[arm]!=weights[arm-1])
            check(llama_set_adapters_lora(ctx,&a,1,&scale)==0,"Invalid adapter");
        llama_memory_clear(llama_get_memory(ctx),true);
        s.arm=arm;
        s.seen=0;
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0 && s.seen==3,"Missing capture");
        auto *p=llama_get_logits_ith(ctx,-1);
        check(p,"Missing scores");
        auto &z=result[arm];
        z.logits.assign(p,p+vocab);
        z.norm=s.norm;
        if(arm==All || arm==Reset) {
            auto &target=result[arm==All?Search:Joint];
            check(z.norm==target.norm && z.logits==target.logits,"Failed full exchange or rollback");
        }
        left[arm]=local(s,s.base);
        if(arm!=Joint) right[arm]=local(s,s.donor);
    }
    right[Joint]=left[Search];
    for(int i=0;i<Count;i++) for(auto &values:{left[i],right[i]})
        raw.write(reinterpret_cast<const char *>(values.data()),sizeof(values));
    for(auto &z:result) {
        std::array<double,4> values;
        int k=0;
        for(int arm:{Joint,Rest}) {
            values[k++]=dist(z.norm,result[arm].norm,0,s.dim);
            values[k++]=dist(z.logits,result[arm].logits,0,vocab);
        }
        auto best=std::max_element(z.logits.begin(),z.logits.end());
        int32_t winner=int32_t(best-z.logits.begin());
        raw.write(reinterpret_cast<const char *>(values.data()),sizeof(values));
        raw.write(reinterpret_cast<const char *>(&winner),sizeof(winner));
    }
    check(bool(raw),"Incomplete measurement");
}
}
int main(int argc,char **argv) try {
    check(argc==9,"Expected model, Joint, output, threads and four test adapters");
    llama_backend_init();
    check(llama_supports_gpu_offload(),"No GPU support");
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.use_extra_bufts=false;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    auto *model=llama_model_load_from_file(argv[1],mp);
    check(model && llama_model_n_layer(model)==26 && llama_vocab_n_tokens(llama_model_get_vocab(model))==vocab,"Changed base");
    State state;
    int count;
    check(bool(std::cin>>state.dim>>count) && state.dim==llama_model_n_embd(model) &&
        count>0 && count<=1536,"Incorrect plan");
    auto cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=cp.n_ubatch=512;
    cp.n_seq_max=1;
    cp.n_threads=cp.n_threads_batch=std::stoi(argv[4]);
    cp.cb_eval=callback;
    cp.cb_eval_user_data=&state;
    auto *ctx=llama_init_from_model(model,cp);
    check(ctx,"Missing context");
    auto *batch=llama_batch_ext_init(ctx);
    check(batch,"Missing batch");
    std::array<llama_adapter_lora *,5> adapters;
    for(int i=0;i<5;i++) {
        adapters[i]=llama_adapter_lora_init(model,argv[i==0?2:i+4]);
        check(adapters[i]!=nullptr,"Missing adapter");
    }
    std::ofstream raw(argv[3],std::ios::binary|std::ios::trunc);
    for(int i=0;i<count;i++) {
        sample(state,ctx,batch,adapters,raw);
        if((i+1)%24==0) std::cout<<"Verified "<<i+1<<" histories"<<std::endl;
    }
    std::string extra;
    raw.close();
    check(bool(raw) && !(std::cin>>extra),"Extra input or incomplete write");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch(const std::exception &e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
