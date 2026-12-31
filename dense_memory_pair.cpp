// Intervene on the live difference between two independent sequence states.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

constexpr int L=26, D=1024, V=131072;
using Vec=std::vector<float>;
using Bank=std::array<Vec,L*2>;
using Pair=std::array<std::vector<int>,2>;
using Scores=std::array<Vec,2>;
static void check(bool b,const char* message){
    if(!b) throw std::runtime_error(message);
}
struct State {
    int n=0, start=0, mode=0, sign=1;
    Bank *save=nullptr;
    const Bank *src=nullptr;
    std::array<bool,L*2> seen{};
    double error=0;
};

static bool hook(ggml_tensor *t,bool ask,void *raw){
    auto &s=*static_cast<State*>(raw);
    int layer=-1;
    int k=std::sscanf(t->name,"Kcur-%d",&layer)==1 ? 0 :
        std::sscanf(t->name,"Vcur-%d",&layer)==1 ? 1 : -1;
    // The runtime also visits aliases named e.g. "Kcur-0 (view)".
    if(ask) return k>=0 && t->ne[0]==D && t->op==GGML_OP_MUL_MAT;
    if(!(k>=0 && layer>=0 && layer<L && t->op==GGML_OP_MUL_MAT &&
          t->ne[0]==D && t->ne[1]==2*s.n && ggml_nelements(t)==2*s.n*D &&
          ggml_is_contiguous(t) && t->type==GGML_TYPE_F32)){
        throw std::runtime_error(std::string("Wrong projection ")+t->name+" "+ggml_op_name(t->op)+
             " "+ggml_type_name(t->type)+" "+std::to_string(t->ne[0])+" x "+std::to_string(t->ne[1])+
             " x "+std::to_string(t->ne[2])+" x "+std::to_string(t->ne[3])+
             " contiguous "+std::to_string(ggml_is_contiguous(t))+" expected tokens "+std::to_string(2*s.n));
    }
    int id=2*layer+k;
    check(!s.seen[id],"Repeated pre-rotation node");
    s.seen[id]=true;
    if(!s.save && !(s.mode&(1<<k))) return true;
    int m=(s.n-s.start)*D;
    Vec a(m),b(m);
    auto get=[&](Vec &v,int j){
        ggml_backend_tensor_get(t,v.data(),(j*s.n+s.start)*D*sizeof(float),m*sizeof(float));
    };
    get(a,0);
    get(b,1);
    if(s.save){
        auto &ref=(*s.save)[id];
        ref.resize(m);
        for(int j=0;j<m;++j){
            ref[j]=a[j]-b[j];
            check(std::isfinite(ref[j]),"Invalid reference");
        }
    }
    if(!(s.mode&(1<<k))) return true;
    check(s.src && int((*s.src)[id].size())==m,"Unaligned perturbation");
    const auto &ref=(*s.src)[id];
    if(layer==0){
        for(int j=0;j<m;++j) check(a[j]-b[j]==ref[j],"Layer zero changed");
        return true;
    }
    for(int j=0;j<m;++j){
        float orig=a[j]-b[j];
        double target=s.sign*double(ref[j]);
        double mid=double(a[j])+b[j];
        double change=(target-orig)*.5;
        a[j]=float(double(a[j])+change);
        b[j]=float(double(b[j])-change);
        double err=std::max(std::abs(double(a[j])+b[j]-mid),std::abs(double(a[j])-b[j]-target));
        err/=1+std::abs(double(a[j]))+std::abs(double(b[j]))+std::abs(orig);
        check(std::isfinite(err) && err<1.e-6,"Midpoint error");
        s.error=std::max(s.error,err);
    }
    for(int j=0;j<2;++j)
        ggml_backend_tensor_set(t,j?b.data():a.data(),(j*s.n+s.start)*D*sizeof(float),m*sizeof(float));
    return true;
}

struct Model {
    State s;
    llama_model *model;
    llama_context *ctx;
    llama_batch_ext *batch;
    Model(const char *path,const char *adapter,uint64_t count) {
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=99;
        mp.load_mode=LLAMA_LOAD_MODE_NONE;
        model=llama_model_load_from_file(path,mp);
        check(model && llama_model_n_params(model)==count && llama_model_n_layer(model)==L &&
              llama_vocab_n_tokens(llama_model_get_vocab(model))==V,"Wrong weights");
        auto cp=llama_context_default_params();
        cp.n_ctx=1024;
        cp.n_batch=cp.n_ubatch=512;
        cp.n_seq_max=2;
        // Separate KV streams keep both sequences at the same cache offset.
        cp.kv_unified=false;
        cp.n_threads=cp.n_threads_batch=4;
        cp.cb_eval=hook;
        cp.cb_eval_user_data=&s;
        ctx=llama_init_from_model(model,cp);
        check(ctx,"Missing context");
        batch=llama_batch_ext_init(ctx);
        auto *ad=llama_adapter_lora_init(model,adapter);
        float scale=1;
        check(batch && ad && !llama_set_adapters_lora(ctx,&ad,1,&scale),"Adapter inactive");
    }
    ~Model(){
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
    }
    Scores run(const Pair &p,int start,Bank *save=nullptr,const Bank *src=nullptr,int mode=0,int sign=1){
        s.n=int(p[0].size()); s.start=start; s.mode=mode; s.sign=sign;
        s.src=src; s.save=save; s.seen.fill(false);
        check(p[0].size()==p[1].size() && s.n*2<=512 && start>0 && start<s.n-1,"Invalid prompt");
        llama_batch_ext_clear(batch);
        llama_memory_clear(llama_get_memory(ctx),true);
        for(int j=0;j<2;j++) for(int i=0;i<s.n;i++) {
            int tok=p[j][i];
            check(tok>=0 && tok<V && ((p[0][i]!=p[1][i])==(i==start)),"Wrong paired input");
            int idx=llama_batch_ext_add_token(batch,j,tok);
            llama_pos pos=i;
            check(idx==j*s.n+i && llama_batch_ext_set_pos(batch,idx,&pos) &&
                llama_batch_ext_set_output_logits(batch,idx,i==s.n-1),"Batch setup");
        }
        check(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch),"Paired inference failed");
        for(int j=0;j<L*2;++j) if(!s.seen[j]) throw std::runtime_error("Missing node "+std::to_string(j));
        Scores out;
        for(int j=0;j<2;j++){
            auto *x=llama_get_logits_ith(ctx,j-2);
            check(x,"Missing logits");
            out[j].assign(x,x+V);
            for(float f:out[j]) check(std::isfinite(f),"Bad logits");
        }
        return out;
    }
};

static void show(const Scores &x){
    for(const auto &v:x) std::cout<<std::max_element(v.begin(),v.end())-v.begin()
        <<" "<<v[57445]<<" "<<v[14089]<<" ";
}

int main(int argc,char **argv) try {
    int n;
    uint64_t donor,receiver;
    check(argc==5 && bool(std::cin>>n>>donor>>receiver) && n>0 && n<=192,"Invalid request");
    llama_backend_init();
    {
        Model wide(argv[1],argv[2],donor), small(argv[3],argv[4],receiver);
        std::cout<<std::setprecision(10);
        for(int i=0;i<n;i++){
            small.s.error=0; // Report the bound for this pair across both batch orders.
            int size,pos;
            check(bool(std::cin>>size>>pos) && size>8 && size<=256,"Length");
            Pair p,q;
            for(auto *set:{&p,&q}) for(auto &seq:*set){
                seq.resize(size);
                for(auto &tok:seq) check(bool(std::cin>>tok),"Short sequence");
            }
            for(int swapped=0;swapped<2;swapped++){
                Bank w,b,wrong;
                auto truth=wide.run(p,pos,&w);
                wide.run(q,pos,&wrong);
                auto base=small.run(p,pos,&b);
                auto write_scores=[&](Scores x){
                    if(swapped) std::swap(x[0],x[1]);
                    show(x);
                };
                // Prior to the first width cut the aligned projections must agree.
                check(w[0]==b[0] && w[1]==b[1],"First layer projections do not agree");
                wrong[0]=b[0]; wrong[1]=b[1]; // Layer zero is never modified.
                check(base==small.run(p,pos,nullptr,&b,3),"Self patch changed scores");
                write_scores(truth); write_scores(base);
                for(int mode:{1,2,3}) write_scores(small.run(p,pos,nullptr,&w,mode));
                write_scores(small.run(p,pos,nullptr,&w,3,-1));
                write_scores(small.run(p,pos,nullptr,&wrong,3));
                auto recovered=small.run(p,pos);
                auto foil=p;
                int &token=foil[1][pos];
                check(token>=1048 && token<1058,"Missing month digit");
                do { token=1048+(token-1048+1)%10; } while(token==foil[0][pos]);
                check(base[0]==small.run(foil,pos)[0],"Second sequence leaked into first");
                check(base==recovered,"Failed recovery");
                std::swap(p[0],p[1]);
                std::swap(q[0],q[1]);
            }
            std::cout<<small.s.error<<std::endl;
        }
        std::string remaining;
        check(!(std::cin>>remaining),"Trailing request");
    }
    llama_backend_free();
    return 0;
} catch(const std::exception &e){
    std::cerr<<e.what()<<"\n";
    return 1;
}
