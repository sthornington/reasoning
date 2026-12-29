// Locate losses before and at the last prompt position. Neither answers nor
// teacher decisions enter this decoder. The larger student is a diagnostic donor.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <string>

using Floats = std::vector<float>;
constexpr int Hidden=3072, Vocab=131072;

static void require(bool ok, const char * msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Tap {
    const char * name;
    int n=0;
    bool seen=false;
    Floats state;
    const Floats * write=nullptr;
};

static bool hook(ggml_tensor * t, bool ask, void * opaque) {
    auto & v=*static_cast<Tap *>(opaque);
    bool target=!std::strcmp(t->name,v.name);
    if(ask) return target;
    require(target && !v.seen && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t)
            && t->ne[0]==Hidden && t->ne[1]==v.n && ggml_nelements(t)==Hidden*v.n,
            "Unexpected residual layout");
    v.seen=true;
    if(v.write) {
        require(v.write->size()==size_t(Hidden*v.n),"Bad substitution");
        ggml_backend_tensor_set(t,v.write->data(),0,v.write->size()*sizeof(float));
    } else {
        v.state.resize(Hidden*v.n);
        ggml_backend_tensor_get(t,v.state.data(),0,v.state.size()*sizeof(float));
        for(float x:v.state) require(std::isfinite(x),"Bad residual");
    }
    return true;
}

struct Network {
    Tap tap{};
    llama_model * model;
    llama_context * ctx;
    llama_batch_ext * batch;
    Network(const char * path, bool parent, bool cpu) {
        tap.name=parent ? "l_out-15" : "l_out-5";
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=cpu ? 0 : 99;
        mp.load_mode=cpu ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
        if(cpu) mp.use_extra_bufts=false;
        model=llama_model_load_from_file(path,mp);
        require(model && llama_model_n_params(model)==(parent ? 2386197504ULL : 1623297024ULL)
            && llama_model_n_layer(model)==(parent ? 26 : 16)
            && llama_vocab_n_tokens(llama_model_get_vocab(model))==Vocab,"Unexpected file");
        auto cp=llama_context_default_params();
        cp.n_ctx=cp.n_ubatch=cp.n_batch=512;
        cp.n_seq_max=1;
        cp.n_threads=cp.n_threads_batch=4;
        if(cpu) cp.offload_kqv=cp.op_offload=false;
        cp.cb_eval=hook;
        cp.cb_eval_user_data=&tap;
        ctx=llama_init_from_model(model,cp);
        require(ctx,"Missing context");
        batch=llama_batch_ext_init(ctx);
        require(batch,"Missing batch");
    }
    ~Network() {
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
    }
    Floats forward(const std::vector<int> & seq,const Floats * patch=nullptr) {
        llama_batch_ext_clear(batch);
        tap.n=int(seq.size());
        tap.seen=false;
        tap.write=patch;
        for(int j=0;j<tap.n;++j) {
            int idx=llama_batch_ext_add_token(batch,0,seq[j]);
            llama_pos pos=j;
            require(idx>=0 && llama_batch_ext_set_pos(batch,idx,&pos)
                    && llama_batch_ext_set_output_logits(batch,idx,j==tap.n-1),"Invalid prompt");
        }
        llama_memory_clear(llama_get_memory(ctx),true);
        require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0 && tap.seen,"Missing callback");
        auto * a=llama_get_logits_ith(ctx,-1);
        require(a,"Missing prediction");
        Floats logits(a,a+Vocab);
        for(float x:logits) require(std::isfinite(x),"Bad logits");
        return logits;
    }
};

static int top(const Floats & v) {
    return int(std::max_element(v.begin(),v.end())-v.begin());
}

static double normalizer(const Floats & x) {
    double high=x[top(x)], total=0;
    for(float v:x) total+=std::exp(double(v)-high);
    return high+std::log(total);
}

static void emit(const char * name,const Floats & x,const Floats & y) {
    double logZ=normalizer(x), kl=normalizer(y)-logZ;
    for(size_t i=0;i<x.size();++i)
        kl+=std::exp(double(x[i])-logZ)*(double(x[i])-y[i]);
    require(std::isfinite(kl) && kl>=-1.e-9,"Invalid divergence");
    std::cout<<name<<' '<<top(y)<<' '<<std::max(0.,kl)<<'\n';
}

struct Example {
    std::vector<int> seq;
    Floats orig,small,source,current;
};

static void run(Network & parent,Network & child) {
    int groups;
    require(bool(std::cin>>groups) && groups>0 && groups<=256,"Bad group count");
    std::cout<<std::setprecision(10);
    for(int g=0;g<groups;++g) {
        int n;
        require(bool(std::cin>>n) && (n==1 || n==2),"Bad group");
        std::vector<Example> rows(n);
        for(auto & ex:rows) {
            int len;
            require(bool(std::cin>>len) && len>1 && len<=512,"Bad length");
            ex.seq.resize(len);
            for(auto & id:ex.seq) require(bool(std::cin>>id) && id>=0 && id<Vocab,"Bad token");
            ex.orig=parent.forward(ex.seq);
            ex.source=parent.tap.state;
            ex.small=child.forward(ex.seq);
            ex.current=child.tap.state;
        }
        if(n==2) require(rows[0].seq.size()==rows[1].seq.size() && rows[0].seq!=rows[1].seq,"Unmatched pair");
        for(int j=0;j<n;++j) {
            auto & ex=rows[j];
            const auto & a=ex.current;
            const auto & b=ex.source;
            size_t end=a.size()-Hidden;
            auto show=[&](const char * key,const Floats & patch) {
                auto x=child.forward(ex.seq,&patch);
                emit(key,ex.orig,x);
                return x;
            };
            emit("source",ex.orig,ex.orig);
            emit("native",ex.orig,ex.small);
            auto last=a, prefix=b;
            std::copy(b.begin()+end,b.end(),last.begin()+end);
            std::copy(a.begin()+end,a.end(),prefix.begin()+end);
            show("last",last);
            show("prefix",prefix);
            if(n==2) {
                auto mean=a,contrast=a,other=a;
                auto & twin=rows[1-j];
                for(size_t i=end;i<b.size();++i) {
                    double delta=double(b[i])-a[i];
                    double linked=double(twin.source[i])-twin.current[i];
                    mean[i]+=0.5*(delta+linked);
                    contrast[i]+=0.5*(delta-linked);
                    other[i]=twin.source[i];
                }
                show("mean",mean);
                show("contrast",contrast);
                show("other",other);
            }
            auto full=show("full",b);
            require(top(full)==top(ex.orig),"Full replay diverged");
            require(child.forward(ex.seq,&a)==ex.small,"Self substitution diverged");
            require(child.forward(ex.seq)==ex.small && child.tap.state==a,"Failed rollback");
            std::cout<<"RESTORED\n";
        }
        if(g%6==5) std::cerr<<"Verified groups "<<g+1<<"/"<<groups<<std::endl;
    }
    std::string extra;
    require(!(std::cin>>extra),"Trailing input");
}

int main(int argc,char ** argv) try {
    require(argc==4 && (!std::strcmp(argv[3],"cpu") || !std::strcmp(argv[3],"gpu")),"Expected two models and device");
    bool cpu=!std::strcmp(argv[3],"cpu");
    llama_backend_init();
    {
        Network parent(argv[1],true,cpu);
        Network child(argv[2],false,cpu);
        run(parent,child);
    }
    llama_backend_free();
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
