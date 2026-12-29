// One loaded llama.cpp file, switching the same two Q6_K rows in both tied tables.
#define main timed_direct_main
#include "timed_rows.cpp"
#undef main

constexpr int RowBytes=2520, Context=1536;
using Patch=std::array<std::array<unsigned char,RowBytes>,2>;

struct Switch {
    llama_context * ctx;
    ggml_tensor * tensors[2];
    int ids[2]={19267,1488};
    Patch base, alternate;
    bool high=false;
    double seconds=0;
    void fetch(ggml_tensor * t, Patch & p) const {
        for(int i=0;i<2;++i) ggml_backend_tensor_get(t,p[i].data(),size_t(ids[i])*RowBytes,RowBytes);
    }
    void check() const {
        llama_synchronize(ctx);
        Patch actual;
        for(auto t:tensors) {
            fetch(t,actual);
            require(actual==(high ? alternate : base),"Tied row readback failed");
        }
    }
    Switch(llama_model * m,llama_context * c):ctx(c),tensors{m->tok_embd,m->output} {
        require(sizeof(Patch)==5040,"Unexpected padding");
        for(auto t:tensors) require(t && t->type==GGML_TYPE_Q6_K && ggml_is_contiguous(t)
            && t->ne[0]==3072 && t->ne[1]==131072 && t->nb[1]==RowBytes && t->buffer,
            "Wrong tied table");
        require(bool(std::cin.read(reinterpret_cast<char*>(&base),sizeof base))
                && bool(std::cin.read(reinterpret_cast<char*>(&alternate),sizeof alternate)),
                "Missing row payload");
        require(base[0]!=alternate[0] && base[1]!=alternate[1],"Empty edit");
        check();
    }
    void set(bool next) {
        auto start=Clock::now();
        check();
        if(high!=next) {
            const Patch & p=next ? alternate : base;
            for(auto t:tensors) for(int i=0;i<2;++i)
                ggml_backend_tensor_set(t,p[i].data(),size_t(ids[i])*RowBytes,RowBytes);
            high=next;
            check();
        }
        seconds+=std::chrono::duration<double>(Clock::now()-start).count();
    }
};

static Tokens tokenize(const llama_vocab * vocab) {
    int n;
    require(bool(std::cin>>n) && n>0 && n<65536 && std::cin.get()=='\n',"Missing prompt");
    std::string s(n,' ');
    require(bool(std::cin.read(s.data(),n)),"Short prompt");
    Tokens p(Context);
    int k=llama_tokenize(vocab,s.data(),n,p.data(),Context,false,true);
    require(k>=6 && k+Budget<Context && p[0]==1 && p[1]==17 &&
            p[k-4]==34 && p[k-3]==35 && p[k-2]==6566 && p[k-1]==1058,
            "Invalid prompt tokens");
    p.resize(k);
    return p;
}

static std::vector<Tokens> respond(llama_context * ctx,llama_batch_ext * b,int size,
                                    const std::vector<Tokens> & prompts) {
    llama_memory_clear(llama_get_memory(ctx),true);
    std::vector<Tokens> result(prompts.size());
    for(int t=0;t<Budget;++t) {
        llama_batch_ext_clear(b);
        std::vector<int> live;
        for(int i=0;i<int(prompts.size());++i) {
            auto & p=prompts[i];
            if(t && result[i].back()==2) continue;
            live.push_back(i);
            if(!t) {
                for(int j=0;j<int(p.size());++j) append(b,p[j],i,j,j+1==int(p.size()));
            } else append(b,result[i].back(),i,int(p.size())+t-1,true);
        }
        if(live.empty()) break;
        require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b)==0,"Tool decode failed");
        for(int j=0;j<int(live.size());++j) {
            auto z=llama_get_logits_ith(ctx,j-int(live.size()));
            require(z,"Missing decision");
            auto top=std::max_element(z,z+size);
            require(std::isfinite(*top),"Invalid decision");
            result[live[j]].push_back(llama_token(top-z));
        }
    }
    return result;
}

int main(int argc,char ** argv) try {
    require(argc==2,"One file required");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;
    auto * m=llama_model_load_from_file(argv[1],mp);
    require(m,"Missing model");
    auto * vocab=llama_model_get_vocab(m);
    require(llama_vocab_eos(vocab)==2,"Unexpected EOS");
    auto cp=llama_context_default_params();
    cp.n_ctx=Slots*Context;
    cp.n_batch=Slots*Context;
    cp.n_seq_max=Slots;
    cp.n_ubatch=512;
    cp.n_threads=cp.n_threads_batch=4;
    auto * ctx=llama_init_from_model(m,cp);
    require(ctx,"Missing context");
    auto * b=llama_batch_ext_init(ctx);
    require(b,"Missing batch");
    Switch rows(m,ctx);
    rows.set(true); rows.set(false);
    std::cout<<"READY "<<llama_model_n_params(m)<<' '<<sizeof(Switch)<<std::endl;
    int mode;
    while(std::cin>>mode) {
        if(mode==-1) break;
        if(mode==2) {
            auto ids=tokenize(vocab);
            for(auto x:ids) std::cout<<x<<' ';
            std::cout<<std::endl;
            continue;
        }
        int n;
        require((mode==0 || mode==1) && bool(std::cin>>n) && n>0 && n<=256,"Bad group");
        rows.seconds=0;
        rows.set(mode==1);
        for(int i=0;i<n;i+=Slots) {
            std::vector<Tokens> p;
            for(int j=i;j<std::min(i+Slots,n);++j) p.push_back(tokenize(vocab));
            auto out=respond(ctx,b,llama_vocab_n_tokens(vocab),p);
            for(auto & ids:out) {
                for(auto x:ids) std::cout<<x<<',';
                std::cout<<' ';
                emit(vocab,ids);
            }
        }
        std::cout<<"DONE "<<rows.seconds<<std::endl;
    }
    require(mode==-1,"Missing termination");
    rows.set(false);
    rows.check();
    std::cout<<"RESTORED"<<std::endl;
    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
