// Compare the first different choice with the weights that finish a reply.
// Use the same fixed-width response controller and emit only final answers.
#define main earlier_parallel_driver
#include "dense_parallel.cpp"
#undef main
#include <iomanip>
#include <limits>

namespace {
enum Action { plain, exchange, other, restore };
struct Run {
    Response reply;
    Tokens greedy;
    float margin = 0;
    bool forced = false;
};

bool same(const Response &a, const Response &b) {
    return a.path == b.path && a.begin == b.begin && a.forced == b.forced &&
        a.voluntary == b.voluntary && a.early == b.early && a.done == b.done &&
        a.finished == b.finished;
}

struct Point {
    int index = -1;
    int stage = 0; // 1 work, 2 closure or end token, 3 final answer
};

Point divergence(const Tokens &x, const Tokens &y) {
    Response a,b;
    const int n=int(std::min(x.size(),y.size()));
    for(int j=0;j<n;++j) {
        bool answer=a.begin>=0 && a.begin<=j;
        a.step(x[j]);
        b.step(y[j]);
        if(x[j]==y[j] || same(a,b)) continue;
        bool close=x[j]==eos || x[j]==35 || y[j]==eos || y[j]==35;
        return {j,close?2:answer?3:1};
    }
    require(x.size()==y.size() && same(a,b),"Untracked stop");
    return {};
}

int nearest(const float *logits,int n,int primary,int donor) {
    int alt=-1;
    float best=std::numeric_limits<float>::infinity();
    for(int j=0;j<n;++j) {
        if(j==primary || j==donor || !std::isfinite(logits[j])) continue;
        float distance=std::abs(logits[j]-logits[donor]);
        if(distance<best) {
            best=distance;
            alt=j;
        }
    }
    require(alt>=0,"No control token");
    return alt;
}

void check_choices() {
    test_policy();
    require(divergence({9,8,35,2},{9,7,35,2}).stage==1,"Work");
    require(divergence({9,35,4,2},{9,35,5,2}).stage==3,"Answer");
    require(divergence({2},{35}).stage==2,"Control branch");
    Tokens x(cap+5,11);
    x.back()=eos;
    Tokens y=x;
    y[cap]=3;
    y[cap+1]=4;
    require(divergence(x,y).index==-1,"Overridden token");
    y[cap+3]=3;
    require(divergence(x,y).index==cap+3,"Different final choice");
    float example[]={0.1f,0.4f,0.39f,0.45f,7.0f};
    require(nearest(example,5,4,1)==2,"Wrong alternative");
}

struct Batch {
    Decoder &d;
    std::array<llama_adapter_lora *,2> adapters;
    int n;
    std::array<Tokens,lanes> prompts;
    using Results=std::array<Run,lanes>;
    std::array<Results,2> natural;
    std::array<Point,lanes> forks;

    void step(int arm, Action method, int i, int row, Run &out) const {
        int token=d.next(row);
        int t=int(out.greedy.size());
        out.greedy.push_back(token);
        if(method==exchange || method==other) {
            int fork=forks[i].index;
            if(fork<0 || t<=fork)
                require(token==natural[arm][i].greedy.at(t),"Different path before exchange");
            if(fork==t) {
                auto *scores=llama_get_logits_ith(d.ctx,row);
                int donor=natural[1-arm][i].greedy.at(t);
                require(donor!=token && scores && std::isfinite(scores[donor]),"Invalid exchange");
                int chosen=method==exchange?donor:nearest(scores,131072,token,donor);
                out.margin=scores[token]-scores[chosen];
                require(std::isfinite(out.margin) && out.margin>=0,"Invalid gap");
                out.forced=true;
                token=chosen;
            }
        }
        out.reply.step(token);
    }

    Results run(int arm,Action method) {
        float scale=1;
        llama_memory_clear(llama_get_memory(d.ctx),true);
        require(llama_set_adapters_lora(d.ctx,&adapters[arm],1,&scale)==0,"Adapter switch failed");
        Results replies;
        for(int i=0;i<lanes;++i) {
            const auto &p=prompts[i<n?i:0];
            llama_batch_ext_clear(d.batch);
            for(int j=0;j<int(p.size());++j)
                d.add(i,j,p[j],j+1==int(p.size()));
            d.process();
            if(i<n) step(arm,method,i,-1,replies[i]);
        }
        for(int t=1;t<allowance;++t) {
            if(std::all_of(replies.begin(),replies.begin()+n,
                [](const auto &v){return v.reply.finished;})) break;
            llama_batch_ext_clear(d.batch);
            for(int i=0;i<lanes;++i) {
                auto &r=replies[i].reply;
                d.add(i,int(prompts[i<n?i:0].size())+t-1,i>=n||r.finished?eos:r.path.back(),true);
            }
            d.process();
            for(int i=0;i<n;++i) if(!replies[i].reply.finished)
                step(arm,method,i,i-lanes,replies[i]);
        }
        for(int i=0;i<n;++i) {
            const auto &old=natural[arm][i];
            const auto &now=replies[i];
            require(now.reply.finished,"Incomplete reply");
            if(method==restore || (method!=plain && forks[i].index<0))
                require(now.greedy==old.greedy && same(old.reply,now.reply),"Restoration failed");
            if(method==exchange || method==other)
                require(now.forced==(forks[i].index>=0),"Unexecuted exchange");
        }
        return replies;
    }

    void measure() {
        for(int i=0;i<n;++i) {
            int len;
            require(bool(std::cin>>len) && len>0 && len+allowance<1536,"Bad question");
            prompts[i].resize(len);
            for(auto &x:prompts[i]) require(bool(std::cin>>x) && x>=0 && x<131072,"Invalid input");
            require(prompts[i].back()==34,"Work field");
        }
        for(int a:{0,1}) natural[a]=run(a,plain);
        for(int i=0;i<n;++i) forks[i]=divergence(natural[0][i].greedy,natural[1][i].greedy);
        std::array<Results,2> swaps,shams;
        for(int a:{0,1}) {
            swaps[a]=run(a,exchange);
            shams[a]=run(a,other);
        }
        for(int a:{0,1}) run(a,restore);
        for(int i=0;i<n;++i) {
            std::cout<<"FORK "<<forks[i].index<<" "<<forks[i].stage;
            for(int a:{0,1}) std::cout<<" "<<swaps[a][i].margin<<" "<<shams[a][i].margin;
            std::cout<<"\n";
            for(int a:{0,1}) for(auto *v:{&natural[a][i],&swaps[a][i],&shams[a][i]})
                v->reply.output(d.vocab,-1);
        }
        std::cout<<std::flush;
    }
};
} // namespace

int main(int argc,char **argv) try {
    check_choices();
    if(argc==1) {std::cout<<"Controller verified\n";return 0;}
    require(argc==4,"Model and two adapters expected");
    llama_backend_init();
    require(llama_supports_gpu_offload(),"GPU unavailable");
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    auto *model=llama_model_load_from_file(argv[1],mp);
    require(model && llama_model_n_layer(model)==26,"Model changed");
    auto *vocab=llama_model_get_vocab(model);
    require(llama_vocab_n_tokens(vocab)==131072 && llama_vocab_eos(vocab)==eos,"Vocabulary changed");
    auto cp=llama_context_default_params();
    cp.n_ctx=lanes*1536;
    cp.n_seq_max=lanes;
    cp.n_batch=4096;
    cp.n_ubatch=512;
    cp.n_threads=cp.n_threads_batch=4;
    cp.kv_unified=false;
    auto *ctx=llama_init_from_model(model,cp);
    require(ctx && llama_n_ctx_seq(ctx)>=1536,"Context changed");
    auto *batch=llama_batch_ext_init(ctx);
    auto *a=llama_adapter_lora_init(model,argv[2]);
    auto *b=llama_adapter_lora_init(model,argv[3]);
    require(batch && a && b,"Missing weights");
    Decoder decoder{ctx,batch,vocab,{},{}};
    std::cout<<std::setprecision(9)<<"READY"<<std::endl;
    int n;
    while(std::cin>>n) {
        require(n>0 && n<=lanes,"Batch size");
        Batch test{decoder,{a,b},n,{},{},{}};
        test.measure();
    }
    require(std::cin.eof(),"Invalid end");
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
