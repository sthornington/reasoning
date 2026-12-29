// Attention output after residual addition is boundary 2*i, FFN output 2*i+1.
#include "network_head.h"
#include <array>

struct Tap {
    const char * name=nullptr;
    int n=0;
    bool seen=false;
    const Floats * write=nullptr;
    int next=9;
    unsigned long long mask=0;
    bool self=false;
    Floats state;
};

static bool hook(ggml_tensor * t,bool ask,void * opaque) {
    auto & tap=*static_cast<Tap *>(opaque);
    int i=tap.next;
    const auto key=std::string(i%2 ? "l_out-" : "ffn_inp-")+std::to_string(i/2);
    bool want=i<=49 && t->name==key;
    if(ask) return want;
    require(want && !tap.seen && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t)
        && t->ne[0]==Hidden && t->ne[1]==tap.n && ggml_nelements(t)==Hidden*tap.n,
        "Unexpected sublayer boundary");
    bool skip=tap.mask&(1ULL<<i);
    if(!skip && (tap.self || (tap.mask&(1ULL<<(i+1))))) {
        tap.state.resize(tap.n*Hidden);
        ggml_backend_tensor_get(t,tap.state.data(),0,tap.state.size()*sizeof(float));
        for(float x:tap.state) require(std::isfinite(x),"Invalid residual");
    }
    if(skip || tap.self) {
        require(tap.state.size()==size_t(tap.n*Hidden),"Missing current residual");
        ggml_backend_tensor_set(t,tap.state.data(),0,tap.state.size()*sizeof(float));
    }
    tap.seen=++tap.next==50;
    return true;
}
#include "network_body.h"

static Floats evaluate(Network & net,const std::vector<int> & seq,unsigned long long mask,bool self=false) {
    net.tap.next=9;
    net.tap.mask=mask;
    net.tap.self=self;
    net.tap.state.clear();
    return net.forward(seq);
}

static void run(Network & net) {
    int n;
    require(bool(std::cin>>n) && n>0 && n<=44,"Expected 1 to 44 prompts");
    std::vector<std::vector<int>> prompts(n);
    std::vector<Floats> original;
    std::cout<<std::setprecision(12);
    for(auto & seq:prompts) {
        int length;
        require(bool(std::cin>>length) && length>1 && length<=512,"Bad prompt length");
        seq.resize(length);
        for(auto & id:seq) require(bool(std::cin>>id) && id>=0 && id<Vocab,"Invalid token");
        original.push_back(evaluate(net,seq,0));
        require(evaluate(net,seq,0,true)==original.back(),"Self substitution failed");
        emit("source",original.back(),original.back());
    }
    std::cout<<"READY"<<std::endl;
    int first,count;
    unsigned long long mask;
    int runs=0;
    while(true) {
        require(bool(std::cin>>first>>count>>mask),"Missing request");
        if(first==0 && count==0 && mask==0) break;
        require(first>=0 && count>0 && first<=n-count && mask && (mask>>50)==0 && !(mask&2047ULL)
            && __builtin_popcountll(mask)<=16,"Invalid intervention");
        for(int i=first;i<first+count;++i) {
            auto logits=evaluate(net,prompts[i],mask);
            emit(std::to_string(mask).c_str(),original[i],logits);
        }
        std::cout<<"DONE "<<first<<' '<<count<<' '<<mask<<std::endl;
        std::cerr<<"Completed "<<++runs<<" interventions of "<<count<<" prompts\n";
    }
    for(int i=0;i<n;++i)
        require(evaluate(net,prompts[i],0)==original[i],"Rollback failed");
    std::cout<<"RESTORED"<<std::endl;
}

int main(int argc,char ** argv) try {
    require(argc==3 && (!std::strcmp(argv[2],"cpu")||!std::strcmp(argv[2],"gpu")),"Model and device required");
    llama_backend_init();
    {
        Network net(argv[1],true,!std::strcmp(argv[2],"cpu"));
        run(net);
    }
    llama_backend_free();
    std::string extra;
    require(!(std::cin>>extra),"Trailing data");
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
