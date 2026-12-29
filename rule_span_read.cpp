// Compare two known answer continuations against the entire vocabulary.
#include "network_head.h"
#include <chrono>

struct Tap {
    int n=0;
    bool seen=false;
    const Floats * write=nullptr;
};
#include "network_body.h"

static void run(Network & net) {
    int count;
    require(bool(std::cin>>count) && count==300, "Missing cases");
    std::cout<<std::setprecision(12);
    for(int i=0;i<count;++i) {
        int a,b,n;
        require(bool(std::cin>>a>>b>>n) && a>=0 && a<Vocab && b>=0 && b<Vocab &&
                a!=b && n>1 && n<=512,"Bad answer");
        std::vector<int> seq(n);
        for(auto & token:seq)
            require(bool(std::cin>>token) && token>=0 && token<Vocab,"Bad token");
        auto logits=net.forward(seq);
        if(i%25==0 || i==count-1)
            require(net.forward(seq)==logits,"Logits changed on replay");
        int best=top(logits);
        std::cout<<i<<' '<<(best==a)<<' '<<(best==b)<<' '<<double(logits[a])-logits[b]<<'\n';
    }
    std::string extra;
    require(!(std::cin>>extra),"Extra data");
}

int main(int argc,char **argv) try {
    require(argc==3,"Need model and removed depth");
    int cut=std::stoi(argv[2]);
    require(cut==0 || cut==2 || cut==4 || cut==8,"Unknown depth");
    llama_backend_init();
    {
        Network net(argv[1],cut,false);
        run(net);
    }
    llama_backend_free();
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
