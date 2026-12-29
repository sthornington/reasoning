// Probe answer margins from physical files with no interventions on the forward pass.
#include "network_head.h"
#include <chrono>
#include <fstream>

struct Tap {
    int n=0;
    bool seen=false;
    const Floats * write=nullptr;
};
#include "network_body.h"

struct Answer {
    int a,b;
    std::vector<int> tokens;
};

static void evaluate(int stage,int i,const Answer & q,const Floats & scores) {
    const int best=top(scores);
    std::cout<<stage<<' '<<i<<' '<<(best==q.a)<<' '<<(best==q.b)<<' '
             <<double(scores[q.a])-scores[q.b]<<'\n';
}

int main(int argc,char **argv) try {
    require(argc==8,"Need donor, base, drop count and four adapters");
    const int drop=std::stoi(argv[3]);
    require(drop==2 || drop==3,"Wrong depth");
    constexpr int n=228;
    std::vector<Answer> panel(n);
    for(auto & q:panel) {
        int length;
        require(bool(std::cin>>q.a>>q.b>>length) && length>1 && length<=512
                && q.a>=0 && q.a<Vocab && q.b>=0 && q.b<Vocab && q.a!=q.b,"Invalid input");
        q.tokens.resize(length);
        for(int & id:q.tokens) require(bool(std::cin>>id) && id>=0 && id<Vocab,"Unknown token");
    }
    std::string extra;
    require(!(std::cin>>extra),"Unexpected cases");
    llama_backend_init();
    std::cout<<std::setprecision(12);
    {
        Network donor(argv[1],drop-1,false);
        for(int i=0;i<n;++i)
            evaluate(0,i,panel[i],donor.forward(panel[i].tokens));
    }
    {
        Network model(argv[2],drop,false);
        std::vector<Floats> baseline;
        for(int i=0;i<n;++i) {
            baseline.push_back(model.forward(panel[i].tokens));
            evaluate(1,i,panel[i],baseline.back());
        }
        for(int m=0;m<4;++m) {
            auto * adapter=llama_adapter_lora_init(model.model,argv[m+4]);
            float scale=1;
            require(adapter && llama_set_adapters_lora(model.ctx,&adapter,1,&scale)==0,"Attach failed");
            for(int i=0;i<n;++i) {
                auto logits=model.forward(panel[i].tokens);
                if(i%57==0) require(logits==model.forward(panel[i].tokens),"Unstable response");
                evaluate(m+2,i,panel[i],logits);
            }
            require(llama_set_adapters_lora(model.ctx,nullptr,0,nullptr)==0,"Remove failed");
            for(int i=0;i<n;i+=(m==3 ? 1 : 19))
                require(model.forward(panel[i].tokens)==baseline[i],"Wrong baseline after removal");
        }
        std::cout<<"RESTORED\n";
    }
    llama_backend_free();
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
