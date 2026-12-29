// Compare each real adapter to the one-block donor, then remove it and replay.
#include "network_head.h"
#include <chrono>
#include <fstream>

struct Tap {
    int n=0;
    bool seen=false;
    const Floats * write=nullptr;
};
#include "network_body.h"

int main(int argc,char **argv) try {
    require(argc==7, "Need donor, base, depth and three adapter paths");
    int drop=std::stoi(argv[3]);
    require(drop==2 || drop==3, "Bad deletion count");
    int n;
    require(bool(std::cin>>n) && n==44, "Bad calibration count");
    std::vector<std::vector<int>> seqs(n);
    for(auto & seq:seqs) {
        int m;
        require(bool(std::cin>>m) && m>1 && m<=512,"Bad prefix length");
        seq.resize(m);
        for(auto & t:seq) require(bool(std::cin>>t) && t>=0 && t<Vocab,"Bad token");
    }
    std::string extra;
    require(!(std::cin>>extra),"Unexpected data");
    std::cout<<std::setprecision(12);
    llama_backend_init();
    std::vector<Floats> reference, baseline;
    {
        Network donor(argv[1],drop-1,false);
        for(auto & seq:seqs) {
            reference.push_back(donor.forward(seq));
            emit("source",reference.back(),reference.back());
        }
    }
    {
        Network base(argv[2],drop,false);
        for(int i=0;i<n;++i) {
            baseline.push_back(base.forward(seqs[i]));
            emit("base",reference[i],baseline.back());
        }
        for(int m=0;m<3;++m) {
            auto * a=llama_adapter_lora_init(base.model,argv[4+m]);
            float scale=1;
            require(a && llama_set_adapters_lora(base.ctx,&a,1,&scale)==0,"Cannot attach adapter");
            for(int i=0;i<n;++i) {
                auto values=base.forward(seqs[i]);
                if(i%11==0) require(values==base.forward(seqs[i]),"Unstable logits");
                emit(std::to_string(m).c_str(),reference[i],values);
            }
            require(llama_set_adapters_lora(base.ctx,nullptr,0,nullptr)==0,"Unable to clear adapter");
            for(int i=0;i<n;++i)
                require(baseline[i]==base.forward(seqs[i]),"Rollback changed logits");
            std::cout<<"RESTORED "<<m<<std::endl;
        }
    }
    llama_backend_free();
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
