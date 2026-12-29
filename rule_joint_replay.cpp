// No callback in the measurement process. Keep the intact logits for KL only.
#include "network_head.h"
#include <chrono>

struct Tap {
    const char * name=nullptr;
    int n=0;
    bool seen=false;
    const Floats * write=nullptr;
};
#include "network_body.h"

static void run(bool cpu) {
    int n;
    require(bool(std::cin>>n) && n>=1 && n<=44,"Bad sample size");
    std::vector<std::vector<int>> seqs(n);
    for(auto & seq:seqs) {
        int length;
        require(bool(std::cin>>length) && length>1 && length<=512,"Bad prompt length");
        seq.resize(length);
        for(auto & id:seq) require(bool(std::cin>>id) && id>=0 && id<Vocab,"Invalid token");
    }
    int models;
    require(bool(std::cin>>models) && models>=1 && models<=7,"Bad model count");
    std::vector<Floats> reference(n);
    std::cout<<std::setprecision(12);
    for(int m=0;m<models;++m) {
        int drop;
        std::string path;
        require(bool(std::cin>>drop>>std::quoted(path)) && drop>=0 && drop<=8 &&
             (drop==0)==(m==0),"Bad model");
        Network net(path.c_str(),drop,cpu);
        std::vector<Floats> first(n);
        for(int pass=0;pass<=3;++pass) {
            for(int j=0;j<n;++j) {
                int i=pass==2?n-1-j:j;
                auto result=net.forward(seqs[i]);
                if(!pass) {
                    first[i]=result;
                    if(!m) reference[i]=result;
                    emit(std::to_string(i).c_str(),reference[i],result);
                } else {
                    require(first[i]==result,"Nonrepeatable logits");
                    std::cout<<"TIME "<<pass<<' '<<i<<' '<<net.ms<<'\n';
                }
            }
        }
        std::cout<<"VERIFIED "<<m<<std::endl;
        std::cerr<<"Replayed file "<<m+1<<"/"<<models<<std::endl;
    }
    std::string extra;
    require(!(std::cin>>extra),"Trailing data");
}

int main(int argc,char **argv) try {
    require(argc==2 && (!std::strcmp(argv[1],"cpu")||!std::strcmp(argv[1],"gpu")),"Expected device");
    llama_backend_init();
    run(!std::strcmp(argv[1],"cpu"));
    llama_backend_free();
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
