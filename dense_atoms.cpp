// Record the last feed-forward feature and the pre-normalization residual.
// Each call is an independent prompt. No teacher labels enter this executable.
#include "network_head.h"
#include <fstream>

constexpr int FF=8448;
struct Tap {
    int n=0, hits=0;
    bool seen=false;
    const Floats * write=nullptr;
    Floats feature=Floats(FF), state=Floats(Hidden);
};

static bool hook(ggml_tensor * t,bool ask,void * opaque) {
    auto & v=*static_cast<Tap *>(opaque);
    bool first=v.hits==0;
    bool match=v.hits<2 && !std::strcmp(t->name,first ? "ffn_swiglu-25":"l_out-25");
    if(ask) return match;
    auto & out=first ? v.feature:v.state;
    require(match && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
            size_t(ggml_nelements(t))==out.size(),"Wrong capture");
    ggml_backend_tensor_get(t,out.data(),0,out.size()*sizeof(float));
    v.seen=++v.hits==2;
    return true;
}
#include "network_body.h"

static void run(Network & net, std::ofstream & file) {
    int n,keep;
    require(bool(std::cin>>n>>keep) && n>0 && n<=8192 && (keep==0||keep==1),"Wrong batch");
    auto * vocab=llama_model_get_vocab(net.model);
    std::vector<int> ids;
    for(std::string word:{" YES"," NO"," zero"," one"," two"," three"," four"," A"," B"," C"," D"}) {
        int token;
        require(llama_tokenize(vocab,word.data(),word.size(),&token,1,false,false)==1,"Split label");
        ids.push_back(token);
        std::cout<<token<<' ';
    }
    std::cout<<'\n'<<std::setprecision(10);
    for(int i=0;i<n;++i) {
        int size;
        require(bool(std::cin>>size) && size>0 && size<65536 && std::cin.get()=='\n',"Bad request");
        std::string s(size,' ');
        require(bool(std::cin.read(s.data(),size)),"Missing request");
        std::vector<int> seq(512);
        int len=llama_tokenize(vocab,s.data(),size,seq.data(),seq.size(),false,true);
        require(len>6 && len<=512 && seq[0]==1 && seq[1]==17 && seq[len-4]==34 &&
            seq[len-3]==35 && seq[len-2]==6566 && seq[len-1]==1058,"Wrong template");
        seq.resize(len);
        auto eval=[&]() {
            net.tap.hits=0;
            return net.forward(seq);
        };
        auto scores=eval();
        if(i%64==0||i==n-1) {
            auto h=net.tap.feature,y=net.tap.state;
            require(scores==eval() && h==net.tap.feature && y==net.tap.state,"Probe did not repeat");
        }
        if(keep) for(auto vec:{&net.tap.feature,&net.tap.state}) {
            for(float v:*vec) require(std::isfinite(v),"Nonfinite state");
            require(bool(file.write(reinterpret_cast<const char *>(vec->data()),vec->size()*sizeof(float))),"Incomplete state");
        }
        std::cout<<i<<' '<<len<<' '<<top(scores);
        for(int j:ids) std::cout<<' '<<scores[j];
        std::cout<<'\n';
    }
    std::string extra;
    require(!(std::cin>>extra),"Unconsumed input");
}

int main(int argc,char **argv) try {
    require(argc==5 && (!std::strcmp(argv[4],"cpu")||!std::strcmp(argv[4],"gpu")),"Arguments");
    llama_backend_init();
    {
        Network net(argv[1],0,!std::strcmp(argv[4],"cpu"));
        if(std::strcmp(argv[2],"none")) {
            auto * adapter=llama_adapter_lora_init(net.model,argv[2]);
            float scale=1.f;
            require(adapter && llama_set_adapters_lora(net.ctx,&adapter,1,&scale)==0,"Adapter inactive");
        }
        std::ofstream out(argv[3],std::ios::binary);
        run(net,out);
        out.close();
        require(bool(out),"Incomplete trace");
    }
    llama_backend_free();
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
