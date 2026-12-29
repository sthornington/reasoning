// At each stage retain just the last prompt position. No labels reach this program.
#include "network_head.h"
#include <fstream>
struct Tap {
    int n=0, observed=0, layers=0;
    bool seen=false;
    const Floats * write=nullptr;
    Floats data;
};
static bool hook(ggml_tensor * t,bool ask,void * opaque) {
    auto & v=*static_cast<Tap *>(opaque);
    const int site=v.observed/2;
    const bool feature=v.observed%2==0;
    const auto key=std::string(feature ? "ffn_swiglu-" : "l_out-")+std::to_string(site);
    const bool want=site<v.layers && t->name==key;
    if(ask) return want;
    int width=feature?8448:Hidden;
    int length=site==v.layers-1 ? 1:v.n;
    require(want && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0]==width &&
            t->ne[1]==length && ggml_nelements(t)==length*width,"Wrong feature dimensions");
    size_t pos=v.data.size();
    v.data.resize(pos+width);
    ggml_backend_tensor_get(t,v.data.data()+pos,size_t(length-1)*width*sizeof(float),width*sizeof(float));
    v.seen=++v.observed==2*v.layers;
    return true;
}
#include "network_body.h"

static void run(Network & net,int drop,std::ofstream & file) {
    auto & tap=net.tap;
    tap.layers=26-drop;
    int n;
    require(bool(std::cin>>n) && n>=1 && n<=576,"Missing cases");
    auto * vocab=llama_model_get_vocab(net.model);
    for(int i=0;i<n;++i) {
        int size;
        require(bool(std::cin>>size) && size>0 && size<65536 && std::cin.get()=='\n',"Malformed length");
        std::string s(size,' ');
        require(bool(std::cin.read(s.data(),size)),"Short input");
        std::vector<int> seq(512);
        int len=llama_tokenize(vocab,s.data(),size,seq.data(),512,false,true);
        require(len>=6 && len<=512 && seq[0]==1 && seq[1]==17 && seq[len-4]==34 &&
                seq[len-3]==35 && seq[len-2]==6566 && seq[len-1]==1058,"Invalid prompt");
        seq.resize(len);
        auto readout=[&]() {
            tap.observed=0;
            tap.data.clear();
            auto scores=net.forward(seq);
            require(tap.data.size()==size_t(tap.layers)*(8448+Hidden),"Missing observations");
            return scores;
        };
        auto out=readout();
        if(i%96==0 || i==n-1) {
            auto initial=tap.data;
            require(out==readout() && initial==tap.data,"Nonrepeatable probe");
        }
        for(float x:tap.data) require(std::isfinite(x),"Invalid probe");
        require(bool(file.write(reinterpret_cast<const char*>(tap.data.data()),tap.data.size()*sizeof(float))),"Write failed");
        std::cout<<i<<' '<<top(out)<<' '<<len<<'\n';
    }
    std::string extra;
    require(!(std::cin>>extra),"Trailing data");
}

int main(int argc,char **argv) try {
    require(argc==5 && (!std::strcmp(argv[4],"cpu") || !std::strcmp(argv[4],"gpu")),"Need model, drop, destination, device");
    int drop=std::stoi(argv[2]);
    require(drop==0 || drop==4 || drop==8,"Unexpected depth");
    llama_backend_init();
    {
        Network model(argv[1],drop,!std::strcmp(argv[4],"cpu"));
        std::ofstream out(argv[3],std::ios::binary);
        run(model,drop,out);
        out.close();
        require(bool(out),"Incomplete output");
    }
    llama_backend_free();
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
