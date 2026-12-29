// Separate the last-position change, its propagation, and the effect of earlier positions.
#include "network_head.h"

struct Tap {
    int n=0, block=13;
    bool seen=false;
    const Floats * write=nullptr;
    Floats last;
};
static bool hook(ggml_tensor * t,bool ask,void * opaque) {
    auto & v=*static_cast<Tap *>(opaque);
    const bool want=t->name=="l_out-"+std::to_string(v.block);
    if(ask) return want;
    int length=v.block==21 ? 1:v.n;
    require(want && !v.seen && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
            t->ne[0]==Hidden && ggml_nelements(t)==length*Hidden,"Bad residual");
    constexpr size_t bytes=Hidden*sizeof(float);
    v.last.resize(Hidden);
    ggml_backend_tensor_get(t,v.last.data(),(length-1)*bytes,bytes);
    if(v.write) {
        require(v.write->size()==Hidden,"Bad residual change");
        for(size_t j=0;j<Hidden;++j) v.last[j]+=v.write->at(j);
        ggml_backend_tensor_set(t,v.last.data(),(length-1)*bytes,bytes);
    }
    v.seen=true;
    return true;
}

#include "network_body.h"

static void record(const Floats & scores) {
    constexpr int fact=19267,web=1488;
    double other=std::max(*std::max_element(scores.begin(),scores.begin()+fact),
                          *std::max_element(scores.begin()+fact+1,scores.end()));
    std::cout<<' '<<top(scores)<<' '<<scores[fact]-other<<' '<<double(scores[fact])-scores[web];
}

static void run(Network & net,const char * adapter) {
    auto * a=llama_adapter_lora_init(net.model,adapter);
    require(a,"Cannot load adapter");
    int n;
    require(bool(std::cin>>n) && n>0 && n<=576,"Missing cases");
    auto * vocab=llama_model_get_vocab(net.model);
    auto & tap=net.tap;
    std::cout<<std::setprecision(17);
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
        tap.block=13;
        auto before=net.forward(seq);
        auto original=tap.last;
        float scale=1;
        require(llama_set_adapters_lora(net.ctx,&a,1,&scale)==0,"Attach failed");
        auto full=net.forward(seq);
        auto delta=tap.last;
        require(llama_set_adapters_lora(net.ctx,nullptr,0,nullptr)==0,"Removal failed");
        double sq=0;
        for(int j=0;j<Hidden;++j) {
            delta[j]-=original[j];
            sq+=double(delta[j])*delta[j];
        }
        require(std::isfinite(sq) && sq>0,"Empty change");
        auto last=net.forward(seq,&delta);
        tap.block=21;
        auto end=net.forward(seq,&delta);
        tap.block=13;
        require(before==net.forward(seq) && original==tap.last,"Rollback failed");
        std::cout<<i<<' '<<len<<' '<<std::sqrt(sq);
        for(auto * scores:{&before,&full,&last,&end}) record(*scores);
        std::cout<<'\n';
    }
    std::string extra;
    require(!(std::cin>>extra),"Trailing data");
}

int main(int argc,char **argv) try {
    require(argc==3,"Need model and adapter");
    llama_backend_init();
    {
        Network model(argv[1],4,false);
        run(model,argv[2]);
    }
    llama_backend_free();
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
