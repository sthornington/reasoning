// Collect the final FFN inputs across one correct command, including its end prediction.
#include "network_head.h"
#include <fstream>

struct Tap {
    int n=0, count=0;
    bool seen=false;
    const Floats * write=nullptr;
    Floats states;
};
static bool hook(ggml_tensor * t,bool ask,void * opaque) {
    auto & tap=*static_cast<Tap*>(opaque);
    bool want=!std::strcmp(t->name,"ffn_swiglu-25");
    if(ask) return want;
    require(want && !tap.seen && t->ne[0]==8448 && t->type==GGML_TYPE_F32 &&
        ggml_is_contiguous(t) && ggml_nelements(t)==8448*tap.count,"Bad final FFN");
    tap.states.resize(8448*tap.count);
    ggml_backend_tensor_get(t,tap.states.data(),0,tap.states.size()*sizeof(float));
    tap.seen=true;
    return true;
}
#include "network_body.h"

static std::string field() {
    int n;
    require(bool(std::cin>>n) && n>0 && n<=65536 && std::cin.get()=='\n',"Invalid input length");
    std::string out(n,' ');
    require(bool(std::cin.read(out.data(),n)),"Incomplete input");
    return out;
}

static void run(Network & net,std::ofstream & file) {
    auto * vocab=llama_model_get_vocab(net.model);
    int count;
    require(bool(std::cin>>count) && count>=1 && count<=480,"Bad example count");
    for(int i=0;i<count;++i) {
        auto first=field();
        auto full=first+" "+field();
        std::vector<int> p(512),seq(512);
        int m=llama_tokenize(vocab,first.data(),first.size(),p.data(),512,false,true);
        int n=llama_tokenize(vocab,full.data(),full.size(),seq.data(),512,false,true);
        require(m>=6 && n>m && n<=512 && n-m<24 && p[0]==1 && p[1]==17 &&
                p[m-1]==1058 && std::equal(p.begin(),p.begin()+m,seq.begin()),"Prefix drift");
        auto readout=[&]() {
            auto & tap=net.tap;
            tap.seen=false;
            tap.count=n-m+1;
            llama_memory_clear(llama_get_memory(net.ctx),true);
            llama_batch_ext_clear(net.batch);
            for(int k=0;k<n;++k) {
                int ix=llama_batch_ext_add_token(net.batch,0,seq[k]);
                llama_pos pos=k;
                require(ix>=0 && llama_batch_ext_set_pos(net.batch,ix,&pos) &&
                    llama_batch_ext_set_output_logits(net.batch,ix,k>=m-1),"Broken position");
            }
            require(llama_process(net.ctx,LLAMA_PROCESS_TYPE_DECODE,net.batch)==0 && tap.seen,"Missing activation");
            for(float value:tap.states) require(std::isfinite(value),"Nonfinite state");
        };
        readout();
        if(i%96==0 || i+1==count) {
            auto old=net.tap.states;
            readout();
            require(old==net.tap.states,"Unstable capture");
        }
        auto & x=net.tap.states;
        require(bool(file.write(reinterpret_cast<const char*>(x.data()),x.size()*sizeof(float))),"Write failed");
        std::cout<<i<<' '<<m<<' '<<n-m<<' '<<seq[m]<<'\n';
    }
    std::string extra;
    require(!(std::cin>>extra),"Trailing data");
}

int main(int argc,char **argv) try {
    require(argc==3,"Need model and capture location");
    llama_backend_init();
    {
        Network model(argv[1],0,false);
        std::ofstream out(argv[2],std::ios::binary);
        run(model,out);
        out.close();
        require(bool(out),"Incomplete output");
    }
    llama_backend_free();
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
