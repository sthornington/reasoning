// Freeze the recipient's own final SwiGLU output while varying a single head.
#include "network_head.h"
#include <array>
#include <fstream>
constexpr int D=128, Q=4096, FF=4864, Layers=26, Width=2*Q+3072;
struct Tap {
    bool seen=false, freeze=false;
    int n=0, hits=0, head=-1, dose=1;
    const Floats *write=nullptr;
    Floats mixed=Floats(Q), input=Floats(Hidden), output=Floats(Hidden);
    Floats feature=Floats(FF), base=Floats(FF);
};

static bool hook(ggml_tensor *t,bool ask,void *raw) {
    auto &v=*static_cast<Tap *>(raw);
    const char *names[]={"kqv_out-25","ffn_inp-25","ffn_swiglu-25","l_out-25"};
    int idx=v.hits;
    bool want=idx<4 && !std::strcmp(t->name,names[idx]);
    if(ask) return want;
    Floats *targets[]={&v.mixed,&v.input,&v.feature,&v.output};
    require(want && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t),"Bad last-layer site");
    auto &x=*targets[idx];
    require(t->ne[0]==int(x.size()) && (t->ne[1]==1||t->ne[1]==v.n)
          && ggml_nelements(t)==t->ne[1]*t->ne[0],"Wrong last-layer shape");
    size_t size=x.size()*sizeof(float),off=(t->ne[1]-1)*size;
    ggml_backend_tensor_get(t,x.data(),off,size);
    for(auto f:x) require(std::isfinite(f),"Invalid activation");
    if(idx==0 && v.dose!=1) {
        Floats z(D);
        for(int i=0;i<D;i++) z[i]=v.dose*x[v.head*D+i];
        ggml_backend_tensor_set(t,z.data(),off+v.head*D*sizeof(float),D*sizeof(float));
    }
    if(idx==2 && v.freeze) ggml_backend_tensor_set(t,v.base.data(),off,size);
    v.seen=++v.hits==4;
    return true;
}
#include "network_body.h"

static void run(Network &net,std::ofstream &out){
    int n,layer;
    auto &v=net.tap;
    std::string src;
    require(bool(std::cin>>n>>src>>layer>>v.head) && n==384 && layer==25 && v.head>=0 && v.head<32,"Wrong selection");
    std::ifstream bank(src,std::ios::binary);
    require(bool(bank),"Missing baseline");
    std::cout<<std::setprecision(10);
    for(int i=0;i<n;i++){
        int len;
        require(bool(std::cin>>len) && len>5 && len<=512,"Invalid input size");
        for(int j=0;j<3;j++){
            int slot;
            require(bool(std::cin>>slot) && slot>=2 && slot<len-8,"Bad source location");
        }
        std::vector<int> seq(len);
        for(auto &t:seq) require(bool(std::cin>>t) && t>=0 && t<Vocab,"Invalid ID");
        Floats expected(Q);
        bank.seekg(((i+1)*Layers*Width-Q)*sizeof(float));
        require(bool(bank.read(reinterpret_cast<char*>(expected.data()),Q*sizeof(float))),"Short reference");
        auto eval=[&](int dose,bool freeze){
            v.hits=0; v.freeze=freeze; v.dose=dose;
            auto scores=net.forward(seq);
            require(v.hits==4 && expected==v.mixed,"Changed baseline head");
            return scores;
        };
        auto show=[](const Floats &scores){
            std::cout<<top(scores);
            for(int id=1048;id<1058;id++) std::cout<<" "<<scores[id];
            std::cout<<"\n";
        };
        auto original=eval(1,false);
        show(original);
        v.base=v.feature;
        auto input=v.input,output=v.output;
        double error=0;
        for(int dose:{0,2}){
            show(eval(dose,false));
            auto changed=v.input,post=v.feature;
            show(eval(dose,true));
            require(v.input==changed && v.feature==post,"Changed state before freeze");
            for(int k=0;k<Hidden;k++){
                double ref=double(output[k])-input[k],now=double(v.output[k])-v.input[k];
                double scale=1+std::abs(output[k])+std::abs(input[k])+std::abs(v.output[k])+std::abs(v.input[k]);
                error=std::max(error,std::abs(ref-now)/scale);
            }
        }
        require(error<=1.e-6,"Feed-forward branch was not fixed");
        require(original==eval(1,false) && v.input==input && v.output==output && v.base==v.feature,"Failed exact restoration");
        out.write(reinterpret_cast<const char*>(&error),sizeof(error));
    }
    std::string extra;
    require(!(std::cin>>extra),"Trailing data");
}
