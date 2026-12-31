// Intervene only on the recipient's chosen 32 post-SwiGLU coordinates.
#include "network_head.h"
#include <array>
#include <fstream>

constexpr int D=128,Q=4096,FF=4864;
struct Tap {
    bool seen=false;
    int n=0,phase=0,dose=1,subset=-1;
    const Floats *write=nullptr;
    Floats mix=Floats(Q),feature=Floats(FF),original;
    std::array<std::array<int,32>,3> ids{};
};

static bool hook(ggml_tensor *t,bool ask,void *state){
    auto &v=*static_cast<Tap *>(state);
    bool want=v.phase<2 && !std::strcmp(t->name,v.phase?"ffn_swiglu-25":"kqv_out-25");
    if(ask) return want;
    auto &x=v.phase?v.feature:v.mix;
    require(want && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t)
        && t->ne[0]==int(x.size()) && (t->ne[1]==1||t->ne[1]==v.n)
        && ggml_nelements(t)==t->ne[0]*t->ne[1],"Unexpected feature site");
    size_t len=x.size()*sizeof(float),off=(t->ne[1]-1)*len;
    ggml_backend_tensor_get(t,x.data(),off,len);
    for(float f:x) require(std::isfinite(f),"Invalid feature");
    if(!v.phase && v.dose!=1) {
        Floats z(D);
        for(int i=0;i<D;i++) z[i]=v.dose*x[24*D+i];
        ggml_backend_tensor_set(t,z.data(),off+24*D*sizeof(float),D*sizeof(float));
    }
    if(v.phase && v.subset>=0){
        auto y=x;
        for(int i:v.ids[v.subset]) y[i]=v.original[i];
        ggml_backend_tensor_set(t,y.data(),off,len);
        Floats read(FF);
        ggml_backend_tensor_get(t,read.data(),off,len);
        require(read==y,"Wrong frozen coordinates");
    }
    v.seen=++v.phase==2;
    return true;
}
#include "network_body.h"

static void run(Network &net,std::ofstream &out){
    auto &v=net.tap;
    int n,layer,head;
    std::string file;
    require(bool(std::cin>>n>>file>>layer>>head) && n==384 && layer==25 && head==24,"Bad experiment");
    std::ifstream groups(file);
    for(auto &row:v.ids){
        std::vector<bool> used(FF);
        for(auto &i:row){
            require(bool(groups>>i) && i>=0 && i<FF && !used[i],"Bad subset");
            used[i]=true;
        }
    }
    std::string extra;
    require(!(groups>>extra),"Trailing channel IDs");
    std::cout<<std::setprecision(10);
    for(int i=0;i<n;i++){
        int length,slot;
        require(bool(std::cin>>length) && length>5 && length<=512,"Wrong length");
        for(int j=0;j<3;j++) require(bool(std::cin>>slot) && slot>1 && slot<length-8,"Wrong quantity");
        std::vector<int> seq(length);
        for(auto &x:seq) require(bool(std::cin>>x) && x>=0 && x<Vocab,"Wrong token");
        auto eval=[&](int dose,int subset){
            v.phase=0; v.dose=dose; v.subset=subset;
            auto scores=net.forward(seq);
            require(v.seen,"Missing feature");
            return scores;
        };
        auto show=[](const Floats &scores){
            std::cout<<top(scores);
            for(int k=1048;k<1058;k++) std::cout<<" "<<scores[k];
            std::cout<<"\n";
        };
        auto baseline=eval(1,-1);
        show(baseline);
        v.original=v.feature;
        auto mixed=v.mix;
        for(int dose:{0,2}){
            show(eval(dose,-1));
            auto pre=v.feature;
            require(mixed==v.mix,"Changed earlier head");
            for(int k=0;k<3;k++){
                show(eval(dose,k));
                require(mixed==v.mix && pre==v.feature,"Upstream change");
            }
        }
        require(baseline==eval(1,-1) && v.original==v.feature && mixed==v.mix,"Rollback failed");
    }
    require(!(std::cin>>extra),"Trailing input");
    out<<"verified "<<n<<" restorations\n";
}
