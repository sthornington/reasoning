// Before the trial, generate network.h from the common one-sequence decoder.
#include <array>
#include <fstream>
#include "network_head.h"

constexpr int Sites=20, Width=4864;
struct Tap {
    const char * name=nullptr;
    int n=0;
    bool seen=false;
    const Floats * write=nullptr;
    std::vector<int> positions;
    std::array<Floats,Sites> z,residual;
    int observed=0;
};

static bool hook(ggml_tensor * t,bool ask,void * opaque) {
    auto & v=*static_cast<Tap*>(opaque);
    if(v.write) {
        if(ask) return !std::strcmp(t->name,v.name);
        require(!v.seen && !std::strcmp(t->name,v.name) && ggml_is_contiguous(t)
            && t->type==GGML_TYPE_F32 && t->ne[0]==Hidden && t->ne[1]==v.n
            && ggml_nelements(t)==int64_t(v.write->size()),"Invalid bypass");
        ggml_backend_tensor_set(t,v.write->data(),0,v.write->size()*sizeof(float));
        v.seen=true;
        return true;
    }
    bool features=!v.positions.empty();
    int step=features ? 2 : 1;
    int site=v.observed/step;
    bool z=features && v.observed%2==0;
    auto key=std::string(z?"ffn_swiglu-":"l_out-")+std::to_string(5+site);
    bool want=site<Sites && key==t->name;
    if(ask) return want;
    int width=z?Width:Hidden;
    require(want && ggml_is_contiguous(t) && t->type==GGML_TYPE_F32 && t->ne[0]==width
        && t->ne[1]==v.n && ggml_nelements(t)==width*v.n,"Invalid residual");
    auto & out=z?v.z[site]:v.residual[site];
    if(features) {
        out.resize(width*v.positions.size());
        for(size_t j=0;j<v.positions.size();++j)
            ggml_backend_tensor_get(t,out.data()+j*width,v.positions[j]*width*sizeof(float),width*sizeof(float));
    } else {
        out.resize(width*v.n);
        ggml_backend_tensor_get(t,out.data(),0,out.size()*sizeof(float));
    }
    for(float x:out) require(std::isfinite(x),"Nonfinite activation");
    v.seen=++v.observed==step*Sites;
    return true;
}
#include "network_body.h"

static void run(Network & net,std::ofstream & file) {
    int n;
    require(bool(std::cin>>n) && n>0 && n<=88,"Bad prompt count");
    std::cout<<std::setprecision(12);
    for(int i=0;i<n;++i) {
        int length,m;
        require(bool(std::cin>>length) && length>=2 && length<=512,"Bad length");
        std::vector<int> seq(length);
        for(int & id:seq) require(bool(std::cin>>id) && id>=0 && id<Vocab,"Bad token");
        require(bool(std::cin>>m) && m>=0 && m<=length,"Invalid observations");
        auto & tap=net.tap;
        tap.positions.resize(m);
        for(int j=0;j<m;++j) {
            int p;
            require(bool(std::cin>>p) && p>=0 && p<length && (!j || p>tap.positions[j-1]),"Invalid position");
            tap.positions[j]=p;
        }
        tap.observed=0;
        auto logits=net.forward(seq);
        if(m) {
            for(int k=0;k<Sites;++k) for(const auto * p:{&tap.z[k],&tap.residual[k]})
                file.write(reinterpret_cast<const char*>(p->data()),p->size()*sizeof(float));
            require(bool(file),"Write failed");
            std::cout<<"FIT "<<m<<'\n';
        } else {
            emit("original",logits,logits);
            for(int end=6;end<=24;++end) {
                auto key="l_out-"+std::to_string(end);
                tap.name=key.c_str();
                if(end==6+i%19) require(net.forward(seq,&tap.residual[end-5])==logits,"Self replay failed");
                for(int len=1;len<=2 && end-len>=5;++len) {
                    auto result=net.forward(seq,&tap.residual[end-len-5]);
                    auto label=std::to_string(end-len+1)+"-"+std::to_string(end);
                    emit(label.c_str(),logits,result);
                }
            }
            tap.observed=0;
            tap.name=nullptr;
            require(net.forward(seq)==logits,"Rollback failed");
            std::cout<<"RESTORED\n";
        }
        std::cerr<<"Evaluated "<<i+1<<"/"<<n<<std::endl;
    }
}

int main(int argc,char **argv) try {
    require(argc==4 && (!std::strcmp(argv[3],"cpu") || !std::strcmp(argv[3],"gpu")),"Expected model, states and device");
    std::ofstream file(argv[2],std::ios::binary|std::ios::trunc);
    require(bool(file),"Cannot open states");
    llama_backend_init();
    {
        Network net(argv[1],true,!std::strcmp(argv[3],"cpu"));
        run(net,file);
    }
    llama_backend_free();
    std::string extra;
    file.close();
    require(bool(file) && !(std::cin>>extra),"Extra data");
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
