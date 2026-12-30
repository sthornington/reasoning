// Swap the final prompt position at one SwiGLU output, before the down projection.
// No puzzle or count labels enter the network.
#include "network_head.h"
#include <array>
#include <fstream>

constexpr int Depth=26, FF=8448;
struct Tap {
    int n=0, layer=-1, observed=0;
    bool seen=false;
    const Floats * write=nullptr;
    Floats * save=nullptr;
};
static bool hook(ggml_tensor * t,bool ask,void * opaque) {
    auto & v=*static_cast<Tap *>(opaque);
    int i=v.observed;
    bool use=i<Depth && t->name=="ffn_swiglu-"+std::to_string(i);
    if(ask) return use;
    int rows=i==Depth-1 ? 1 : v.n;
    require(use && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
            t->ne[0]==FF && ggml_nelements(t)==FF*rows,"Invalid SwiGLU output");
    size_t bytes=sizeof(float)*FF, start=(rows-1)*bytes;
    if (v.save) ggml_backend_tensor_get(t,v.save->data()+i*FF,start,bytes);
    if (i==v.layer) {
        require(v.write && v.write->size()==FF*Depth,"Missing donor");
        ggml_backend_tensor_set(t,v.write->data()+i*FF,start,bytes);
    }
    v.seen=++v.observed==Depth;
    return true;
}
#include "network_body.h"

static void run(Network & net,std::ofstream & out) {
    int n,m;
    require(bool(std::cin>>n>>m) && n==16 && m>0 && m<=4096,"Bad dimensions");
    std::vector<int> ids;
    auto * vocab=llama_model_get_vocab(net.model);
    for(std::string word:{" YES"," NO"," zero"," one"," two"," three"," four"," A"," B"," C"," D"}) {
        int token;
        require(llama_tokenize(vocab,word.data(),word.size(),&token,1,false,false)==1,"Split label");
        ids.push_back(token);
        std::cout<<token<<' ';
    }
    std::cout<<'\n'<<std::setprecision(10);
    std::vector<Floats> states(n,Floats(Depth*FF)), original(n);
    std::vector<std::vector<int>> seq(n);
    auto eval=[&](int r, int layer=-1, const Floats * patch=nullptr, Floats * dest=nullptr) {
        auto & t=net.tap;
        t.observed=0; t.layer=layer; t.save=dest;
        return net.forward(seq[r],patch);
    };
    int index=0;
    auto print=[&](int r, const Floats & scores) {
        std::cout<<index++<<' '<<seq[r].size()<<' '<<top(scores);
        for(int j:ids) std::cout<<' '<<scores[j];
        std::cout<<'\n';
    };
    for(int i=0;i<n;++i) {
        int size;
        require(bool(std::cin>>size) && size>0 && size<65536 && std::cin.get()=='\n',"Bad prompt");
        std::string s(size,' ');
        require(bool(std::cin.read(s.data(),size)),"Short prompt");
        auto & q=seq[i]; q.resize(512);
        int len=llama_tokenize(vocab,s.data(),size,q.data(),512,false,true);
        require(len>6 && len<=512 && q[0]==1 && q[1]==17 && q[len-4]==34 &&
                q[len-3]==35 && q[len-2]==6566 && q[len-1]==1058,"Wrong template");
        q.resize(len);
        original[i]=eval(i,-1,nullptr,&states[i]);
        for(float x:states[i]) require(std::isfinite(x),"Bad state");
        require(bool(out.write(reinterpret_cast<const char *>(states[i].data()),states[i].size()*sizeof(float))),"Write error");
        print(i,original[i]);
    }
    for(int i=0;i<m;++i) {
        int r,d,l;
        require(bool(std::cin>>r>>d>>l) && r>=0 && r<n && d>=0 && d<n && l>=0 && l<Depth,"Bad intervention");
        auto y=eval(r,l,&states[d]);
        if(r==d) require(y==original[r],"Identity swap changed logits");
        if(i%64==0 || i==m-1) require(y==eval(r,l,&states[d]),"Different repeated swap");
        print(r,y);
    }
    for(int i=0;i<n;++i) {
        Floats check(Depth*FF);
        require(eval(i,-1,nullptr,&check)==original[i] && check==states[i],"Rollback failed");
    }
    std::string rest;
    require(!(std::cin>>rest),"Unexpected request");
}
int main(int argc,char **argv) try {
    require(argc==4,"Arguments");
    llama_backend_init();
    {
        Network net(argv[1],0,false);
        auto * adapter=llama_adapter_lora_init(net.model,argv[2]);
        float scale=1.f;
        require(adapter && llama_set_adapters_lora(net.ctx,&adapter,1,&scale)==0,"Adapter inactive");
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
