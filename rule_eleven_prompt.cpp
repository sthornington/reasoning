// Mask contiguous token spans at a fixed down projection before reading the next token.
#include "network_head.h"
#include <array>

struct Tap {
    int n=0, layer=0, begin=0, end=0;
    bool seen=false, keep=false, self=false;
    const Floats *write=nullptr;
};

static bool hook(ggml_tensor * t,bool ask,void * opaque) {
    auto &v=*static_cast<Tap*>(opaque);
    bool wanted=t->name=="ffn_swiglu-"+std::to_string(v.layer);
    if(ask) return wanted;
    constexpr int width=8448;
    const size_t bytes=width*sizeof(float);
    require(wanted && !v.seen && ggml_is_contiguous(t) && t->type==GGML_TYPE_F32 &&
            t->ne[0]==width && t->ne[1]==v.n && ggml_nelements(t)==width*v.n,"Changed activation");
    require(0<=v.begin && v.begin<=v.end && v.end<=v.n,"Invalid span");
    if(v.self) {
        Floats buffer(width*v.n);
        ggml_backend_tensor_get(t,buffer.data(),0,v.n*bytes);
        ggml_backend_tensor_set(t,buffer.data(),0,v.n*bytes);
    } else {
        auto mask=[&](int a,int b) {
            if(a==b) return;
            Floats zero(width*(b-a),0);
            ggml_backend_tensor_set(t,zero.data(),a*bytes,(b-a)*bytes);
        };
        if(v.keep) { mask(0,v.begin); mask(v.end,v.n); }
        else mask(v.begin,v.end);
    }
    v.seen=true;
    return true;
}
#include "network_body.h"

int main(int argc,char **argv) try {
    require(argc==3,"Need parent and drop");
    int drop=std::stoi(argv[2]);
    require(drop==0 || drop==1,"Invalid parent");
    llama_backend_init();
    std::cout<<std::setprecision(10);
    {
        Network net(argv[1],drop,false);
        net.tap.layer=11-drop;
        auto *vocab=llama_model_get_vocab(net.model);
        for(int i=0;i<96;++i) {
            std::array<int,6> offsets{};
            for(int &x:offsets) require(bool(std::cin>>x) && x>0 && x<65536,"Invalid offset");
            int size=offsets.back();
            require(std::cin.get()=='\n',"Bad header");
            std::string text(size,' ');
            require(bool(std::cin.read(text.data(),size)),"Missing prompt");
            auto encode=[&](int n) {
                std::vector<int> ids(512);
                int m=llama_tokenize(vocab,text.data(),n,ids.data(),512,false,true);
                require(m>2 && m<=512,"Invalid prefix");
                ids.resize(m);
                return ids;
            };
            auto seq=encode(size);
            const int n=seq.size();
            require(seq[0]==1 && seq[1]==17 && seq[n-4]==34 && seq[n-1]==1058,"Unexpected template");
            std::vector<int> edges={0,2};
            for(int length:offsets) {
                auto prefix=encode(length);
                int pos=std::mismatch(prefix.begin(),prefix.end(),seq.begin(),seq.end()).first-prefix.begin();
                require(pos>edges.back() && int(prefix.size())-pos<=2,"Inexact boundary");
                edges.push_back(pos);
                std::cout<<pos<<' ';
            }
            require(edges.back()==n && edges.size()==8,"Incomplete partition");
            std::cout<<'\n';
            auto eval=[&](int a=0,int b=0,bool keep=false,bool self=false) {
                net.tap.begin=a; net.tap.end=b; net.tap.keep=keep; net.tap.self=self;
                return net.forward(seq);
            };
            auto report=[](const Floats & z) {
                std::cout<<top(z);
                for(int t:{19267,1488,57445,14089}) std::cout<<' '<<z[t];
                std::cout<<'\n';
            };
            auto original=eval();
            require(eval(0,0,false,true)==original,"Self replay failed");
            report(original);
            report(eval(0,n));
            for(size_t j=0;j+1<edges.size();++j) {
                report(eval(edges[j],edges[j+1]));
                report(eval(edges[j],edges[j+1],true));
            }
            require(eval()==original,"Rollback changed logits");
            if(i%8==7) std::cerr<<"Completed "<<i+1<<"/96"<<std::endl;
        }
        std::string extra;
        require(!(std::cin>>extra),"Extra prompts");
        std::cout<<"RESTORED"<<std::endl;
    }
    llama_backend_free();
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
