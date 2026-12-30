// Probe one deployed model at a time. The program never receives answers or group assignments.
#include "network_head.h"
#include <fstream>
#include <array>

constexpr int FF=8448, Depth=26;
struct Tap {
    int n=0, observed=0, layer=-1, prompt=0;
    bool seen=false, all=false, keep=false;
    const Floats * write=nullptr;
    Floats data;
    std::vector<std::pair<int, float>> gains;
};
static bool hook(ggml_tensor * t,bool ask,void * opaque) {
    auto & v=*static_cast<Tap *>(opaque);
    int i=v.observed/2;
    bool branch=v.observed%2==0;
    auto name=std::string(branch ? "ffn_swiglu-" : "l_out-")+std::to_string(i);
    bool use=i<Depth && t->name==name;
    if(ask) return use;
    int width=branch ? FF:Hidden, rows=i==Depth-1 ? 1:v.n;
    require(use && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
            t->ne[0]==width && ggml_nelements(t)==width*rows,"Invalid activation");
    size_t bytes=width*sizeof(float);
    if (v.keep) {
        auto pos=v.data.size();
        v.data.resize(pos+width);
        ggml_backend_tensor_get(t,v.data.data()+pos,(rows-1)*bytes,bytes);
    }
    if (branch && i==v.layer && (v.all || rows>1 || v.n==v.prompt)) {
        size_t start=v.all || rows==1 ? 0:v.prompt-1;
        Floats act((v.all ? rows:1)*width);
        ggml_backend_tensor_get(t,act.data(),start*bytes,act.size()*sizeof(float));
        for(size_t j=0;j<act.size();j+=width)
            for(auto [id,g]:v.gains) act[j+id]*=g;
        ggml_backend_tensor_set(t,act.data(),start*bytes,act.size()*sizeof(float));
    }
    v.seen=++v.observed==2*Depth;
    return true;
}
#include "network_body.h"

static void run(Network & net,std::ofstream & raw) {
    auto & tap=net.tap;
    auto * vocab=llama_model_get_vocab(net.model);
    int n,keep,layer,scope,number;
    require(bool(std::cin>>n>>keep>>layer>>scope>>number) && n>=1 && n<=512 &&
            keep>=0 && keep<=n && layer>=-1 && layer<Depth && (scope==0 || scope==1) &&
            number>=0 && number<=FF && ((layer==-1)==(number==0)),"Wrong probe");
    tap.layer=layer;
    tap.all=scope;
    int previous=-1;
    for(int i=0;i<number;++i) {
        int id;
        float gain;
        require(bool(std::cin>>id>>gain) && id>previous && id<FF &&
             gain>=0.5f && gain<=1.5f && gain!=1,"Invalid channel");
        tap.gains.emplace_back(id,gain);
        previous=id;
    }
    std::array<int,26> letters;
    for(int k=0;k<26;++k) {
        char word[]={' ',char('A'+k)};
        require(llama_tokenize(vocab,word,2,&letters[k],1,false,false)==1,"Not one token");
    }
    std::cout<<std::setprecision(10);
    for(int id:letters) std::cout<<id<<' ';
    std::cout<<'\n';
    for(int i=0;i<n;++i) {
        int size;
        require(bool(std::cin>>size) && size>0 && size<65536 && std::cin.get()=='\n',"Bad prompt size");
        std::string text(size,' ');
        require(bool(std::cin.read(text.data(),size)),"Short prompt");
        std::vector<int> ids(512);
        int len=llama_tokenize(vocab,text.data(),size,ids.data(),512,false,true);
        require(len>6 && len<512 && ids[0]==1 && ids[1]==17 && ids[len-4]==34 &&
                ids[len-3]==35 && ids[len-2]==6566 && ids[len-1]==1058,"Wrong reply format");
        ids.resize(len);
        tap.prompt=len;
        tap.keep=i<keep;
        auto eval=[&](){
            tap.observed=0;
            tap.data.clear();
            return net.forward(ids);
        };
        auto scores=eval();
        if(i%96==0 || i==n-1) {
            auto earlier=tap.data;
            require(scores==eval() && earlier==tap.data,"Incomplete replay");
        }
        if(tap.keep) {
            require(tap.data.size()==size_t(Depth)*(FF+Hidden),"Missing states");
            for(float x:tap.data) require(std::isfinite(x),"Invalid state");
            require(bool(raw.write(reinterpret_cast<const char *>(tap.data.data()),tap.data.size()*sizeof(float))),"Changed write");
        }
        int first=top(scores), second=-1;
        if(!keep && std::find(letters.begin(),letters.end(),first)!=letters.end()) {
            ids.push_back(first);
            second=top(eval());
            if(i%96==0 || i==n-1) require(top(eval())==second,"Unstable ending");
        }
        require(llama_vocab_eos(vocab)==2,"Wrong EOS");
        std::cout<<i<<' '<<len<<' '<<first<<' '<<second;
        for(int id:letters) std::cout<<' '<<scores[id];
        std::cout<<'\n';
    }
    std::string remaining;
    require(!(std::cin>>remaining),"Trailing prompts");
}
int main(int argc,char **argv) try {
    require(argc==4 && (!std::strcmp(argv[3],"cpu") || !std::strcmp(argv[3],"gpu")),"Arguments");
    llama_backend_init();
    {
        Network net(argv[1],0,!std::strcmp(argv[3],"cpu"));
        std::ofstream out(argv[2],std::ios::binary);
        run(net,out);
        out.close();
        require(bool(out),"Incomplete output");
    }
    llama_backend_free();
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
