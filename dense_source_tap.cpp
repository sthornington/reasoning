// Inspect or replace one final-position query or attention output per prompt.
#include "network_head.h"
#include <fstream>
#include <array>
#include <cstdio>

constexpr int L=26, D=128, Q=32*D, K=8*D, Width=Q+3*K+Q;
struct Tap {
    int n=0, where=-1, head=-1, mode=-1;
    bool seen=false, verbose=true;
    const Floats *write=nullptr;
    std::array<int,3> cells{};
    std::array<int,L> visits{};
    Floats buf=Floats(L*Width);
};

static bool hook(ggml_tensor *t, bool ask, void *raw) {
    auto &v=*static_cast<Tap*>(raw);
    int layer=-1,kind=-1;
    if(t->op==GGML_OP_ROPE && std::sscanf(t->name,"Qcur-%d",&layer)==1) kind=0;
    else if(t->op==GGML_OP_ROPE && std::sscanf(t->name,"Kcur-%d",&layer)==1) kind=1;
    else if(std::sscanf(t->name,"kqv_out-%d",&layer)==1) kind=2;
    if(ask) {
        if(v.verbose && (std::strstr(t->name,"cur-0") || std::strstr(t->name,"kqv_out-0")))
            std::cerr<<t->name<<" "<<ggml_op_name(t->op)<<" "<<t->ne[0]<<" "<<t->ne[1]<<" "<<t->ne[2]<<" "<<t->ne[3]<<"\n";
        return kind!=-1;
    }
    require(kind>=0 && layer>=0 && layer<L,"Unknown attention node");
    const int width=kind==1 ? K:Q;
    require(ggml_is_contiguous(t) && t->type==GGML_TYPE_F32 && ggml_nelements(t)==width*v.n &&
        ((kind==2 && t->ne[0]==Q) || (kind!=2 && t->ne[0]==D && t->ne[1]*D==width)),
        "Unexpected attention layout");
    int bit=1<<kind;
    require(!(v.visits[layer]&bit),"Repeated site");
    v.visits[layer]|=bit;
    float *base=v.buf.data()+layer*Width;
    if(kind==1) {
        for(int i=0;i<3;i++) ggml_backend_tensor_get(t,base+Q+i*K,v.cells[i]*K*sizeof(float),K*sizeof(float));
    } else {
        const size_t off=(v.n-1)*Q*sizeof(float);
        ggml_backend_tensor_get(t,base+(kind==2?Q+3*K:0),off,Q*sizeof(float));
        if(v.where==layer && v.mode==kind) {
            require(v.write && v.write->size()==D && v.head>=0 && v.head<32,"Missing replacement");
            ggml_backend_tensor_set(t,v.write->data(),off+v.head*D*sizeof(float),D*sizeof(float));
        }
    }
    v.seen=true;
    return true;
}
#include "network_body.h"

static void run(Network &net,std::ofstream &out) {
    int n;
    std::string file;
    require(bool(std::cin>>n>>file) && n>0 && n<=768,"Bad count");
    auto &v=net.tap;
    std::ifstream patches;
    int layer=-1;
    if(file!="-"){
        require(bool(std::cin>>layer>>v.head) && layer>=0 && layer<L && v.head>=0 && v.head<32,"Bad patch site");
        patches.open(file,std::ios::binary);
        require(bool(patches),"Missing patch file");
    }
    std::array<int,10> digits;
    auto *vocab=llama_model_get_vocab(net.model);
    for(int i=0;i<10;i++){
        char c='0'+i;
        require(llama_tokenize(vocab,&c,1,&digits[i],1,false,false)==1 && digits[i]==1048+i,"Bad digit id");
    }
    std::cout<<std::setprecision(10);
    for(int i=0;i<n;i++){
        int len;
        require(bool(std::cin>>len) && len>5 && len<=512,"Invalid prompt length");
        for(auto &j:v.cells) require(bool(std::cin>>j) && j>=2 && j<len-8,"Bad digit position");
        std::vector<int> seq(len);
        for(auto &x:seq) require(bool(std::cin>>x) && x>=0 && x<Vocab,"Invalid token");
        for(int j:v.cells) require(seq[j]>=1048 && seq[j]<=1057 && seq[j-1]==1046,"Not a decimal digit");
        auto eval=[&](int mode,const Floats *change) {
            v.visits.fill(0);
            v.mode=mode;
            v.where=layer;
            auto logits=net.forward(seq,change);
            for(auto mask:v.visits) require(mask==7,"Missing attention state");
            for(float x:v.buf) require(std::isfinite(x),"Invalid attention record");
            v.verbose=false;
            return logits;
        };
        auto show=[&](const Floats &logits) {
            std::cout<<top(logits);
            for(int id:digits) std::cout<<" "<<logits[id];
            std::cout<<"\n";
        };
        auto initial=eval(-1,nullptr);
        show(initial);
        if(layer<0) {
            out.write(reinterpret_cast<const char*>(v.buf.data()),v.buf.size()*sizeof(float));
            require(bool(out),"Incomplete attention record");
            if(i%24==0 || i+1==n){
                auto prior=v.buf;
                require(initial==eval(-1,nullptr) && prior==v.buf,"Failed repeat");
            }
        } else {
            auto orig=v.buf;
            for(int a=0;a<4;a++){
                Floats change(D);
                require(bool(patches.read(reinterpret_cast<char*>(change.data()),D*sizeof(float))),"Short donor data");
                for(float x:change) require(std::isfinite(x),"Invalid replacement");
                auto scores=eval(a<2?0:2,&change);
                int end=layer*Width+Q+3*K;
                require(std::equal(orig.begin(),orig.begin()+end,v.buf.begin()),"Upstream queries or keys changed");
                auto x=orig.begin()+end, y=v.buf.begin()+end;
                require(std::equal(x,x+v.head*D,y) && std::equal(x+(v.head+1)*D,x+Q,y+(v.head+1)*D),"Unrelated head changed");
                show(scores);
            }
            require(initial==eval(-1,nullptr) && orig==v.buf,"Failed rollback");
        }
    }
    if(layer>=0) require(patches.peek()==EOF,"Extra patches");
    std::string other;
    require(!(std::cin>>other),"Trailing histories");
}
