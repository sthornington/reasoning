// Split the final down projection at the actual base and scaled LoRA tensors.
#include "network_head.h"
#include <array>
#include <fstream>

constexpr int D=128,Q=4096,FF=4864,Layers=26,Width=2*Q+3072;
enum {Mixed,Input,Feature,Base,Adapter,Output,Count};
using States=std::array<Floats,Count>;
struct Tap {
    bool seen=false;
    int n=0,mask=0,head=-1,dose=1,freeze=0;
    const Floats *write=nullptr;
    States x={Floats(Q),Floats(Hidden),Floats(FF),Floats(Hidden),Floats(Hidden),Floats(Hidden)},original;
};

static int site(ggml_tensor *t) {
    if(!std::strcmp(t->name,"kqv_out-25")) return Mixed;
    if(!std::strcmp(t->name,"ffn_inp-25")) return Input;
    if(!std::strcmp(t->name,"ffn_swiglu-25")) return Feature;
    if(!std::strcmp(t->name,"l_out-25")) return Output;
    if(t->op==GGML_OP_MUL_MAT && !std::strcmp(t->src[0]->name,"blk.25.ffn_down.weight"))
        return Base;
    if(t->op==GGML_OP_SCALE && t->src[0]->op==GGML_OP_MUL_MAT &&
       !std::strcmp(t->src[0]->src[0]->name,"blk.25.ffn_down.weight.lora_b"))
        return Adapter;
    return -1;
}

static bool hook(ggml_tensor *t,bool ask,void *raw) {
    auto &v=*static_cast<Tap *>(raw);
    int slot=site(t);
    if(ask) return slot>=0;
    require(slot>=0 && !(v.mask&(1<<slot)) && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t),"Bad branch site");
    auto &x=v.x[slot];
    require(t->ne[0]==int(x.size()) && (t->ne[1]==1||t->ne[1]==v.n)
          && ggml_nelements(t)==t->ne[1]*t->ne[0],"Wrong branch shape");
    size_t size=x.size()*sizeof(float),off=(t->ne[1]-1)*size;
    ggml_backend_tensor_get(t,x.data(),off,size);
    for(auto f:x) require(std::isfinite(f),"Nonfinite activity");
    if(slot==Mixed && v.dose!=1) {
        Floats z(D);
        for(int i=0;i<D;i++) z[i]=v.dose*x[v.head*D+i];
        ggml_backend_tensor_set(t,z.data(),off+v.head*D*sizeof(float),D*sizeof(float));
    }
    if(v.freeze&(1<<slot)) {
        require((slot==Base||slot==Adapter) && v.original[slot].size()==x.size(),"Wrong restoration site");
        ggml_backend_tensor_set(t,v.original[slot].data(),off,size);
    }
    v.mask|=1<<slot;
    v.seen=v.mask==(1<<Count)-1;
    return true;
}
#include "network_body.h"

static void run(Network &net,std::ofstream &out){
    int n,layer;
    auto &v=net.tap;
    std::string src;
    require(bool(std::cin>>n>>src>>layer>>v.head) && n==384 && layer==25 && v.head==24,"Wrong selection");
    std::ifstream bank(src,std::ios::binary);
    require(bool(bank),"Missing baseline");
    std::cout<<std::setprecision(10);
    double error=0;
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
        auto eval=[&](int dose,int freeze){
            v.mask=0; v.freeze=freeze; v.dose=dose;
            auto scores=net.forward(seq);
            const auto &x=v.x;
            require(v.seen && expected==x[Mixed],"Changed baseline or missing projection");
            auto &a=(freeze&(1<<Base)?v.original:x)[Base];
            auto &b=(freeze&(1<<Adapter)?v.original:x)[Adapter];
            for(int k=0;k<Hidden;k++){
                double total=double(a[k])+b[k]+x[Input][k];
                double scale=1.+std::abs(a[k])+std::abs(b[k])+std::abs(x[Input][k]);
                error=std::max(error,std::abs(total-x[Output][k])/scale);
            }
            require(error<=1.e-6,"Invalid decomposition");
            return scores;
        };
        auto dump=[&](){
            for(auto s:{Feature,Base,Adapter,Input,Output})
                out.write(reinterpret_cast<const char*>(v.x[s].data()),v.x[s].size()*sizeof(float));
        };
        auto show=[](const Floats &scores){
            std::cout<<top(scores);
            for(int id=1048;id<1058;id++) std::cout<<" "<<scores[id];
            std::cout<<"\n";
        };
        auto reference=[&](const Floats &scores){
            int32_t id=top(scores);
            out.write(reinterpret_cast<const char*>(&id),4);
            out.write(reinterpret_cast<const char*>(scores.data()+1048),10*4);
        };
        auto original=eval(1,0);
        v.original=v.x;
        show(original);
        dump();
        for(int dose:{0,2}){
            reference(eval(dose,0));
            dump();
            auto before=v.x;
            for(int flags:{1<<Base,1<<Adapter,(1<<Base)|(1<<Adapter)}){
                auto scores=eval(dose,flags);
                for(int k=0;k<Output;k++) require(before[k]==v.x[k],"Unrelated change at projection");
                if(flags==((1<<Base)|(1<<Adapter))) reference(scores);
                else show(scores);
            }
        }
        require(original==eval(1,0) && v.original==v.x,"Changed after restoring");
        require(bool(out),"Failed to save branch comparison");
    }
    out.write(reinterpret_cast<const char*>(&error),sizeof(error));
    std::string extra;
    require(!(std::cin>>extra),"Trailing input");
}
