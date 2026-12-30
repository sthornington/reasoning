// Intervene on one residual at the final prompt position. No solution labels enter here.
#include "network_head.h"
#include <array>
#include <fstream>

constexpr int Depth=26, Span=Hidden*Depth;
static const int widths[Depth]={COMPACT_WIDTHS};
struct Tap {
    bool small=false,seen=false;
    int n=0,stage=0,layer=-1;
    const Floats *write=nullptr;
    Floats branch=Floats(Span), feature, prior=Floats(Hidden), last=Floats(Hidden);
};

static bool hook(ggml_tensor *t,bool ask,void *raw) {
    auto &v=*static_cast<Tap *>(raw);
    int s=v.stage%3,i=v.stage/3;
    const char *name=s==0?"ffn_inp-":s==1?"ffn_swiglu-":"l_out-";
    bool want=i<Depth && t->name==name+std::to_string(i);
    if(ask) return want;
    int width=s==1 ? (v.small?widths[i]:8448) : Hidden;
    require(want && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0]==width &&
            (t->ne[1]==v.n || (i==Depth-1 && t->ne[1]==1)) &&
            ggml_nelements(t)==width*t->ne[1],"Wrong intermediate state");
    size_t bytes=sizeof(float)*width,off=(t->ne[1]-1)*bytes;
    if(s==0) ggml_backend_tensor_get(t,v.prior.data(),off,bytes);
    if(s==1 && v.small) {
        size_t n=v.feature.size();
        v.feature.resize(n+width);
        ggml_backend_tensor_get(t,v.feature.data()+n,off,bytes);
    }
    if(s==2) {
        ggml_backend_tensor_get(t,v.last.data(),off,bytes);
        for(int h=0;h<Hidden;h++) v.branch[i*Hidden+h]=v.last[h]-v.prior[h];
        if(i==v.layer) {
            require(v.write && v.write->size()==Hidden,"Wrong patch");
            for(int h=0;h<Hidden;h++) v.last[h]+=(*v.write)[h];
            ggml_backend_tensor_set(t,v.last.data(),off,bytes);
        }
    }
    v.seen=++v.stage==Depth*3;
    return true;
}
#include "network_body.h"

static void record(std::ofstream &out,const Floats &x) {
    for(float z:x) require(std::isfinite(z),"Nonfinite state");
    require(bool(out.write(reinterpret_cast<const char*>(x.data()),x.size()*4)),"Short write");
}
static void run(Network &net,const char *path,bool small) {
    int n,m;
    require(bool(std::cin>>n>>m) && n>0 && n<=1024 && m>=0 && m<=26,"Invalid dimensions");
    std::vector<int> layers(m);
    for(int &l:layers) require(bool(std::cin>>l) && l>=0 && l<Depth,"Bad layer");
    int yes,no;
    auto *vocab=llama_model_get_vocab(net.model);
    require(llama_tokenize(vocab," YES",4,&yes,1,false,false)==1 &&
            llama_tokenize(vocab," NO",3,&no,1,false,false)==1 &&
            yes==57445 && no==14089,"Changed answer labels");
    auto &v=net.tap;
    v.small=small;
    Floats empty(Hidden,0.f),patch(Hidden);
    std::ofstream out;
    std::ifstream in;
    if(m) in.open(path,std::ios::binary); else out.open(path,std::ios::binary);
    require(m ? in.good() : out.good(),"Invalid file");
    std::cout<<std::setprecision(10);
    for(int r=0;r<n;r++){
        int len;
        require(bool(std::cin>>len) && len!=0 && len>=-512 && len<=65536 && std::cin.get()=='\n',"Bad length");
        std::vector<int> seq(512);
        if(len<0){
            len=-len;
            for(int j=0;j<len;j++) require(bool(std::cin>>seq[j]) && seq[j]>=0 && seq[j]<Vocab,"Wrong token");
        }else{
            std::string s(len,' ');
            require(bool(std::cin.read(s.data(),len)),"Short input");
            len=llama_tokenize(vocab,s.data(),len,seq.data(),512,false,true);
            require(len>6 && len<=512 && seq[0]==1 && seq[1]==17 && seq[len-4]==34 &&
                    seq[len-3]==35 && seq[len-2]==6566 && seq[len-1]==1058,"Changed prompt template");
        }
        seq.resize(len);
        auto eval=[&](int i,const Floats *delta){
            v.stage=0; v.feature.clear(); v.layer=i;
            return net.forward(seq,delta);
        };
        auto emit_row=[&](int col,const Floats &scores){
            std::cout<<r<<' '<<col<<' '<<len<<' '<<top(scores)<<' '<<scores[yes]<<' '<<scores[no]<<'\n';
        };
        auto scores=eval(-1,nullptr);
        emit_row(-1,scores);
        auto b=v.branch,f=v.feature;
        if(!m) {record(out,b); record(out,f);}
        if(r%32==0 || r==n-1){
            require(scores==eval(r%Depth,&empty) && v.branch==b && v.feature==f,"Identity failed");
        }
        for(int k=0;k<m;k++){
            require(bool(in.read(reinterpret_cast<char*>(patch.data()),Hidden*4)),"Missing patch");
            for(float x:patch) require(std::isfinite(x),"Bad patch");
            emit_row(k,eval(layers[k],&patch));
        }
        if(m) require(scores==eval(-1,nullptr) && b==v.branch && f==v.feature,"Rollback failed");
    }
    if(m) require(in.peek()==EOF,"Unused patches");
    else {out.close();require(bool(out),"Incomplete capture");}
    std::string extra;
    require(!(std::cin>>extra),"Unused input");
}
int main(int argc,char **argv) try {
    require(argc==5 && (!std::strcmp(argv[3],"wide")||!std::strcmp(argv[3],"compact")) &&
            (!std::strcmp(argv[4],"gpu")||!std::strcmp(argv[4],"cpu")),"Bad arguments");
    bool small=!std::strcmp(argv[3],"compact");
    llama_backend_init();
    {Network net(argv[1],small?1:0,!std::strcmp(argv[4],"cpu")); run(net,argv[2],small);}
    llama_backend_free();
    return 0;
} catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
