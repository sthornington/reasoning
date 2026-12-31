// Cross a learned edit before the card digit with three ways to process its suffix.
#include "paired.inc"

namespace scope {
enum Mode { capture, off, prefix, suffix, whole, donor, mixed };
Mode current=capture;
Bank states;
int count=0;

static int delta(ggml_tensor *t){
    if(t->op!=GGML_OP_SCALE || t->src[0]->op!=GGML_OP_MUL_MAT) return -1;
    const char *w=t->src[0]->src[0]->name;
    int layer=-1;
    if(std::sscanf(w,"blk.%d",&layer)!=1 ||
       std::string(w)!="blk."+std::to_string(layer)+".attn_v.weight.lora_b") return -1;
    return layer;
}
}

static bool observe(ggml_tensor *t,bool ask,void *raw){
    using namespace scope;
    auto &s=*static_cast<State *>(raw);
    const int edit=delta(t);
    int layer=-1;
    int key=std::sscanf(t->name,"Kcur-%d",&layer)==1 ? 0 :
        std::sscanf(t->name,"Vcur-%d",&layer)==1 ? 1 : -1;
    bool add=key==1 && current!=capture && layer>0;
    bool projection=key>=0 && t->ne[0]==D && t->op==(add?GGML_OP_ADD:GGML_OP_MUL_MAT);
    if(ask) return edit>=0 || projection;
    check(t->ne[0]==D && t->ne[1]==2*s.n && ggml_nelements(t)==2*s.n*D &&
          t->type==GGML_TYPE_F32 && ggml_is_contiguous(t),"Unexpected value shape");
    if(edit>=0){
        check(current!=capture && edit==++count && edit<L,"Incorrect adapter order");
        bool before=current==prefix || current==whole || current==mixed;
        bool after=current==suffix || current==whole;
        Vec zeros(s.n*D,0);
        for(int i=0;i<2;i++){
            const size_t origin=i*s.n*D*sizeof(float);
            const size_t split=s.start*D*sizeof(float);
            if(!before) ggml_backend_tensor_set(t,zeros.data(),origin,split);
            if(!after) ggml_backend_tensor_set(t,zeros.data(),origin+split,(s.n-s.start)*D*sizeof(float));
        }
        return true;
    }
    check(projection && layer>=0 && layer<L && !s.seen[layer*2+key],"Wrong attention projection");
    s.seen[layer*2+key]=true;
    if(key==0 || layer==0) return true;
    if(add) check(count==layer && delta(t->src[1])==layer,"Missing live edit");
    const int m=(s.n-s.start)*D;
    for(int i=0;i<2;i++){
        auto &v=states[layer*2+i];
        size_t off=(i*s.n+s.start)*D*sizeof(float);
        if(current==capture){
            v.resize(m);
            ggml_backend_tensor_get(t,v.data(),off,m*sizeof(float));
            for(float f:v) check(std::isfinite(f),"Invalid value");
        }else if(current==donor || current==mixed){
            check(int(v.size())==m,"Wrong value length");
            ggml_backend_tensor_set(t,v.data(),off,m*sizeof(float));
        }
    }
    return true;
}

int main(int argc,char **argv) try {
    using namespace scope;
    int n;
    uint64_t large,small;
    check(argc==5 && bool(std::cin>>n>>large>>small) && n==192,"Invalid request");
    llama_backend_init();
    {
        Model wide(argv[1],argv[2],large), student(argv[3],argv[4],small);
        std::cout<<std::setprecision(10);
        for(int i=0;i<n;i++){
            int size,pos;
            check(bool(std::cin>>size>>pos) && size>8 && size<=256,"Length");
            Pair p;
            for(auto &seq:p){
                seq.resize(size);
                for(auto &tok:seq) check(bool(std::cin>>tok),"Short sequence");
            }
            for(int flip=0;flip<2;flip++){
                auto run=[&](Mode action){
                    count=0;
                    current=action;
                    auto ans=(action==capture?wide:student).run(p,pos);
                    check(count==(action==capture?0:L-1),"Missing adapter");
                    if(flip) std::swap(ans[0],ans[1]);
                    return ans;
                };
                show(run(capture));
                auto baseline=run(off);
                show(baseline);
                for(auto m:{prefix,suffix,whole,donor,mixed}) show(run(m));
                check(baseline==run(off),"Incomplete recovery");
                std::swap(p[0],p[1]);
            }
            std::cout<<std::endl;
        }
        std::string other;
        check(!(std::cin>>other),"Trailing request");
    }
    llama_backend_free();
    return 0;
} catch(const std::exception &e){
    std::cerr<<e.what()<<"\n";
    return 1;
}
