// The build includes a copy of the paired runner with this callback substituted.
#include <fstream>
#include "pair.inc"

namespace lesson {
constexpr int H=3072;
enum Mode { plain, teacher, original, contrast, center, full, swapped };
Mode action=plain;
bool record=false;
std::ofstream file;
std::array<std::array<Vec,2>,L> values;
std::array<std::array<int,3>,L> selected;
int next=1;

void put(const float *x, int n) {
    for(int i=0;i<n;++i) check(std::isfinite(x[i]),"Invalid training state");
    file.write(reinterpret_cast<const char *>(x),sizeof(float)*n);
    check(bool(file),"Cannot save states");
}

void collect(ggml_tensor *t, State &s, int l) {
    int m=(s.n-s.start)*D;
    std::array<Vec,2> v;
    for(int i=0;i<2;i++){
        v[i].resize(m);
        ggml_backend_tensor_get(t,v[i].data(),(i*s.n+s.start)*D*sizeof(float),m*sizeof(float));
    }
    auto &w=values[l];
    if(action==teacher){
        w=std::move(v);
        return;
    }
    check(int(w[0].size())==m && int(w[1].size())==m,"Wrong target size");
    Vec diff(m), mean(m);
    for(int i=0;i<m;i++){
        diff[i]=.5f*((w[0][i]-w[1][i])-(v[0][i]-v[1][i]));
        mean[i]=float(.5*((double(w[0][i])-v[0][i])+(double(w[1][i])-v[1][i])));
    }
    if(action==original){
        std::vector<std::pair<double,int>> energy;
        for(int i=0;i<m/D-1;i++){
            double norm=0;
            for(int j=i*D;j<(i+1)*D;j++) norm+=double(diff[j])*diff[j];
            check(std::isfinite(norm),"Bad contrast");
            energy.emplace_back(-norm,i);
        }
        check(energy.size()>=2,"Short suffix");
        std::sort(energy.begin(),energy.end());
        selected[l]={energy[0].second,energy[1].second,m/D-1};
        return;
    }
    if(record && (action==contrast || action==full)){
        auto *x=t->src[1];
        std::string name="blk."+std::to_string(l)+".attn_v.weight";
        check(t->src[0] && name==t->src[0]->name && x && x->type==GGML_TYPE_F32 &&
              x->ne[0]==H && ggml_nelements(x)==2*s.n*H && ggml_is_contiguous(x) &&
              l==next++,"Unexpected value input, weight or order");
        Vec inputs(2*s.n*H);
        ggml_backend_tensor_get(x,inputs.data(),0,inputs.size()*sizeof(float));
        for(int p:selected[l]){
            float index=float(p);
            put(&index,1);
            for(int j=0;j<2;j++) put(inputs.data()+(j*s.n+s.start+p)*H,H);
            put(diff.data()+p*D,D);
            if(action==full) put(mean.data()+p*D,D);
        }
        put(inputs.data()+(s.start-1)*H,H);
    }
    if(action==contrast) return; // The original hook makes this intervention.
    for(int i=0;i<2;i++){
        if(action==center){
            for(int j=0;j<m;j++) v[i][j]+=mean[j];
        }else v[i]=w[i^(action==swapped)];
        ggml_backend_tensor_set(t,v[i].data(),(i*s.n+s.start)*D*sizeof(float),m*sizeof(float));
    }
}
}

static bool observe(ggml_tensor *t,bool ask,void *raw){
    using namespace lesson;
    if(!ask && action!=plain){
        int l=-1;
        if(std::sscanf(t->name,"Vcur-%d",&l)==1 && l>0){
            auto &s=*static_cast<State*>(raw);
            check(l<L && t->type==GGML_TYPE_F32 && t->ne[0]==D &&
                  t->ne[1]==2*s.n && ggml_is_contiguous(t),"Wrong value node");
            collect(t,s,l);
        }
    }
    return hook(t,ask,raw);
}

int main(int argc,char **argv) try {
    using namespace lesson;
    int n;
    uint64_t donor,receiver;
    check(argc==6 && bool(std::cin>>n>>donor>>receiver) && n==192,"Invalid request");
    file.open(argv[5],std::ios::binary);
    check(bool(file),"Missing trace");
    llama_backend_init();
    {
        Model wide(argv[1],argv[2],donor), small(argv[3],argv[4],receiver);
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
                Bank w,b;
                record=!flip;
                action=teacher;
                auto a=wide.run(p,pos,&w);
                action=original;
                auto x=small.run(p,pos,&b);
                auto report=[&](Scores y){
                    if(flip) std::swap(y[0],y[1]);
                    show(y);
                };
                report(a); report(x);
                action=plain;
                check(w[0]==b[0] && w[1]==b[1],"Unmatched projections");
                check(x==small.run(p,pos,nullptr,&b,3),"Self replay failed");
                for(Mode mode:{contrast,center,full,swapped}){
                    action=mode;
                    next=1;
                    report(mode==contrast ? small.run(p,pos,nullptr,&w,2) : small.run(p,pos));
                    if(record && (mode==contrast || mode==full)) check(next==L,"Missing layer");
                }
                action=plain;
                check(x==small.run(p,pos),"Failed recovery");
                std::swap(p[0],p[1]);
            }
            std::cout<<std::endl;
        }
        std::string end;
        check(!(std::cin>>end),"Trailing request");
    }
    llama_backend_free();
    file.close();
    check(bool(file),"Trace incomplete");
    return 0;
} catch(const std::exception &e){
    std::cerr<<e.what()<<"\n";
    return 1;
}
