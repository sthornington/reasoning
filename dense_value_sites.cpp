// Reuse the exact ranking and the paired runner used to record training states.
#include "selector.inc"

namespace sites {
enum Treatment { none, all, top, rest, rotated, exchanged };
Treatment current=none;
int writes=0;

void patch(ggml_tensor *t, State &s, int l) {
    const auto &idx=lesson::selected[l];
    const auto &bank=lesson::values[l];
    const int n=s.n-s.start;
    check(n==62 && idx[2]==n-1 && idx[0]!=idx[1] && idx[0]>=0 && idx[1]>=0 &&
          idx[0]<n-1 && idx[1]<n-1, "Unexpected position");
    std::array<bool,62> selected{};
    for(int p:idx){
        if(current==rotated && p<n-1) p=(p+30)%(n-1);
        selected[p]=true;
    }
    int changed=0;
    // Send contiguous ranges only. Unselected positions are left untouched.
    for(int p=0;p<n;){
        auto active=[&](int j){
            return current==all || (selected[j]!=(current==rest));
        };
        if(!active(p)){ ++p; continue; }
        int a=p;
        do { ++p; } while(p<n && active(p));
        changed+=p-a;
        for(int seq=0;seq<2;seq++){
            const auto &v=bank[seq^(current==exchanged)];
            check(int(v.size())==n*D,"Unaligned donor");
            ggml_backend_tensor_set(t,v.data()+a*D,(seq*s.n+s.start+a)*D*sizeof(float),
                                    (p-a)*D*sizeof(float));
        }
    }
    check(changed==(current==all?n:current==rest?n-3:3),"Wrong mask cardinality");
    ++writes;
}
}

static bool observe(ggml_tensor *t,bool ask,void *raw){
    bool accepted=hook(t,ask,raw);
    if(ask) return accepted;
    int layer=-1;
    if(std::sscanf(t->name,"Vcur-%d",&layer)==1 && layer>0){
        auto &s=*static_cast<State*>(raw);
        if(sites::current!=sites::none) sites::patch(t,s,layer);
        else if(lesson::action!=lesson::plain) lesson::collect(t,s,layer);
    }
    return accepted;
}

int main(int argc,char **argv) try {
    using namespace sites;
    int n;
    uint64_t donor,receiver;
    check(argc==5 && bool(std::cin>>n>>donor>>receiver) && n==192,"Invalid request");
    llama_backend_init();
    {
        Model wide(argv[1],argv[2],donor), student(argv[3],argv[4],receiver);
        std::cout<<std::setprecision(10);
        for(int i=0;i<n;i++){
            int size,pos;
            check(bool(std::cin>>size>>pos) && size>62 && size<=256 && size-pos==62,"Length");
            Pair pair;
            for(auto &seq:pair){
                seq.resize(size);
                for(auto &tok:seq) check(bool(std::cin>>tok),"Short sequence");
            }
            decltype(lesson::selected) fixed{};
            int orderChanges=0;
            for(int flip=0;flip<2;flip++){
                auto report=[&](Scores v){
                    if(flip) std::swap(v[0],v[1]);
                    show(v);
                };
                current=none;
                lesson::action=lesson::teacher;
                report(wide.run(pair,pos));
                lesson::action=lesson::original;
                auto original=student.run(pair,pos);
                report(original);
                if(!flip) fixed=lesson::selected;
                else {
                    for(int l=1;l<L;l++) orderChanges+=fixed[l]!=lesson::selected[l];
                    lesson::selected=fixed;
                }
                lesson::action=lesson::plain;
                for(auto mode:{all,top,rest,rotated,exchanged}){
                    current=mode;
                    writes=0;
                    report(student.run(pair,pos));
                    check(writes==L-1,"Missing value sites");
                }
                current=none;
                check(student.run(pair,pos)==original,"Failed rollback");
                std::swap(pair[0],pair[1]);
            }
            std::cout<<orderChanges;
            for(int l=1;l<L;l++) for(int p:fixed[l]) std::cout<<" "<<p;
            std::cout<<std::endl;
        }
        std::string extra;
        check(!(std::cin>>extra),"Trailing input");
    }
    llama_backend_free();
    return 0;
} catch(const std::exception &e){
    std::cerr<<e.what()<<"\n";
    return 1;
}
