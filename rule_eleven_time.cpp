// Mask one update before a prediction, then exchange features on matched displays.
#include "network_head.h"
#include <array>

enum Action {pass, all, earlier, last, replace_last};
struct Tap {
    int n=0, layer=0, branch=0, observed=0;
    bool seen=false;
    Action action=pass;
    const Floats *write=nullptr;
    std::array<Floats,2> read;
};

static bool hook(ggml_tensor * t, bool ask, void * opaque) {
    auto &v=*static_cast<Tap*>(opaque);
    int branch=v.observed;
    std::string key=std::string(branch ? "ffn_swiglu-" : "attn_out-")+std::to_string(v.layer);
    bool wanted=branch<2 && key==t->name;
    if(ask) return wanted;
    const int width=branch?8448:Hidden;
    require(wanted && ggml_is_contiguous(t) && t->type==GGML_TYPE_F32 &&
            t->ne[0]==width && t->ne[1]==v.n && ggml_nelements(t)==width*v.n,"Changed site");
    auto &dst=v.read[branch];
    dst.resize(width);
    size_t bytes=width*sizeof(float), offset=(v.n-1)*bytes;
    ggml_backend_tensor_get(t,dst.data(),offset,bytes);
    for(float x:dst) require(std::isfinite(x),"Nonfinite observation");
    if(v.branch==branch && v.action!=pass) {
        if(v.action==replace_last) {
            require(v.write && v.write->size()==size_t(width),"Bad donor");
            ggml_backend_tensor_set(t,v.write->data(),offset,bytes);
        } else {
            int n=v.action==last?1:v.action==earlier?v.n-1:v.n;
            Floats zero(n*width,0);
            ggml_backend_tensor_set(t,zero.data(),v.action==last?offset:0,n*bytes);
        }
    }
    v.seen=++v.observed==2;
    return true;
}
#include "network_body.h"

static Floats score(Network &net,const std::vector<int>&seq,int branch=0,Action action=pass,const Floats *donor=nullptr) {
    auto & tap=net.tap;
    tap.observed=0;
    tap.branch=branch;
    tap.action=action;
    return net.forward(seq,donor);
}

static void record(const Floats & out) {
    std::cout<<top(out);
    for(int token:{19267,1488,57445,14089}) std::cout<<' '<<out[token];
    std::cout<<'\n';
}

int main(int argc, char **argv) try {
    require(argc==5,"Need parent, drop and two interventions");
    const int drop=std::stoi(argv[2]);
    require(drop==0 || drop==1,"Unexpected parent");
    constexpr int count=96;
    std::vector<std::vector<int>> seqs;
    std::vector<std::array<Floats,2>> states;
    std::vector<Floats> original;
    std::array<std::vector<Floats>,2> masked;
    std::cout<<std::setprecision(10);
    llama_backend_init();
    {
        Network net(argv[1],drop,false);
        net.tap.layer=11-drop;
        auto *vocab=llama_model_get_vocab(net.model);
        for(int i=0;i<count;++i) {
            int length;
            require(bool(std::cin>>length) && length>0 && length<65536 && std::cin.get()=='\n',"Invalid length");
            std::string text(length,' ');
            require(bool(std::cin.read(text.data(),length)),"Missing prompt");
            std::vector<int> seq(512);
            int n=llama_tokenize(vocab,text.data(),length,seq.data(),512,false,true);
            require(n>8 && n<=512 && seq[0]==1 && seq[1]==17 && seq[n-4]==34 && seq[n-3]==35 &&
                    seq[n-2]==6566 && seq[n-1]==1058,"Changed boundary");
            seq.resize(n);
            seqs.push_back(seq);
            original.push_back(score(net,seq));
            states.push_back(net.tap.read);
            record(original.back());
        }
        std::string extra;
        require(!(std::cin>>extra),"Extra cases");
        for(int b=0;b<2;++b) {
            for(int i=0;i<count;++i) {
                require(score(net,seqs[i],b,replace_last,&states[i][b])==original[i],"Self substitution failed");
                masked[b].push_back(score(net,seqs[i],b,all));
                record(masked[b].back());
                record(score(net,seqs[i],b,earlier));
                record(score(net,seqs[i],b,last));
                record(score(net,seqs[i],b,replace_last,&states[i^4][b]));
            }
            for(int start=0;start<count;start+=4) {
                for(int missing:{start,start+2}) {
                    int reading=start+3;
                    record(score(net,seqs[reading],b,replace_last,&states[missing][b]));
                    record(score(net,seqs[missing],b,replace_last,&states[reading][b]));
                }
            }
            for(int i=0;i<count;++i)
                require(score(net,seqs[i])==original[i],"Intervention did not roll back");
            std::cout<<"RESTORED "<<b<<std::endl;
        }
    }
    for(int b=0;b<2;++b) {
        Network net(argv[3+b],drop,false);
        net.tap.layer=11-drop;
        int equal=0,hits=0;
        double largest=0;
        for(int i=0;i<count;++i) {
            auto actual=score(net,seqs[i]);
            const auto &expected=masked[b][i];
            equal+=actual==expected;
            hits+=top(actual)==top(expected);
            for(int j=0;j<Vocab;++j)
                largest=std::max(largest,std::abs(double(actual[j])-expected[j]));
        }
        std::cout<<"PHYSICAL "<<b<<' '<<equal<<' '<<hits<<' '<<largest<<std::endl;
    }
    llama_backend_free();
    return 0;
} catch(const std::exception &e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
