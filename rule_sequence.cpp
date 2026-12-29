// Use the current input to each bypassed block. The native comparison disables
// callbacks and loads a physically smaller file in an independent process.
#include "bypass.h"
#include <chrono>

using Clock=std::chrono::steady_clock;
using Predictions=std::vector<Floats>;

struct Example {
    std::vector<int> seq,target;
    Predictions original;
    std::vector<double> logz;
    std::vector<std::vector<double>> probs;
    double elapsed=0;

    void read() {
        int n,m;
        require(bool(std::cin>>n>>m) && n>=3 && m>=2 && m<=96 && n+m-1<=512,"Bad example");
        seq.resize(n);
        target.resize(m);
        for(auto *vec:{&seq,&target}) for(int &v:*vec)
            require(bool(std::cin>>v) && v>=0 && v<Vocab,"Invalid token");
        require(target.back()==2 && std::count(target.begin(),target.end(),2)==1,"Missing stop");
        seq.insert(seq.end(),target.begin(),target.end()-1);
    }

    Predictions score(Network &net,unsigned mask=0,bool self=false) {
        auto &tap=net.tap;
        tap.next=5;
        tap.mask=mask;
        tap.self=self;
        tap.state.clear();
        tap.n=int(seq.size());
        tap.seen=false;
        tap.write=nullptr;
        int count=int(target.size());
        llama_batch_ext_clear(net.batch);
        for(int i=0;i<tap.n;++i) {
            int id=llama_batch_ext_add_token(net.batch,0,seq[i]);
            llama_pos pos=i;
            require(id>=0 && llama_batch_ext_set_pos(net.batch,id,&pos) &&
                    llama_batch_ext_set_output_logits(net.batch,id,i>=tap.n-count),"Bad input");
        }
        llama_memory_clear(llama_get_memory(net.ctx),true);
        auto start=Clock::now();
        require(llama_process(net.ctx,LLAMA_PROCESS_TYPE_DECODE,net.batch)==0 &&
                (net.native ? !tap.seen : tap.seen),"Incorrect callback state");
        Predictions rows(count);
        for(int k=0;k<count;++k) {
            auto *p=llama_get_logits_ith(net.ctx,k-count);
            require(p && p==llama_get_logits_ith(net.ctx,tap.n-count+k),"Bad output order");
            rows[k].assign(p,p+Vocab);
        }
        elapsed=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        for(const auto &row:rows) for(float x:row) require(std::isfinite(x),"Invalid logits");
        return rows;
    }

    void baseline(Network &net) {
        original=score(net);
        if(!net.native) require(score(net,0,true)==original,"Self substitution failed");
        for(auto &row:original) {
            double z=normalizer(row);
            logz.push_back(z);
            probs.emplace_back(Vocab);
            for(int i=0;i<Vocab;++i) probs.back()[i]=std::exp(double(row[i])-z);
        }
    }

    void emit(const Predictions &rows) const {
        std::cout<<elapsed;
        for(size_t j=0;j<rows.size();++j) {
            const auto &row=rows[j];
            double z=normalizer(row),d=z-logz[j];
            for(int i=0;i<Vocab;++i)
                d+=probs[j][i]*(double(original[j][i])-row[i]);
            require(std::isfinite(d) && d>=-1.e-8,"Divergence out of range");
            std::cout<<' '<<top(row)<<' '<<std::max(0.,d)<<' '<<z-row[target[j]];
        }
        std::cout<<'\n';
    }
};

int main(int argc,char **argv) try {
    require(argc==3,"Expected parent and mode");
    const std::string mode(argv[2]);
    const bool native=mode=="native";
    require(native || mode=="scan","Unrecognized mode");
    int n;
    require(bool(std::cin>>n) && n>0 && n<=128,"Unexpected panel");
    std::vector<Example> examples(n);
    for(auto& e:examples) e.read();
    llama_backend_init();
    std::cout<<std::setprecision(12);
    {
        Network net(argv[1],0,native);
        for(auto &ex:examples) {
            ex.baseline(net);
            ex.emit(ex.original);
        }
        std::cout<<"READY"<<std::endl;
        int first,count,number=0;
        unsigned mask;
        while(true) {
            require(bool(std::cin>>first>>count>>mask),"Missing selection");
            if(!first && !count && !mask) break;
            require(first>=0 && count>0 && first+count<=n && mask && !(mask&~0x1ffffc0u)
                    && __builtin_popcount(mask)<=8,"Invalid intervention");
            if(native) {
                std::string path;
                require(bool(std::cin>>std::quoted(path)),"Missing native file");
                Network reduced(path.c_str(),__builtin_popcount(mask),true);
                for(int i=first;i<first+count;++i) examples[i].emit(examples[i].score(reduced));
            } else {
                for(int i=first;i<first+count;++i) examples[i].emit(examples[i].score(net,mask));
            }
            std::cout<<"DONE "<<first<<' '<<count<<' '<<mask<<std::endl;
            std::cerr<<"Verified intervention "<<++number<<" on "<<count<<" examples"<<std::endl;
        }
        for(auto &ex:examples) require(ex.score(net)==ex.original,"Rollback failed");
        std::cout<<"RESTORED"<<std::endl;
    }
    llama_backend_free();
    return 0;
} catch(const std::exception &e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
