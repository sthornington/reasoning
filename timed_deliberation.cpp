// Reuse the exact, fingerprinted Q4 row intervention from the direct test.
#define main timed_direct_main
#include "timed_rows.cpp"
#undef main

constexpr int Span=1024, Batch=24, Total=768, Cap=741;
const Tokens forced{35,6566,1058};

struct Boundary {
    int work=0;
    std::string state;
    int stop=0;
    int start=0; // cache position immediately before the boundary
    int remaining() const { return state=="closed" ? Total-stop : Budget; }
};

static std::vector<llama_token> step(Gain & gain, llama_batch_ext * batch, int n, int vocab) {
    require(llama_process(gain.ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Decode failed");
    Tokens result;
    for(int j=-n;j<0;++j) {
        const float * logits=llama_get_logits_ith(gain.ctx,j);
        require(logits,"Missing logits");
        auto best=std::max_element(logits,logits+vocab);
        require(std::isfinite(*best),"No finite maximum");
        result.push_back(llama_token(best-logits));
    }
    return result;
}

// Keep only the KV state. No working tokens leave this loop.
static std::vector<Boundary> think(Gain & gain, llama_batch_ext * batch, int vocab,
                                    const std::vector<Tokens> & prompts) {
    int n=int(prompts.size());
    std::vector<Boundary> info(n);
    gain.set(false);
    llama_memory_clear(llama_get_memory(gain.ctx),true);
    llama_batch_ext_clear(batch);
    std::vector<int> active;
    for(int i=0;i<n;++i) {
        auto & p=prompts[i];
        active.push_back(i);
        for(int j=0;j<int(p.size());++j) append(batch,p[j],i,j,j+1==int(p.size()));
        info[i].start=int(p.size());
    }
    for(int t=0;!active.empty();++t) {
        auto next=step(gain,batch,int(active.size()),vocab);
        // At the cap we have just cached the last work token. Ignore its logits.
        if(t==Cap) break;
        llama_batch_ext_clear(batch);
        std::vector<int> pending;
        for(int j=0;j<int(active.size());++j) {
            int i=active[j];
            auto & v=info[i];
            if(next[j]==35 || next[j]==2) {
                v.state=next[j]==35 ? "closed" : "early";
                v.stop=t+1+(next[j]==2 ? int(forced.size()) : 0);
            } else {
                append(batch,next[j],i,v.start++,true);
                pending.push_back(i);
                if(++v.work==Cap) {
                    v.state="limit";
                    v.stop=Cap+int(forced.size());
                }
            }
        }
        active.swap(pending);
    }
    for(auto & v:info) require(v.stop>0 && v.stop+v.remaining()<=Total,"Work overrun");
    return info;
}

static std::vector<Tokens> answer(Gain & gain, llama_batch_ext * batch, int vocab,
                                   const std::vector<Boundary> & info, int mode) {
    auto mem=llama_get_memory(gain.ctx);
    int n=int(info.size());
    std::vector<Tokens> result(n);
    llama_synchronize(gain.ctx);
    for(int i=0;i<n;++i) {
        int pos=info[i].start;
        require(llama_memory_seq_rm(mem,i,pos,-1) &&
                llama_memory_seq_pos_max(mem,i)==pos-1,"Could not restore work cache");
    }
    for(int t=0;t<Total;++t) {
        llama_batch_ext_clear(batch);
        std::vector<int> active;
        for(int i=0;i<n;++i) {
            auto & v=info[i];
            int len=v.state=="closed" ? 1 : int(forced.size());
            if(t>=v.remaining() || (t && result[i].back()==2)) continue;
            active.push_back(i);
            if(!t) {
                for(int j=0;j<len;++j) append(batch,forced[j],i,v.start+j,j+1==len);
            } else {
                append(batch,result[i].back(),i,v.start+len+t-1,true);
            }
        }
        if(active.empty()) break;
        gain.set(mode & (t ? 1 : 2));
        auto next=step(gain,batch,int(active.size()),vocab);
        for(int j=0;j<int(active.size());++j) result[active[j]].push_back(next[j]);
    }
    return result;
}

static void output(const llama_vocab * vocab, const Tokens & v, bool natural) {
    int begin=0;
    // Portable.decode scores only the suffix after the last voluntary close.
    if(natural) for(int j=0;j<int(v.size());++j) if(v[j]==35) begin=j+1;
    std::cout<<v.size()<<' '<<v.front()<<' '<<(v.back()==2)<<' ';
    if(v.back()!=2 || int(v.size())==begin+1) {
        std::cout<<"-\n";
        return;
    }
    int n=llama_detokenize(vocab,v.data()+begin,int(v.size())-begin-1,nullptr,0,false,false);
    require(n<=0 && n>=-16777216,"Unexpected detokenization size");
    std::vector<char> raw(-n);
    if(n==0) std::cout<<'-';
    else {
        int used=llama_detokenize(vocab,v.data()+begin,int(v.size())-begin-1,raw.data(),
                                  -n,false,false);
        require(used>=0 && used<=-n,"Detokenization failed");
        raw.resize(used);
        if(!used) std::cout<<'-';
        const char * hex="0123456789abcdef";
        for(unsigned char x:raw) std::cout<<hex[x>>4]<<hex[x&15];
    }
    std::cout<<'\n';
}

int main(int argc, char ** argv) try {
    require(argc==2,"Expected one model path");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;
    auto * model=llama_model_load_from_file(argv[1],mp);
    require(model && llama_model_n_params(model)==2692905984ULL,"Unexpected model");
    auto * vocab=llama_model_get_vocab(model);
    require(llama_vocab_eos(vocab)==2,"Unexpected EOS");
    int size=llama_vocab_n_tokens(vocab);
    auto cp=llama_context_default_params();
    cp.n_ctx=Batch*Span;
    cp.n_batch=Batch*(Span-Total);
    cp.n_ubatch=512;
    cp.n_seq_max=Batch;
    cp.n_threads=cp.n_threads_batch=4;
    auto * ctx=llama_init_from_model(model,cp);
    require(ctx,"Missing context");
    Gain gain(model,ctx);
    gain.set(true); gain.verify();
    gain.set(false); gain.verify();
    auto * batch=llama_batch_ext_init(ctx);
    require(batch,"Missing batch");
    int count;
    require(bool(std::cin>>count) && count>0 && count<=4096,"Bad count");
    for(int start=0;start<count;start+=Batch) {
        std::vector<Tokens> prompts(std::min(Batch,count-start));
        for(auto & p:prompts) {
            int n;
            require(bool(std::cin>>n) && n>0 && n+Total<=Span,"Bad length");
            p.resize(n);
            for(auto & tok:p) require(bool(std::cin>>tok) && tok>=0 && tok<size,"Bad token");
            require(p.back()==34,"Missing opening token");
        }
        auto clock=Clock::now();
        auto info=think(gain,batch,size,prompts);
        auto elapsed=[&](){
            llama_synchronize(ctx);
            return std::chrono::duration<double>(Clock::now()-clock).count();
        };
        std::cout<<"WORK "<<start<<' '<<elapsed()<<' '<<sizeof(Gain)<<'\n';
        for(auto & v:info) std::cout<<v.state<<' '<<v.work<<' '<<v.stop<<'\n';
        std::vector<Tokens> baseline;
        for(int mode:{0,3,2,1,0}) {
            gain.seconds=0;
            clock=Clock::now();
            auto tokens=answer(gain,batch,size,info,mode);
            std::cout<<"MODE "<<mode<<' '<<elapsed()<<' '<<gain.seconds<<'\n';
            gain.verify();
            if(!mode && !baseline.empty()) require(tokens==baseline,"Rollback changed tokens");
            if(!mode) baseline=tokens;
            for(int i=0;i<int(info.size());++i) output(vocab,tokens[i],info[i].state=="closed");
        }
        std::cout.flush();
        std::cerr<<"Verified "<<start+prompts.size()<<"/"<<count<<"\n";
    }
    gain.set(false); gain.verify();
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
