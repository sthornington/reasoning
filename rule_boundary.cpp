// Include the same source used by the independently measured narrow deployment.
#include "timed_deliberation.cpp"
#include <fstream>

constexpr int Channels=4864;
using Matrix = std::vector<float>;
struct State {
    Matrix x, gate, up;
    void save(std::ofstream & out, const std::array<int,Count> & ids, int n) const {
        require(int(x.size())==n*Width, "Missing final input");
        out.write(reinterpret_cast<const char*>(x.data()),x.size()*sizeof(float));
        for(auto p : {&gate,&up}) {
            require(int(p->size())==n*Channels, "Missing projection");
            for(int i=0;i<n;++i) for(int j : ids) {
                float v=(*p)[i*Channels+j];
                out.write(reinterpret_cast<const char*>(&v),sizeof(v));
            }
        }
        require(bool(out),"Failed activation write");
    }
};
struct Swap {
    int n=0, seen=0, mask=0;
    bool flip=false, armed=false;
    State * sink=nullptr;
    const State * source=nullptr;
    const std::array<int,Count> * ids=nullptr;
    void begin(int size, State * record, const State * donor, int fields,
               const std::array<int,Count> & rows, bool opposite) {
        n=size; seen=0; mask=fields; armed=true;
        sink=record; source=donor; ids=&rows; flip=opposite;
    }
    void check() const {require(!armed && seen==7,"Incomplete activation exchange");}
};

static bool observe(ggml_tensor * t, bool ask, void * user) {
    auto & s=*static_cast<Swap*>(user);
    if(!s.armed) return !ask;
    int what=!std::strcmp(t->name,"ffn_norm-25") ? 4 :
             !std::strcmp(t->name,"ffn_gate-25") ? 1 :
             !std::strcmp(t->name,"ffn_up-25") ? 2 : 0;
    if(ask) return what!=0;
    require(what && !(s.seen&what),"Unexpected callback");
    int width=what==4 ? Width : Channels;
    require(t->type==GGML_TYPE_F32 && t->ne[0]==width && t->ne[1]==s.n &&
            ggml_nelements(t)==s.n*width && ggml_is_contiguous(t),"Unexpected projection shape");
    Matrix current(s.n*width);
    ggml_backend_tensor_get(t,current.data(),0,current.size()*sizeof(float));
    if(s.sink) {
        auto & field=what==4?s.sink->x:what==1?s.sink->gate:s.sink->up;
        field=current;
    }
    if(s.mask&what) {
        require(s.source && what!=4,"Unexpected replacement");
        const auto & values=what==1?s.source->gate:s.source->up;
        require(values.size()==current.size(),"Wrong donor");
        for(int i=0;i<s.n;++i) for(int j:*s.ids)
            current[i*width+j]=values[(i^int(s.flip))*width+j];
        ggml_backend_tensor_set(t,current.data(),0,current.size()*sizeof(float));
    }
    s.seen|=what;
    if(s.seen==7) s.armed=false;
    return true;
}

static std::vector<Boundary> prefill(Gain & gain, llama_batch_ext * batch, int size,
                                      const std::vector<Tokens> & prompts) {
    int n=int(prompts.size());
    std::vector<Boundary> info(n);
    llama_memory_clear(llama_get_memory(gain.ctx),true);
    llama_batch_ext_clear(batch);
    for(int i=0;i<n;++i) {
        int length=int(prompts[i].size());
        for(int j=0;j<length;++j) append(batch,prompts[i][j],i,j,j+1==length);
        info[i].start=length;
        info[i].state="empty"; // same forced boundary, with a 24-token answer
    }
    step(gain,batch,n,size);
    return info;
}

int main(int argc, char ** argv) try {
    require(argc==3,"Need model and private activation file");
    std::ofstream file(argv[2],std::ios::binary|std::ios::trunc);
    require(bool(file),"Cannot open activation file");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;
    auto * model=llama_model_load_from_file(argv[1],mp);
    require(model && llama_model_n_params(model)==2386197504ULL,"Wrong model");
    auto * vocab=llama_model_get_vocab(model);
    require(llama_vocab_eos(vocab)==2,"Wrong stop");
    int size=llama_vocab_n_tokens(vocab);
    Swap swap;
    auto cp=llama_context_default_params();
    cp.n_ctx=Batch*Span;
    cp.n_batch=Batch*(Span-Total);
    cp.n_ubatch=512;
    cp.n_seq_max=Batch;
    cp.n_threads=cp.n_threads_batch=4;
    cp.cb_eval=observe;
    cp.cb_eval_user_data=&swap;
    auto * ctx=llama_init_from_model(model,cp);
    require(ctx,"Missing context");
    Gain gain(model,ctx);
    std::array<int,Count> other;
    for(int j=0;j<Count;++j) {
        int v;
        require(bool(std::cin>>v) && v>=0 && v<Channels && (!j || v>other[j-1])
            && std::find(gain.ids.begin(),gain.ids.end(),v)==gain.ids.end(),"Bad control channels");
        other[j]=v;
    }
    auto * batch=llama_batch_ext_init(ctx);
    require(batch,"Missing batch");
    int count;
    require(bool(std::cin>>count) && count>0 && count<=4096 && count%Batch==0,"Bad count");
    for(int start=0;start<count;start+=Batch) {
        std::vector<Tokens> prompts(Batch);
        for(auto & p:prompts) {
            int length;
            require(bool(std::cin>>length) && length>0 && length+Total<=Span,"Bad length");
            p.resize(length);
            for(auto & tok:p) require(bool(std::cin>>tok) && tok>=0 && tok<size,"Bad token");
            require(p.back()==34,"Missing opening token");
        }
        State empty, after;
        auto info=prefill(gain,batch,size,prompts);
        auto sample=[&](const char * name,State * sink,const State * source,int mask,
                        bool opposite=false,bool nearby=false) {
            swap.begin(Batch,sink,source,mask,nearby?other:gain.ids,opposite);
            auto tokens=answer(gain,batch,size,info,0);
            swap.check();
            if(name) {
                std::cout<<name<<'\n';
                for(int j=0;j<Batch;++j) output(vocab,tokens[j],info[j].state=="closed");
            }
            return tokens;
        };
        sample("empty",&empty,nullptr,0);
        info=think(gain,batch,size,prompts);
        std::cout<<"WORK "<<start<<'\n';
        for(auto & v:info) std::cout<<v.state<<' '<<v.work<<' '<<v.stop<<'\n';
        auto normal=answer(gain,batch,size,info,0);
        require(normal==sample("after",&after,nullptr,0),"Observation changed answers");
        require(normal==sample(nullptr,nullptr,&after,3),"Self swap changed answers");
        sample("gate",nullptr,&empty,1);
        sample("gate-flip",nullptr,&empty,1,true);
        sample("up",nullptr,&empty,2);
        sample("up-flip",nullptr,&empty,2,true);
        sample("both",nullptr,&empty,3);
        sample("both-flip",nullptr,&empty,3,true);
        sample("nearby",nullptr,&empty,3,false,true);
        require(normal==answer(gain,batch,size,info,0),"Rollback altered replies");
        gain.verify();
        empty.save(file,gain.ids,Batch);
        after.save(file,gain.ids,Batch);
        std::cout<<"RESTORED\n"<<std::flush;
        std::cerr<<"Verified "<<start+Batch<<"/"<<count<<"\n";
    }
    file.close();
    require(bool(file),"Failed to flush activations");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
