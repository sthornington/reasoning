// Work and KV stay in memory. A prefix never includes the first answer token.
using Bytes=std::vector<uint8_t>;
constexpr int layers=26, kv=1024;
struct Slot {
    Bytes raw;
    int positions=0;
    std::array<size_t,2*layers> first{};
    template<class T> T take(size_t &i) const {
        require(i+sizeof(T)<=raw.size(),"Short header");
        T x;
        std::memcpy(&x,raw.data()+i,sizeof(T));
        i+=sizeof(T);
        return x;
    }
    void parse(int seq) {
        size_t i=0;
        require(take<uint32_t>(i)==0xaf143cd8 && take<int>(i)==seq,"Cache identity");
        require(take<int>(i)==lanes,"Different streams");
        for(int s=0;s<lanes;s++) {
            require(take<int>(i)==(s==seq ? positions:0),"Mismatched cell count");
            if(seq!=s) continue;
            for(int j=0;j<positions;j++) {
                require(take<int>(i)==j && take<int>(i)==1 && take<int>(i)==seq,"Different cell order");
            }
            require(take<int>(i)==0 && take<int>(i)==layers,"Unexpected cache organization");
            require(take<int>(i)==0 && take<int>(i)==0,"Unexpected rotations");
            for(auto &pos:first) {
                require(take<int>(i)==GGML_TYPE_F16 && take<uint64_t>(i)==2*kv,"Unexpected row type");
                pos=i;
                i+=2*kv*positions;
            }
        }
        require(i==raw.size(),"Incomplete regions");
    }
    void capture(Decoder &d,int seq,int n) {
        positions=n;
        auto mem=llama_get_memory(d.ctx);
        require(llama_memory_seq_rm(mem,seq,n,-1),"Cannot trim padding");
        require(llama_memory_seq_pos_min(mem,seq)==0 && llama_memory_seq_pos_max(mem,seq)==n-1,"Wrong cache span");
        const size_t count=llama_state_seq_get_size(d.ctx,seq);
        require(count>0 && count<(180u<<20),"Cache size");
        raw.resize(count);
        require(llama_state_seq_get_data(d.ctx,raw.data(),count,seq)==count,"Incomplete cache capture");
        parse(seq);
    }
    static bool use(int m,int j) {
        switch(m) {
            case 0: return true;
            case 1: return false;
            case 2: return j<layers;
            case 3: return j>=layers;
            case 4: return j%layers<layers/2;
            case 5: return j%layers>=layers/2;
            default: throw std::runtime_error("Unknown patch");
        }
    }
    // Begin with the smaller file. Replace only contiguous KV payloads.
    void load(Decoder &d,int seq,const Slot &wide,int mode) const {
        require(raw.size()==wide.raw.size() && first==wide.first && positions==wide.positions,"Unaligned payload");
        Bytes buf=raw;
        const size_t width=2*kv*positions;
        size_t prev=0;
        for(int j=0;j<2*layers;j++) {
            size_t pos=first[j];
            require(pos>=prev && pos+width<=raw.size(),"Overlapping ranges");
            require(!std::memcmp(raw.data()+prev,wide.raw.data()+prev,pos-prev),"Metadata changed");
            if(use(mode,j)) std::memcpy(buf.data()+pos,wide.raw.data()+pos,width);
            prev=pos+width;
        }
        require(!std::memcmp(raw.data()+prev,wide.raw.data()+prev,buf.size()-prev),"Trailing metadata");
        require(mode!=0 || buf==wide.raw,"Cannot reproduce wider cache");
        require(mode!=1 || buf==raw,"Cannot reproduce narrower cache");
        require(llama_state_seq_set_data(d.ctx,buf.data(),buf.size(),seq)==buf.size(),"Restore failed");
        auto mem=llama_get_memory(d.ctx);
        require(llama_memory_seq_pos_min(mem,seq)==0 && llama_memory_seq_pos_max(mem,seq)==positions-1,"Shifted positions");
    }
};

using Cached=std::array<Slot,lanes>;
using Prefix=std::array<Tokens,lanes>;

// Recompute all K and V under fixed work, in exactly the original decode shape.
Cached encode(Decoder &d,const Prefix &prompts,const Replies &work,int n) {
    llama_memory_clear(llama_get_memory(d.ctx),true);
    int longest=0;
    for(int i=0;i<lanes;i++) {
        const auto &p=prompts[i];
        llama_batch_ext_clear(d.batch);
        for(int j=0;j<int(p.size());j++) d.add(i,j,p[j],j+1==int(p.size()));
        d.process();
        longest=std::max(longest,work[i].begin-1);
    }
    for(int t=0;t<longest;t++){
        llama_batch_ext_clear(d.batch);
        for(int i=0;i<lanes;i++)
            d.add(i,int(prompts[i].size())+t,i<n && t+1<work[i].begin?work[i].path[t]:eos,true);
        d.process();
    }
    Cached result;
    for(int i=0;i<n;i++) result[i].capture(d,i,int(prompts[i].size())+work[i].begin-1);
    return result;
}

Replies finish(Decoder &d,const Replies &work,const std::array<Cached,2> &states,int n,int mode) {
    llama_memory_clear(llama_get_memory(d.ctx),true);
    Replies out=work;
    for(int i=0;i<n;i++) states[1][i].load(d,i,states[0][i],mode);
    int max_steps=1536;
    for(int i=0;i<n;i++) max_steps=std::min(max_steps,1536-states[0][i].positions);
    for(int step=0;step<max_steps;step++) {
        if(std::all_of(out.begin(),out.begin()+n,[](auto &z){return z.finished;})) return out;
        llama_batch_ext_clear(d.batch);
        for(int i=0;i<lanes;i++){
            auto &z=out[i];
            d.add(i,(i<n?states[0][i].positions:0)+step,i<n && !z.finished?z.path.back():eos,true);
        }
        d.process();
        for(int i=0;i<n;i++) if(!out[i].finished) out[i].step(d.next(i-lanes));
    }
    throw std::runtime_error("Answer too long for padded batch");
}

void cross(std::array<Decoder*,2> models,int begin,int n) {
    for(int writer=0;writer<2;writer++){
        Prefix prompts;
        Replies work;
        for(int i=0;i<lanes;i++) {
            int id=begin+(i<n?i:0);
            const auto &src=models[writer]->seen.at(id);
            prompts[i]=src.first;
            require(prompts[i]==models[1-writer]->seen.at(id).first,"Changed request");
            work[i]=work_only(src.second);
            require(work[i].begin==int(work[i].path.size()),"Wrong closure");
        }
        std::array<Cached,2> states;
        for(int e=0;e<2;e++) states[e]=encode(*models[e],prompts,work,n);
        Replies reference;
        for(auto [mode,reader]:std::array<std::pair<int,int>,9>{{
           {0,0},{0,1},{1,0},{1,1},{2,1},{3,1},{4,1},{5,1},{1,1}
        }}) {
            Replies y=finish(*models[reader],work,states,n,mode);
            for(int i=0;i<n;i++) {
                if(mode==writer && reader==writer)
                    require(exact_reply(y[i],models[writer]->seen.at(begin+i).second),"Native answer mismatch");
                if(mode==1 && reader==1 && reference[i].finished) {
                    require(exact_reply(y[i],reference[i]),"Failed removal");
                    continue;
                }
                if(mode==1 && reader==1) reference[i]=y[i];
                y[i].output(models[reader]->vocab,work[i].begin);
            }
        }
    }
    std::cout<<std::flush;
}

struct Model {
    llama_model *model;
    llama_context *ctx;
    llama_batch_ext *batch;
    Decoder d{};
    void start(const char *file,const char *weights,int width){
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=99;
        model=llama_model_load_from_file(file,mp);
        require(model && llama_model_n_layer(model)==26 && llama_model_n_embd(model)==width,"Unexpected model");
        const auto *vocab=llama_model_get_vocab(model);
        require(llama_vocab_n_tokens(vocab)==131072 && llama_vocab_eos(vocab)==eos,"Vocabulary changed");
        auto cp=llama_context_default_params();
        cp.n_ctx=lanes*1536;
        cp.n_seq_max=lanes;
        cp.n_batch=4096;
        cp.n_ubatch=512;
        cp.n_threads=cp.n_threads_batch=4;
        cp.kv_unified=false;
        ctx=llama_init_from_model(model,cp);
        require(ctx && llama_n_ctx_seq(ctx)>=1536,"Context failure");
        batch=llama_batch_ext_init(ctx);
        auto *adapter=llama_adapter_lora_init(model,weights);
        float scale=1;
        require(batch && adapter && llama_set_adapters_lora(ctx,&adapter,1,&scale)==0,"Adapter failure");
        d={ctx,batch,vocab,{},{}};
    }
    void stop() {
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
    }
};
} // namespace

int main(int argc,char **argv) try {
    test_policy(); check_work();
    for(int i=0;i<2*layers;i++){
        require(Slot::use(2,i)!=Slot::use(3,i) && Slot::use(4,i)!=Slot::use(5,i),"Overlapping controls");
    }
    if(argc==1){std::cout<<"Policy checked\n";return 0;}
    require(argc==5,"Need two deployments");
    llama_backend_init();
    require(llama_supports_gpu_offload(),"GPU unavailable");
    Model parent,child;
    parent.start(argv[1],argv[2],3072);
    child.start(argv[3],argv[4],2816);
    std::cout<<"READY"<<std::endl;
    int first,n;
    while(std::cin>>first>>n) {
        require(first>=0 && n>=1 && n<=lanes && first+n<=questions,"Bad range");
        parent.d.group(0,n);
        child.d.group(0,n);
        cross({&parent.d,&child.d},first,n);
        std::cerr<<"Verified interchanges "<<first+n<<std::endl;
    }
    require(std::cin.eof(),"Bad input");
    parent.stop(); child.stop();
    llama_backend_free();
    std::cout<<"VERIFIED"<<std::endl;
    return 0;
} catch(const std::exception &e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
