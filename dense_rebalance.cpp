// Compiled inside the same llama.cpp runner as the autonomous student.
struct LayerMask {
    ggml_tensor *gate;
    Bytes original;
    uint64_t active=0;

    void init(llama_model *model,int i) {
        auto name="blk."+std::to_string(i)+".ffn_gate.weight";
        gate=const_cast<ggml_tensor*>(model->get_tensor(name.c_str()));
        require(gate && gate->type==GGML_TYPE_Q3_K && gate->ne[0]==3072 &&
            gate->ne[1]==8448 && gate->nb[1]==1320 && ggml_is_contiguous(gate) &&
            ggml_nbytes(gate)==33*block_bytes && gate->buffer &&
            !ggml_backend_buffer_is_host(gate->buffer),"Invalid gate");
        original.resize(33*block_bytes);
        ggml_backend_tensor_get(gate,original.data(),0,original.size());
    }

    void change(uint64_t next,Bytes &scratch,const Bytes &zero) {
        require((next>>33)==0,"Bad bit mask");
        for(int j=0;j<33;j++) {
            uint64_t bit=1ULL<<j;
            if(!((active^next)&bit) && next) continue;
            size_t offset=j*block_bytes;
            const auto *want=next&bit ? zero.data() : original.data()+offset;
            if((active^next)&bit)
                ggml_backend_tensor_set(gate,want,offset,block_bytes);
            ggml_backend_tensor_get(gate,scratch.data(),offset,block_bytes);
            require(std::equal(scratch.begin(),scratch.end(),want),"Gate did not match");
        }
        active=next;
    }
};

struct Distribution {
    std::vector<float> anchor;
    std::vector<double> weight;
    double partition;
    int winner;
    double compare(const float *out,bool original) {
        require(out,"No logits");
        const auto *end=out+vocab_size;
        auto m=std::max_element(out,end);
        double sum=0;
        for(auto p=out;p!=end;++p) sum+=std::exp(double(*p)-double(*m));
        const double logz=double(*m)+std::log(sum);
        require(std::isfinite(logz),"Nonfinite logits");
        if(anchor.empty()) {
            require(original,"Expected uncut model first");
            anchor.assign(out,end);
            partition=logz;
            winner=m-out;
            weight.reserve(vocab_size);
            for(float v:anchor) weight.push_back(std::exp(v-logz));
        }
        if(original) require(std::equal(out,end,anchor.begin()),"Wide logits changed");
        double kl=logz-partition;
        for(int j=0;j<vocab_size;++j)
            kl+=weight[j]*(double(anchor[j])-out[j]);
        require(std::isfinite(kl) && kl>=-1e-8,"Invalid divergence");
        std::cout<<' '<<int(m-out)<<' '<<std::max(0.,kl);
        return kl;
    }
};

static void evaluate(Runner &runner,llama_model *model) {
    int n=number();
    require(n>=1 && n<=192,"Invalid count");
    std::vector<Tokens> prompts(n);
    for(auto &p:prompts) {
        int length=number();
        require(length>4 && length<=512,"Bad length");
        p.resize(length);
        for(auto &v:p) {
            v=number();
            require(v>=0 && v<vocab_size,"Bad id");
        }
    }
    std::array<LayerMask,26> layers;
    for(int j=0;j<26;++j) layers[j].init(model,j);
    Bytes check(block_bytes),zero(block_bytes);
    std::vector<Distribution> ref(n);
    int count=number();
    require(count>=3 && count<=100,"Invalid candidate count");
    std::cout.precision(17);
    for(int r=0;r<count;r++) {
        const bool original=(r==0 || r==count-1);
        llama_synchronize(runner.ctx);
        for(auto &layer:layers) {
            uint64_t mask;
            require(bool(std::cin>>mask) && (mask==0)==original,"Bad gate vector");
            layer.change(mask,check,zero);
        }
        std::cout<<"RESULT "<<r;
        for(int j=0;j<n;++j) {
            llama_memory_clear(llama_get_memory(runner.ctx),true);
            llama_batch_ext_clear(runner.batch);
            const auto &p=prompts[j];
            for(int i=0;i<int(p.size());++i) runner.add(0,i,p[i],i+1==int(p.size()));
            runner.decode();
            ref[j].compare(llama_get_logits_ith(runner.ctx,-1),original);
        }
        std::cout<<std::endl;
    }
    llama_synchronize(runner.ctx);
    for(auto &layer:layers) layer.change(0,check,zero);
    std::string extra;
    require(!(std::cin>>extra),"Trailing experiment data");
}
