// Replaces Switch in the frozen turn runner. Each bit addresses one physical copy.
// The diagnostic saves opening scores on the host only until the replay checks finish.
struct Switch {
    llama_context * ctx;
    ggml_tensor * tensors[2];
    int ids[2]={19267,1488};
    Patch base, alternate;
    int mask=0;
    double seconds=0;
    int previous=-1;
    size_t position=0;
    std::vector<std::vector<float>> reference[2];

    static int bits(int mode) {
        // 2 is reserved for the tokenizer. 8 is a follow-up turn.
        switch(mode) {
            case 0: case 8: return 0;
            case 3: case 6: return 1;
            case 4: case 7: return 2;
            case 1: case 5: return 3;
            default: throw std::runtime_error("Bad intervention");
        }
    }
    void check() const {
        llama_synchronize(ctx);
        Patch actual;
        for(int j=0;j<2;++j) {
            for(int i=0;i<2;++i)
                ggml_backend_tensor_get(tensors[j],actual[i].data(),size_t(ids[i])*RowBytes,RowBytes);
            require(actual==((mask & (1<<j)) ? alternate : base),"Row mismatch");
        }
    }
    Switch(llama_model * m,llama_context * c):ctx(c),tensors{m->tok_embd,m->output} {
        require(sizeof(Patch)==5040 && tensors[0]!=tensors[1],"Tied copies not separable");
        for(auto t:tensors) require(t && t->type==GGML_TYPE_Q6_K && ggml_is_contiguous(t)
            && t->ne[0]==3072 && t->ne[1]==131072 && t->nb[1]==RowBytes && t->buffer,
            "Wrong table");
        require(bool(std::cin.read(reinterpret_cast<char*>(&base),sizeof base))
                && bool(std::cin.read(reinterpret_cast<char*>(&alternate),sizeof alternate)),
                "Missing row payload");
        require(base[0]!=alternate[0] && base[1]!=alternate[1],"Empty edit");
        check();
    }
    void set(int next) {
        auto start=Clock::now();
        check();
        if(mask!=next) {
            for(int j=0;j<2;++j) if((mask^next) & (1<<j)) {
                const Patch & p=(next & (1<<j)) ? alternate : base;
                for(int i=0;i<2;++i)
                    ggml_backend_tensor_set(tensors[j],p[i].data(),size_t(ids[i])*RowBytes,RowBytes);
            }
            mask=next;
            check();
        }
        seconds+=std::chrono::duration<double>(Clock::now()-start).count();
    }
    void inspect(int mode, const Tokens & prompt, const float * z, int n) {
        require(n==131072 && mask==bits(mode),"Unexpected logit shape or rows");
        if(mode==8) return;
        for(auto id:ids) require(std::count(prompt.begin(),prompt.end(),id)==1,"Unexpected tool tokens");
        if(previous!=mode) {
            if(previous>=0) require(position==reference[0].size(),"Missing openings");
            position=0;
            previous=mode;
        }
        int other=0;
        std::vector<float> rest(z,z+n);
        for(auto id:ids) rest[id]=-INFINITY;
        other=int(std::max_element(rest.begin(),rest.end())-rest.begin());
        require(std::isfinite(z[ids[0]]) && std::isfinite(z[ids[1]]) && std::isfinite(z[other]),
                "Nonfinite scores");
        auto & bank=reference[mask&1];
        if((mode==0 && reference[1].empty()) || mode==3) {
            require(position==bank.size() && position<288,"Unexpected reference");
            bank.push_back(std::move(rest));
        } else {
            require(position<bank.size() && !std::memcmp(bank[position].data(),rest.data(),sizeof(float)*n),
                    "Non-target output changed");
        }
        ++position;
        std::cout<<"SCORE "<<std::hexfloat<<z[ids[0]]<<' '<<z[ids[1]]<<' '<<z[other]<<' '
                 <<other<<' '<<std::defaultfloat<<std::endl;
    }
    void finish() const {
        require(previous==0 && mask==0 && position==reference[0].size()
                && position==reference[1].size() && (position==240 || position==288),
                "Incomplete logit verification");
    }
};
