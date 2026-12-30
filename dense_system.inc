// Compiled inside dense_parallel.cpp, before Decoder. No generated suffix is serialized.
using Bytes = std::vector<uint8_t>;

struct SystemState {
    Tokens prefix;
    Bytes kv;

    static Bytes read_seq(llama_context *ctx) {
        size_t n = llama_state_seq_get_size(ctx, 0);
        require(n > 0 && n < (64u << 20), "Unexpected prefix size");
        Bytes buf(n);
        require(llama_state_seq_get_data(ctx, buf.data(), n, 0)==n, "Short state capture");
        return buf;
    }

    void restore(llama_context *ctx, int seq) const {
        auto mem = llama_get_memory(ctx);
        require(llama_memory_seq_pos_max(mem, seq)==-1, "Dirty attention cache");
        require(llama_state_seq_set_data(ctx, kv.data(), kv.size(), seq)==kv.size(), "Short restore");
        require(llama_memory_seq_pos_min(mem, seq)==0 &&
                llama_memory_seq_pos_max(mem, seq)==int(prefix.size())-1, "Misplaced prefix");
    }

    void write(std::ostream &out) const {
        int n=int(prefix.size()), size=int(kv.size());
        out.write((const char *)&n, sizeof(n));
        out.write((const char *)prefix.data(), n*sizeof(int));
        out.write((const char *)&size, sizeof(size));
        out.write((const char *)kv.data(), size);
        require(bool(out), "Short state write");
    }
};

struct SystemBank {
    std::vector<SystemState> states;

    void load(llama_context *ctx, const std::string &name) {
        if (name=="-") return;
        std::ifstream input(name, std::ios::binary);
        require(bool(input), "Missing cache");
        for(int expected: {139,134,165}) {
            int n, size;
            require(bool(input.read((char *)&n,sizeof(n))) && n==expected, "Wrong boundary");
            SystemState x;
            x.prefix.resize(n);
            input.read((char *)x.prefix.data(), n*sizeof(int));
            require(bool(input.read((char *)&size,sizeof(size))) && size>0 && size<(64<<20), "Invalid state");
            x.kv.resize(size);
            require(bool(input.read((char *)x.kv.data(), size)), "Truncated state");
            llama_memory_clear(llama_get_memory(ctx),true);
            x.restore(ctx,0);
            require(SystemState::read_seq(ctx)==x.kv,"Changed state on reload");
            states.emplace_back(std::move(x));
        }
        require(input.peek()==EOF, "Trailing state");
    }

    int install(llama_context *ctx, int seq, const Tokens &tokens) const {
        if(states.empty()) return 0;
        const SystemState *match=nullptr;
        for(const auto &x: states) {
            if(tokens.size()>x.prefix.size() && std::equal(x.prefix.begin(),x.prefix.end(),tokens.begin())) {
                require(!match,"Ambiguous prefix");
                match=&x;
            }
        }
        require(match,"Unregistered system prompt");
        match->restore(ctx,seq);
        return int(match->prefix.size());
    }

    template<class D> void extract(D &d, const char *name) {
        std::ofstream out(name, std::ios::binary|std::ios::trunc);
        require(bool(out), "Missing state destination");
        for(int expected: {139,134,165}) {
            int n;
            require(bool(std::cin>>n) && n==expected, "Unexpected length");
            SystemState x;
            llama_memory_clear(llama_get_memory(d.ctx),true);
            llama_batch_ext_clear(d.batch);
            for(int j=0;j<n;++j) {
                int token;
                require(bool(std::cin>>token) && token>=0 && token<131072, "Bad system token");
                x.prefix.push_back(token);
                d.add(0,j,token,j+1==n);
            }
            require(x.prefix[0]==1 && x.prefix[1]==17 && x.prefix[n-2]==18 && x.prefix[n-1]==3,
                    "Invalid system delimiters");
            d.process();
            x.kv=SystemState::read_seq(d.ctx);
            llama_memory_clear(llama_get_memory(d.ctx),true);
            x.restore(d.ctx,0);
            require(SystemState::read_seq(d.ctx)==x.kv, "Prefix did not round trip");
            x.write(out);
        }
        out.close();
        require(bool(out), "Short bank");
    }

    template<class D> void measure(D &d, const char *dest) const {
        std::ofstream out(dest,std::ios::binary|std::ios::trunc);
        int n, count=0;
        while (std::cin>>n) {
            require(n>0 && n<=512,"Unknown prompt length");
            Tokens tokens(n);
            for(auto &x:tokens) require(bool(std::cin>>x) && x>=0 && x<131072,"Invalid token");
            llama_memory_clear(llama_get_memory(d.ctx),true);
            int from=install(d.ctx,0,tokens);
            llama_batch_ext_clear(d.batch);
            for(int i=from;i<n;i++) d.add(0,i,tokens[i],i+1==n);
            d.process();
            auto *scores=llama_get_logits_ith(d.ctx,-1);
            require(scores && std::all_of(scores,scores+131072,[](float x){return std::isfinite(x);}),
                    "Invalid prediction");
            out.write((const char *)scores,131072*sizeof(float));
            require(bool(out), "Short output");
            ++count;
        }
        out.close();
        require(bool(out) && count==256 && std::cin.eof(), "Incomplete panel");
    }
};
