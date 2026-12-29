// Thirteen directions over the input to attention at block five.
// No paired example or reference activation enters the live projection.
struct Stream {
    using Scores = std::array<float,12>;
    using Features = std::array<double,13>;
    std::array<Scores,Batch> scores{};
    std::array<float,Width*13> weights{};
    std::array<int,Count> indices{};
    float scale=0;
    int remaining=0;
    std::vector<float> input;

    void load(const char * path,const Gain & gain) {
        std::ifstream f(path,std::ios::binary);
        f.read(reinterpret_cast<char*>(indices.data()),sizeof(indices));
        f.read(reinterpret_cast<char*>(&scale),sizeof(scale));
        f.read(reinterpret_cast<char*>(weights.data()),sizeof(weights));
        require(f && f.peek()==EOF && indices==gain.ids &&
                std::isfinite(scale) && scale>0,"Bad adapter header");
        for(auto x:weights) require(std::isfinite(x),"Invalid adapter");
    }
    bool read(ggml_tensor * t,bool ask) {
        bool want=!std::strcmp(t->name,"attn_norm-5");
        if(ask) return want;
        require(want && t->ne[0]==Width && t->ne[1]==remaining &&
                t->type==GGML_TYPE_F32 && ggml_nelements(t)==Width*remaining &&
                ggml_is_contiguous(t),"Unexpected input layout");
        input.resize(Width*remaining);
        ggml_backend_tensor_get(t,input.data(),0,input.size()*sizeof(float));
        remaining=0;
        return true;
    }
    Scores project(int n) const {
        std::vector<Features> a(n,Features{});
        for(int i=0;i<n;++i) for(int d=0;d<Width;++d) {
            double x=input[i*Width+d];
            for(int j=0;j<13;++j) a[i][j]+=x*weights[d*13+j];
        }
        Scores dst{};
        for(int sign:{1,-1}) {
            double peak=-INFINITY;
            for(auto & row:a) peak=std::max(peak,sign*row[12]/scale);
            std::array<double,12> total{};
            double mass=0;
            for(auto & row:a) {
                double w=std::exp(sign*row[12]/scale-peak);
                mass+=w;
                for(int j=0;j<12;++j) total[j]+=w*row[j];
            }
            for(int j=0;j<12;++j) {
                dst[j]+=sign*0.5*n*scale*(total[j]/mass);
                require(std::isfinite(dst[j]),"Bad attention score");
            }
        }
        return dst;
    }
    void collect(Gain & gain,llama_batch_ext * batch,int vocab,const std::vector<Tokens> & prompts) {
        auto start=Clock::now();
        for(int i=0;i<Batch;++i) {
            auto & p=prompts[i];
            llama_memory_clear(llama_get_memory(gain.ctx),true);
            llama_batch_ext_clear(batch);
            int n=int(p.size());
            for(int j=0;j<n;++j) append(batch,p[j],0,j,j+1==n);
            remaining=n;
            step(gain,batch,1,vocab);
            require(!remaining,"Missing block five");
            scores[i]=project(n);
        }
        std::cout<<"READ "<<std::chrono::duration<double>(Clock::now()-start).count()<<'\n';
    }
    State apply(const State & src,float factor) const {
        State value=src;
        for(int i=0;i<Batch;++i) for(int j=0;j<Count;++j)
            value.up[i*Channels+indices[j]]=scores[i][j%12]*factor;
        return value;
    }
};
static Stream stream;
