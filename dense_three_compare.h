// A fixed output vocabulary for the local task. Every decision about which
// coordinate to emit is learned, including the first token and termination.
    int32_t mode;
    float threshold, gain;
    std::array<std::array<float,width>,5> keys{};
    std::array<std::array<float,width>,2> magnitude{};
    std::array<std::array<float,8448>,25> queries{};
    std::vector<int> history;
    std::vector<std::array<float,5>> scores;
    std::vector<std::array<float,2>> values;
    std::array<float,25> decision{};
    int slot=-2;

    void read_head(std::ifstream &f) {
        f.read(reinterpret_cast<char*>(&mode),sizeof(mode));
        f.read(reinterpret_cast<char*>(&threshold),sizeof(threshold));
        f.read(reinterpret_cast<char*>(&gain),sizeof(gain));
        f.read(reinterpret_cast<char*>(keys.data()),sizeof(keys));
        f.read(reinterpret_cast<char*>(magnitude.data()),sizeof(magnitude));
        f.read(reinterpret_cast<char*>(queries.data()),sizeof(queries));
        check(f && (mode==0 || mode==1 || mode==2 || mode==-2)
                && threshold==0.35f && gain==48,"Bad decision head");
        for(const auto &a:keys) for(float v:a) check(std::isfinite(v),"Bad key");
        for(const auto &a:magnitude) for(float v:a) check(std::isfinite(v),"Bad magnitude");
        for(const auto &a:queries) for(float v:a) check(std::isfinite(v),"Bad query");
    }

    template<size_t N,size_t K>
    std::array<float,K> project(const float *v,const std::array<std::array<float,N>,K> &w) {
        double norm=0;
        for(size_t i=0;i<N;++i) norm+=double(v[i])*v[i];
        check(norm>0 && std::isfinite(norm),"Invalid activation");
        norm=std::sqrt(norm);
        std::array<float,K> result;
        for(size_t j=0;j<K;++j) {
            double dot=0;
            for(size_t i=0;i<N;++i) dot+=double(v[i])*w[j][i];
            result[j]=float(dot/norm);
            check(std::isfinite(result[j]),"Invalid coordinate");
        }
        return result;
    }

    void observe(ggml_tensor *t,int depth) {
        check(t->type==GGML_TYPE_F32 && ggml_is_contiguous(t),"Invalid tensor");
        size_t n=ggml_nelements(t);
        if(depth>0) {
            check(t->ne[0]==width && n && n%width==0,"Invalid site");
            std::vector<float> a(n);
            ggml_backend_tensor_get(t,a.data(),0,n*sizeof(float));
            for(size_t i=0;i<n;i+=width) {
                if(depth==1) values.push_back(project(a.data()+i,magnitude));
                else scores.push_back(project(a.data()+i,keys));
            }
        } else {
            std::array<float,8448> v;
            check(t->ne[0]==8448 && n==8448 && slot==-2,"Invalid final feature");
            ggml_backend_tensor_get(t,v.data(),0,sizeof(v));
            decision=project(v.data(),queries);
            int winner=std::max_element(decision.begin(),decision.begin()+23)-decision.begin();
            slot=decision[winner]>=threshold ? winner : -1;
        }
    }

    size_t pick(int j) const {
        size_t best=0;
        for(size_t i=1;i<scores.size();++i) if(scores[i][j]>scores[best][j]) best=i;
        return best;
    }

    int choose(const float *logits,int best) const {
        check(history.size()==scores.size() && values.size()==scores.size()
              && !values.empty() && slot!=-2,"Mismatched context");
        if(mode==0 || slot<0) return best;
        int token=-1;
        if(slot==2) {
            bool yes=decision[24]>0;
            if(mode!=1) {
                auto a=pick(3), b=pick(4);
                if(a+2>=values.size() || b+2>=values.size()) return best;
                float sign=(values[b][0]-values[a][0])+(values[b+2][1]-values[a+2][1]);
                yes=sign*decision[23]*mode>0;
            }
            token=yes ? 57445 : 14089;
        } else if(slot==0) token=19267;
        else if(slot==1) token=1488;
        else if(slot==3) token=4061;
        else if(slot==5) token=34112;
        else if(slot==6 || slot==14 || slot==18) token=1032;
        else if(slot==22) token=2;
        else {
            size_t pos;
            if(slot==4) pos=pick(1);
            else if(slot>=7 && slot<=13) pos=pick(2)+slot-7;
            else if(slot>=15 && slot<=17) pos=pick(0)+slot-15;
            else if(slot>=19 && slot<=21) pos=pick(4)+slot-19;
            else throw std::runtime_error("Unknown coordinate");
            if(pos>=history.size()) return best;
            token=history[pos];
        }
        check(token>=0 && token<vocab,"Invalid token");
        return logits[token]+gain>logits[best] ? token : best;
    }
