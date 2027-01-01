// Fields and operations injected into the existing single-student bridge.
// Slot, key and token selection see only model features and the actual history.
    int32_t layer, delta;
    float threshold, gain;
    std::array<float,width> key{};
    std::array<std::array<float,8448>,3> query{};
    std::vector<int> history;
    std::vector<float> scores;
    int slot = -2;

    void read_head(std::ifstream &f) {
        f.read(reinterpret_cast<char*>(&layer),sizeof(layer));
        f.read(reinterpret_cast<char*>(&delta),sizeof(delta));
        f.read(reinterpret_cast<char*>(&threshold),sizeof(threshold));
        f.read(reinterpret_cast<char*>(&gain),sizeof(gain));
        f.read(reinterpret_cast<char*>(key.data()),sizeof(key));
        f.read(reinterpret_cast<char*>(query.data()),sizeof(query));
        check(f && ((layer==12 && delta==0) || (layer==6 && delta==17))
                && threshold==0.5f && (gain==0 || gain==24),"Invalid address weights");
        for(float x:key) check(std::isfinite(x),"Invalid key");
        for(const auto &q:query) for(float x:q) check(std::isfinite(x),"Invalid query");
    }

    template<size_t N>
    float project(const float *v, const std::array<float,N> &w) {
        double dot=0, norm=0;
        for(size_t i=0;i<N;++i) {
            dot+=double(v[i])*w[i];
            norm+=double(v[i])*v[i];
        }
        check(norm>0 && std::isfinite(norm) && std::isfinite(dot),"Invalid projection");
        return float(dot/std::sqrt(norm));
    }

    void observe(ggml_tensor *t, bool address) {
        check(t->type==GGML_TYPE_F32 && ggml_is_contiguous(t),"Invalid feature type");
        size_t n=ggml_nelements(t);
        if(address) {
            check(t->ne[0]==width && n && n%width==0,"Invalid address feature");
            std::vector<float> a(n);
            ggml_backend_tensor_get(t,a.data(),0,n*sizeof(float));
            for(size_t i=0;i<n;i+=width) scores.push_back(project(a.data()+i,key));
        } else {
            std::array<float,8448> v;
            check(t->ne[0]==8448 && n>=8448 && slot==-2,"Wrong query feature");
            ggml_backend_tensor_get(t,v.data(),(n-8448)*sizeof(float),sizeof(v));
            float top=threshold;
            slot=-1;
            for(int i=0;i<3;++i) {
                float z=project(v.data(),query[i]);
                if(z>=top) {slot=i;top=z;}
            }
        }
    }

    int choose(const float *logits, int best) {
        check(scores.size()==history.size() && !scores.empty() && slot!=-2,
              "Lost address or timing signal");
        if(gain==0 || slot<0) return best;
        size_t idx=std::max_element(scores.begin(),scores.end())-scores.begin()+delta+slot;
        if(idx>=history.size()) return best;
        int token=history[idx];
        check(token>=0 && token<vocab,"Invalid history token");
        return logits[token]+gain>logits[best] ? token : best;
    }
