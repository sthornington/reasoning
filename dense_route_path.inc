// Last position only. Layer 2 follows any exchange and precedes all later attention.
struct Trace {
    static constexpr int Steps=47;
    std::array<std::array<V,Steps>,Count> state;
    V fitted;
    int next=0;

    void initial(int arm,V &x,const V &base,ggml_tensor *t,int width) {
        if(arm==Fit) fitted=x;
        if(arm==Weak || arm==Reverse) {
            check(x==base && x.size()==fitted.size(),"Crossed probe inputs");
            const double factor=arm==Weak ? 0.0625 : -1.0;
            for(size_t i=0;i<x.size();++i)
                x[i]=float(double(base[i])+factor*(double(fitted[i])-base[i]));
            ggml_backend_tensor_set(t,x.data(),0,x.size()*sizeof(float));
        }
        state[arm][0].assign(x.end()-width,x.end());
        next=1;
    }

    bool follow(ggml_tensor *t,bool ask,int arm,int width,int tokens) {
        const int layer=3+(next-1)/2;
        const std::string name=(next%2 ? "ffn_inp-" : "l_out-")+std::to_string(layer);
        const bool match=name==t->name;
        if(ask) return match;
        size_t n=size_t(width)*(layer==25 ? 1 : tokens);
        check(match && next>0 && next<Steps && t->type==GGML_TYPE_F32 &&
              t->ne[0]==width && ggml_is_contiguous(t) && size_t(ggml_nelements(t))==n,
              "Unexpected layer trace");
        auto &x=state[arm][next++];
        x.resize(width);
        ggml_backend_tensor_get(t,x.data(),(n-width)*sizeof(float),width*sizeof(float));
        return true;
    }

    void write(std::ofstream &out,int width) const {
        for(int k=0;k<Steps;++k) {
            check(state[Search][k]==state[All][k] && state[Reset][k]==state[Joint][k],
                  "Layer trace did not replay");
            for(const auto &arm:state) {
                const double d[]={dist(arm[k],state[Joint][k],0,width),
                                  dist(arm[k],state[Rest][k],0,width)};
                out.write(reinterpret_cast<const char *>(d),sizeof(d));
            }
        }
    }
};
