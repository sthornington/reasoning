// Only the last residual of a single layer can change in an intervention.
struct Entry {
    static constexpr int sites[] = {0,2,3,5,7,8,10,12,13,15,17,18,20,22};
    static constexpr int count=14, hidden=4864, train=144, extent=count*dim;
    int n=0, index=0, arm=0, chosen=-1, fields=0;
    bool save=false, sweep=false, record=false, touched=false;
    std::vector<float> features=std::vector<float>(4*count*hidden);
    std::vector<double> delta=std::vector<double>(2*extent);
    std::vector<float> clean=std::vector<float>(dim);
    std::ofstream columns;
    void init(char **argv) {
        std::string mode=argv[5];
        save=mode=="fit" || mode=="reset" || mode=="padded";
        sweep=mode=="scan";
        record=save && mode!="padded";
        chosen=std::stoi(argv[6]);
        if (record) {
            columns.open(argv[7],std::ios::binary|std::ios::trunc);
            check(bool(columns),"Missing feature file");
        }
        if (save) return;
        check(sweep || (mode=="held" && chosen>=0 && chosen<count),"Unregistered mode");
        for (int k=0;k<2;++k) {
            std::ifstream data(argv[8+k],std::ios::binary);
            data.seekg(-std::streamoff(delta.size()*sizeof(double)),std::ios::end);
            std::vector<double> values(delta.size());
            data.read(reinterpret_cast<char*>(values.data()),delta.size()*sizeof(double));
            check(bool(data),"Could not load mean states");
            for(size_t j=0;j<delta.size();++j) delta[j]+=(k==0?1:-1)*values[j]/train;
        }
    }
    int passes() const {return save ? 1 : (sweep ? count+3 : 6);}
    int layer(int k) {
        auto last=sites+count;
        auto at=std::find(sites,last,k);
        return at==last ? -1 : int(at-sites);
    }
    bool want(ggml_tensor *t,int s) {
        return record && index<3*train && s%2==1 && layer(s/2)>=0 &&
            std::string(t->name)=="ffn_swiglu-"+std::to_string(s/2);
    }
    void gather(ggml_tensor *t,int s) {
        check(t->type==GGML_TYPE_F32 && t->ne[0]==hidden &&
              ggml_nelements(t)==n*hidden && ggml_is_contiguous(t) &&
              layer(s/2)==fields,"Unexpected SwiGLU");
        int start=index<train ? 0 : 3;
        int pos[]={0,n/2,n-2,n-1};
        for(int h=start;h<4;++h) {
            float *part=features.data()+((h-start)*count+fields)*hidden;
            ggml_backend_tensor_get(t,part,pos[h]*hidden*sizeof(float),hidden*sizeof(float));
            for(int a=0;a<hidden;++a) check(std::isfinite(part[a]),"Nonfinite hidden");
        }
        ++fields;
    }
    void apply(ggml_tensor *t,int s,const float *x) {
        if(s%2==0) return;
        int id=layer(s/2);
        if(id<0) return;
        if(save) {
            if(index<2*train) {
                size_t at=(index/train)*extent+id*dim;
                for(int j=0;j<dim;++j) delta[at+j]+=x[j];
            }
            return;
        }
        if(arm==0 || arm==passes()-1) return;
        int selected=sweep ? (arm==1 ? 0 : arm-2) : chosen;
        if(id!=selected) return;
        check(!touched,"Multiple interventions");
        touched=true;
        size_t start=(!sweep && arm==4 ? extent : 0)+id*dim;
        int sign=arm==1 ? 0 : (!sweep && arm==3 ? -1 : 1);
        for(int j=0;j<dim;++j) {
            clean[j]=float(x[j]+sign*delta[start+j]);
            check(std::isfinite(clean[j]),"Nonfinite write");
        }
        ggml_backend_tensor_set(t,clean.data(),(ggml_nelements(t)-dim)*sizeof(float),dim*sizeof(float));
    }
    void finish_prompt() {
        if(!save) check(touched==(arm!=0 && arm!=passes()-1),"Missing intervention");
        if(record && index<3*train) {
            check(fields==count,"Incomplete features");
            columns.write(reinterpret_cast<const char*>(features.data()),(index<train?4:1)*count*hidden*sizeof(float));
            check(bool(columns),"Cannot write features");
        }
    }
    void finish(std::ofstream &out) {
        if(save) out.write(reinterpret_cast<const char*>(delta.data()),delta.size()*sizeof(double));
        if(record) { columns.close(); check(!columns.fail(),"Feature write failed"); }
    }
};
