"""Add a learned query/key residual to the physical decoder, reusing its tied vocabulary."""

from dataclasses import replace
from pathlib import Path

import dense_three_receipts_attention as fit
from dense_action_parent import isolated

SCRIPT = Path(__file__)
k, t, n = fit.k, fit.t, fit.n
ATTEND = r"""
    static constexpr int dim=16;
    using Vector=std::array<float,dim>;
    std::vector<Vector> keys;
    std::vector<State> values;
    std::vector<double> previous;
    std::vector<float> weights;
    int layer=-1,carry=0,control=0;
    bool start=false;
    std::ifstream model;
    State scale;
    size_t origin=0, stride=0;
    ggml_type type=GGML_TYPE_COUNT;

    static double norm(const State &x) {
        double v=0;
        for(float a:x) v+=double(a)*a;
        check(v>0 && std::isfinite(v),"Invalid attention input");
        return std::sqrt(v);
    }

    void load(const char *file,const std::string &path){
        std::ifstream in(path,std::ios::binary);
        int rank=0;
        for(int *i:{&rank,&layer,&carry,&control}) in.read(reinterpret_cast<char*>(i),4);
        check(in && rank==dim && (layer==4 || layer==9) && (carry==6 || carry==0)
              && control>=0 && control<=2,"Wrong attention header");
        weights.resize(2*dim*(width+2));
        in.read(reinterpret_cast<char*>(weights.data()),4*weights.size());
        check(in && in.peek()==EOF,"Bad attention payload");
        for(float v:weights)check(std::isfinite(v),"Bad attention weight");
        auto *info=gguf_init_from_file(file,{true,nullptr});
        check(info,"Missing GGUF");
        auto mat=gguf_find_tensor(info,"token_embd.weight");
        auto final=gguf_find_tensor(info,"output_norm.weight");
        check(mat>=0 && final>=0 && gguf_find_tensor(info,"output.weight")<0,"Expected tied weights");
        auto data=gguf_get_data_offset(info);
        origin=data+gguf_get_tensor_offset(info,mat);
        type=gguf_get_tensor_type(info,mat);
        stride=ggml_row_size(type,width);
        check(ggml_get_type_traits(type)->to_float && stride*vocab==gguf_get_tensor_size(info,mat)
            && gguf_get_tensor_type(info,final)==GGML_TYPE_F32 && sizeof(scale)==gguf_get_tensor_size(info,final),
            "Unexpected embedding table");
        model.open(file,std::ios::binary);
        model.seekg(data+gguf_get_tensor_offset(info,final));
        model.read(reinterpret_cast<char*>(scale.data()),sizeof(scale));
        gguf_free(info);
        check(bool(model),"Missing output norm");
    }

    void begin(const std::vector<llama_token> &ids){
        start=true;
        previous.clear();
        keys.clear();
        values.resize(ids.size()+1);
        std::vector<unsigned char> buf(stride);
        for(size_t i=0;i<values.size();++i){
            int tok=i==ids.size() ? 2 : ids[i];
            check(tok>=0 && tok<vocab,"Bad token");
            model.seekg(origin+tok*stride);
            model.read(reinterpret_cast<char*>(buf.data()),stride);
            check(bool(model),"Missing embedding");
            State &row=values[i];
            ggml_get_type_traits(type)->to_float(buf.data(),row.data(),width);
            for(int j=0;j<width;++j) row[j]*=scale[j];
            double length=norm(row);
            for(float &v:row)v/=length;
        }
    }

    Vector project(const State &x,int which) const {
        Vector y;
        double factor=std::sqrt(double(width))/norm(x);
        const float *w=weights.data()+which*dim*(width+1);
        for(int r=0;r<dim;++r,w+=width+1) {
            double dot=0;
            for(int j=0;j<width;++j)dot+=double(x[j])*w[j];
            y[r]=float(dot*factor+w[width]);
        }
        return y;
    }

    void capture(ggml_tensor *t,int64_t n){
        check(n==int64_t(values.size()-1)*width && keys.empty(),"Incomplete prompt attention");
        std::vector<State> prompt(values.size()-1);
        ggml_backend_tensor_get(t,prompt.data(),0,n*sizeof(float));
        for(const auto &v:prompt)keys.push_back(project(v,0));
        keys.emplace_back();
        std::copy(weights.end()-2*dim,weights.end()-dim,keys.back().begin());
    }

    void apply(State &x) {
        check(!keys.empty() && keys.size()==values.size(),"Missing attention");
        Vector query=project(x,1);
        if(start && control==1) std::copy(weights.end()-dim,weights.end(),query.begin());
        std::vector<double> scores(keys.size());
        for(size_t i=0;i<keys.size();++i){
            for(int j=0;j<dim;++j)scores[i]+=query[j]*double(keys[i][j]);
            scores[i]/=std::sqrt(double(dim));
            if(i>0 && i+1<keys.size() && !previous.empty())scores[i]+=carry*previous[i-1];
        }
        double peak=*std::max_element(scores.begin(),scores.end()),sum=0;
        for(double &a:scores){a=std::exp(a-peak);sum+=a;}
        check(std::isfinite(sum) && sum>=1,"Invalid attention");
        double strength=norm(x)*4;
        for(size_t i=0;i<scores.size();++i){
            scores[i]/=sum;
            size_t at=(control==2 && i+1<keys.size()) ? (i+1)%(keys.size()-1) : i;
            float weight=float(strength*scores[i]);
            for(int j=0;j<width;++j)x[j]+=weight*values[at][j];
        }
        previous=std::move(scores);
        start=false;
    }
"""


def program(kind):
    src = t.b.program(kind)
    a = src.index("    int rank=0;")
    b = src.index("    Stack values;", a)
    # Keep the block snapshots separate from the values read from the embedding table.
    src = src[:a] + ATTEND.replace("values", "embeddings") + src[b:]
    a = src.index("    if(i==p.depth-1")
    b = src.index("    if(p.site==i)", a)
    src = (
        src[:a]
        + r"""
    if(i==p.layer && p.start) p.capture(t,n);
    if(i==p.depth-1 && p.layer>=0) {
        State changed=a;
        p.apply(changed);
        ggml_backend_tensor_set(t,changed.data(),offset,sizeof(changed));
    }
"""
        + src[b:]
    )
    a = src.index("    probe.exchange=")
    b = src.index("    auto write_int=", a)
    src = (
        src[:a]
        + r"""
    check(!capture && depth==11 && mode!="swap","Only causal inference is supported");
    if(mode!="plain") probe.load(argv[1],mode);
"""
        + src[b:]
    )
    return k.patch(
        src,
        [
            (
                '#include "ggml-backend.h"',
                '#include "ggml-backend.h"\n#include "gguf.h"',
            ),
            (
                "        auto ids=unpack();",
                "        auto ids=unpack(); if(probe.layer>=0)probe.begin(ids);",
            ),
        ],
    )


backend = isolated(n.runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = k.ROOT / "native", SCRIPT, program
native = backend.native(n.runner.TOOLS)


def job():
    prev = t.b.job()
    return replace(
        prev,
        key="receipts-open-attend-build",
        marker=native.BUILD,
        command=(*prev.command[:-1], SCRIPT.name),
        requires=(t.b.native.BUILD,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        native.build()
        native.built()
