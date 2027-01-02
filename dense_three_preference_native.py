"""Layerwise matched swaps at the last prompt token with the reader bypassed."""

import sys
from dataclasses import replace
from pathlib import Path

import dense_three_blind_trial as z
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = z.teacher.ROOT / "preference"
runner = z.fit.runner
LAYERS = 15
# The leading space is part of every candidate token.
CHOICES = (" YES", " NO", " UNKNOWN", " X", " Y", " A", " B")
TOKENS = (57445, 14089, 117195, 2628, 1945, 1349, 1398)
HEAD = r"""
using State=std::array<float,width>;
using Stack=std::array<State,15>;
struct Probe {
    Stack values;
    int count=0, site=-1;
    const Stack *donor=nullptr;
};

static bool tap(ggml_tensor *t, bool ask, void *data) {
    bool observe=!std::strncmp(t->name,"l_out-",6);
    if(ask) return observe;
    auto &p=*static_cast<Probe*>(data);
    int i=p.count++;
    int64_t n=ggml_nelements(t);
    check(observe && i<15 && ("l_out-"+std::to_string(i))==t->name &&
          t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
          t->ne[0]==width && n>=width && n%width==0,"Unexpected layer");
    size_t offset=(n-width)*sizeof(float);
    auto &a=p.values[i];
    ggml_backend_tensor_get(t,a.data(),offset,sizeof(a));
    if(p.site==i) {
        check(p.donor!=nullptr,"No matched donor");
        const State &s=(*p.donor)[i];
        ggml_backend_tensor_set(t,s.data(),offset,sizeof(s));
    }
    return true;
}
"""

LOOP = r"""
    const char *labels[]={@LABELS@};
    const int tokens[]={@TOKENS@};
    for(int i=0;i<7;++i) {
        llama_token x[8];
        check(llama_tokenize(v,labels[i],int(std::strlen(labels[i])),x,8,false,false)==1 &&
              x[0]==tokens[i],"Wrong action vocabulary");
    }
    using Request=std::vector<llama_token>;
    auto unpack=[&]() {
        int bytes;
        check(bool(std::cin >> bytes) && bytes>0 && bytes<=8192,"Wrong input length");
        std::string prompt(bytes,' ');
        for(auto &c:prompt) {
            int b;
            check(bool(std::cin>>b) && b>0 && b<=255,"Invalid byte");
            c=char(b);
        }
        Request ids(512);
        int n=llama_tokenize(v,prompt.data(),bytes,ids.data(),512,false,true);
        check(n>6 && n<488 && ids[0]==1 && ids[1]==17,"Invalid prompt");
        ids.resize(n);
        for(int x:ids) prefix<<x<<' ';
        prefix<<'\n';
        check(bool(prefix),"Write failed");
        return ids;
    };
    auto score=[&](const Request &ids,int site,const Stack *other,const Stack *self) {
        llama_memory_clear(llama_get_memory(ctx),true);
        llama_batch_ext_clear(batch);
        int n=int(ids.size());
        for(int i=0;i<n;++i) add(batch,ids[i],i,i==n-1);
        probe.count=0; probe.site=site; probe.donor=other;
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Decode failed");
        const auto *p=llama_get_logits_ith(ctx,-1);
        check(p && probe.count==15,"Skipped residual");
        if(self) for(int i=0;i<=site;i++) check((*self)[i]==probe.values[i],"Changed pre-intervention state");
        int top=std::max_element(p,p+vocab)-p;
        for(int i=0;i<vocab;++i) check(std::isfinite(p[i]),"Nonfinite logit");
        std::array<float,9> out;
        out[0]=float(top); out[1]=p[top];
        for(int j=0;j<7;++j) out[2+j]=p[tokens[j]];
        return out;
    };
    auto save=[&](const auto &x) {
        raw.write(reinterpret_cast<const char*>(x.data()),sizeof(x));
        check(bool(raw),"Write failed");
    };
    auto start=std::chrono::steady_clock::now();
    for(int j=0;j<rows;) {
        int paired;
        check(bool(std::cin>>paired) && (paired==1 || paired==2) && j+paired<=rows,"Invalid pair");
        auto a=unpack();
        auto first=score(a,-1,nullptr,nullptr);
        Stack left=probe.values;
        save(first);
        if(paired==2) {
            auto b=unpack();
            auto second=score(b,-1,nullptr,nullptr);
            Stack right=probe.values;
            save(second);
            for(int k=0;k<15;++k) {
                auto x=score(a,k,&right,&left);
                auto y=score(b,k,&left,&right);
                if(k==14) check(x==second && y==first,"Final swap failed");
                save(x); save(y);
            }
            check(score(b,-1,nullptr,nullptr)==second && probe.values==right,"Second rollback failed");
        }
        check(score(a,-1,nullptr,nullptr)==first && probe.values==left,"First rollback failed");
        j+=paired;
        if(j%24==0) std::cout<<"Verified prefixes "<<j<<std::endl;
    }
"""


def program(kind):
    import json

    if kind != runner.TOOLS:
        raise ValueError("Unrecognized backend")
    src = runner.program(kind)
    start = src.index("struct Bridge {")
    add = src.index("static void add(")
    run = src.index("    auto start=std::chrono::steady_clock::now();")
    end = src.index("    double elapsed=", run)
    loop = LOOP.replace("@LABELS@", ",".join(map(json.dumps, CHOICES))).replace(
        "@TOKENS@", ",".join(map(str, TOKENS))
    )
    src = src[:start] + HEAD + src[add:run] + loop + src[end:]
    for before, after in (
        (
            "Bridge bridge;\n    bridge.load(argv[5]);",
            """Probe probe;
    const std::string mode=argv[5];
    check(mode=="on" || mode=="off","Unknown adapter arm");""",
        ),
        ("cp.cb_eval_user_data=&bridge;", "cp.cb_eval_user_data=&probe;"),
        (
            "batch && adapter && llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0",
            'batch && adapter && (mode=="off" || llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0)',
        ),
        ("threads and residual weights", "threads and adapter condition"),
    ):
        if src.count(before) != 1:
            raise ValueError("Missing native site")
        src = src.replace(before, after)
    return src


backend = isolated(runner.backend)
backend.SCRIPT, backend.ROOT, backend.program = SCRIPT, ROOT / "native", program
native = backend.native(runner.TOOLS)


def job():
    b = next(runner.jobs())
    return replace(
        b,
        key="preference-build",
        marker=native.BUILD,
        command=(*b.command[:-2], SCRIPT.name, "build"),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] != ["build"]:
            raise ValueError("Unknown probe")
        native.build()
        native.built()
