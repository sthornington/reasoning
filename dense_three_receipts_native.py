"""Greedy vocabulary decoding and last-block residual replacement on full and cut GGUFs."""

from dataclasses import replace
from pathlib import Path

import dense_three_receipts_open as q
from dense_action_parent import isolated

SCRIPT = Path(__file__)
z, n = q.z, q.n
MAXTOK = 5
RANK = 32
STEPSIZE = (2 + 2 * n.D) * 4
STRIDE = 4 + MAXTOK * STEPSIZE
MEMBERS = r"""
    int depth=0;
    bool exchange=false;
    int rank=0;
    std::vector<float> weights;
    void correct(State &r) const {
        double norm=0;
        for(float x:r) norm+=double(x)*x;
        norm=std::sqrt(norm);
        check(norm>0 && std::isfinite(norm),"Empty state");
        std::vector<double> latent(rank);
        for(int k=0;k<rank;++k) {
            const float *a=weights.data()+k*(width+1);
            double dot=0;
            for(int i=0;i<width;++i) dot+=double(r[i])*a[i];
            latent[k]=dot/norm+a[width];
        }
        const float *b=weights.data()+rank*(width+1);
        for(int j=0;j<width;++j) {
            double update=b[rank*width+j];
            for(int k=0;k<rank;++k) update+=b[k*width+j]*latent[k];
            r[j]+=float(norm*update);
            check(std::isfinite(r[j]),"Bad residual correction");
        }
    }
"""
PATCH = r"""    if(i==p.depth-1 && (p.exchange || p.rank)) {
        State replacement=p.exchange ? p.values[10] : a;
        if(p.rank) p.correct(replacement);
        ggml_backend_tensor_set(t,replacement.data(),offset,sizeof(replacement));
    }
"""
RUN = r"""
    const bool capture=mode=="trace";
    probe.depth=depth;
    probe.exchange=mode=="swap";
    if(probe.exchange || capture) check(depth==15,"Need full body");
    if(!capture && !probe.exchange && mode!="plain") {
        check(depth==11,"Correction expects a cut body");
        std::ifstream f(mode,std::ios::binary);
        f.read(reinterpret_cast<char*>(&probe.rank),4);
        check(bool(f) && probe.rank==32,"Wrong residual rank");
        probe.weights.resize(probe.rank*(2*width+1)+width);
        f.read(reinterpret_cast<char*>(probe.weights.data()),probe.weights.size()*4);
        check(f && f.peek()==EOF,"Wrong correction size");
        for(float x:probe.weights) check(std::isfinite(x),"Bad projection coefficient");
    }
    auto write_int=[&](int i){raw.write(reinterpret_cast<char*>(&i),4);};
    auto start=std::chrono::steady_clock::now();
    for(int j=0;j<rows;++j) {
        auto ids=unpack();
        llama_memory_clear(llama_get_memory(ctx),true);
        llama_batch_ext_clear(batch);
        int pos=int(ids.size());
        for(int i=0;i<pos;++i) add(batch,ids[i],i,i==pos-1);
        Request gold,answer;
        if(capture) {
            std::string target;
            check(bool(std::cin>>target) && target.size()==3,"Bad training sequence");
            for(auto c:target) check(c>='0' && c<='9',"Unexpected training target");
            gold.resize(4);
            int len=llama_tokenize(v,target.data(),int(target.size()),gold.data(),4,false,false);
            check(len>0 && len<=4,"Unexpected target tokens");
            gold.resize(len);
            std::array<char,256> checktext{};
            int l=llama_detokenize(v,gold.data(),len,checktext.data(),256,false,false);
            check(l>=0 && std::string(checktext.data(),l)==target,"Failed answer roundtrip");
            gold.push_back(2);
            write_int(int(gold.size()));
        }
        for(int step=0;step<24;++step) {
            probe.count=0;
            check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Language decode failed");
            const float *logits=llama_get_logits_ith(ctx,-1);
            check(logits && probe.count==depth,"Missing block");
            int best=0;
            for(int i=0;i<vocab;++i) {
                check(std::isfinite(logits[i]),"Invalid logit");
                if(logits[i]>logits[best])best=i;
            }
            int token=best;
            if(capture) {
                token=gold.at(step);
                write_int(token);
                write_int(best);
                for(int site:{10,14}) {
                    const auto &state=probe.values[site];
                    raw.write(reinterpret_cast<const char*>(state.data()),sizeof(state));
                }
            }
            answer.push_back(token);
            if(token==2 || step==23) break;
            llama_batch_ext_clear(batch);
            add(batch,token,pos++,true);
        }
        if(capture) {
            check(answer==gold,"Training prefix mismatch");
            std::vector<char> zeros((5-gold.size())*(2+2*width)*4,0);
            if(!zeros.empty()) raw.write(zeros.data(),zeros.size());
        } else {
            std::array<char,8192> text{};
            int count=int(answer.size());
            int len=count-(answer.back()==2);
            int bytes=len ? llama_detokenize(v,answer.data(),len,text.data(),int(text.size()),false,false) : 0;
            check(bytes>=0,"Bad generated text");
            write_int(count);
            write_int(bytes);
            raw.write(reinterpret_cast<const char*>(answer.data()),count*4);
            raw.write(text.data(),bytes);
        }
        check(bool(raw),"Language write failed");
        if(j%24==0)std::cout<<"Completed "<<j+1<<" of "<<rows<<std::endl;
    }
"""


def program(kind):
    code = z.program(kind)
    for old, new in [
        ("struct Probe {", "struct Probe {" + MEMBERS),
        ("    if(p.site==i) {", PATCH + "    if(p.site==i) {"),
    ]:
        if code.count(old) != 1:
            raise ValueError("Native instrumentation changed")
        code = code.replace(old, new)
    a = code.index("    const bool capture=")
    b = code.index("    double elapsed=", a)
    return code[:a] + RUN + code[b:]


backend = isolated(n.runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = q.ROOT / "native", SCRIPT, program
native = backend.native(n.runner.TOOLS)


def job():
    base = next(n.jobs())
    return replace(
        base,
        key="receipts-open-build",
        marker=native.BUILD,
        command=(*base.command[:-2], SCRIPT.name),
        requires=(z.native.BUILD,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        native.build()
        native.built()
