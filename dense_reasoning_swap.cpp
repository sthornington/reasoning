// Measure a frozen GGUF under same-case and paired BF16 feed-forward inputs.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

static void verify(bool valid, const char *msg) {
    if (!valid) throw std::runtime_error(msg);
}

constexpr int Width=9216, Hidden=3072, Vocab=131072, Rows=96;
using Input=std::array<float,Width>;
using State=std::array<float,Hidden>;

struct Readout {
    Input x;
    State h;
    int hits=0;
    const Input * donor=nullptr;
};

static bool capture(ggml_tensor *t, bool ask, void *opaque) {
    auto &tap=*static_cast<Readout *>(opaque);
    bool input=tap.hits==0;
    bool match=tap.hits<2 && std::strcmp(t->name,input?"ffn_swiglu-25":"l_out-25")==0;
    if (ask) return match;
    const int size=input?Width:Hidden;
    verify(match && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t)
            && ggml_nelements(t)==size && t->ne[0]==size,"Unexpected tensor");
    float *dest=input?tap.x.data():tap.h.data();
    ggml_backend_tensor_get(t,dest,0,size*sizeof(float));
    for (int k=0;k<size;++k) verify(std::isfinite(dest[k]),"Nonfinite activation");
    if (input && tap.donor) {
        ggml_backend_tensor_set(t,tap.donor->data(),0,sizeof(Input));
        Input check;
        ggml_backend_tensor_get(t,check.data(),0,sizeof(Input));
        verify(check==*tap.donor,"Inexact intervention");
    }
    ++tap.hits;
    return true;
}

int main(int argc,char **argv) try {
    verify(argc==4,"Expected GGUF, donor inputs and private output");
    std::ifstream file(argv[2],std::ios::binary);
    file.seekg(744ULL*Width*2);
    std::vector<Input> donors(Rows);
    for (auto &v:donors) {
        std::array<uint16_t,Width> words;
        verify(bool(file.read(reinterpret_cast<char *>(words.data()),sizeof(words))),"Missing BF16 donor");
        for (int j=0;j<Width;++j) {
            uint32_t raw=uint32_t(words[j])<<16;
            std::memcpy(&v[j],&raw,sizeof(float));
            verify(std::isfinite(v[j]),"Bad input");
        }
    }
    verify(file.peek()==EOF,"Trailing donor data");
    std::ofstream out(argv[3],std::ios::binary);
    verify(bool(out),"Missing output");
    llama_backend_init();
    verify(llama_supports_gpu_offload(),"GPU unavailable");
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    auto *model=llama_model_load_from_file(argv[1],mp);
    verify(model && llama_model_n_params(model)==3429006336ULL &&
        llama_model_n_layer(model)==26 && llama_vocab_n_tokens(llama_model_get_vocab(model))==Vocab,"Bad architecture");
    Readout tap;
    auto cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=cp.n_ubatch=512;
    cp.n_seq_max=1;
    cp.n_threads=cp.n_threads_batch=3;
    cp.cb_eval=capture;
    cp.cb_eval_user_data=&tap;
    auto *ctx=llama_init_from_model(model,cp);
    verify(ctx,"No runtime");
    auto *batch=llama_batch_ext_init(ctx);
    verify(batch,"No batch");
    for (int row=0;row<Rows;++row) {
        int n;
        verify(bool(std::cin>>n) && n>4 && n<=512,"Bad request");
        llama_batch_ext_clear(batch);
        for (int j=0;j<n;++j) {
            int id;
            verify(bool(std::cin>>id) && id>=0 && id<Vocab,"Bad input token");
            int k=llama_batch_ext_add_token(batch,0,id);
            llama_pos pos=j;
            verify(k>=0 && llama_batch_ext_set_pos(batch,k,&pos)
                && llama_batch_ext_set_output_logits(batch,k,j==n-1),"Bad token");
        }
        auto evaluate=[&](const Input *donor) {
            tap.hits=0;
            tap.donor=donor;
            llama_memory_clear(llama_get_memory(ctx),true);
            verify(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0 && tap.hits==2,"Missing trace");
            auto *p=llama_get_logits_ith(ctx,-1);
            verify(p,"Missing output");
            std::vector<float> logits(p,p+Vocab);
            for (float x:logits) verify(std::isfinite(x),"Nonfinite logit");
            return logits;
        };
        auto original=evaluate(nullptr);
        auto x=tap.x;
        auto h=tap.h;
        std::array<State,3> states;
        std::array<std::vector<float>,3> logits;
        states[0]=h;
        logits[0]=original;
        for (int j=0;j<2;++j) {
            logits[1+j]=evaluate(&donors[row^j]);
            verify(tap.x==x,"Upstream input changed");
            states[1+j]=tap.h;
        }
        verify(evaluate(nullptr)==original && x==tap.x && h==tap.h,"Failed activation rollback");
        // Probe IDs are read strictly after generation and rollback.
        int a,b;
        verify(bool(std::cin>>a>>b) && a!=b && std::min(a,b)>=0 && std::max(a,b)<Vocab,"Bad probes");
        out.write(reinterpret_cast<const char *>(x.data()),sizeof(x));
        for (int j=0;j<3;++j) {
            auto &v=logits[j];
            auto best=std::max_element(v.begin(),v.end());
            float selected=v[a], gap=selected-v[b];
            int id=int(best-v.begin());
            v[a]=-INFINITY;
            float stats[]={float(id),float(id==a),gap,selected-*std::max_element(v.begin(),v.end())};
            out.write(reinterpret_cast<const char *>(states[j].data()),sizeof(State));
            out.write(reinterpret_cast<const char *>(stats),sizeof(stats));
        }
        verify(bool(out),"Write failed");
        if ((row+1)%12==0) std::cout<<"Restored "<<row+1<<" probes"<<std::endl;
    }
    std::string extra;
    verify(!(std::cin>>extra),"Trailing requests");
    out.close();
    verify(bool(out),"Incomplete output");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
