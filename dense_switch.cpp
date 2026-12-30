// Compare equal-byte Q3_K layer edits in one private GPU copy.
// Each probe starts with empty attention memory and two scored next tokens.
#include "llama.h"
#include "llama-model.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void check(bool value, const char *msg) {
    if (!value) throw std::runtime_error(msg);
}

constexpr int layers=26, width=3072, rows=8448, vocab=131072, bytes=rows*1320;
using Buffer=std::vector<uint8_t>;
struct Matrix {
    ggml_tensor *tensor{};
    Buffer original, corrected;
    void load(llama_model *model, const std::string &root, const std::string &key) {
        tensor=const_cast<ggml_tensor *>(model->get_tensor(key.c_str()));
        check(tensor && tensor->type==GGML_TYPE_Q3_K && ggml_is_contiguous(tensor)
            && tensor->ne[0]==width && tensor->ne[1]==rows && tensor->nb[1]==1320
            && ggml_nbytes(tensor)==bytes && tensor->buffer
            && !ggml_backend_buffer_is_host(tensor->buffer),"Wrong device layout");
        original.resize(bytes);
        ggml_backend_tensor_get(tensor,original.data(),0,bytes);
        std::ifstream in(root+"/"+key+".0.codes",std::ios::binary);
        corrected.resize(bytes);
        check(in.read(reinterpret_cast<char *>(corrected.data()),bytes)
              && in.peek()==EOF && original!=corrected,"Missing correction");
    }
    void write(bool on) {
        const auto &v=on?corrected:original;
        ggml_backend_tensor_set(tensor,v.data(),0,bytes);
    }
    void verify(bool on, Buffer &buf) const {
        ggml_backend_tensor_get(tensor,buf.data(),0,bytes);
        check(buf==(on?corrected:original),"Device readback changed");
    }
};

struct Example {
    int active, n, at[2], gold[2];
    std::vector<int> tokens;
    void read() {
        check(bool(std::cin>>active>>n>>at[0]>>gold[0]>>at[1]>>gold[1])
            && (active==0 || active==1) && n>=5 && n<=512
            && 0<=at[0] && at[0]<at[1] && at[1]==n-1
            && gold[0]>=0 && gold[0]<vocab && gold[1]>=0 && gold[1]<vocab,"Wrong sample");
        tokens.resize(n);
        for (int &token:tokens)
            check(bool(std::cin>>token) && token>=0 && token<vocab,"Wrong token");
        check(tokens[at[0]+1]==gold[0],"Mismatched prefix");
    }
};

static void score(const float *p, int gold) {
    check(p!=nullptr,"Missing logits");
    const int best=int(std::max_element(p,p+vocab)-p);
    double sum=0;
    for (int j=0;j<vocab;++j) sum+=std::exp(p[j]-p[best]);
    const double loss=std::log(sum)+double(p[best])-double(p[gold]);
    check(std::isfinite(loss) && loss>=0,"Nonfinite loss");
    std::cout<<' '<<best<<' '<<loss;
}

int main(int argc, char **argv) try {
    check(argc==4,"Expected model, adapter and corrections folder");
    int cases,count;
    check(bool(std::cin>>cases>>count) && cases>0 && cases<=256 && count>1 && count<100,
          "Unexpected experiment");
    std::vector<Example> items(cases);
    for (auto &x:items) x.read();
    std::vector<int> masks(count);
    for (int &m:masks) check(bool(std::cin>>m) && m>=0 && m<(1<<layers),"Invalid layer mask");
    std::string extra;
    check(masks.front()==0 && masks.back()==0 && !(std::cin>>extra),"Missing rollback");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;
    mp.use_extra_bufts=false;
    auto *model=llama_model_load_from_file(argv[1],mp);
    check(model && llama_model_n_params(model)==3244981248ULL
        && llama_model_n_layer(model)==layers && llama_vocab_n_tokens(llama_model_get_vocab(model))==vocab,
        "Unexpected model");
    auto cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=cp.n_ubatch=512;
    cp.n_seq_max=1;
    cp.n_threads=cp.n_threads_batch=4;
    auto *ctx=llama_init_from_model(model,cp);
    check(ctx,"Missing context");
    auto *batch=llama_batch_ext_init(ctx);
    auto *adapter=llama_adapter_lora_init(model,argv[2]);
    check(batch && adapter,"Missing batch or adapter");
    std::array<Matrix,2*layers> tensors;
    for (int i=0;i<layers;++i) {
        const auto key="blk."+std::to_string(i)+".ffn_";
        tensors[2*i].load(model,argv[3],key+"gate.weight");
        tensors[2*i+1].load(model,argv[3],key+"up.weight");
    }
    int mask=0,active=0;
    Buffer buf(bytes);
    std::cout<<std::setprecision(16);
    for (int next:masks) {
        llama_synchronize(ctx);
        for (int j=0;j<2*layers;++j) {
            int bit=1<<(j/2);
            if ((mask^next)&bit) {
                tensors[j].write(next&bit);
                tensors[j].verify(next&bit,buf);
            }
        }
        mask=next;
        std::cout<<mask;
        for (const auto &x:items) {
            llama_memory_clear(llama_get_memory(ctx),true);
            if (active!=x.active) {
                float scale=1;
                active=x.active;
                check(llama_set_adapters_lora(ctx,active?&adapter:nullptr,active,active?&scale:nullptr)==0,
                      "Adapter switch failed");
            }
            llama_batch_ext_clear(batch);
            for (int i=0;i<x.n;++i) {
                int k=llama_batch_ext_add_token(batch,0,x.tokens[i]);
                llama_pos pos=i;
                check(k>=0 && llama_batch_ext_set_pos(batch,k,&pos)
                    && llama_batch_ext_set_output_logits(batch,k,i==x.at[0] || i==x.at[1]),"Batch failed");
            }
            check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Decode failed");
            for (int j=0;j<2;++j) {
                auto *p=llama_get_logits_ith(ctx,j-2);
                check(p==llama_get_logits_ith(ctx,x.at[j]),"Different token position");
                score(p,x.gold[j]);
            }
        }
        std::cout<<std::endl;
    }
    llama_synchronize(ctx);
    for (const auto &t:tensors) t.verify(false,buf);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch(const std::exception &err) {
    std::cerr<<err.what()<<std::endl;
    return 1;
}
