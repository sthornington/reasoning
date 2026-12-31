// A CPU-only graph and adapter check before requesting the accelerator.
#include "llama.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

static void check(bool ok,const char *why){
    if(!ok) throw std::runtime_error(why);
}

int main(int argc,char **argv) try {
    check(argc==5,"Arguments");
    const int width=std::stoi(argv[3]);
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;
    auto *m=llama_model_load_from_file(argv[1],mp);
    check(m && llama_model_n_embd(m)==width && llama_model_n_head(m)==32 &&
          llama_model_n_head_kv(m)==8 && llama_model_n_layer(m)==26 &&
          llama_model_n_params(m)==std::stoull(argv[4]),"Unexpected model dimensions");
    auto *vocab=llama_model_get_vocab(m);
    check(llama_vocab_n_tokens(vocab)==131072,"Vocabulary changed");
    auto cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=cp.n_ubatch=128;
    cp.n_threads=cp.n_threads_batch=2;
    cp.offload_kqv=cp.op_offload=false;
    auto *ctx=llama_init_from_model(m,cp);
    auto *ad=llama_adapter_lora_init(m,argv[2]);
    float one=1;
    check(ctx && ad && !llama_set_adapters_lora(ctx,&ad,1,&one),"Invalid adapter");
    auto *b=llama_batch_ext_init(ctx);
    check(b,"Missing batch");
    for(int i=0;i<3;i++){
        int j=llama_batch_ext_add_token(b,0,i+1);
        llama_pos pos=i;
        check(i==j && llama_batch_ext_set_pos(b,j,&pos) &&
              llama_batch_ext_set_output_logits(b,j,i==2),"Sequence setup failed");
    }
    check(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b),"Forward failed");
    const float *out=llama_get_logits_ith(ctx,-1);
    check(out,"No logits");
    float lo=out[0],hi=lo;
    for(int i=0;i<131072;i++){
        check(std::isfinite(out[i]),"Nonfinite logit");
        lo=std::min(lo,out[i]);
        hi=std::max(hi,out[i]);
    }
    check(lo<hi,"Collapsed scores");
    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
    std::cout<<width<<" 131072\n";
    return 0;
} catch(const std::exception &e){
    std::cerr<<e.what()<<"\n";
    return 1;
}
