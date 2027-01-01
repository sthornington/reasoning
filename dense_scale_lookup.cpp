// Independent single-prefix measurements for the final feed-forward projection.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int width = 2816, hidden = 8448, vocab = 131072;
void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}
int read(int low, int high) {
    int x;
    check(bool(std::cin >> x) && x >= low && x <= high, "Bad input");
    return x;
}
struct Tap {
    int seen = 0;
    std::array<float, hidden+width> state{};
};

bool capture(ggml_tensor *t, bool ask, void *data) {
    bool input = !std::strcmp(t->name, "ffn_swiglu-25");
    bool output = !std::strcmp(t->name, "l_out-25");
    if (ask) return input || output;
    auto &tap = *static_cast<Tap *>(data);
    int n = input ? hidden : width;
    check((input || output) && tap.seen++ == (input ? 0 : 1) &&
        t->type == GGML_TYPE_F32 && t->ne[0] == n && ggml_nelements(t) == n &&
        ggml_is_contiguous(t), "Unexpected last layer");
    float *p = tap.state.data() + (input ? 0 : hidden);
    ggml_backend_tensor_get(t, p, 0, n * sizeof(float));
    for (int i=0; i<n; ++i) check(std::isfinite(p[i]), "Invalid state");
    return true;
}
}

int main(int argc, char **argv) try {
    check(argc == 6, "Expected model, adapter, output, threads and capture flag");
    int threads = std::stoi(argv[4]), keep = std::stoi(argv[5]);
    check(threads > 0 && threads <= 6 && (keep==0 || keep==1), "Invalid settings");
    std::ofstream out(argv[3], std::ios::binary | std::ios::trunc);
    check(bool(out), "Failed to open private output");
    llama_backend_init();
    check(llama_supports_gpu_offload(), "GPU not linked");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    auto *model = llama_model_load_from_file(argv[1], mp);
    check(model && llama_model_n_layer(model) == 26 && llama_model_n_embd(model) == width &&
        llama_vocab_n_tokens(llama_model_get_vocab(model)) == vocab, "Unexpected model");
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.offload_kqv = cp.op_offload = true;
    Tap tap;
    cp.cb_eval = capture;
    cp.cb_eval_user_data = &tap;
    auto *ctx = llama_init_from_model(model, cp);
    check(ctx, "Missing context");
    auto *batch = llama_batch_ext_init(ctx);
    auto *adapter = llama_adapter_lora_init(model, argv[2]);
    float scale = 1.0f;
    check(batch && adapter && llama_set_adapters_lora(ctx,&adapter,1,&scale)==0, "Adapter missing");
    int count=read(1,4096);
    for (int j=0; j<count; ++j) {
        int n=read(5,512);
        llama_batch_ext_clear(batch);
        for (int i=0; i<n; ++i) {
            int id=read(0,vocab-1);
            int k=llama_batch_ext_add_token(batch,0,id);
            llama_pos pos=i;
            check(k >= 0 && llama_batch_ext_set_pos(batch,k,&pos) &&
                  llama_batch_ext_set_output_logits(batch,k,i+1==n), "Bad position");
        }
        auto run = [&]() {
            tap.seen=0;
            llama_memory_clear(llama_get_memory(ctx),true);
            check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0, "Decode failure");
            auto *p=llama_get_logits_ith(ctx,-1);
            check(p && tap.seen==2, "Missing final projection");
            for (int k=0; k<vocab; ++k) check(std::isfinite(p[k]), "Invalid score");
            return std::vector<float>(p,p+vocab);
        };
        auto y=run();
        if (j%64==0 || j+1==count) {
            auto state=tap.state;
            check(run()==y && tap.state==state, "Unstable replay");
        }
        auto top=std::max_element(y.begin(),y.end());
        std::array<float,6> rec{y[19267],y[1488],y[57445],y[14089],float(top-y.begin()),*top};
        out.write(reinterpret_cast<const char *>(rec.data()),sizeof(rec));
        if (keep) out.write(reinterpret_cast<const char *>(tap.state.data()),sizeof(tap.state));
        check(bool(out), "Incomplete record");
        if ((j+1)%128==0 || j+1==count) std::cout << "Verified " << j+1 << "/" << count << std::endl;
    }
    std::string extra;
    out.close();
    check(!(std::cin >> extra) && bool(out), "Trailing input or failed output");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
