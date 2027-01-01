// Evaluate a one-vector residual connection in a single student, including all generated tokens.
#include "ggml-backend.h"
#include <array>
#include <chrono>
#include <cstring>
#include <sys/resource.h>
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int vocab = 131072, width = 2816, hidden = 5120, budget = 24;

static void check(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Bridge {
    std::array<int32_t,4> channel{};
    std::array<float,width> output{};
    int stage=0;
    float value=0;

    void load(const char *path) {
        std::ifstream f(path,std::ios::binary);
        f.read(reinterpret_cast<char*>(channel.data()),sizeof(channel));
        f.read(reinterpret_cast<char*>(output.data()),sizeof(output));
        check(f && f.peek()==EOF,"Incomplete projection");
        for(int j=0;j<4;j++) check(channel[j]>=0 && channel[j]<hidden &&
          (!j || channel[j]>channel[j-1]),"Bad channel index");
        for(float x:output) check(std::isfinite(x),"Bad output weight");
    }
};

static bool tap(ggml_tensor *t, bool ask, void *data) {
    const bool read=!std::strcmp(t->name,"ffn_swiglu-13");
    const bool write=!std::strcmp(t->name,"l_out-25");
    if(ask) return read || write;
    auto &b=*static_cast<Bridge*>(data);
    check((read || write) && b.stage++==(read ? 0 : 1) &&
          t->type==GGML_TYPE_F32 && ggml_is_contiguous(t),"Unexpected bridge site");
    if(read) {
        check(t->ne[0]==hidden && ggml_nelements(t)>=hidden,"Wrong channel count");
        std::array<float,hidden> z;
        size_t offset=sizeof(float)*(ggml_nelements(t)-hidden);
        ggml_backend_tensor_get(t,z.data(),offset,sizeof(z));
        const auto &k=b.channel;
        b.value=(z[k[0]]+z[k[1]])-(z[k[2]]+z[k[3]]);
        check(std::isfinite(b.value),"Bad activation");
    } else {
        check(t->ne[0]==width && ggml_nelements(t)==width,"Wrong readout");
        std::array<float,width> r;
        ggml_backend_tensor_get(t,r.data(),0,sizeof(r));
        for (int i=0;i<width;++i) r[i]+=b.value*b.output[i];
        ggml_backend_tensor_set(t,r.data(),0,sizeof(r));
    }
    return true;
}

static void add(llama_batch_ext *batch, llama_token token, llama_pos pos, bool last) {
    int i = llama_batch_ext_add_token(batch, 0, token);
    check(i >= 0 && llama_batch_ext_set_pos(batch, i, &pos)
        && llama_batch_ext_set_output_logits(batch, i, last), "Batch failed");
}

int main(int argc, char **argv) try {
    check(argc==6,"Expected model, adapter, output, threads and residual weights");
    int threads=std::stoi(argv[4]), rows=0;
    check(bool(std::cin>>rows) && rows>=1 && rows<=1440 && threads>0 && threads<=6,"Invalid dimensions");
    Bridge bridge;
    bridge.load(argv[5]);
    constexpr bool gpu=true;
    std::ofstream raw(argv[3], std::ios::binary | std::ios::trunc);
    check(bool(raw), "Private output unavailable");
    llama_backend_init();
    check(!gpu || llama_supports_gpu_offload(), "GPU unavailable");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = gpu ? 99 : 0;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    auto *model = llama_model_load_from_file(argv[1], mp);
    check(model && llama_model_n_layer(model) == 26, "Unexpected model");
    auto *v = llama_model_get_vocab(model);
    check(llama_vocab_n_tokens(v) == vocab && llama_vocab_eos(v) == 2, "Wrong vocabulary");
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.offload_kqv = cp.op_offload = gpu;
    cp.cb_eval=tap;
    cp.cb_eval_user_data=&bridge;
    auto *ctx = llama_init_from_model(model, cp);
    check(ctx, "No context");
    auto *batch = llama_batch_ext_init(ctx);
    auto *adapter = llama_adapter_lora_init(model, argv[2]);
    float scale = 1.0f;
    check(batch && adapter && llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0, "No adapter");
    auto start=std::chrono::steady_clock::now();
    for (int j = 0; j < rows; ++j) {
        int n;
        check(bool(std::cin >> n) && n > 4 && n + budget < 512, "Wrong context");
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            int t;
            check(bool(std::cin >> t) && t >= 0 && t < vocab, "Invalid prompt token");
            add(batch, t, i, i == n - 1);
        }
        std::vector<llama_token> reply;
        for (int step = 0; step < budget; ++step) {
            bridge.stage=0;
            check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "Decode failed");
            const auto *p = llama_get_logits_ith(ctx, -1);
            check(p && bridge.stage==2,"Missing logits or skipped connection");
            int best = std::max_element(p, p + vocab) - p;
            check(std::isfinite(p[best]), "Invalid logit");
            for(int k=0;k<vocab;++k) check(std::isfinite(p[k]),"Nonfinite score");
            reply.push_back(best);
            if (best == 2) break;
            llama_batch_ext_clear(batch);
            add(batch, best, n + step, true);
        }
        char text[8192];
        int count = int(reply.size());
        int len = llama_detokenize(v, reply.data(), count - int(reply.back() == 2), text, sizeof(text), true, false);
        check(len >= 0 && len <= int(sizeof(text)), "Detokenization failed");
        const int32_t header[] = {count, len};
        raw.write(reinterpret_cast<const char *>(header), sizeof(header));
        raw.write(reinterpret_cast<const char *>(reply.data()), count * sizeof(llama_token));
        raw.write(text, len);
        check(bool(raw), "Write failed");
        if (j == 0 || (j + 1) % 12 == 0) std::cout << "Generated " << j + 1 << std::endl;
    }
    double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    struct rusage usage{};
    check(getrusage(RUSAGE_SELF,&usage)==0,"No memory reading");
    double stats[]={elapsed,double(usage.ru_maxrss)};
    raw.write(reinterpret_cast<const char*>(stats),sizeof(stats));
    raw.close();
    std::string extra;
    check(!(std::cin >> extra) && bool(raw), "Unexpected trailing data");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
