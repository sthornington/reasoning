// Direct single-request greedy replies with the model's unaltered output vocabulary.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int vocab = 131072, yes = 57445, no = 14089, budget = 24;

static void check(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

static void add(llama_batch_ext *batch, llama_token token, llama_pos pos, bool last) {
    int i = llama_batch_ext_add_token(batch, 0, token);
    check(i >= 0 && llama_batch_ext_set_pos(batch, i, &pos)
        && llama_batch_ext_set_output_logits(batch, i, last), "Batch failed");
}

int main(int argc, char **argv) try {
    check(argc == 7, "Expected model, adapter, output, threads, device and batch size");
    int threads = std::stoi(argv[4]), rows = std::stoi(argv[6]);
    check(threads >= 1 && threads <= 6 && rows > 0 && rows <= 1440, "Invalid limits");
    std::string device = argv[5];
    bool gpu = device == "gpu";
    check(gpu || device == "cpu", "Wrong device");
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
    auto *ctx = llama_init_from_model(model, cp);
    check(ctx, "No context");
    auto *batch = llama_batch_ext_init(ctx);
    auto *adapter = llama_adapter_lora_init(model, argv[2]);
    float scale = 1.0f;
    check(batch && adapter && llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0, "No adapter");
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
            check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "Decode failed");
            const auto *p = llama_get_logits_ith(ctx, -1);
            check(p, "Missing logits");
            int best = std::max_element(p, p + vocab) - p;
            check(std::isfinite(p[best]), "Invalid logit");
            if (step == 0) {
                int other = 0;
                for (int k = 0; k < vocab; ++k) {
                    check(std::isfinite(p[k]), "Invalid first scores");
                    if (k != yes && k != no && p[k] > p[other]) other = k;
                }
                const float scores[] = {p[yes], p[no], float(other), p[other]};
                raw.write(reinterpret_cast<const char *>(scores), sizeof(scores));
            }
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
