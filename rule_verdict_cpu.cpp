// Inspect the last normalized activation and the two verdict logits on CPU.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

constexpr int dim = 3072, vocab = 131072, yes = 57445, no = 14089;
struct Capture {
    int count = 0;
    std::array<float, dim> values;
};

static bool capture(ggml_tensor *t, bool ask, void *data) {
    if (ask) return std::strcmp(t->name, "result_norm") == 0;
    auto &state = *static_cast<Capture *>(data);
    check(!std::strcmp(t->name, "result_norm") && ggml_is_contiguous(t) &&
          t->type == GGML_TYPE_F32 && ggml_nelements(t) == dim && t->ne[0] == dim,
          "Wrong final normalization");
    ggml_backend_tensor_get(t, state.values.data(), 0, dim * sizeof(float));
    ++state.count;
    return true;
}

int main(int argc, char **argv) try {
    check(argc == 5, "Expected base, adapter, states and thread count");
    int threads = std::stoi(argv[4]);
    check(threads >= 1 && threads <= 6, "Invalid CPU thread count");
    std::ofstream raw(argv[3], std::ios::binary | std::ios::trunc);
    check(bool(raw), "No private output");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    auto *model = llama_model_load_from_file(argv[1], mp);
    check(model && llama_model_n_layer(model) == 26 &&
          llama_vocab_n_tokens(llama_model_get_vocab(model)) == vocab, "Unexpected model");
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.offload_kqv = cp.op_offload = false;
    Capture state;
    cp.cb_eval = capture;
    cp.cb_eval_user_data = &state;
    auto *ctx = llama_init_from_model(model, cp);
    check(ctx, "No CPU context");
    auto *batch = llama_batch_ext_init(ctx);
    auto *adapter = llama_adapter_lora_init(model, argv[2]);
    float scale = 1.0f;
    check(batch && adapter && llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0, "No adapter");
    int count;
    check(bool(std::cin >> count) && count > 0 && count <= 512, "Invalid sample");
    for (int j = 0; j < count; ++j) {
        int n;
        check(bool(std::cin >> n) && n > 4 && n <= 512, "Wrong sequence length");
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            int token;
            check(bool(std::cin >> token) && token >= 0 && token < vocab, "Wrong token");
            int k = llama_batch_ext_add_token(batch, 0, token);
            llama_pos pos = i;
            check(k >= 0 && llama_batch_ext_set_pos(batch, k, &pos) &&
                  llama_batch_ext_set_output_logits(batch, k, i+1 == n), "Invalid token position");
        }
        state.count = 0;
        llama_memory_clear(llama_get_memory(ctx), true);
        check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "Failed decoding");
        auto *p = llama_get_logits_ith(ctx, -1);
        check(p && state.count == 1, "Missing final activation");
        int best = 0;
        for (int k = 0; k < vocab; ++k) {
            check(std::isfinite(p[k]), "Nonfinite score");
            if (k != yes && k != no && p[k] > p[best]) best = k;
        }
        for (auto x : state.values) check(std::isfinite(x), "Nonfinite activation");
        raw.write(reinterpret_cast<const char *>(state.values.data()), dim * sizeof(float));
        const float stats[] = {p[yes], p[no], float(best), p[best]};
        raw.write(reinterpret_cast<const char *>(stats), sizeof(stats));
        check(bool(raw), "Activation write failed");
        if (j == 0 || (j+1) % 12 == 0) std::cout << "Captured " << j+1 << std::endl;
    }
    std::string extra;
    raw.close();
    check(!(std::cin >> extra) && bool(raw), "Trailing input or output error");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
