// Exact factorial exchanges at layer 22 on one GPU, with the two real adapters.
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
constexpr int dim = 2816, vocab = 131072;
using Values = std::vector<float>;
using Score = std::array<float, 4>;
void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

int read(int low, int high) {
    int x;
    check(bool(std::cin >> x) && x >= low && x <= high, "Unexpected input");
    return x;
}

struct Swap {
    int file = 0, mask = -1, events = 0;
    std::array<int, 5> edge{};
    Values pre, endpoint[2], tmp;

    void tap(ggml_tensor *t, bool before) {
        const auto length = edge.back() * dim;
        check(t->type == GGML_TYPE_F32 && t->ne[0] == dim && ggml_is_contiguous(t)
              && ggml_nelements(t) == length, "Invalid layer 22 boundary");
        check(events++ == (before ? 0 : 1), "Unexpected order");
        tmp.resize(length);
        ggml_backend_tensor_get(t, tmp.data(), 0, length * sizeof(float));
        if (file == 0 && mask < 0) {
            for (float f : tmp) check(std::isfinite(f), "Bad state");
            (before ? pre : endpoint[0]) = tmp;
        } else if (before) {
            check(tmp == pre, "Upstream state changed");
        } else if (mask < 0 && file == 1) {
            for (float f : tmp) check(std::isfinite(f), "Bad donor");
            endpoint[1] = tmp;
        } else {
            check(tmp == endpoint[file], "State drift before patch");
            for (int g = 0; g < 4; ++g) {
                const auto &src = endpoint[(mask >> g) & 1];
                int start = edge[g] * dim, end = edge[g+1] * dim;
                std::copy(src.begin()+start, src.begin()+end, tmp.begin()+start);
            }
            ggml_backend_tensor_set(t, tmp.data(), 0, length * sizeof(float));
        }
    }
};

bool capture(ggml_tensor *t, bool ask, void *data) {
    bool before = !std::strcmp(t->name, "ffn_inp-22");
    bool after = !std::strcmp(t->name, "l_out-22");
    if (ask) return before || after;
    check(before || after, "Unknown callback");
    static_cast<Swap *>(data)->tap(t, before);
    return true;
}

std::vector<int> prompt(const llama_vocab *v, int length) {
    int n = read(0, 512);
    std::vector<int> ids(n);
    for (auto &x : ids) x = read(0, vocab-1);
    int bytes = read(0, 4096);
    check(length == 4+n+bytes && (n >= 5 || bytes), "Malformed prefix");
    if (bytes) {
        std::string text(bytes, ' ');
        for (char &c : text) c = static_cast<char>(read(1, 127));
        std::vector<int> native(512);
        int count = llama_tokenize(v, text.data(), bytes, native.data(), 512, false, true);
        check(count >= 5 && count <= 512, "Invalid token count");
        native.resize(count);
        if (!n) return native;
        check(count == n && std::equal(ids.begin(), ids.end(), native.begin()), "Tokenizer mismatch");
    }
    return ids;
}

int boundary(const std::vector<int> &ids, int token) {
    check(std::count(ids.begin(), ids.end(), token) == 1, "Ambiguous delimiter");
    return std::find(ids.begin(), ids.end(), token) - ids.begin();
}
}

int main(int argc, char **argv) try {
    check(argc == 6, "Expected model, first adapter, output, threads, second adapter");
    int threads = std::stoi(argv[4]);
    check(threads > 0 && threads <= 6, "Thread count");
    std::ofstream out(argv[3], std::ios::binary | std::ios::trunc);
    check(bool(out), "Cannot write private output");
    llama_backend_init();
    check(llama_supports_gpu_offload(), "GPU not linked");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    auto *model = llama_model_load_from_file(argv[1], mp);
    check(model && llama_model_n_layer(model) == 26 && llama_model_n_embd(model) == dim &&
          llama_vocab_n_tokens(llama_model_get_vocab(model)) == vocab, "Unexpected model");
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.offload_kqv = cp.op_offload = true;
    Swap state;
    cp.cb_eval = capture;
    cp.cb_eval_user_data = &state;
    auto *ctx = llama_init_from_model(model, cp);
    check(ctx, "Missing context");
    auto *batch = llama_batch_ext_init(ctx);
    llama_adapter_lora *adapters[] = {llama_adapter_lora_init(model, argv[2]),
                                      llama_adapter_lora_init(model, argv[5])};
    check(batch && adapters[0] && adapters[1], "Cannot load adapter pair");
    float scale = 1.0f;
    int count = read(1, 1024), active = -1;
    for (int j = 0; j < count; ++j) {
        int length = read(9, 4700);
        int a = read(0, vocab-1), b = read(0, vocab-1);
        auto ids = prompt(llama_model_get_vocab(model), length);
        int n = int(ids.size());
        check(a != b && n+4 <= length && ids[0] == 1 && ids[1] == 17, "Bad prefix");
        state.edge = {0, boundary(ids, 3)+1, boundary(ids, 4), n-1, n};
        for (int g=0; g<4; ++g) check(state.edge[g+1] > state.edge[g], "Empty group");
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            int k = llama_batch_ext_add_token(batch, 0, ids[i]);
            llama_pos pos = i;
            check(k >= 0 && llama_batch_ext_set_pos(batch, k, &pos) &&
                  llama_batch_ext_set_output_logits(batch, k, i+1 == n), "Bad position");
        }
        auto run = [&](int file, int mask) {
            if (active != file) {
                check(llama_set_adapters_lora(ctx, &adapters[file], 1, &scale) == 0, "Switch failed");
                active = file;
            }
            state.file = file;
            state.mask = mask;
            state.events = 0;
            llama_memory_clear(llama_get_memory(ctx), true);
            check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "Failed decoding");
            auto *p = llama_get_logits_ith(ctx, -1);
            check(p && state.events == 2, "Missing layer");
            Values logits(p, p+vocab);
            for (float x : logits) check(std::isfinite(x), "Invalid score");
            return logits;
        };
        auto left = run(0, -1);
        auto right = run(1, -1);
        check(run(1, 0) == left, "Reverse exchange failed");
        for (int mask=0; mask<16; ++mask) {
            auto y = run(0, mask);
            if (mask==0) check(y == left, "Self exchange failed");
            if (mask==15) check(y == right, "Forward exchange failed");
            auto top = std::max_element(y.begin(), y.end());
            Score s{y[a], y[b], float(top-y.begin()), *top};
            out.write(reinterpret_cast<const char *>(s.data()), sizeof(s));
        }
        check(run(0, -1) == left, "Rollback failed");
        check(bool(out), "Score write failed");
        if (j == 0 || (j+1)%8 == 0 || j+1==count) std::cout << "Verified " << j+1 << "/" << count << std::endl;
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
