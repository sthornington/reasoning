// At a fixed final normalized activation, change only the vocabulary precision.
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

constexpr int dim = 3072, vocab = 131072, yes = 57445, no = 14089;
static void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

int main(int argc, char **argv) try {
    check(argc == 5, "Expected GGUF, states, count, precision");
    const int n = std::stoi(argv[3]), bits = std::stoi(argv[4]);
    check(n > 0 && n <= 1024 && (bits == 3 || bits == 6), "Wrong shape or precision");
    ggml_cpu_init();
    const auto kind = bits == 3 ? GGML_TYPE_Q3_K : GGML_TYPE_Q6_K;
    const auto *cpu = ggml_get_type_traits_cpu(kind);
    check(cpu && cpu->vec_dot && cpu->vec_dot_type == GGML_TYPE_Q8_K, "Unsupported vocabulary");
    auto *meta = gguf_init_from_file(argv[1], {true, nullptr});
    check(meta && gguf_find_tensor(meta, "output.weight") < 0, "Expected tied table");
    const auto index = gguf_find_tensor(meta, "token_embd.weight");
    const size_t size = ggml_row_size(kind, dim);
    check(index >= 0 && gguf_get_tensor_type(meta, index) == kind &&
          gguf_get_tensor_size(meta, index) == vocab * size, "Wrong token matrix");
    const auto position = gguf_get_data_offset(meta) + gguf_get_tensor_offset(meta, index);
    gguf_free(meta);
    std::ifstream model(argv[1], std::ios::binary), states(argv[2], std::ios::binary);
    check(bool(model.seekg(position)), "Missing token table");
    const size_t stride = ggml_row_size(cpu->vec_dot_type, dim);
    std::vector<char> vectors(n*stride);
    for (int i = 0; i < n; ++i) {
        std::array<float, dim+4> row;
        check(bool(states.read(reinterpret_cast<char *>(row.data()), sizeof(row))), "Missing state");
        for (auto x : row) check(std::isfinite(x), "Invalid state");
        ggml_get_type_traits_cpu(cpu->vec_dot_type)->from_float(row.data(), vectors.data()+i*stride, dim);
    }
    check(states.peek() == std::ifstream::traits_type::eof(), "Extra states");
    constexpr int chunk = 128;
    std::vector<char> weights(chunk*size);
    std::vector<float> positive(n), negative(n), best(n, -INFINITY);
    std::vector<int> rival(n, -1);
    for (int k = 0; k < vocab; k += chunk) {
        check(bool(model.read(weights.data(), weights.size())), "Truncated vocabulary");
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < chunk; ++j) {
                float score;
                cpu->vec_dot(dim, &score, 0, weights.data()+j*size, 0, vectors.data()+i*stride, 0, 1);
                check(std::isfinite(score), "Bad score");
                const auto id = k+j;
                if (id == yes) positive[i] = score;
                else if (id == no) negative[i] = score;
                else if (score > best[i]) { best[i] = score; rival[i] = id; }
            }
        }
    }
    std::cout.precision(10);
    for (int i = 0; i < n; ++i)
        std::cout << positive[i] << ' ' << negative[i] << ' ' << rival[i] << ' ' << best[i] << '\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
