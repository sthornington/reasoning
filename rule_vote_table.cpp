// Exact CPU score for the two changed rows. The other 131070 scores are
// identical only in the intervention that holds the last activation fixed.
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("Unexpected tied vote table or activation");
}
constexpr int dim = 3072, vocab = 131072;
int main(int argc, char **argv) try {
    check(argc == 2 || argc == 3);
    ggml_cpu_init();
    auto *meta = gguf_init_from_file(argv[1], {true, nullptr});
    check(meta && gguf_find_tensor(meta, "output.weight") < 0);
    auto id = gguf_find_tensor(meta, "token_embd.weight");
    auto type = GGML_TYPE_Q6_K;
    auto width = ggml_row_size(type, dim);
    check(id >= 0 && gguf_get_tensor_type(meta, id) == type &&
          width == 2520 && gguf_get_tensor_size(meta, id) == vocab * width);
    auto offset = gguf_get_data_offset(meta) + gguf_get_tensor_offset(meta, id);
    gguf_free(meta);
    if (argc == 2) { std::cout << offset << std::endl; return 0; }

    std::ifstream model(argv[1], std::ios::binary);
    std::array<std::vector<char>, 2> rows;
    for (int i = 0; i < 2; ++i) {
        rows[i].resize(width);
        int token = i == 0 ? 57445 : 14089;
        check(model.seekg(offset + token * width) && model.read(rows[i].data(), width));
    }
    auto cpu = ggml_get_type_traits_cpu(type);
    std::vector<char> input(ggml_row_size(cpu->vec_dot_type, dim));
    std::ifstream states(argv[2], std::ios::binary);
    check(bool(states));
    std::cout.precision(10);
    while (states.peek() != EOF) {
        std::array<float, dim + 4> row;
        check(bool(states.read(reinterpret_cast<char *>(row.data()), sizeof(row))));
        ggml_get_type_traits_cpu(cpu->vec_dot_type)->from_float(row.data(), input.data(), dim);
        for (auto &r : rows) {
            float score;
            cpu->vec_dot(dim, &score, 0, r.data(), 0, input.data(), 0, 1);
            check(std::isfinite(score));
            std::cout << score << ' ';
        }
        std::cout << row[dim+2] << ' ' << row[dim+3] << '\n';
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
