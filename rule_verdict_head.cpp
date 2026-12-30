// Reuse the captured, normalized final state only for changes to the final scale.
// Recompute the full tied vocabulary with the actual Q6_K x Q8_K CPU dot product.
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}
constexpr int dim = 3072, vocab = 131072, yes = 57445, no = 14089;
using Row = std::array<float, dim>;
struct Table {
    std::ifstream file;
    size_t scale, emb;
    Row values;
    explicit Table(const char *name) : file(name, std::ios::binary) {
        auto *meta = gguf_init_from_file(name, {true, nullptr});
        check(meta && gguf_find_tensor(meta, "output.weight") < 0, "Expected tied head");
        auto location = [&](const char *key, ggml_type type, int n) {
            int64_t i = gguf_find_tensor(meta, key);
            check(i >= 0 && gguf_get_tensor_type(meta, i) == type &&
                gguf_get_tensor_size(meta, i) == n * ggml_row_size(type, dim), "Wrong tensor layout");
            return gguf_get_data_offset(meta) + gguf_get_tensor_offset(meta, i);
        };
        scale = location("output_norm.weight", GGML_TYPE_F32, 1);
        emb = location("token_embd.weight", GGML_TYPE_Q6_K, vocab);
        gguf_free(meta);
        check(file.seekg(scale) &&
            file.read(reinterpret_cast<char *>(values.data()), sizeof(Row)), "Missing scale");
        for (float x : values) check(std::isfinite(x), "Nonfinite scale");
    }
};

int main(int argc, char **argv) try {
    check(argc == 4 || argc == 6, "Expected base, parameter path, mode and optionally states and count");
    ggml_cpu_init();
    Table parent(argv[1]);
    const auto *cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q6_K);
    auto traits = ggml_get_type_traits(GGML_TYPE_Q6_K);
    size_t size = ggml_row_size(GGML_TYPE_Q6_K, dim);
    if (std::string(argv[3]) == "extract") {
        check(argc == 4, "Bad parameter request");
        std::ofstream out(argv[2], std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(parent.values.data()), sizeof(Row));
        for (int token : {yes, no}) {
            std::vector<char> packed(size);
            check(parent.file.seekg(parent.emb + token * size) &&
                  parent.file.read(packed.data(), size), "Missing output weights");
            Row row;
            traits->to_float(packed.data(), row.data(), dim);
            out.write(reinterpret_cast<const char *>(row.data()), sizeof(Row));
        }
        out.close();
        check(bool(out), "Output write failed");
        std::cout << parent.scale << std::endl;
        return 0;
    }
    check(argc == 6 && std::string(argv[3]) == "score", "Unexpected mode");
    Table edit(argv[2]);
    int n = std::stoi(argv[5]);
    check(n > 0 && n <= 512 && edit.scale == parent.scale && edit.emb == parent.emb,
        "Incompatible edit");
    std::ifstream states(argv[4], std::ios::binary);
    size_t stride = ggml_row_size(cpu->vec_dot_type, dim);
    std::vector<char> vectors(stride * n);
    for (int i = 0; i < n; ++i) {
        Row row;
        std::array<float, 4> observed;
        check(states.read(reinterpret_cast<char *>(row.data()), sizeof(row)) &&
              states.read(reinterpret_cast<char *>(observed.data()), sizeof(observed)),
              "Missing activation");
        for (int j = 0; j < dim; ++j) {
            if (edit.values[j] != parent.values[j]) {
                check(parent.values[j] != 0, "Cannot restore zero direction");
                row[j] = (row[j] / parent.values[j]) * edit.values[j];
            }
        }
        ggml_get_type_traits_cpu(cpu->vec_dot_type)->from_float(row.data(), vectors.data() + i*stride, dim);
    }
    std::vector<float> positive(n), negative(n), best(n, -INFINITY);
    std::vector<int> token(n, -1);
    constexpr int chunk = 128;
    std::vector<char> weights(size * chunk);
    edit.file.seekg(edit.emb);
    for (int k = 0; k < vocab; k += chunk) {
        check(bool(edit.file.read(weights.data(), weights.size())), "Short output table");
        for (int i = 0; i < n; ++i) {
            for (int offset = 0; offset < chunk; ++offset) {
                float score;
                cpu->vec_dot(dim, &score, 0, weights.data() + offset * size, 0,
                             vectors.data() + i * stride, 0, 1);
                check(std::isfinite(score), "Nonfinite readout");
                int id = k + offset;
                if (id == yes) positive[i] = score;
                else if (id == no) negative[i] = score;
                else if (score > best[i]) {best[i] = score; token[i] = id;}
            }
        }
    }
    std::cout.precision(10);
    for (int i = 0; i < n; ++i) {
        std::cout << positive[i] << ' ' << negative[i] << ' ' << token[i] << ' ' << best[i] << '\n';
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
