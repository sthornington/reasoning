// Injected into the existing one-sequence tracer after its dimension declaration.
struct Entry {
    std::string mode;
    int skip = -1, tokens = 0, visits = 0;
    std::ifstream src;
    std::ofstream dst;

    void open(const char *action, const char *file, const char *group) {
        mode = action;
        skip = std::stoi(group) * 256;
        if (mode == "record") {
            check(dim == 3072 && skip < 0, "Wrong discovery width");
            dst.open(file, std::ios::binary | std::ios::trunc);
            check(bool(dst), "Cannot record boundary");
        } else {
            check(dim == 2816 && skip >= 0 && skip <= 2816, "Wrong cut");
            check(mode=="self" || mode=="parent" || mode=="shift" || mode=="restore", "Unknown treatment");
            if (mode=="parent" || mode=="shift") {
                src.open(file, std::ios::binary);
                check(bool(src), "Missing parent");
            }
        }
    }

    void apply(ggml_tensor *t) {
        check(++visits == 1 && tokens > 4 && ggml_nelements(t) == dim*tokens, "Missing positions");
        if (mode=="restore") return;
        std::vector<float> x(dim*tokens);
        ggml_backend_tensor_get(t, x.data(), 0, x.size()*sizeof(float));
        for (float v : x) check(std::isfinite(v), "Invalid native state");
        if (mode=="record") {
            dst.write(reinterpret_cast<const char *>(x.data()), x.size()*sizeof(float));
            check(bool(dst), "Short write");
            return;
        }
        if (mode!="self") {
            std::vector<float> y(3072*tokens), out(x.size());
            src.read(reinterpret_cast<char *>(y.data()), y.size()*sizeof(float));
            check(bool(src), "Short read");
            for (int i=0; i<tokens; ++i) {
                const int j = mode=="shift" ? (i+1)%tokens : i;
                for (int a=0; a<dim; ++a) {
                    const float wanted = y[j*3072+a+(a>=skip ? 256 : 0)];
                    out[i*dim+a] = mode=="shift" ? x[i*dim+a]+(wanted-x[j*dim+a]) : wanted;
                }
            }
            x.swap(out);
        }
        for (float v : x) check(std::isfinite(v), "Invalid intervention");
        ggml_backend_tensor_set(t, x.data(), 0, x.size()*sizeof(float));
        std::vector<float> checkback(x.size());
        ggml_backend_tensor_get(t, checkback.data(), 0, x.size()*sizeof(float));
        check(!std::memcmp(x.data(),checkback.data(),x.size()*sizeof(float)), "Failed substitution");
    }

    void close() {
        if (src.is_open()) check(src.peek()==EOF && src.eof(), "Unconsumed donor positions");
        if (dst.is_open()) { dst.close(); check(bool(dst), "Failed flush"); }
    }
};
static Entry entry;
