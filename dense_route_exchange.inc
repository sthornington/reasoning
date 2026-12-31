// At each selected block only one exchange is active during a pass.
struct Transfer {
    static constexpr int sites[] = {SITES};
    static constexpr int total = int(sizeof(sites) / sizeof(sites[0]));
    std::array<std::vector<float>,total> source, original;
    std::vector<int> tokens;
    int arm = -1, first = -1, end = -1;

    void begin(int n, bool donor) {
        if (donor) tokens.resize(n);
        check(int(tokens.size()) == n, "Length mismatch");
        first = end = -1;
    }

    void observe(int i, int token, bool donor) {
        if (donor) tokens[i] = token;
        else if (token != tokens[i]) {
            if (first < 0) first = i;
            end = i + 1;
        }
    }

    void apply(ggml_tensor *t, int index) {
        for (int k = 0; k < total; ++k) {
            if (index != 2*sites[k]+1) continue;
            // -1 donor, 0 recipient, 1 self, then three arms per site, then rollback.
            if (arm > 1 && (arm-2)/3 != k) return;
            if (arm == 1 && k != 0) return;
            size_t n = tokens.size()*dim;
            check(size_t(ggml_nelements(t)) == n, "Missing positions");
            std::vector<float> values(n);
            ggml_backend_tensor_get(t,values.data(),0,n*sizeof(float));
            if (arm == -1) source[k] = values;
            else if (arm == 0) {
                check(first > 0 && end > first && size_t(end) < tokens.size(),"No matched suffix");
                check(std::equal(values.begin(),values.begin()+first*dim,source[k].begin()),"Prefix changed");
                original[k] = values;
            } else {
                check(original[k] == values, "Unstable receiver");
                if (arm != 1) {
                    const int part = (arm-2)%3;
                    const size_t start = part == 1 ? end*dim : 0;
                    const size_t stop = part == 0 ? end*dim : n;
                    std::copy(source[k].begin()+start,source[k].begin()+stop,values.begin()+start);
                }
                ggml_backend_tensor_set(t,values.data(),0,n*sizeof(float));
            }
        }
    }
};
