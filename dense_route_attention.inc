struct Transfer {
    static constexpr unsigned masks[] = {MASKS};
    static constexpr int stop = int(sizeof(masks)/sizeof(masks[0]));
    std::array<std::vector<float>,26> source, original;
    std::vector<int> tokens;
    int next = 0, arm = -1, end = -1;

    void begin(int n, bool donor) {
        if (donor) tokens.resize(n);
        check(int(tokens.size()) == n, "Wrong repeated length");
        end = -1;
    }
    void observe(int i, int token, bool donor) {
        if (donor) tokens[i] = token;
        else if (token != tokens[i]) end = i+1;
    }
    void swap(ggml_tensor *t) {
        const int k = next++;
        check(t->type == GGML_TYPE_F32 && t->ne[0] == dim &&
              ggml_is_contiguous(t) && size_t(ggml_nelements(t)) == dim*tokens.size(),
              "Incomplete projected attention");
        if (arm < 0) {
            source[k].resize(dim*tokens.size());
            ggml_backend_tensor_get(t,source[k].data(),0,source[k].size()*sizeof(float));
            return;
        }
        check(end > 0 && size_t(end) < tokens.size(),"No shared suffix");
        const size_t offset = dim*size_t(end);
        const size_t count = dim*tokens.size()-offset;
        std::vector<float> x(count);
        ggml_backend_tensor_get(t,x.data(),offset*sizeof(float),count*sizeof(float));
        if (arm == 0) original[k] = x;
        if (arm == 1 || arm == stop-1) check(original[k] == x,"Receiver drift");
        if (masks[arm] & (1u << k)) {
            const float *values = arm == 1 ? original[k].data() : source[k].data()+offset;
            ggml_backend_tensor_set(t,values,offset*sizeof(float),count*sizeof(float));
        }
    }
};
