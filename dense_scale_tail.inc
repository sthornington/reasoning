// Replay identical prompts across files. Only the boundary after layer 22 is mutable.
struct Boundary {
    std::fstream bank;
    bool write = false;
    std::array<std::vector<float>,2> donor;
    std::vector<float> local;
    int arm = 0, side = 0;
    size_t length = 0;
    void open(const char *path, bool export_states) {
        write = export_states;
        bank.open(path, std::ios::binary | (write ? (std::ios::out | std::ios::trunc) : std::ios::in));
        check(bool(bank), "Cannot open boundary file");
    }
    void begin(int i, int n) {
        side = i%2;
        length = size_t(n)*dim;
        if (write) return;
        if (side == 0) {
            for (auto &src:donor) {
                src.resize(length);
                bank.read(reinterpret_cast<char *>(src.data()), length*sizeof(float));
                check(bool(bank), "Missing donor");
            }
        }
        check(donor[side].size()==length,"Different length in pair");
    }
    void apply(ggml_tensor *t) {
        check(size_t(ggml_nelements(t))==length, "Missing boundary tokens");
        std::vector<float> data(length);
        ggml_backend_tensor_get(t,data.data(),0,length*sizeof(float));
        for (float x:data) check(std::isfinite(x), "Nonfinite input");
        if (write) {
            bank.write(reinterpret_cast<const char *>(data.data()),length*sizeof(float));
            check(bool(bank), "Failed boundary export");
            return;
        }
        if (arm==0) {
            local=data;
            return;
        }
        check(data==local,"Recipient changed");
        if (arm==8) return;
        if (arm>1) {
            auto &src=donor[arm<5 ? side : 1-side];
            const int part=(arm-2)%3;
            const size_t start=part==1 ? length-dim : 0;
            const size_t stop=part==0 ? length-dim : length;
            std::copy(src.begin()+start,src.begin()+stop,data.begin()+start);
        }
        ggml_backend_tensor_set(t,data.data(),0,length*sizeof(float));
    }
    void finish() {
        if (!write) check(bank.peek()==std::char_traits<char>::eof(),"Trailing donor states");
        bank.close();
        check(!bank.fail(),"Boundary close failed");
    }
};
