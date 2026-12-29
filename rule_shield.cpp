// Observe the final feed-forward input at specified training positions.
#include <fstream>
struct Capture {
    std::ofstream out;
    int remaining=0;
    int batches=0;
    void begin(int n) {
        require(!remaining && n>0,"Capture overlap");
        remaining=n;
    }
    void check() {
        require(!remaining && bool(out),"Missing training positions");
        ++batches;
    }
};
static Capture capture;

static bool observe_input(ggml_tensor * t, bool ask, void * user) {
    auto & c=*static_cast<Capture*>(user);
    if(ask) return c.remaining && !std::strcmp(t->name,"ffn_norm-25");
    int n=int(t->ne[1]);
    require(!std::strcmp(t->name,"ffn_norm-25") && n>0 && n<=c.remaining &&
            t->type==GGML_TYPE_F32 && t->ne[0]==Width && ggml_nelements(t)==Width*n &&
            ggml_is_contiguous(t),"Unexpected final layer");
    std::vector<float> x(n*Width);
    ggml_backend_tensor_get(t,x.data(),0,x.size()*sizeof(float));
    c.out.write(reinterpret_cast<const char*>(x.data()),x.size()*sizeof(float));
    c.remaining-=n;
    return true;
}

static void training(Gain & gain, llama_batch_ext * batch, const char * path) {
    std::ifstream src(path);
    for(int i=0;i<136;++i) {
        int n, outputs;
        require(bool(src>>n>>outputs) && n>0 && n<=Span && outputs>0 &&
                outputs<=n && outputs<=24,"Invalid training prefix");
        llama_memory_clear(llama_get_memory(gain.ctx),true);
        llama_batch_ext_clear(batch);
        for(int j=0;j<n;++j) {
            int token;
            require(bool(src>>token) && token>=0 && token<131072,"Invalid token");
            append(batch,token,0,j,j>=n-outputs);
        }
        capture.begin(outputs);
        require(llama_process(gain.ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Training decode failed");
        capture.check();
    }
    std::string extra;
    require(!(src>>extra),"Additional examples");
    llama_memory_clear(llama_get_memory(gain.ctx),true);
}
