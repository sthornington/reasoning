// A CPU-only check of the actual GGUF model and adapter at selected work positions.
// Reference logits stay in the private run directory and never enter the report.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Vector = std::vector<float>;
constexpr int vocab = 131072, context = 512, samples = 24;
static void check(bool ok, const char * msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Trial {
    std::vector<int> seq, positions;
    void read() {
        int n;
        check(bool(std::cin >> n) && n >= samples && n <= context, "Invalid context");
        seq.resize(n);
        for (auto & t : seq) check(bool(std::cin >> t) && t>=0 && t<vocab, "Bad token");
        positions.resize(samples);
        int prior = -1;
        for (auto & p : positions) {
            check(bool(std::cin >> p) && p>prior && p<n, "Bad sampling positions");
            prior = p;
        }
        check(positions.back()==n-1 && seq[positions.front()]==34, "Wrong bounds");
    }
};

struct Network {
    llama_model * model;
    llama_context * ctx;
    llama_batch_ext * batch;
    llama_adapter_lora * adapter;
    Network(const char * file, const char * edit, bool donor, int threads) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers=0;
        mp.use_extra_bufts=false;
        mp.load_mode=LLAMA_LOAD_MODE_MMAP;
        model=llama_model_load_from_file(file,mp);
        check(model && llama_model_n_params(model)==(donor?3244981248ULL:2692905984ULL)
            && llama_model_n_layer(model)==26 && llama_vocab_n_tokens(llama_model_get_vocab(model))==vocab,
            "Changed file structure");
        auto cp=llama_context_default_params();
        cp.n_ctx=cp.n_ubatch=cp.n_batch=context;
        cp.n_seq_max=1;
        cp.n_threads=cp.n_threads_batch=threads;
        cp.offload_kqv=cp.op_offload=false;
        ctx=llama_init_from_model(model,cp);
        check(ctx,"Context failed");
        batch=llama_batch_ext_init(ctx);
        adapter=llama_adapter_lora_init(model,edit);
        check(batch && adapter,"Missing batch or adapter");
    }
    ~Network() {
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
    }
    void attach(bool on) {
        float scale=1.0f;
        check(llama_set_adapters_lora(ctx,on ? &adapter:nullptr,on?1:0,on?&scale:nullptr)==0,
              "Changing adapter failed");
    }
    Vector forward(const Trial & q) {
        llama_batch_ext_clear(batch);
        for (int i=0;i<int(q.seq.size());++i) {
            int k=llama_batch_ext_add_token(batch,0,q.seq[i]);
            llama_pos pos=i;
            bool output=std::binary_search(q.positions.begin(),q.positions.end(),i);
            check(k>=0 && llama_batch_ext_set_pos(batch,k,&pos) &&
                  llama_batch_ext_set_output_logits(batch,k,output),"Invalid batch");
        }
        llama_memory_clear(llama_get_memory(ctx),true);
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Decode failed");
        Vector result;
        result.reserve(samples*vocab);
        for (int j=0;j<samples;++j) {
            auto * p=llama_get_logits_ith(ctx,j-samples);
            check(p && p==llama_get_logits_ith(ctx,q.positions[j]),"Wrong logits order");
            result.insert(result.end(),p,p+vocab);
        }
        for (float z:result) check(std::isfinite(z),"Nonfinite score");
        return result;
    }
};

static void compare(const Vector & parent,const Vector & observed) {
    int wrong=0;
    double kl=0;
    for(int j=0;j<samples;++j) {
        const float * a=parent.data()+j*vocab, *b=observed.data()+j*vocab;
        auto x=std::max_element(a,a+vocab), y=std::max_element(b,b+vocab);
        wrong+=x-a!=y-b;
        double sa=0,sb=0,delta=0;
        for(int k=0;k<vocab;++k) {
            double w=std::exp(double(a[k])-*x);
            sa+=w; sb+=std::exp(double(b[k])-*y); delta+=w*(double(a[k])-b[k]);
        }
        double d=delta/sa+double(*y)-*x+std::log(sb/sa);
        check(std::isfinite(d) && d>=-1.e-8,"Bad divergence");
        kl+=std::max(0.,d);
    }
    std::cout<<" "<<wrong<<" "<<kl/samples;
}

int main(int argc,char **argv) try {
    const char * cuda=std::getenv("CUDA_VISIBLE_DEVICES");
    check(cuda && !*cuda && argc==6,"Expected CPU mode, operation, model, adapter, cache, threads");
    const std::string action=argv[1];
    const bool donor=action=="write";
    int n=0,threads=std::stoi(argv[5]);
    check((donor || action=="read") && threads>=1 && threads<=10 && bool(std::cin>>n)
          && n>=1 && n<=128,"Invalid operation");
    std::fstream cache(argv[4],std::ios::binary | (donor ? std::ios::out|std::ios::trunc : std::ios::in));
    check(bool(cache),"Reference cache missing");
    std::cout<<std::setprecision(15);
    llama_backend_init();
    {
        Network model(argv[2],argv[3],donor,threads);
        Trial first;
        Vector original;
        for(int i=0;i<n;++i) {
            Trial q;
            q.read();
            if (!i) {
                first=q;
                original=model.forward(first);
                model.attach(true);
            }
            auto start=std::chrono::steady_clock::now();
            auto observed=model.forward(q);
            auto seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            check(i || original!=observed,"No adapter effect");
            std::cout<<i<<" "<<seconds;
            if (donor) {
                cache.write(reinterpret_cast<const char*>(observed.data()),observed.size()*sizeof(float));
            } else {
                Vector ref(samples*vocab);
                cache.read(reinterpret_cast<char*>(ref.data()),ref.size()*sizeof(float));
                compare(ref,observed);
            }
            check(bool(cache),"Cache operation failed");
            std::cout<<std::endl;
        }
        model.attach(false);
        check(original==model.forward(first),"Adapter removal changed baseline");
    }
    llama_backend_free();
    std::string extra;
    check(!(std::cin>>extra) && (donor || cache.peek()==EOF),"Unexpected trailing data");
    std::cout<<"RESTORED"<<std::endl;
    return 0;
} catch (const std::exception & e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
