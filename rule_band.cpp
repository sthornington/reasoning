// Swap aligned Q3_K groups at all positions and replay the complete vocabulary.
#define main earlier_timing_main
#include "timed_rows.cpp"
#undef main
#include "gguf.h"
#include <cstdint>
#include <fstream>
#include <iomanip>

using Bytes = std::vector<unsigned char>;
constexpr int Groups=33, Unit=110, RowSize=Groups*Unit, Vocab=131072;
constexpr size_t Size=Width*RowSize;
constexpr const char * Name="blk.11.ffn_down.weight"; // Original block 12 after deleting 8.

static size_t offset(const char * path) {
    auto * info=gguf_init_from_file(path,{true,nullptr});
    require(info,"Missing directory");
    int64_t id=gguf_find_tensor(info,Name);
    require(id>=0 && gguf_get_tensor_type(info,id)==GGML_TYPE_Q3_K &&
            gguf_get_tensor_size(info,id)==Size,"Bad tensor span");
    size_t at=gguf_get_data_offset(info)+gguf_get_tensor_offset(info,id);
    gguf_free(info);
    return at;
}

static Bytes load(const char * path,size_t pos) {
    Bytes data(Size);
    std::ifstream file(path,std::ios::binary);
    require(file.seekg(pos) && file.read(reinterpret_cast<char*>(data.data()),Size),"Missing matrix");
    return data;
}

static Tokens prompt(const llama_vocab * v) {
    int length;
    require(bool(std::cin>>length) && length>0 && length<65536 && std::cin.get()=='\n',"Invalid prompt");
    std::string text(length,' ');
    require(bool(std::cin.read(text.data(),length)),"Short prompt");
    Tokens seq(512);
    int n=llama_tokenize(v,text.data(),length,seq.data(),512,false,true);
    require(n>8 && n<=512 && seq[0]==1 && seq[1]==17 && seq[n-4]==34 && seq[n-3]==35 &&
            seq[n-2]==6566 && seq[n-1]==1058,"Unexpected token sequence");
    seq.resize(n);
    return seq;
}

static void evaluate(const char * path,const Bytes & base,const Bytes & donor) {
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;
    auto * model=llama_model_load_from_file(path,mp);
    require(model && llama_model_n_params(model)==2807700480ULL && llama_model_n_layer(model)==22,
            "Wrong compressed model");
    auto * vocab=llama_model_get_vocab(model);
    require(llama_vocab_n_tokens(vocab)==Vocab,"Wrong vocabulary");
    auto * w=const_cast<ggml_tensor*>(model->get_tensor(Name));
    require(w && w->type==GGML_TYPE_Q3_K && w->ne[0]==8448 && w->ne[1]==Width &&
            w->nb[1]==RowSize && ggml_is_contiguous(w) && w->buffer &&
            !ggml_backend_buffer_is_host(w->buffer),"Unexpected projection format");
    int labels[4], label=0;
    for(const char * word:{": FACT",": WEB",": YES",": NO"}) {
        int ids[8];
        int n=llama_tokenize(vocab,word,std::strlen(word),ids,8,false,true);
        require(n==(label<2 ? 3 : 2) && ids[0]==1058,"Changed first action tokens");
        labels[label]=ids[1];
        std::cout<<labels[label++]<<' ';
    }
    std::cout<<'\n'<<std::setprecision(17);
    int count, runs;
    require(bool(std::cin>>count>>runs) && count>=Slots && count%Slots==0 && count<=288 &&
            runs>=1 && runs<=40,"Malformed grid");
    std::vector<Tokens> cases;
    for(int i=0;i<count;++i) cases.push_back(prompt(vocab));
    auto cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=Slots*512;
    cp.n_seq_max=Slots;
    cp.n_ubatch=512;
    cp.n_threads=cp.n_threads_batch=4;
    auto * ctx=llama_init_from_model(model,cp);
    require(ctx,"Missing context");
    auto * batch=llama_batch_ext_init(ctx);
    require(batch,"Bad batch");
    Bytes current(Size),actual(Size);
    std::vector<float> original(size_t(count)*Vocab);
    ggml_backend_tensor_get(w,actual.data(),0,Size);
    require(base==actual,"Source mismatch");
    for(int step=0;step<=runs;++step) {
        uint64_t mask=0;
        if(step<runs) require(bool(std::cin>>mask) && mask<(1ULL<<Groups) && (step || !mask),"Bad switch");
        llama_synchronize(ctx);
        current=base;
        for(int i=0;i<Groups;++i) if(mask&(1ULL<<i))
            for(size_t off=i*Unit;off<Size;off+=RowSize)
                std::memcpy(current.data()+off,donor.data()+off,Unit);
        if(step) ggml_backend_tensor_set(w,current.data(),0,Size);
        ggml_backend_tensor_get(w,actual.data(),0,Size);
        require(current==actual,"Switch readback failed");
        for(int start=0;start<count;start+=Slots) {
            llama_memory_clear(llama_get_memory(ctx),true);
            llama_batch_ext_clear(batch);
            for(int i=0;i<Slots;++i) {
                const auto & seq=cases[start+i];
                for(int j=0;j<int(seq.size());++j)
                    append(batch,seq[j],i,j,j+1==int(seq.size()));
            }
            require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Decode failed");
            for(int i=0;i<Slots;++i) {
                const auto * z=llama_get_logits_ith(ctx,i-Slots);
                require(z,"Missing logits");
                auto * ref=original.data()+size_t(start+i)*Vocab;
                if(!step) std::memcpy(ref,z,Vocab*sizeof(float));
                if(step==runs) {
                    require(!std::memcmp(ref,z,Vocab*sizeof(float)),"Rollback mismatch");
                    continue;
                }
                int top=int(std::max_element(z,z+Vocab)-z);
                double total=0;
                for(int j=0;j<Vocab;++j) total+=std::exp(double(z[j])-z[top]);
                require(std::isfinite(total) && total>=1,"Invalid logits");
                std::cout<<mask<<' '<<start+i<<' '<<top<<' '<<std::log(total)+z[top];
                for(int id:labels) std::cout<<' '<<z[id];
                std::cout<<'\n';
            }
        }
        std::cout.flush();
        std::cerr<<"Completed "<<step+1<<" / "<<runs+1<<std::endl;
    }
    std::cout<<"RESTORED "<<count<<std::endl;
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
}

int main(int argc, char ** argv) try {
    require(argc==3 || argc==4,"Two sources required");
    auto at=offset(argv[1]);
    require(at==offset(argv[2]),"Different directories");
    std::cout<<at<<' '<<Size<<std::endl;
    if(argc==4) {require(!std::strcmp(argv[3],"inspect"),"Unexpected mode");return 0;}
    llama_backend_init();
    evaluate(argv[1],load(argv[1],at),load(argv[2],at));
    llama_backend_free();
    std::string extra;
    require(!(std::cin>>extra),"Trailing input");
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
