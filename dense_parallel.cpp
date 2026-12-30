// Autonomous greedy inference with a fixed decode width and independent prompt caches.
#include "llama.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

namespace {
constexpr int lanes=12, cap=741, allowance=768, limit=24, questions=224;
constexpr std::array<int,3> boundary={35,6566,1058};
constexpr int eos=2;
static_assert(cap+boundary.size()+limit==allowance);
using Tokens=std::vector<llama_token>;

void require(bool condition,const char *message) {
    if(!condition) throw std::runtime_error(message);
}

struct Response {
    Tokens path;
    int forced=-1;
    bool voluntary=false,early=false,done=false,finished=false;
    int begin=-1;

    void step(int token) {
        int i=int(path.size());
        require(!finished && i+int(early)<allowance,"Unexpected continuation");
        if(!voluntary && forced<0) {
            if(i==cap || token==eos) {
                forced=i;
                early=(i<cap);
                begin=i+int(boundary.size());
            } else if(token==35) {
                voluntary=true;
            }
        }
        if(forced>=0 && i<begin) token=boundary[i-forced];
        if(voluntary && token==35) begin=i+1;
        path.push_back(token);
        done=(token==eos);
        finished=done || (forced>=0 && i+1==begin+limit) || i+1+int(early)==allowance;
        if(finished) require(begin>=0 && i+1>=begin,"Absent work boundary");
    }

    void output(const llama_vocab *vocab,int diff) const {
        require(finished,"Unfinished generation");
        std::cout<<"FINAL "<<(voluntary?"closed":early?"early":"limit")<<' '
                 <<(path.size()+int(early))<<' '<<done<<' '<<diff<<' ';
        // Only detokenize the final response. Do not serialize the work.
        std::array<char,65536> buf;
        int n=done && int(path.size())>begin+1 ?
            llama_detokenize(vocab,path.data()+begin,int(path.size())-1-begin,
                             buf.data(),int(buf.size()),false,false):0;
        require(n>=0,"Detokenization failed");
        const char *hex="0123456789abcdef";
        if(!n) std::cout<<'-';
        for(int j=0;j<n;j++) {
            unsigned char c=buf[j];
            std::cout<<hex[c>>4]<<hex[c&15];
        }
        std::cout<<'\n';
    }
};

void test_policy() {
    Response natural,early,forced,longer;
    for(int k:{8,35,9,eos}) natural.step(k);
    require(natural.done && natural.voluntary && natural.begin==2,"Bad voluntary close");
    early.step(eos); early.step(9); early.step(9); early.step(eos);
    require(early.done && early.early && early.begin==3 && early.path[2]==1058,"Bad early stop");
    for(int i=0;i<allowance;i++) {
        forced.step(i==cap ? 35:8);
        longer.step(i==cap-1?35:8);
    }
    require(!forced.done && forced.finished && !forced.early && forced.begin==744 &&
        std::equal(boundary.begin(),boundary.end(),forced.path.begin()+cap),"Bad forced close");
    require(!longer.done && longer.finished && longer.voluntary && longer.begin==cap,"Bad budget");
}

struct Decoder {
    llama_context *ctx;
    llama_batch_ext *batch;
    const llama_vocab *vocab;
    std::map<int,std::pair<Tokens,Response>> seen;
    std::array<bool,questions> compared{};

    void add(int seq,int pos,int token,bool output) {
        int i=llama_batch_ext_add_token(batch,seq,token);
        llama_pos p=pos;
        require(i>=0 && llama_batch_ext_set_pos(batch,i,&p)
                && llama_batch_ext_set_output_logits(batch,i,output),"Batch input failed");
    }

    void process() {
        require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Decoding failed");
    }

    int next(int index) {
        auto *scores=llama_get_logits_ith(ctx,index);
        require(scores,"Missing logits");
        auto *best=std::max_element(scores,scores+llama_vocab_n_tokens(vocab));
        require(std::isfinite(*best),"Nonfinite winner");
        return int(best-scores);
    }

    int difference(int round,int id,const Tokens &input,const Response &z) {
        if(id<0) return -1;
        if(!round) {
            require(seen.emplace(id,std::make_pair(input,z)).second,"Duplicate question");
            return -1;
        }
        require(!compared[id] && seen.at(id).first==input,"Question changed");
        compared[id]=true;
        auto &original=seen.at(id).second;
        const auto &a=original.path;
        if(a==z.path && original.early==z.early && original.voluntary==z.voluntary) return 0;
        auto m=std::mismatch(a.begin(),a.end(),z.path.begin(),z.path.end());
        int pos=int(m.first-a.begin());
        if(original.early!=z.early) pos=std::min(pos,original.early?original.forced:z.forced);
        return 1+pos;
    }

    void group(int round,int n) {
        require((round==0 || round==1) && n>0 && n<=lanes,"Bad batch");
        llama_memory_clear(llama_get_memory(ctx),true);
        std::array<Tokens,lanes> prompts;
        std::array<int,lanes> ids;
        std::array<Response,lanes> replies;
        for(int i=0;i<n;i++) {
            int size;
            require(bool(std::cin>>ids[i]>>size) && ids[i]>=-1 && ids[i]<questions &&
                size>0 && size+allowance<1536,"Invalid request");
            auto &p=prompts[i];
            p.resize(size);
            for(auto &x:p) require(bool(std::cin>>x) && x>=0 && x<llama_vocab_n_tokens(vocab),"Bad token");
            require(p.back()==34,"Missing open work field");
        }
        for(int i=0;i<lanes;i++) {
            if(i>=n) prompts[i]=prompts[0];
            const auto &p=prompts[i];
            llama_batch_ext_clear(batch);
            for(int j=0;j<int(p.size());j++) add(i,j,p[j],j+1==int(p.size()));
            process();
            if(i<n) replies[i].step(next(-1));
        }
        for(int t=1;t<allowance;t++) {
            if(std::all_of(replies.begin(),replies.begin()+n,[](const auto &z){return z.finished;})) break;
            llama_batch_ext_clear(batch);
            for(int i=0;i<lanes;i++) {
                auto &z=replies[i];
                add(i,int(prompts[i].size())+t-1,i>=n || z.finished ? eos : z.path.back(),true);
            }
            process();
            for(int i=0;i<n;i++) if(!replies[i].finished) replies[i].step(next(i-lanes));
        }
        for(int i=0;i<n;i++) replies[i].output(vocab,difference(round,ids[i],prompts[i],replies[i]));
        std::cout<<std::flush;
    }
};
} // namespace

int main(int argc,char **argv) try {
    test_policy();
    if(argc==1) {std::cout<<"Policy checked\n";return 0;}
    require(argc==3,"Expected model and adapter");
    llama_backend_init();
    require(llama_supports_gpu_offload(),"GPU unavailable");
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    auto *model=llama_model_load_from_file(argv[1],mp);
    require(model && llama_model_n_layer(model)==26,"Wrong model");
    const auto *vocab=llama_model_get_vocab(model);
    require(llama_vocab_n_tokens(vocab)==131072 && llama_vocab_eos(vocab)==eos,"Wrong vocabulary");
    auto cp=llama_context_default_params();
    cp.n_ctx=lanes*1536;
    cp.n_seq_max=lanes;
    cp.n_batch=4096;
    cp.n_ubatch=512;
    cp.n_threads=cp.n_threads_batch=4;
    cp.kv_unified=false;
    auto *ctx=llama_init_from_model(model,cp);
    require(ctx && llama_n_ctx_seq(ctx)>=1536,"Invalid context");
    auto *batch=llama_batch_ext_init(ctx);
    auto *adapter=llama_adapter_lora_init(model,argv[2]);
    float scale=1;
    require(batch && adapter && llama_set_adapters_lora(ctx,&adapter,1,&scale)==0,"Missing adapter");
    Decoder d{ctx,batch,vocab,{},{}};
    std::cout<<"READY"<<std::endl;
    int round,n;
    while(std::cin>>round>>n) d.group(round,n);
    require(std::cin.eof() && d.seen.size()==questions &&
        std::all_of(d.compared.begin(),d.compared.end(),[](bool x){return x;}),"Missing comparison");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::cout<<"VERIFIED"<<std::endl;
    return 0;
} catch(const std::exception &e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
