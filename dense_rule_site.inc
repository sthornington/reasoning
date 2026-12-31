#include "ggml-backend.h"
#include <iomanip>
namespace {
constexpr int depth=26, sites=2*depth, vocab_size=131072;
enum Method { capture, identity, single, remove_write, attention, feedforward, rollback };
using Vec=std::vector<float>;
struct Transfer {
    bool active=false;
    int index=0, site=-1;
    Method mode=capture;
    std::array<Vec,sites> saved,swapped;
    Vec empty;
    std::array<std::string,sites> names;
    Transfer() {
        for(int i=0;i<sites;i++)
            names[i]=(i%2?"ffn_swiglu-":"attn_out-")+std::to_string(i/2);
    }
};

bool trace(ggml_tensor *t,bool ask,void *opaque) {
    auto &v=*static_cast<Transfer*>(opaque);
    int k=v.index;
    bool hit=v.active && k<sites && t->name==v.names[k];
    if(ask) return hit;
    int w=int(t->ne[0]);
    require(hit && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        (k%2 ? (w==8448 || w==5888) : w==3072) && ggml_nelements(t)==lanes*w,
        "Unexpected branch shape");
    auto &orig=v.saved[k], &swap=v.swapped[k];
    size_t bytes=sizeof(float)*lanes*w;
    if(v.mode==capture) {
        orig.resize(lanes*w);
        swap.resize(lanes*w);
        ggml_backend_tensor_get(t,orig.data(),0,bytes);
        for(int j=0;j<lanes;j++) std::copy_n(orig.data()+(j^1)*w,w,swap.data()+j*w);
        for(float x:orig) require(std::isfinite(x),"Nonfinite activation");
    } else {
        require(orig.size()==size_t(lanes*w),"Activation shape drift");
        if(v.mode==identity) ggml_backend_tensor_set(t,orig.data(),0,bytes);
        if((v.mode==single && k==v.site) || (v.mode==attention && k%2==0) ||
           (v.mode==feedforward && k%2==1)) ggml_backend_tensor_set(t,swap.data(),0,bytes);
        if(v.mode==remove_write && k==v.site) {
            v.empty.assign(lanes*w,0.f);
            ggml_backend_tensor_set(t,v.empty.data(),0,bytes);
        }
    }
    v.index++;
    return true;
}

void map_sites(Decoder &d,Transfer &v) {
    const auto forks=points(d);
    std::cout<<std::setprecision(10);
    for(int base=0;base<questions;base+=lanes) {
        const int n=std::min(lanes,questions-base);
        auto mem=llama_get_memory(d.ctx);
        llama_memory_clear(mem,true);
        std::array<int,lanes> pos{},last{};
        for(int i=0;i<lanes;i++) {
            int id=base+(i<n?i:i%2);
            const auto &z=d.seen.at(id);
            auto p=z.first;
            if(forks[id].pos>0) p.insert(p.end(),z.second.path.begin(),
                                        z.second.path.begin()+forks[id].pos);
            pos[i]=int(p.size())-1;
            last[i]=p.back();
            require(pos[i]>1 && pos[i]<1536,"Invalid site context");
            if(i%2) require(pos[i-1]==pos[i] && last[i-1]==last[i],"Unaligned replay");
            llama_batch_ext_clear(d.batch);
            for(int j=0;j<pos[i];j++) d.add(i,j,p[j],j+1==pos[i]);
            d.process();
        }
        std::array<Vec,lanes> original;
        for(int i=0;i<n;i++) {
            auto f=forks[base+i];
            std::cout<<"SITE "<<base+i<<' '<<f.pos<<' '<<f.available<<'\n';
        }
        auto eval=[&](Method method,int branch=-1) {
            v.active=true;
            v.index=0;
            v.site=branch;
            v.mode=method;
            llama_batch_ext_clear(d.batch);
            for(int i=0;i<lanes;i++) d.add(i,pos[i],last[i],true);
            d.process();
            for(int i=0;i<n;i++) {
                const float *scores=llama_get_logits_ith(d.ctx,i-lanes);
                require(scores && v.index==sites,"Missing activation");
                if(method==capture) {
                    original[i].assign(scores,scores+vocab_size);
                    for(float x:original[i]) require(std::isfinite(x),"Invalid logits");
                }
                if(method==identity || method==rollback) {
                    require(std::equal(original[i].begin(),original[i].end(),scores),
                            "Identity or rollback changed logits");
                    if(method==rollback) d.compared[base+i]=true;
                    continue;
                }
                int id=base+i, at=forks[id].pos;
                if(at<0) continue;
                int own=d.seen.at(id).second.path.at(at);
                int other=d.seen.at(id^1).second.path.at(at);
                int winner=d.next(i-lanes);
                double gap=double(scores[other])-scores[own];
                require(std::isfinite(gap),"Invalid margin");
                int side=winner==own?0:winner==other?1:2;
                std::cout<<"OBS "<<id<<' '<<method<<' '<<branch<<' '<<side<<' '<<gap<<'\n';
            }
            v.active=false;
            for(int i=0;i<lanes;i++)
                require(llama_memory_seq_rm(mem,i,pos[i],-1),"Could not rewind one row");
        };
        eval(capture);
        eval(identity);
        eval(attention);
        eval(feedforward);
        for(int k=0;k<sites;k++) {
            eval(single,k);
            eval(remove_write,k);
        }
        eval(rollback);
        std::cout<<std::flush;
    }
}
}
