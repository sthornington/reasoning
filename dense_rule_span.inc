#include <limits>
#include <iomanip>
namespace {
// Match the displaced token's logit, excluding control and special tokens.
int control(const float *s,int actual,int alternate) {
    int best=-1;
    double delta=std::numeric_limits<double>::infinity();
    for(int j=1000;j<131072;j++) {
        if(j==actual || j==alternate || !std::isfinite(s[j])) continue;
        double gap=std::abs(double(s[j])-s[alternate]);
        if(gap<delta) {best=j;delta=gap;}
    }
    require(best>=0,"No control");
    return best;
}

void intervene(Decoder &d) {
    const auto forks=points(d);
    std::cout<<std::setprecision(10);
    for(int base=0;base<questions;base+=lanes) {
        int n=std::min(lanes,questions-base);
        std::array<std::array<Response,lanes>,5> out;
        std::array<float,lanes> donor_gap{},sham_gap{};
        for(int mode:{1,2,3,4,0}) {
            auto &reply=out[mode];
            llama_memory_clear(llama_get_memory(d.ctx),true);
            auto choose=[&](int i,int row) {
                int id=base+i;
                auto &r=reply[i];
                int t=int(r.path.size());
                int token=(t==0 && fixed_opening>=0)?fixed_opening:d.next(row);
                const auto &f=forks[id];
                if(mode && f.pos>=0 && t<=f.pos)
                    require(d.seen.at(id).second.path.at(t)==token,"Path drift before fork");
                if(mode && f.pos>=0 && t>=f.pos && t<f.pos+span(f,mode)) {
                    int alt=d.seen.at(id^1).second.path.at(t);
                    require(alt!=eos && alt!=35 && r.begin<0,"Outside work");
                    if(t==f.pos) {
                        auto *s=llama_get_logits_ith(d.ctx,row);
                        require(s && alt!=token && std::isfinite(s[alt]),"Missing alternate");
                        if(mode==2) {
                            alt=control(s,token,alt);
                            sham_gap[i]=s[token]-s[alt];
                        } else if(mode==1) donor_gap[i]=s[token]-s[alt];
                    }
                    token=alt;
                }
                r.step(token);
            };
            for(int i=0;i<lanes;i++) {
                auto &p=d.seen.at(base+(i<n?i:0)).first;
                llama_batch_ext_clear(d.batch);
                for(int j=0;j<int(p.size());j++) d.add(i,j,p[j],j+1==int(p.size()));
                d.process();
                if(i<n) choose(i,-1);
            }
            for(int t=1;t<allowance;t++) {
                if(std::all_of(reply.begin(),reply.begin()+n,[](auto &r){return r.finished;})) break;
                llama_batch_ext_clear(d.batch);
                for(int i=0;i<lanes;i++) {
                    auto &p=d.seen.at(base+(i<n?i:0)).first;
                    d.add(i,int(p.size())+t-1,i>=n||reply[i].finished?eos:reply[i].path.back(),true);
                }
                d.process();
                for(int i=0;i<n;i++) if(!reply[i].finished) choose(i,i-lanes);
            }
            for(int i=0;i<n;i++) {
                auto &r=reply[i];
                int id=base+i;
                auto f=forks[id];
                require(r.finished,"Incomplete span");
                if(!mode || f.pos<0) {
                    require(same_reply(r,d.seen.at(id).second),"Span rollback mismatch");
                    if(!mode) d.compared[id]=true;
                } else if(mode!=2) {
                    int len=f.pos+span(f,mode);
                    require(work_length(r)>=len && std::equal(r.path.begin(),r.path.begin()+len,
                        d.seen.at(id^1).second.path.begin()),"Donor interval not reproduced");
                }
            }
        }
        for(int i=0;i<n;i++) {
            auto f=forks[base+i];
            for(int m=3;m<=4;m++) for(int k=1;k<m;k++) if(k!=2 && span(f,m)==span(f,k))
                require(same_reply(out[m][i],out[k][i]),"Equal intervals diverged");
            std::cout<<"SPAN "<<base+i<<" "<<f.pos<<" "<<f.available<<" "
                <<donor_gap[i]<<" "<<sham_gap[i]<<"\n";
            for(int mode:{1,2,3,4}) out[mode][i].output(d.vocab,-1);
        }
        std::cout<<std::flush;
    }
}
}
