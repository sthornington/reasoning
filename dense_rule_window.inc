#include <iomanip>
// A fixed release position in two histories, with symmetric 16-token edits.
namespace {
constexpr int width=16, experiments=8;
enum Edit { own, other, first, middle, last, keep_first, keep_middle, keep_last };

bool donor(int mode, int i, int length) {
    require(i>=0 && i<length && length>=3*width && mode>=0 && mode<experiments,
            "Invalid interval");
    if(mode<first) return mode==other;
    int j=(mode-first)%3;
    int start=j==0?0:j==1?(length-width)/2:length-width;
    bool inside=i>=start && i<start+width;
    return inside!=(mode>=keep_first);
}

void check_window() {
    for(int length:{48,49,81,371}) {
        for(int mode=first;mode<=last;mode++) {
            int count=0;
            for(int i=0;i<length;i++) {
                require(donor(mode,i,length)!=donor(mode+3,i,length),"Invalid complement");
                count+=donor(mode,i,length);
            }
            require(count==width,"Unequal windows");
        }
    }
    require(donor(first,0,81) && donor(middle,32,81) && donor(last,80,81)
            && !donor(own,5,81) && donor(other,5,81),"Window order");
}

struct Window {
    Response result;
    int changed=0;
    double cost=0;
};

void windows(Decoder &d,const std::vector<int> &ids) {
    const auto forks=points(d);
    for(int base=0;base<int(ids.size());base+=lanes) {
        int n=std::min(lanes,int(ids.size())-base);
        std::array<std::array<Window,lanes>,experiments> output;
        for(int mode:{other,first,middle,last,keep_first,keep_middle,keep_last,own}) {
            auto &trial=output[mode];
            llama_memory_clear(llama_get_memory(d.ctx),true);
            auto choose=[&](int i,int row) {
                const int id=ids[base+i];
                const auto &f=forks[id];
                const int length=span(f,4);
                auto &w=trial[i];
                auto &r=w.result;
                int t=int(r.path.size());
                int token=(t==0 && fixed_opening>=0)?fixed_opening:d.next(row);
                const auto &self=d.seen.at(id).second.path;
                if(t<=f.pos) require(token==self.at(t),"Prefix changed");
                if(t>=f.pos && t<f.pos+length) {
                    int source=id^int(donor(mode,t-f.pos,length));
                    int next=d.seen.at(source).second.path.at(t);
                    require(next!=eos && next!=35 && r.begin<0,"Outside calculation");
                    auto *s=llama_get_logits_ith(d.ctx,row);
                    require(s && std::isfinite(s[next]) && s[token]>=s[next],"Invalid cost");
                    w.cost+=double(s[token])-s[next];
                    w.changed+=(next!=self.at(t));
                    token=next;
                }
                r.step(token);
            };
            for(int i=0;i<lanes;i++) {
                const auto &p=d.seen.at(ids[base+(i<n?i:0)]).first;
                llama_batch_ext_clear(d.batch);
                for(int j=0;j<int(p.size());j++) d.add(i,j,p[j],j+1==int(p.size()));
                d.process();
                if(i<n) choose(i,-1);
            }
            for(int t=1;t<allowance;t++) {
                if(std::all_of(trial.begin(),trial.begin()+n,
                   [](const auto &w){return w.result.finished;})) break;
                llama_batch_ext_clear(d.batch);
                for(int i=0;i<lanes;i++) {
                    const auto &p=d.seen.at(ids[base+(i<n?i:0)]).first;
                    const auto &r=trial[i].result;
                    d.add(i,int(p.size())+t-1,i>=n||r.finished?eos:r.path.back(),true);
                }
                d.process();
                for(int i=0;i<n;i++) if(!trial[i].result.finished) choose(i,i-lanes);
            }
        }
        for(int i=0;i<n;i++) {
            int id=ids[base+i];
            auto f=forks[id];
            int length=span(f,4), release=f.pos+length;
            auto &src=d.seen.at(id).second;
            require(same_reply(src,output[own][i].result) && output[own][i].cost==0,
                    "Own tokens changed");
            std::cout<<"WINDOW "<<id<<" "<<f.pos<<" "<<f.available<<" "<<release<<"\n";
            for(int m=0;m<experiments;m++) {
                const auto &w=output[m][i];
                require(work_length(w.result)>=release,"Premature closure");
                for(int j=0;j<length;j++) {
                    auto &expected=d.seen.at(id^int(donor(m,j,length))).second.path;
                    require(w.result.path.at(f.pos+j)==expected.at(f.pos+j),"Window mismatch");
                }
                for(int k=0;k<m;k++) {
                    auto &prev=output[k][i];
                    if(std::equal(w.result.path.begin(),w.result.path.begin()+release,
                                  prev.result.path.begin()))
                        require(same_reply(w.result,prev.result) && w.cost==prev.cost,
                                "Equal forced prefixes diverged");
                }
                std::cout<<"EDIT "<<m<<" "<<w.changed<<" "<<w.cost<<"\n";
                w.result.output(d.vocab,-1);
            }
        }
        std::cout<<std::flush;
        std::cerr<<"Window directions verified "<<base+n<<"\n";
    }
}

void experiment(Decoder &d) {
    std::cout<<std::setprecision(15);
    int count;
    require(bool(std::cin>>count) && count>=0 && count<=questions && count%2==0,
            "Expected paired subset");
    std::vector<int> ids(count);
    for(int i=0;i<count;i++) {
        require(bool(std::cin>>ids[i]) && ids[i]>=0 && ids[i]<questions &&
                ids[i]%2==i%2 && (!i || ids[i]>ids[i-1]) &&
                (i%2==0 || ids[i]==ids[i-1]+1),"Unpaired direction");
    }
    for(int round:{0,1}) {
        for(int j=0;j<questions;j+=lanes) {
            int stage,n;
            require(bool(std::cin>>stage>>n) && stage==round &&
                    n==std::min(lanes,questions-j),"Missing batch");
            d.group(round,n);
        }
        if(!round) windows(d,ids);
    }
    std::cin>>std::ws;
}
}
