// A fork is strictly inside both calculations. Never transplant a closure or answer.
namespace {
struct Fork {
    int pos=-1, available=0;
};

int work_length(const Response &r) {
    require(r.finished && r.begin>=0,"No original answer boundary");
    if(!r.voluntary) {
        require(r.forced>=0 && r.begin==r.forced+3,"Unexpected deadline");
        return r.forced;
    }
    auto end=std::find(r.path.begin(),r.path.end(),35);
    require(end!=r.path.end() && r.forced<0,"Voluntary close missing");
    return int(end-r.path.begin());
}

Fork locate(const Response &a,const Response &b) {
    int n=std::min(work_length(a),work_length(b));
    for(int j=0;j<n;j++) if(a.path[j]!=b.path[j]) return {j,n-j};
    return {};
}

int span(const Fork &f,int mode) {
    if(f.pos<0 || mode==0) return 0;
    if(mode==1 || mode==2) return 1;
    if(mode==3) return std::min(f.available,16);
    require(mode==4,"Unknown interval");
    return (f.available+1)/2;
}

bool same_reply(const Response &a,const Response &b) {
    return a.path==b.path && a.begin==b.begin && a.forced==b.forced &&
           a.done==b.done && a.early==b.early && a.voluntary==b.voluntary &&
           a.finished==b.finished;
}

void check_fork() {
    Response a,b,c,e,f;
    for(int t:{9,4,6,35,7,2}) a.step(t);
    for(int t:{9,5,6,35,7,2}) b.step(t);
    for(int t:{9,4,6,35,8,2}) c.step(t);
    for(int t:{9,2,6,6,7,2}) e.step(t);
    for(int t:{9,4,6,35,35,8,2}) f.step(t);
    auto x=locate(a,b);
    require(x.pos==1 && x.available==2 && span(x,3)==2 &&
        locate(a,c).pos<0 && locate(e,b).pos<0 && locate(a,f).pos<0 &&
        span({0,35},4)==18 && span({0,35},3)==16 && span({},2)==0,"Fork unit check");
    Response long_a,long_b;
    for(int i=0;i<cap+4;i++) {
        long_a.step(i==cap+3?eos:4);
        long_b.step(i==cap+3?eos:i==cap-1?7:4);
    }
    auto y=locate(long_a,long_b);
    require(y.pos==cap-1 && y.available==1 && same_reply(a,a) && !same_reply(a,c),
            "Cap unit check");
}

using Points=std::array<Fork,questions>;
Points points(Decoder &d) {
    require(d.seen.size()==questions,"Missing originals");
    Points f;
    for(int j=0;j<questions;j+=2) {
        auto &a=d.seen.at(j), &b=d.seen.at(j+1);
        require(a.first.size()==b.first.size() && a.first.back()==b.first.back(),
                "Prompt alignment");
        int changes=0;
        for(size_t k=0;k<a.first.size();k++) changes+=a.first[k]!=b.first[k];
        require(changes==1,"Extra prompt change");
        f[j]=f[j+1]=locate(a.second,b.second);
        require(f[j].pos!=0 || fixed_opening==-1,"Forced opening differed");
    }
    return f;
}
}
