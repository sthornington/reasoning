// Keep calculation tokens in the process. Recompute every cached activation
// under the intervened prompt, with the source calculation held fixed.
namespace {
Response work_only(const Response &src) {
    require(src.finished && src.begin>=0,"No original boundary");
    Response part=src;
    if(src.voluntary) {
        auto it=std::find(part.path.begin(),part.path.end(),35);
        require(it!=part.path.end() && src.forced<0,"Invalid voluntary closure");
        part.begin=int(it-part.path.begin())+1;
    } else {
        require(src.forced>=0 && src.begin==src.forced+int(boundary.size()),
                "Incorrect reserve");
    }
    require(part.begin>0 && part.begin<int(part.path.size()),"Empty answer budget");
    part.path.resize(part.begin);
    part.done=part.finished=false;
    return part;
}

void check_work() {
    Response regular,forced,early;
    for(int tok:{9,35,10,35,11,eos}) regular.step(tok);
    for(int i=0;i<=cap+3;++i) forced.step(i==cap+3?eos:10);
    for(int tok:{9,eos,6,8,10,eos}) early.step(tok);
    auto a=work_only(regular), b=work_only(forced), c=work_only(early);
    require(a.path==Tokens({9,35}) && a.begin==2,"Included an answer token");
    require(b.path.size()==size_t(cap+3) && !b.finished && !b.early,"Lost reserve");
    require(c.path==Tokens({9,35,6566,1058}) && c.early,"Lost early stop");
    a.step(12);
    a.step(eos);
    require(a.done && a.begin==2 && a.path.size()==4,"Restart failed");
}

bool exact_reply(const Response &x, const Response &y) {
    return x.path==y.path && x.begin==y.begin && x.done==y.done &&
        x.early==y.early && x.voluntary==y.voluntary && x.forced==y.forced &&
        x.finished==y.finished;
}

using Replies=std::array<Response,lanes>;

Replies finish_again(Decoder &d,int start,int n,int mask) {
    llama_memory_clear(llama_get_memory(d.ctx),true);
    Replies out;
    std::array<int,lanes> offset{};
    for(int i=0;i<lanes;++i) {
        int id=start+(i<n?i:0);
        const auto &prompt=d.seen.at(id^mask).first;
        auto &r=out[i];
        r=work_only(d.seen.at(id).second);
        int pos=0;
        llama_batch_ext_clear(d.batch);
        for(int x:prompt) d.add(i,pos++,x,false);
        for(int j=0;j<r.begin;++j)
            d.add(i,pos++,r.path[j],j+1==r.begin);
        require(int(prompt.size())+allowance<1536,"Replay context");
        offset[i]=pos;
        d.process();
        if(i<n) r.step(d.next(-1));
    }
    // Skip finished lanes. A late closure cannot force padding beyond
    // another prompt's context limit.
    for(int t=1;t<allowance;++t) {
        llama_batch_ext_clear(d.batch);
        int active=0;
        std::array<int,lanes> row{};
        for(int i=0;i<n;++i) {
            if(out[i].finished) continue;
            int pos=offset[i]+t-1;
            require(pos<1536,"Exhausted context");
            row[i]=active++;
            d.add(i,pos,out[i].path.back(),true);
        }
        if(!active) break;
        d.process();
        for(int i=0;i<n;++i)
            if(!out[i].finished) out[i].step(d.next(row[i]-active));
    }
    for(int i=0;i<n;++i) require(out[i].finished,"Open replay");
    return out;
}

void transfers(Decoder &d) {
    require(d.seen.size()==questions,"Missing sources");
    for(int start=0;start<questions;start+=lanes) {
        int n=std::min(lanes,questions-start);
        auto own=finish_again(d,start,n,0);
        for(int mask:{0,1,2,3,0}) {
            // Recompute the unmodified condition on both sides of the edits.
            bool reset=mask==0 && d.compared[start];
            auto answers=mask==0 && !reset?own:finish_again(d,start,n,mask);
            for(int i=0;i<n;++i) {
                int id=start+i;
                if(reset) {
                    require(exact_reply(own[i],answers[i]),"Rollback mismatch");
                    continue;
                }
                if(!mask) d.compared[id]=true;
                bool same=exact_reply(d.seen.at(id).second,answers[i]);
                answers[i].output(d.vocab,!mask?int(!same):-1);
            }
        }
    }
}
} // namespace
