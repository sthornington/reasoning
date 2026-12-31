// Greedy generation. Stop borrowing tokens after the last permitted disagreement.
namespace {
constexpr int games=24, window=128;
using Pointers=std::array<int,games>;
constexpr int limits[]={0,128,1,4,16,128,1,4,16,128,0};
constexpr int arms=int(sizeof(limits)/sizeof(int));

Tokens lead(const Response &r) {
    const Response w=work_only(r);
    const int n=w.voluntary?w.begin-1:w.forced;
    require(n>=0 && n<w.begin && w.path[n]==35,"No close marker");
    Tokens out(w.path.begin(),w.path.begin()+std::min(n,window));
    require(std::find(out.begin(),out.end(),35)==out.end() &&
            std::find(out.begin(),out.end(),eos)==out.end(),"Closure inside work");
    return out;
}

struct Borrow {
    const Tokens *src=nullptr;
    int limit=0,changed=0,first=-1,last=-1;
    void step(Response &z,int greedy) {
        const int t=int(z.path.size());
        require(!z.finished,"Inactive sequence");
        if(t<int(src->size()) && changed<limit && greedy!=(*src)[t]) {
            if(changed==0) first=t;
            ++changed;
            last=t;
            greedy=(*src)[t];
        }
        z.step(greedy);
        if(t<int(src->size()) && changed<limit)
            require(z.path.back()==(*src)[t],"Not following donor");
    }
};

void test_borrow() {
    Tokens seed={8,11,13};
    Response a,b;
    Borrow x{&seed,1}, y{&seed,2};
    for(int t:{8,9,12,35,7,eos}) {
        x.step(a,t);
        y.step(b,t);
    }
    require(a.path==Tokens({8,11,12,35,7,eos}) && x.first==1 && x.last==1 &&
            y.changed==2 && y.last==2 && lead(b)==seed,"Disagreement cap");
}

void trials(Decoder &d,const Decoder &wide,const Pointers &next) {
    std::array<Tokens,games> seeds;
    for(int i=0;i<games;i++) {
        const auto &src=wide.seen.at(i);
        require(src.first==d.seen.at(i).first,"Misaligned histories");
        seeds[i]=lead(src.second);
    }
    Tokens common=seeds[0];
    for(auto &v:seeds) {
        auto mm=std::mismatch(common.begin(),common.end(),v.begin(),v.end());
        common.resize(mm.first-common.begin());
    }
    std::cout<<"COMMON "<<common.size()<<std::endl;
    for(int a=0;a<arms;a++) for(int start=0;start<games;start+=lanes) {
        llama_memory_clear(llama_get_memory(d.ctx),true);
        std::array<Borrow,lanes> edits;
        Replies out;
        for(int i=0;i<lanes;i++) {
            int id=start+i;
            auto &x=edits[i];
            x.src=a==1?&common:&seeds[a>=6 && a<=9?next[id]:id];
            x.limit=limits[a];
            const auto &p=d.seen.at(id).first;
            llama_batch_ext_clear(d.batch);
            for(int j=0;j<int(p.size());j++) d.add(i,j,p[j],j+1==int(p.size()));
            d.process();
            x.step(out[i],d.next(-1));
        }
        for(int t=1;t<allowance;t++){
            if(std::all_of(out.begin(),out.end(),[](auto &z){return z.finished;})) break;
            llama_batch_ext_clear(d.batch);
            for(int i=0;i<lanes;i++) {
                auto &z=out[i];
                d.add(i,int(d.seen.at(start+i).first.size())+t-1,z.finished?eos:z.path.back(),true);
            }
            d.process();
            for(int i=0;i<lanes;i++)
                if(!out[i].finished) edits[i].step(out[i],d.next(i-lanes));
        }
        for(int i=0;i<lanes;i++) {
            auto &x=edits[i];
            auto &z=out[i];
            const auto &base=d.seen.at(start+i).second;
            require(z.finished && x.changed<=x.limit,"Incomplete continuation");
            require(x.changed || exact_reply(z,base),"Native rollback changed");
            if(x.changed){
                require(x.first>=0 && x.last>=x.first && x.last<int(x.src->size()),"Bad positions");
                require(std::equal(z.path.begin(),z.path.begin()+x.last+1,x.src->begin()),"Changed prefix");
            }
            if(x.changed<x.limit)
                require(z.path.size()>=x.src->size() && std::equal(x.src->begin(),x.src->end(),z.path.begin()),"Stopped before release");
            std::cout<<"EDIT "<<x.src->size()<<' '<<x.first<<' '<<x.last<<'\n';
            z.output(d.vocab,x.changed);
        }
        std::cout<<std::flush;
        std::cerr<<"Checked prefix arm "<<a<<" through "<<start+lanes<<std::endl;
    }
}
} // namespace

int main(int argc,char **argv) try {
    test_policy(); check_work(); test_borrow();
    if(argc==1) {std::cout<<"Policy checked\n";return 0;}
    require(argc==5,"Expected Joint files");
    llama_backend_init();
    require(llama_supports_gpu_offload(),"GPU unavailable");
    Model parent,child;
    parent.start(argv[1],argv[2],3072);
    child.start(argv[3],argv[4],2816);
    std::cout<<"READY"<<std::endl;
    Pointers next;
    for(int i=0;i<games;i++)
        require(bool(std::cin>>next[i]) && next[i]>=0 && next[i]<games && next[i]!=i,"Misaligned controls");
    for(int b=0;b<games;b+=lanes){
        int first,n;
        require(bool(std::cin>>first>>n) && first==b && n==lanes,"Invalid group");
        parent.d.group(0,lanes);
        child.d.group(0,lanes);
    }
    trials(child.d,parent.d,next);
    parent.stop();child.stop();
    llama_backend_free();
    std::cout<<"VERIFIED"<<std::endl;
    return 0;
} catch(const std::exception &e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
