// Release only a vote and its support, never a per-prompt working trajectory.
namespace {
constexpr int length=10, cases=24;
using Prompts=std::array<Tokens,cases>;
std::pair<int,int> choose(const Tokens &v) {
    std::map<int,int> counts;
    for(int t:v) ++counts[t];
    std::pair<int,int> winner{-1,0};
    for(auto p:counts) if(p.second>winner.second) winner=p;
    require(winner.first>=0 && winner.first!=eos && winner.first!=35,"Invalid consensus");
    return winner;
}
void fit(Decoder &d) {
    Prompts prompts;
    for(auto &p:prompts) {
        int size;
        require(bool(std::cin>>size) && size>0 && size<768,"Bad fit input");
        p.resize(size);
        for(auto &k:p) require(bool(std::cin>>k) && k>=0 && k<131072,"Not a token");
        require(p.back()==34,"Missing work start");
    }
    Tokens common;
    for(int t=0;t<length;t++) {
        Tokens choices;
        for(int start=0;start<cases;start+=lanes) {
            llama_memory_clear(llama_get_memory(d.ctx),true);
            for(int i=0;i<lanes;i++) {
                const auto &p=prompts[start+i];
                llama_batch_ext_clear(d.batch);
                for(int j=0;j<int(p.size());j++) d.add(i,j,p[j],j+1==int(p.size()));
                d.process();
                if(!t) choices.push_back(d.next(-1));
            }
            for(int j=0;j<t;j++) {
                llama_batch_ext_clear(d.batch);
                for(int i=0;i<lanes;i++) d.add(i,int(prompts[start+i].size())+j,common[j],true);
                d.process();
            }
            if(t) for(int i=0;i<lanes;i++) choices.push_back(d.next(i-lanes));
        }
        require(choices.size()==cases,"Wrong voting population");
        auto [k,count]=choose(choices);
        common.push_back(k);
        std::cout<<"VOTE "<<k<<' '<<count<<std::endl;
    }
}
void play(Decoder &d) {
    int mode,n,size;
    while(std::cin>>mode>>n>>size) {
        require((mode==0||mode==1||mode==2) && (size==0||(mode==2&&size==length)),"Unknown policy");
        d.policy.resize(size);
        for(auto &k:d.policy)
            require(bool(std::cin>>k) && k>=0 && k<131072 && k!=eos && k!=35,"Unsafe boundary");
        d.changed.fill(0);
        d.group(mode==1,n);
    }
    require(std::cin.eof() && !d.seen.empty(),"Incomplete run");
    for(auto &v:d.seen) require(d.compared[v.first],"Missing rollback");
}
} // namespace

int main(int argc,char **argv) try {
    test_policy();
    require(choose({8,9,9,8}).first==8 && choose({8,9,9}).second==2,"Vote failure");
    if(argc==1) {std::cout<<"Policy checked\n";return 0;}
    require(argc==5,"Need a single deployment");
    llama_backend_init();
    require(llama_supports_gpu_offload(),"No GPU");
    Model model;
    model.start(argv[1],argv[2],std::stoi(argv[3]));
    std::cout<<"READY"<<std::endl;
    const std::string task=argv[4];
    if(task=="fit") fit(model.d);
    else if(task=="play") play(model.d);
    else throw std::runtime_error("Unknown task");
    model.stop();
    llama_backend_free();
    std::cout<<"VERIFIED"<<std::endl;
    return 0;
} catch(const std::exception &e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
