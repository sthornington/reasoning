// This block replaces the swaps in the private copy of the original boundary probe.
        std::array<int,Batch> predicted, actual;
        for(int i=0;i<Batch;++i) {
            require(bool(std::cin>>predicted[i]>>actual[i]),"Missing selection");
            for(int bits:{predicted[i],actual[i]})
                require(bits>0 && bits<4096 && __builtin_popcount(bits)==4,"Bad selection");
        }
        auto select=[&](const char * name,int kind,bool boost) {
            State edited=after;
            for(int i=0;i<Batch;++i) {
                int bits=predicted[i];
                if(kind==1) bits=((bits<<1)&4095)|(bits>>11);
                if(kind==2) bits=actual[i];
                if(kind==3) bits=boost?4095:0;
                for(int j=0;j<Count;++j) {
                    float & v=edited.up[i*Channels+gain.ids[j]];
                    bool active=bits&(1<<(j%12));
                    if(!boost && !active) v=0;
                    if(boost && active) v*=2;
                    require(std::isfinite(v),"Invalid selected activation");
                }
            }
            sample(name,nullptr,&edited,2);
        };
        select("keep",0,false);
        select("keep-shift",1,false);
        select("prompt",2,false);
        select("boost",0,true);
        select("boost-shift",1,true);
        select("double",3,true);
        select("mute",3,false);
