// Replace the 24 clue responses only at the first answer decision.
        using Signal=std::array<std::array<float,12>,Batch>;
        std::array<Signal,5> src;
        for(auto & rows:src) for(auto & row:rows) for(auto & v:row)
            require(bool(std::cin>>v) && std::isfinite(v),"Bad training readout");
        auto inject=[&](const char * name,int site,float scale,int shift,bool earlier=false) {
            State edited=after;
            for(int i=0;i<Batch;++i) for(int j=0;j<Count;++j) {
                int pos=i*Channels+gain.ids[j];
                edited.up[pos]=scale*src[site][i^shift][j%12];
                if(earlier) edited.gate[pos]=empty.gate[pos];
            }
            sample(name,nullptr,&edited,earlier?3:2);
        };
        inject("five",0,10,0);
        inject("middle",1,10,0);
        inject("late",2,10,0);
        inject("mean",3,10,0);
        inject("last",4,10,0);
        inject("rule",0,10,1);
        inject("clues",0,10,2);
        inject("reverse",0,-10,0);
        inject("double",0,20,0);
        inject("early",0,10,0,true);
        inject("early-double",0,20,0,true);
