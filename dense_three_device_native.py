"""Intervene at the terminal token of each block with the actual paired device difference."""

from pathlib import Path

import dense_three_action_exit_trial as t
from dense_action_parent import isolated

SCRIPT = Path(__file__)
a, n = t.a, t.n
ROOT = a.ROOT / "device-patch"
D = 9


def program(kind):
    source = t.program(kind)
    # Reuse the deployed decoding path and intervene only after the pre-swap tap.
    for old, new in [
        ("const Stack *donor=nullptr;", "const Stack *donor=nullptr; int sign=0;"),
        (
            "ggml_backend_tensor_set(t,s.data(),offset,sizeof(s));",
            """
        check(p.sign==1 || p.sign==-1,"Invalid direction");
        State z=s;
        if(p.sign<0) for(int k=0;k<width;++k) z[k]=2*a[k]-s[k];
        ggml_backend_tensor_set(t,z.data(),offset,sizeof(z));""",
        ),
        ("check(argc==6,", "check(argc==8,"),
        (
            "const bool gpu=threads==4;",
            r"""
    check(threads==3,"Expected a CPU run");
    const bool gpu=false;
    std::ifstream donors(argv[6],std::ios::binary);
    check(bool(donors),"No donor records");
    std::vector<int> sites{-1};
    for(char ch:std::string(argv[7])) {
        int k=ch-'1';
        check(k>=0 && k<9 && std::find(sites.begin(),sites.end(),k)==sites.end(),"Bad site");
        sites.push_back(k);
    }
    check(sites.back()==8, "Missing direct replacement");
    sites.push_back(-1);""",
        ),
        ("check(depth==4 || depth==7 || depth==9 || depth==11,", "check(depth==9,"),
        (
            "auto ids=unpack();",
            r"""
        auto ids=unpack();
        Stack donor{}, baseline{};
        donors.read(reinterpret_cast<char*>(donor.data()),9*sizeof(State));
        check(bool(donors),"Incomplete donor stream");
        for(int i=0;i<9;++i) for(float x:donor[i]) check(std::isfinite(x),"Nonfinite donor");
        probe.donor=&donor;
        int pass=0;
        for(int site:sites) for(int direction:{1,-1}) {
        if(site<0 && direction<0) continue;
        probe.site=site;
        probe.sign=direction;""",
        ),
        (
            "const auto &r=probe.values[layer];",
            r"""
            if(!pass) {
                baseline=probe.values;
                for(int i=0;i<9;++i) {
                    double xx=0, yy=0, xy=0;
                    for(int k=0;k<width;++k) {
                        double x=baseline[i][k],y=donor[i][k];
                        xx+=x*x; yy+=y*y; xy+=x*y;
                    }
                    check(xx>0 && yy>0,"Zero state");
                    double cs=xy/std::sqrt(xx*yy);
                    raw.write(reinterpret_cast<const char*>(&cs),sizeof(cs));
                }
            } else {
                for(int i=0;i<=(site<0?8:site);++i)
                    check(probe.values[i]==baseline[i],"Pre-intervention state changed");
            }
            ++pass;
            // The tap records the incoming state. At the final site explicitly
            // read the replacement, which has no more blocks to traverse.
            State r=probe.values[layer];
            if(site==layer) {
                r=donor[layer];
                if(direction<0) for(int k=0;k<width;++k) r[k]=2*baseline[layer][k]-r[k];
            }""",
        ),
        (
            'check(bool(raw),"Action write failed");',
            r"""
        check(bool(raw),"Action write failed");
        }
        if(j%4==0) std::cout<<"Paired row "<<j+1<<" of "<<rows<<std::endl;""",
        ),
        (
            "double elapsed=",
            'check(donors.peek()==EOF,"Trailing states"); double elapsed=',
        ),
    ]:
        if source.count(old) != 1:
            raise ValueError("Unexpected native runner")
        source = source.replace(old, new)
    return source


backend = isolated(n.runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT / "native", SCRIPT, program
native = backend.native(n.runner.TOOLS)

if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        native.build()
        native.built()
