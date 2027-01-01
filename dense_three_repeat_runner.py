"""Look for repeated residual patterns around two learned positions in a prompt."""

from pathlib import Path

import dense_action_parent as modules
import dense_three_evidence_runner as parent

SCRIPT = Path(__file__)
ROOT = parent.ROOT / "repeat"
LOGIC, TOOLS = KINDS = parent.KINDS
backend = modules.isolated(parent.parent.parent.base.base)
backend.SCRIPT, backend.ROOT = SCRIPT, ROOT
native = backend.native

MATCHER = """
    static constexpr size_t span=width/16;
    using View=std::array<float,span>;
    using Features=std::array<float,16>;
    std::array<std::vector<View>,2> cache;
    std::array<std::array<float,9>,2> judge{};
    static View sketch(const float *v) {
        View x;
        double total=0;
        for(size_t k=0;k<span;k++) {
            x[k]=v[16*k+5]; total+=double(x[k])*x[k];
        }
        check(total>0 && std::isfinite(total),"Invalid activation");
        double scale=1/std::sqrt(total);
        for(auto &z:x) z=float(z*scale);
        return x;
    }

    Features match(int move) const {
        Features result;
        result.fill(-1);
        size_t n=scores.size();
        check(n>0 && cache[0].size()==n && cache[1].size()==n,"Unmatched residual stream");
        for(int role=0;role<2;role++) {
            size_t q=pick(role+1);
            size_t length=role ? 7 : 2;
            if(move==role+1) q=(q+1)%n;
            if(q+length>n) continue;
            for(size_t layer=0;layer<2;layer++) {
                const auto &x=cache[layer];
                float *out=result.data()+role*8+layer*4;
                for(size_t j=0;j+length<=n;j++) {
                    if(j+length>q && q+length>j) continue;
                    float min_score=1, sum=0;
                    for(size_t offset=0;offset<length;offset++) {
                        double dot=0;
                        for(size_t k=0;k<span;k++)
                            dot+=double(x[q+offset][k])*x[j+offset][k];
                        const float similarity=float(dot);
                        min_score=std::min(min_score,similarity);
                        sum+=similarity;
                        if(!offset) out[0]=std::max(out[0],similarity);
                        if(offset+1==length) out[1]=std::max(out[1],similarity);
                    }
                    out[2]=std::max(out[2],min_score);
                    out[3]=std::max(out[3],sum/length);
                }
            }
        }
        return result;
    }

    int source() const {
        auto x=match(timing-10);
        double y[2];
        for(size_t i=0;i<2;i++) {
            y[i]=judge[i][8];
            for(int k=0;k<8;k++) y[i]+=double(judge[i][k])*x[8*i+k];
            check(std::isfinite(y[i]),"Invalid evidence score");
        }
        return y[0]<=0 ? 0 : (y[1]<=0 ? 1 : 2);
    }
"""


def make(kind, measure):
    src = parent.program(kind)
    active = "true" if measure else "timing>=10"
    for before, after in (
        ("    int timing=6;", "    int timing=6;" + MATCHER),
        ("timing>=6 && timing<=9", "timing>=6 && timing<=12"),
        ("if(timing==7 && j<3)", "if((timing==7 || timing>=10) && j<3)"),
        (
            "if(K==25 && j<3 && (!initial || timing==7))",
            "if(K==25 && j<3 && (!initial || timing==7 || timing>=10))",
        ),
        (
            "        bridge.history.clear();",
            "        for(auto &x:bridge.cache) x.clear();\n        bridge.history.clear();",
        ),
        (
            "                if(depth==1) values.push_back(project(a.data()+i,magnitude));",
            f"""                if(initial && ({active})) cache[depth-1].push_back(sketch(a.data()+i));
                if(depth==1) values.push_back(project(a.data()+i,magnitude));""",
        ),
        (
            "            if(initial && timing==7) {",
            """            if(initial && timing>=10) {
                slot=source();
            } else if(initial && timing==7) {""",
        ),
        (
            '        check(f && f.peek()==EOF,"Incomplete projection");',
            """        if(timing>=10) {
            f.read(reinterpret_cast<char*>(judge.data()),sizeof(judge));
            for(const auto &row:judge) for(float v:row) check(std::isfinite(v),"Invalid row");
        }
        check(f && f.peek()==EOF,"Incomplete projection");""",
        ),
    ):
        if src.count(before) != 1:
            raise ValueError("Unexpected replay source")
        src = src.replace(before, after)
    if measure:
        if kind != LOGIC:
            raise ValueError("Wrong measurement mode")
        start = src.index("            best=bridge.choose(p,best);")
        end = src.index("        check(bool(raw)", start)
        src = (
            src[:start]
            + """
            check(step==0 && bridge.timing==6,"Missing control");
            auto result=bridge.match(0);
            raw.write(reinterpret_cast<const char*>(result.data()),sizeof(result));
            for(int j=1;j<=2;j++) {
                float id=float(bridge.pick(j));
                raw.write(reinterpret_cast<const char*>(&id),sizeof(id));
            }
            break;
        }
"""
            + src[end:]
        )
    return src


backend.program = lambda k: make(k, False)
probe = modules.isolated(parent.parent.parent.base.base)
probe.SCRIPT, probe.ROOT = SCRIPT, ROOT / "measure"
probe.program = lambda k: make(k, True)
reader = probe.native(LOGIC)


def job():
    from campaign import Work

    return Work(
        "repeat-vector-build",
        reader.BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        tuple(parent.native(k).BUILD for k in KINDS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        for z in (native(LOGIC), native(TOOLS), reader):
            z.build()
            z.built()
            print("Verified repeat runner", z.ROOT.name, flush=True)
