"""Replace one prompt-wide key by scores relative to a learned name pointer."""

from pathlib import Path

import dense_three_repeat_runner as parent
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = parent.ROOT / "subject"
LOGIC, TOOLS = KINDS = parent.KINDS
backend = isolated(parent.backend)
backend.SCRIPT, backend.ROOT = SCRIPT, ROOT
native = backend.native

BIND = """
    using Contact=std::array<float,4>;
    std::array<Contact,16> relation{};
    size_t selected=0;
    std::vector<Contact> contacts() const {
        const size_t n=scores.size(), q=pick(1);
        check(n && cache[0].size()==n && cache[1].size()==n,"Missing contact activations");
        std::vector<Contact> out(n,Contact{});
        for(size_t j=0;j<n;++j) {
            if(j==q || j==q+1) continue;
            for(size_t b=0;b<2;++b) for(size_t k=0;k<2 && q+k<n;++k) {
                double dot=0;
                for(size_t i=0;i<span;++i)
                    dot+=double(cache[b][q+k][i])*cache[b][j][i];
                out[j][2*b+k]=float(dot);
            }
        }
        return out;
    }

    size_t locate() const {
        const auto u=contacts();
        size_t best=0;
        double high=0;
        for(size_t j=1;j<u.size();++j) {
            double score=0;
            for(size_t k=0;k<relation.size() && k<j;++k)
                for(size_t d=0;d<4;++d)
                    score+=double(relation[k][d])*u[j-k-1][d];
            if(score>high) {best=j; high=score;}
        }
        return timing==16 ? (best+1)%u.size() : best;
    }
"""


def make(kind, measure):
    src = parent.make(kind, False)
    for before, after in (
        (
            "    Features match(int move) const {",
            BIND + "\n    Features match(int move) const {",
        ),
        ("timing>=6 && timing<=12", "timing==10 || (timing>=13 && timing<=17)"),
        (
            'check(f && timing==10 || (timing>=13 && timing<=17),"Invalid time condition");',
            'check(f && (timing==10 || (timing>=13 && timing<=17)),"Invalid time condition");',
        ),
        (
            "        f.read(reinterpret_cast<char*>(keys.data()),sizeof(keys));",
            """        for(int j=0;j<5;++j) {
            if((timing==13 || timing==16) && j==2) keys[j].fill(0);
            else f.read(reinterpret_cast<char*>(keys[j].data()),sizeof(keys[j]));
        }""",
        ),
        (
            '        check(f && f.peek()==EOF,"Incomplete projection");',
            """        if(timing>=13 && timing<=16) {
            f.read(reinterpret_cast<char*>(relation.data()),sizeof(relation));
            for(const auto &r:relation) for(float v:r) check(std::isfinite(v),"Bad location score");
        }
        check(f && f.peek()==EOF,"Incomplete projection");""",
        ),
        (
            "            size_t q=pick(role+1);",
            """            const bool read_new=timing==13 || timing==14 || timing==16;
            size_t q=(role && read_new) ? selected : pick(role+1);""",
        ),
        (
            "                slot=source();",
            """                selected=(timing==10 || timing==17) ? pick(2) : locate();
                slot=source();""",
        ),
        (
            "pos=pick(2)+slot-7;",
            "pos=((timing==10 || timing==14) ? pick(2) : selected)+slot-7;",
        ),
    ):
        if src.count(before) != 1:
            raise ValueError("Unmatched observer source")
        src = src.replace(before, after)
    if measure:
        if kind != LOGIC:
            raise ValueError("Wrong capture mode")
        start = src.index("            best=bridge.choose(p,best);")
        end = src.index("        check(bool(raw)", start)
        src = (
            src[:start]
            + """
            check(step==0 && bridge.timing==10,"Invalid calibration");
            auto result=bridge.match(0);
            raw.write(reinterpret_cast<const char*>(result.data()),sizeof(result));
            for(int j=1;j<=2;j++) {
                float id=float(bridge.pick(j));
                raw.write(reinterpret_cast<const char*>(&id),sizeof(id));
            }
            auto u=bridge.contacts();
            check(u.size()<=512,"Oversize contact map");
            u.resize(512,Bridge::Contact{});
            raw.write(reinterpret_cast<const char*>(u.data()),512*sizeof(Bridge::Contact));
            break;
        }
"""
            + src[end:]
        )
    return src


backend.program = lambda k: make(k, False)
probe = isolated(parent.probe)
probe.SCRIPT, probe.ROOT = SCRIPT, ROOT / "measure"
probe.program = lambda k: make(k, True)
reader = probe.native(LOGIC)


def job():
    from campaign import Work

    return Work(
        "subject-map-build",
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
            print("Verified subject runner", z.ROOT.name, flush=True)
