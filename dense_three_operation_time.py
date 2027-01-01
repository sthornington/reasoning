"""Separate the causal effects of three rows on initial and later token choices."""

from pathlib import Path

import dense_three_alphabet_runner as parent
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = parent.ROOT / "step"
LOGIC, TOOLS = KINDS = parent.KINDS
backend = isolated(parent.base.base)
backend.SCRIPT, backend.ROOT = SCRIPT, ROOT
native = backend.native


def program(kind):
    if kind not in KINDS:
        raise ValueError("Unsupported runner")
    src = parent.program(kind)
    for before, after in (
        (
            "    int slot=-2;",
            """    int slot=-2;
    int timing=4;
    std::array<std::array<float,8448>,3> later{};""",
        ),
        (
            "        f.read(reinterpret_cast<char*>(&mode),sizeof(mode));",
            """        f.read(reinterpret_cast<char*>(&timing),sizeof(timing));
        check(f && timing>=4 && timing<=6,"Invalid time condition");
        mode=4;""",
        ),
        (
            '        check(f && f.peek()==EOF,"Incomplete projection");',
            """        if(timing==5) {
            f.read(reinterpret_cast<char*>(later.data()),sizeof(later));
            for(const auto &row:later) for(float x:row) check(std::isfinite(x),"Bad later row");
        }
        check(f && f.peek()==EOF,"Incomplete projection");""",
        ),
        (
            "            for(size_t i=0;i<N;++i) dot+=double(v[i])*w[j][i];",
            """            const float *row=w[j].data();
            if(K==25 && !initial && j<3) {
                if(timing==5) row=later[j].data();
                if(timing==6) {result[j]=0; continue;}
            }
            for(size_t i=0;i<N;++i) dot+=double(v[i])*row[i];""",
        ),
        (
            "            int winner=std::max_element(decision.begin(),decision.begin()+23)-decision.begin();",
            """            int begin=(!initial && timing==6) ? 3 : 0;
            int winner=std::max_element(decision.begin()+begin,decision.begin()+23)-decision.begin();""",
        ),
    ):
        if src.count(before) != 1:
            raise ValueError("Unexpected projection source")
        src = src.replace(before, after)
    return src


backend.program = program


def job():
    from campaign import Work

    return Work(
        "operation-time-build",
        native(TOOLS).BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        tuple(parent.native(k).BUILD for k in KINDS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        for k in KINDS:
            z = native(k)
            z.build()
            z.built()
            print("Checked timed projection", k, flush=True)
