"""Add a learned rank-two residual on the first token, with no external format input."""

from pathlib import Path

import dense_three_select_runner as base
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = base.ROOT / "alphabet"
LOGIC, TOOLS = KINDS = base.KINDS
backend = isolated(base.base)
backend.SCRIPT, backend.ROOT = SCRIPT, ROOT
native = backend.native


def program(kind):
    code = base.program(kind)
    for before, after in (
        (
            "    bool initial=false;",
            """    bool initial=false;
    std::array<std::array<float,width>,4> pair{};
    std::array<double,2> route{};""",
        ),
        (
            "        read_head(f); read_delta(f);",
            """        read_head(f); read_delta(f);
        f.read(reinterpret_cast<char*>(pair.data()),sizeof(pair));
        check(f && ng==5 && nu==0,"Wrong answer projection");
        for(const auto &row:pair)
            for(float v:row) check(std::isfinite(v),"Bad answer weight");""",
        ),
        (
            "            shift.fill(0);",
            """            shift.fill(0);
            route.fill(0);
            for(int j=0;j<2;++j)
                for(int i=0;i<width;++i)
                    route[j] += double(x[i])*pair[j][i];""",
        ),
        (
            "        ggml_backend_tensor_set(t,r.data(),0,sizeof(r));",
            """        if (b.initial) {
            double ss=0;
            for(float v:r) ss+=double(v)*v;
            const double scale=std::sqrt(ss/width);
            check(std::isfinite(scale) && scale>0,"Invalid residual norm");
            for(int i=0;i<width;++i) {
                r[i]+=float(scale*(b.route[0]*b.pair[2][i]+b.route[1]*b.pair[3][i]));
                check(std::isfinite(r[i]),"Invalid residual");
            }
        }
        ggml_backend_tensor_set(t,r.data(),0,sizeof(r));""",
        ),
    ):
        if code.count(before) != 1:
            raise ValueError("Unexpected selector layout")
        code = code.replace(before, after)
    return code


backend.program = program


def job():
    from campaign import Work

    return Work(
        "alphabet-build",
        native(TOOLS).BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        tuple(base.native(k).BUILD for k in KINDS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        for kind in KINDS:
            z = native(kind)
            z.build()
            z.built()
            print("Verified residual decoder", kind, flush=True)
