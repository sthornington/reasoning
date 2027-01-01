"""Deliver a local low-rank change only at the answer boundary, with one model pass."""

from functools import cache
from pathlib import Path

import dense_three_mode_trial as base
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = base.fit.ROOT / "local-joint"
LOGIC, TOOLS = KINDS = ("responses", base.TOOLS)

MEMBERS = """
    // Only the skip to the final block sees the change. The original state
    // continues through every attention cache and residual connection.
    int32_t ng=0, nu=0;
    std::vector<float> delta;
    std::array<double,8> shift{};
    std::array<double,4> gate0{}, up0{};
    bool initial=false;
    int seen=0;

    void read_delta(std::ifstream &f) {
        f.read(reinterpret_cast<char*>(&ng),sizeof(ng));
        f.read(reinterpret_cast<char*>(&nu),sizeof(nu));
        check(f && (ng==0 || ng==2 || ng==4) && (nu==0 || nu==1 || nu==4)
            && ng+nu>0, "Wrong projection dimensions");
        delta.resize(width*(ng+nu));
        f.read(reinterpret_cast<char*>(delta.data()),sizeof(float)*delta.size());
        for(float x:delta) check(std::isfinite(x), "Bad first-token weight");
    }

    void measure(ggml_tensor *t, int mask) {
        if (!initial) return;
        const size_t size = mask==1 ? width : hidden;
        check(!(seen & mask) && t->type==GGML_TYPE_F32 &&
              ggml_is_contiguous(t) && size_t(t->ne[0])==size &&
              ggml_nelements(t)>=int64_t(size), "Bad first-token site");
        seen |= mask;
        std::array<float,hidden> x;
        const size_t last=(ggml_nelements(t)-size)*sizeof(float);
        ggml_backend_tensor_get(t,x.data(),last,size*sizeof(float));
        if (mask==1) {
            shift.fill(0);
            for(int j=0;j<ng+nu;++j)
                for(int i=0;i<width;++i)
                    shift[j] += double(x[i])*delta[j*width+i];
        } else {
            for (int j=0;j<4;++j) (mask==2 ? gate0 : up0)[j]=x[channel[j]];
        }
    }

    double adjustment() const {
        check(seen==7,"Missing local projection");
        double sum=0;
        for(int j=0;j<4;++j) {
            double g=gate0[j], u=up0[j];
            double dg=ng==0 ? 0 : (ng==2 && j>1 ? -shift[3-j] : shift[j]);
            double du=nu==0 ? 0 : shift[ng + (nu==1 ? 0 : j)];
            double before=g/(1+std::exp(-g))*u;
            double after=(g+dg)/(1+std::exp(-(g+dg)))*(u+du);
            sum+=(j<2 ? 1 : -1)*(after-before);
        }
        return sum;
    }
"""


def program(kind):
    if kind not in KINDS:
        raise ValueError("Unknown delivery engine")
    code = (base.prior.runner if kind == LOGIC else base.tools).program()
    for old, new in (
        ("    int stage=0;", MEMBERS + "\n    int stage=0;"),
        ("        read_head(f);", "        read_head(f); read_delta(f);"),
        (
            "    if(ask) return read || write || address || query;",
            """    const bool norm=!std::strcmp(t->name,"ffn_norm-13");
    const bool gate=!std::strcmp(t->name,"ffn_gate-13");
    const bool up=!std::strcmp(t->name,"ffn_up-13");
    if(ask) return read || write || address || query || norm || gate || up;
    if(norm || gate || up) {head.measure(t,norm ? 1 : gate ? 2 : 4); return true;}""",
        ),
        (
            "bridge.stage=0; bridge.slot=-2;",
            "bridge.stage=0; bridge.slot=-2; bridge.initial=(step==0); bridge.seen=0;",
        ),
        (
            '        check(std::isfinite(b.value),"Bad activation");',
            """        if(b.initial) b.value+=float(b.adjustment());
        check(std::isfinite(b.value),"Bad activation");""",
        ),
    ):
        if code.count(old) != 1:
            raise ValueError("Unknown decoder layout " + old)
        code = code.replace(old, new)
    if kind == LOGIC:
        if code.count("if(b.patch) b.value=b.forced;") != 1:
            raise ValueError("Unrecognized intervention")
        code = code.replace(
            "if(b.patch) b.value=b.forced;",
            'check(!b.patch,"External signal forbidden");',
        )
    return code


@cache
def native(kind):
    z = isolated(base.fresh.logic.native)
    z.ROOT = ROOT / kind
    z.EXE, z.BUILD = z.ROOT / "one", z.ROOT / "native.json"
    z.SCRIPT, z.program = SCRIPT, lambda: program(kind)
    built = z.built
    z.built = lambda file=z.BUILD: built(file)
    return z


def job():
    from campaign import Work

    return Work(
        "local-build",
        native(TOOLS).BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (base.prior.runner.BUILD, base.tools.BUILD),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        for kind in KINDS:
            z = native(kind)
            z.build()
            z.built()
            print("Verified one-pass decoder", kind, flush=True)
