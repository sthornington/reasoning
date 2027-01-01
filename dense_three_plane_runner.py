"""Deliver two fixed residual projections, leaving the comparison and cache untouched."""

from pathlib import Path

import dense_three_local_runner as base
import dense_three_plane_capture as capture
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = capture.ROOT / "delivery"
LOGIC, TOOLS = KINDS = base.KINDS

MEMBERS = """
    std::array<std::array<float,width>,4> plane{};
    std::array<double,2> factors{};
    void read_plane(std::ifstream &f) {
        f.read(reinterpret_cast<char*>(plane.data()),sizeof(plane));
        check(bool(f),"Incomplete two-direction correction");
        for(const auto &row:plane) for(float x:row) check(std::isfinite(x),"Invalid weight");
    }
    void sense_plane(const float *x) {
        factors.fill(0);
        for(int j=0;j<2;++j)
            for(int i=0;i<width;++i)
                factors[j]+=double(x[i])*plane[j][i];
    }
    void write_plane(float *v) const {
        for(int i=0;i<width;++i)
            v[i]+=float(factors[0]*plane[2][i]+factors[1]*plane[3][i]);
    }
"""


def program(kind):
    code = base.program(kind)
    for old, new in (
        ("    int stage=0;", MEMBERS + "\n    int stage=0;"),
        ("read_head(f); read_delta(f);", "read_head(f); read_delta(f); read_plane(f);"),
        (
            "            shift.fill(0);",
            "            sense_plane(x.data());\n            shift.fill(0);",
        ),
        (
            "        ggml_backend_tensor_set(t,r.data(),0,sizeof(r));",
            "        if(b.initial) b.write_plane(r.data());\n        ggml_backend_tensor_set(t,r.data(),0,sizeof(r));",
        ),
    ):
        if code.count(old) != 1:
            raise ValueError("Unexpected final state layout")
        code = code.replace(old, new)
    return code


sandbox = isolated(base)
sandbox.ROOT, sandbox.SCRIPT, sandbox.program = ROOT, SCRIPT, program
native = sandbox.native


def jobs():
    from campaign import Work

    for kind in KINDS:
        yield Work(
            "readout-build-" + kind,
            native(kind).BUILD,
            ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, kind),
            (base.native(kind).BUILD,),
        )


if __name__ == "__main__":
    import sys

    (name,) = sys.argv[1:]
    z = native(name)
    z.build()
    z.built()
    print("Verified residual intervention", name)
