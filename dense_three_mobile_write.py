"""Local position-independent readout with two weight rows and a sparse variant."""

import sys
from dataclasses import replace
from pathlib import Path

import dense_three_mobile_capture as cap
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = cap.ROOT / "deployed"
parent = cap.RUNNER
LOGIC, TOOLS = parent.KINDS
# 42 late, 43 early, 44 early without reversal, 45 compressed early.
READ = """            if(timing==45) {
                f.read(reinterpret_cast<char*>(subset.data()),sizeof(subset));
                for(size_t j=0;j<subset.size();++j)
                    check(subset[j]<span && (!j || subset[j]>subset[j-1]),"Invalid selection");
            }
            size_t n=timing==36 ? 529 : timing==45 ? 98 : 354;
            f.read(reinterpret_cast<char*>(factors.data()),n*sizeof(float));
            for(float v:factors) check(std::isfinite(v),"Invalid factor");"""

RULE = """
    std::array<float,529> factors{};
    std::array<uint16_t,48> subset{};
    void direction() {
        if(timing==36) {
            auto u=condition();
            double z=factors[528];
            for(size_t i=0;i<u.size();++i) z+=double(factors[i])*u[i];
            decision[23]=float(z);
        } else {
            const auto &layer=cache[timing==42 ? 1 : 0];
            size_t n=timing==45 ? subset.size() : span;
            const auto j=pick(3);
            double root=0,neg=0;
            for(size_t d=1;d<=5 && d<=j;++d) {
                const auto &v=layer[j-d];
                double a=factors[n],b=factors[n+n+1];
                for(size_t i=0;i<n;++i) {
                    const auto h=v[timing==45 ? subset[i] : i];
                    a+=double(h)*factors[i];
                    b+=double(h)*factors[n+1+i];
                }
                if(std::abs(a)>std::abs(root)) root=a;
                neg=std::max(neg,b);
            }
            decision[23]=float(neg>0.5 && timing!=44 ? -root : root);
        }
        check(std::isfinite(decision[23]),"Nonfinite comparison");
    }
"""


def program(kind):
    code = parent.program(kind)
    for prev, after in (
        (parent.READ, "\n" + READ + "\n"),
        (parent.DIRECTION, RULE),
        (
            "(timing==36 || (timing>=38 && timing<=41))",
            "(timing==36 || (timing>=42 && timing<=45))",
        ),
    ):
        if code.count(prev) != 1:
            raise ValueError("Unrecognized execution path")
        code = code.replace(prev, after)
    return code


backend = isolated(parent.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT, SCRIPT, program
native = backend.native


def jobs():
    base = next(cap.jobs())
    for kind in parent.KINDS:
        yield replace(
            base,
            key="mobile-reader-" + kind,
            marker=native(kind).BUILD,
            command=(*base.command[:-2], SCRIPT.name, kind),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        k = sys.argv[1]
        if k not in parent.KINDS:
            raise ValueError("Unknown task")
        target = native(k)
        target.build()
        target.built()
