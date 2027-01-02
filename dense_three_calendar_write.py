"""Share the selected date across the missing-source and measurement readers."""

import sys
from dataclasses import replace
from pathlib import Path

import dense_three_calendar_panel as panel
import dense_three_mobile_write as old
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = panel.ROOT / "native"
LOGIC, TOOLS = old.parent.KINDS

FEATURES = """
    // Compare seven successive residual states. Supervision is absent at inference.
    std::vector<Contact> timeline(size_t q) const {
        const size_t n=cache[0].size();
        std::vector<Contact> v(n,Contact{});
        if(q+7>n) return v;
        for(size_t k=0;k+7<=n;++k) {
            if(k<q+7 && k+7>q) continue;
            for(size_t b=0;b<2;++b) {
                double low=1;
                for(size_t t=0;t<7;++t) {
                    double dot=0;
                    for(size_t i=0;i<span;++i)
                        dot+=double(cache[b][q+t][i])*cache[b][k+t][i];
                    low=std::min(low,dot);
                }
                for(size_t d=7;d<=22 && k+d<n;++d) {
                    auto &h=v[k+d][2*b+(d>=15)];
                    h=std::max(h,float(low));
                }
            }
        }
        return v;
    }
"""


def program(kind):
    code = old.program(kind)
    for x, y in (
        ("timing<=45", "timing<=47"),
        ("if(timing==45) {", "if(timing>=45) {"),
        ("timing==45 ? 98", "timing>=45 ? 98"),
        ("timing==45 ? subset.size()", "timing>=45 ? subset.size()"),
        ("timing==45 ? subset[i]", "timing>=45 ? subset[i]"),
        (
            "    void pin() {",
            FEATURES
            + """
    void pin() {
        std::vector<Contact> relations;
        if(timing>=46) relations=timeline(selected+size_t(timing==47));""",
        ),
        (
            "                    double z=0;\n                    if(j>0)",
            """                    if(b==1 && timing>=46) pool=relations[j];
                    double z=0;
                    if(j>0)""",
        ),
    ):
        if code.count(x) != 1:
            raise ValueError("Changed native reader " + x)
        code = code.replace(x, y)
    return code


backend = isolated(old.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT, SCRIPT, program
native = backend.native


def jobs():
    for j, kind in zip(old.jobs(), old.parent.KINDS, strict=True):
        yield replace(
            j,
            key="calendar-reader-" + kind,
            marker=native(kind).BUILD,
            command=(*j.command[:-2], SCRIPT.name, kind),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] not in old.parent.KINDS:
            raise ValueError("Unknown calendar runtime")
        target = native(sys.argv[1])
        target.build()
        target.built()
