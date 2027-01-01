"""Separate decoder for one five-row factorization at the first generated token."""

from pathlib import Path

import dense_three_local_runner as base
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = base.ROOT / "selection"
LOGIC, TOOLS = KINDS = base.KINDS
backend = isolated(base)
backend.SCRIPT, backend.ROOT = SCRIPT, ROOT
native = backend.native


def program(kind):
    code = base.program(kind)
    # Layout (5,0) contains just the five projections. (4,9) appends them to
    # the previous correction. The standard (4,4) path is unchanged.
    for before, after in (
        (
            "std::array<double,8> shift{};",
            "std::array<double,13> shift{};",
        ),
        (
            (
                "check(f && (ng==0 || ng==2 || ng==4) && (nu==0 || nu==1 || nu==4)\n"
                '            && ng+nu>0, "Wrong projection dimensions");'
            ),
            """check(f && ((ng==5 && nu==0) || (ng==4 && nu==9)
            || ((ng==0 || ng==2 || ng==4) && (nu==0 || nu==1 || nu==4) && ng+nu>0)),
            "Wrong projection dimensions");""",
        ),
        (
            "    double adjustment() const {",
            """    double selection(int i) const {
        check(seen==7 && ((i==0 && ng==5 && nu==0) ||
              (i==8 && ng==4 && nu==9)), "Missing selector inputs");
        return shift[i]*shift[i+1]*(shift[i+2] + shift[i+3]*shift[i+4]);
    }

    double adjustment() const {""",
        ),
        (
            "        if(b.initial) b.value+=float(b.adjustment());",
            """        if(b.initial) {
            if(b.ng==5) b.value=float(b.selection(0));
            else {
                b.value+=float(b.adjustment());
                if(b.nu==9) b.value+=float(b.selection(8));
            }
        }""",
        ),
    ):
        if code.count(before) != 1:
            raise ValueError("Unexpected decoder structure")
        code = code.replace(before, after)
    return code


backend.program = program


def job():
    from campaign import Work

    return Work(
        "selection-build",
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
            print("Verified selector decoder", kind, flush=True)
