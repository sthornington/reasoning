"""Replace just the comparison axis in a physically reloaded two-row student."""

import math
import struct
import sys
from pathlib import Path

import dense_three_negation_write as parent
import dense_three_operator_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "installed"
backend = isolated(parent.backend)
backend.ROOT, backend.SCRIPT = ROOT, SCRIPT
native = backend.native
LOGIC, TOOLS = KINDS = parent.KINDS
f = parent.f
BASE = parent.BOTH
BOTH = fit.EARLY
EDITS = fit.METHODS
RESET = "rollback"
ORDER = (BASE, *EDITS, RESET)
CODES = {fit.EARLY: 42, fit.PLAIN: 42, fit.SAMPLE: 43, fit.LATE: 44, fit.SHUFFLE: 42}

DIRECTION = """
    std::array<float,width+1> base_row{};
    std::array<float,529> modifier{};
    std::vector<double> pooled;
    void accumulate_base(int depth,const float *x) {
        if(timing==38 || depth!=(timing==44 ? 2 : 1)) return;
        if(cache[depth-1].empty()) pooled.clear();
        const size_t n=timing==43 ? span : width;
        double value=0,norm=0;
        for(size_t i=0;i<n;++i) {
            double z=x[timing==43 ? i*16+5 : i];
            norm+=z*z;
            value+=z*base_row[i];
        }
        check(std::isfinite(value) && norm>0 && std::isfinite(norm),"Invalid base signal");
        pooled.push_back(value/std::sqrt(norm));
    }
    void direction() {
        auto u=condition();
        double gate=modifier[528];
        for(size_t j=0;j<528;++j) gate+=double(modifier[j])*u[j];
        double base=0;
        if(timing==38) {
            base=base_row[528];
            for(size_t j=0;j<528;++j) base+=double(base_row[j])*u[j];
        } else {
            check(pooled.size()==cache[1].size(),"Missing pooled scores");
            base=base_row[timing==43 ? span : width];
            size_t pos=pick(3);
            for(size_t d=2;d<=5 && d<=pos;++d) base+=pooled[pos-d]*0.25;
        }
        decision[23]=float(base*gate);
        check(std::isfinite(decision[23]),"Invalid comparison");
    }
"""

READ = """
            size_t n=timing==38 ? 529 : timing==43 ? span+1 : width+1;
            f.read(reinterpret_cast<char*>(base_row.data()),n*sizeof(float));
            f.read(reinterpret_cast<char*>(modifier.data()),sizeof(modifier));
            for(float v:base_row) check(std::isfinite(v),"Invalid base row");
            for(float v:modifier) check(std::isfinite(v),"Invalid modifier row");
"""


def program(kind):
    src = parent.program(kind)
    for x, y in (
        (
            "(timing==36 || (timing>=38 && timing<=41))",
            "(timing==38 || (timing>=42 && timing<=44))",
        ),
        (parent.DIRECTION, DIRECTION),
        (parent.READ, READ),
        (
            "if(initial && (timing>=10)) cache[depth-1].push_back(sketch(a.data()+i));",
            "if(initial && (timing>=10)) { accumulate_base(depth,a.data()+i); cache[depth-1].push_back(sketch(a.data()+i)); }",
        ),
    ):
        if src.count(x) != 1:
            raise ValueError("Changed runtime")
        src = src.replace(x, y)
    return src


backend.program = program


def marker(c):
    if c not in fit.CUTS:
        raise ValueError("Unknown file")
    return ROOT / (c + ".json")


def head(c, a):
    if a not in ORDER:
        raise ValueError("Unknown row")
    if a in (BASE, RESET):
        return parent.head(c, BASE)
    return ROOT / (c + "-" + a + ".head")


def install(raw, rows):
    p = f.POLICY
    if (
        len(raw) != 872404
        or struct.unpack_from("<i", raw, p) != (38,)
        or set(rows) != set(EDITS)
    ):
        raise ValueError("Expected the two-row baseline")
    result = {}
    for a, v in rows.items():
        length = fit.dimension(a)
        if len(v) != length * 4 or not all(
            map(math.isfinite, struct.unpack("<" + str(length) + "f", v))
        ):
            raise ValueError("Changed length or invalid row")
        result[a] = (
            raw[:p] + struct.pack("<i", CODES[a]) + raw[p + 4 : -4232] + v + raw[-2116:]
        )
    return result


def candidates(c):
    return install(
        head(c, BASE).read_bytes(),
        {a: fit.path(c, a).read_bytes() for a in fit.METHODS},
    )


def config(c):
    fit.checked(c)
    parent.checked(c)
    return {
        "script": checksum(SCRIPT),
        "base": checksum(head(c, BASE)),
        "fit": read(fit.marker(c))["digest"],
        "tools": [native(k).built() for k in KINDS],
    }


def checked(c, file=None):
    doc = fit.s.panel.STORE.load(file or marker(c), config(c))
    if any(head(c, a).read_bytes() != v for a, v in candidates(c).items()) or doc != {
        a: checksum(head(c, a)) for a in EDITS
    }:
        raise ValueError("Changed export")
    return doc


def prepare(c):
    if marker(c).exists():
        return checked(c)
    spec = config(c)
    for a, v in candidates(c).items():
        head(c, a).write_bytes(v)
    fit.s.panel.STORE.save(
        marker(c),
        spec,
        {a: checksum(head(c, a)) for a in EDITS},
        lambda p: checked(c, p),
    )


def build():
    from campaign import Work

    return Work(
        "operator-depth-build",
        native(TOOLS).BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        tuple(parent.native(k).BUILD for k in KINDS),
    )


def job(c):
    from campaign import Work

    return Work(
        "operator-depth-install-" + c,
        marker(c),
        ("python3", "-B", SCRIPT.name, c),
        (native(TOOLS).BUILD, parent.marker(c), fit.marker(c)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            for k in KINDS:
                native(k).build()
                native(k).built()
        else:
            prepare(sys.argv[1])
