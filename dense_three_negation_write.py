"""Export single, factored and sorted comparison rows into the native decoder."""

import struct
import sys
from pathlib import Path

import dense_three_contrast_write as parent
import dense_three_negation_fit as fit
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
BASE = fit.old.LABELS
BOTH = fit.FACTOR
POS, NEG = "positive", "negative"
EDITS = (*fit.METHODS, POS, NEG)
RESET = "rollback"
ORDER = (BASE, *EDITS, RESET)
CODES = dict(zip(EDITS, (38, 38, 38, 39, 39, 40, 41), strict=True))

DIRECTION = """
    std::array<float,1058> factors{};
    std::array<uint16_t,48> subset{};
    void direction() {
        auto u=condition();
        size_t n=timing==39 ? subset.size() : u.size();
        double value[2]={0,1};
        for(int b=0;b<(timing==36 ? 1 : 2);++b) {
            const float *w=factors.data()+b*(n+1);
            double z=w[n];
            for(size_t j=0;j<n;++j)
                z+=double(w[j])*u[timing==39 ? subset[j] : j];
            value[b]=z;
        }
        if(timing==40) value[1]=1;
        if(timing==41) value[1]=-1;
        decision[23]=float(value[0]*value[1]);
        check(std::isfinite(decision[23]),"Invalid factored coefficient");
    }
"""

READ = """
            if(timing==39) {
                f.read(reinterpret_cast<char*>(subset.data()),sizeof(subset));
                for(size_t j=0;j<subset.size();++j)
                    check(subset[j]<528 && (!j || subset[j]>subset[j-1]),"Invalid selection");
            }
            size_t n=timing==36 ? 529 : timing==39 ? 98 : 1058;
            f.read(reinterpret_cast<char*>(factors.data()),n*sizeof(float));
            for(float v:factors) check(std::isfinite(v),"Invalid factor");
"""


def program(kind):
    src = parent.program(kind)
    for x, y in (
        (
            "(timing==33 || timing==36 || timing==37)",
            "(timing==36 || (timing>=38 && timing<=41))",
        ),
        (parent.DIRECTION, DIRECTION),
        (
            """size_t n=timing==33 ? 29 : timing==37 ? 177 : 529;
            f.read(reinterpret_cast<char*>(rule.data()),n*sizeof(float));
            for(float v:rule) check(std::isfinite(v),"Invalid inequality projection");""",
            READ,
        ),
    ):
        if src.count(x) != 1:
            raise ValueError("Changed decoder")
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
        len(raw) != 870288
        or struct.unpack_from("<i", raw, p) != (36,)
        or set(rows) != set(fit.METHODS)
    ):
        raise ValueError("Changed label baseline")
    for a, v in rows.items():
        fit.decode(a, v)
    return {
        a: raw[:p]
        + struct.pack("<i", code)
        + raw[p + 4 : -2116]
        + rows[a if a in rows else BOTH]
        for a, code in CODES.items()
    }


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
    doc = fit.panel.STORE.load(file or marker(c), config(c))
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
    fit.panel.STORE.save(
        marker(c),
        spec,
        {a: checksum(head(c, a)) for a in EDITS},
        lambda p: checked(c, p),
    )


def build():
    from campaign import Work

    return Work(
        "polarity-build",
        native(TOOLS).BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        tuple(parent.native(k).BUILD for k in KINDS),
    )


def job(c):
    from campaign import Work

    return Work(
        "polarity-install-" + c,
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
