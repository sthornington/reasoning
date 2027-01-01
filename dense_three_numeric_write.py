"""Replace two 2,816-wide attention rows by projections at numeric boundaries."""

import math
import struct
import sys
from pathlib import Path

import dense_three_numeric_span as fit
import dense_three_verdict_write as parent
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
f = fit.f
ROOT = fit.ROOT / "deployed"
backend = isolated(parent.backend)
backend.ROOT, backend.SCRIPT = ROOT, SCRIPT
native = backend.native
LOGIC, TOOLS = KINDS = parent.KINDS
BASE = parent.BOTH
FREEZE, BOTH, CARD, VALUE, WRONG, ONLY, BEFORE, AFTER = EDITS = (
    "fixed",
    fit.FULL,
    "card",
    "value",
    fit.WRONG,
    fit.ONLY,
    fit.BEFORE,
    fit.AFTER,
)
RESET = "rollback"
ORDER = (BASE, *EDITS, RESET)
CODES = dict(zip(EDITS, range(25, 33), strict=True))
STRIDE = 4 * f.d.D

LOOKUP = """
    using SpanRow=std::array<float,60>;
    std::array<SpanRow,2> fields{};
    size_t pinned[2]={};
    bool replace_key(int j) const {
        return timing>=26 && ((j==0 && timing!=28) || (j==4 && timing!=27));
    }
    void pin() {
        const auto u=contacts();
        const size_t n=u.size();
        for(int b=0;b<2;++b) {
            size_t best=0;
            if(!replace_key(4*b)) {
                for(size_t j=1;j<n;++j) if(scores[j][4*b]>scores[best][4*b]) best=j;
            } else {
                const auto &w=fields[b];
                double high=0;
                for(size_t j=0;j<n;++j) {
                    Contact pool{};
                    for(size_t k=(j>22 ? j-22 : 0);k+1<j;++k)
                        for(size_t a=0;a<2;++a) {
                            float l=u[k][2*a],r=u[k+1][2*a+1];
                            pool[a]=std::max(pool[a],(l+r)*0.5f);
                            pool[a+2]=std::max(pool[a+2],std::min(l,r));
                        }
                    double z=0;
                    if(j>0) for(size_t i=0;i<28;++i)
                        z+=double(w[i])*cache[1][j-1][6*i+3];
                    if(j+3<n) for(size_t i=0;i<28;++i)
                        z+=double(w[28+i])*cache[1][j+3][6*i+3];
                    for(size_t d=0;d<4;++d) z+=double(w[56+d])*pool[d];
                    check(std::isfinite(z),"Nonfinite span score");
                    if(j==0 || z>high) {high=z;best=j;}
                }
            }
            pinned[b]=best;
        }
    }
"""


def program(kind):
    src = parent.program(kind)
    for old, new in (
        (
            "    void read_head(std::ifstream &f) {",
            LOOKUP + "\n    void read_head(std::ifstream &f) {",
        ),
        (
            "(timing==13 || (timing>=20 && timing<=24))",
            "(timing==22 || (timing>=25 && timing<=32))",
        ),
        ("if(j==2) keys[j].fill(0);", "if(j==2 || replace_key(j)) keys[j].fill(0);"),
        (
            "            if(K==25 && j<3",
            "            if(K==5 && (j==2 || replace_key(int(j)))) { result[j]=0; continue; }\n            if(K==25 && j<3",
        ),
        (
            "                slot=source();",
            "                slot=source();\n                if(timing>=25) pin();",
        ),
        (
            "    size_t pick(int j) const {",
            "    size_t pick(int j) const {\n        if(timing>=25 && (j==0 || j==4)) return pinned[j/4];",
        ),
        (
            "const int code=gate_write ? b.timing : 13;",
            "const int code=gate_write ? 22 : 13;",
        ),
        (
            '        check(f && f.peek()==EOF,"Incomplete projection");',
            """        for(int j=0;j<2;++j) if(replace_key(4*j)) {
            f.read(reinterpret_cast<char*>(fields[j].data()),sizeof(SpanRow));
            for(float v:fields[j]) check(std::isfinite(v),"Invalid span weights");
        }
        check(f && f.peek()==EOF,"Incomplete projection");""",
        ),
    ):
        if src.count(old) != 1:
            raise ValueError("Changed deployment source")
        src = src.replace(old, new)
    return src


backend.program = program


def marker(c):
    if c not in f.CUTS:
        raise ValueError("Unknown size")
    return ROOT / (c + ".json")


def head(c, a):
    if a not in ORDER:
        raise ValueError("Wrong treatment")
    if a in (BASE, RESET):
        return parent.head(c, BASE)
    return ROOT / (c + "-" + a + ".head")


def install(raw, rows):
    p = f.POLICY
    lo = p + 12
    if (
        len(raw) != 924012
        or struct.unpack_from("<i", raw, p) != (22,)
        or set(rows) != set(fit.ARMS)
        or any(
            len(v) != 480 or not all(map(math.isfinite, struct.unpack("<120f", v)))
            for v in rows.values()
        )
    ):
        raise ValueError("Wrong fit or starting file")
    heads = {}
    for a, code in CODES.items():
        use_card = a not in (FREEZE, VALUE)
        use_value = a not in (FREEZE, CARD)
        data = rows[fit.FULL if a in (CARD, VALUE, FREEZE) else a]
        weights = (data[:240] if use_card else b"") + (data[240:] if use_value else b"")
        heads[a] = (
            raw[:p]
            + struct.pack("<i", code)
            + raw[p + 4 : lo]
            + raw[lo + STRIDE * use_card : lo + STRIDE * (4 - use_value)]
            + raw[lo + 4 * STRIDE :]
            + weights
        )
    return heads


def candidates(c):
    return install(
        head(c, BASE).read_bytes(), {a: fit.path(c, a).read_bytes() for a in fit.ARMS}
    )


def config(c):
    parent.checked(c)
    fit.checked(c)
    return {
        "script": checksum(SCRIPT),
        "baseline": read(parent.marker(c))["digest"],
        "fit": read(fit.marker(c))["digest"],
        "source": checksum(head(c, BASE)),
        "executables": [native(k).built() for k in KINDS],
    }


def checked(c, file=None):
    doc = f.STORE.load(file or marker(c), config(c))
    if any(head(c, a).read_bytes() != v for a, v in candidates(c).items()) or doc != {
        a: checksum(head(c, a)) for a in EDITS
    }:
        raise ValueError("Changed deployed rows")
    return doc


def prepare(c):
    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    for a, v in candidates(c).items():
        head(c, a).write_bytes(v)
    f.STORE.save(
        marker(c),
        cfg,
        {a: checksum(head(c, a)) for a in EDITS},
        lambda path: checked(c, path),
    )


def build():
    from campaign import Work

    return Work(
        "decision-span-build",
        native(TOOLS).BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        tuple(parent.native(k).BUILD for k in KINDS),
    )


def job(c):
    from campaign import Work

    return Work(
        "decision-span-install-" + c,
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
