"""Replace the final comparison direction with a local activation projection."""

import math
import struct
import sys
from pathlib import Path

import dense_three_local_rule as fit
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
f = fit.f.f
parent = fit.f
ROOT = fit.ROOT / "deployed"
backend = isolated(parent.backend)
backend.ROOT, backend.SCRIPT = ROOT, SCRIPT
native = backend.native
LOGIC, TOOLS = KINDS = parent.KINDS
BASE = parent.BOTH
BOTH, SPACE, DIGIT, SHIFT, NEG = EDITS = (
    fit.WORD,
    fit.SPACE,
    fit.DIGIT,
    "shift",
    "negate",
)
RESET = "rollback"
ORDER = (BASE, *EDITS, RESET)
CODES = {BOTH: 33, SPACE: 34, DIGIT: 35, SHIFT: 34, NEG: 33}
D = 8448
START = f.POLICY + 12 + 4 * parent.STRIDE + 4 * D * 20

LOCAL = """
    std::array<float,29> rule{};
    void direction() {
        const size_t pos=pick(3);
        size_t lag=35-timing;
        double z=rule[28];
        if(pos>=lag) {
            const auto &x=cache[1][pos-lag];
            for(size_t i=0;i<28;++i) z+=double(rule[i])*x[6*i+3];
        }
        check(std::isfinite(z),"Invalid rule score");
        decision[23]=float(z);
    }
"""


def program(kind):
    src = parent.program(kind)
    for old, new in (
        (
            "(timing==22 || (timing>=25 && timing<=32))",
            "(timing==26 || (timing>=33 && timing<=35))",
        ),
        (
            "    void read_head(std::ifstream &f) {",
            LOCAL + "\n    void read_head(std::ifstream &f) {",
        ),
        (
            "if((timing==7 || timing>=10) && j<3) queries[j].fill(0);",
            "if(j<3 || (timing>=33 && j==23)) queries[j].fill(0);",
        ),
        (
            "if(K==25 && j<3 && (!initial || timing==7 || timing>=10)) {",
            "if(K==25 && (j<3 || (timing>=33 && j==23))) {",
        ),
        (
            "                if(timing>=25) pin();",
            "                if(timing>=25) pin();\n                if(timing>=33) direction();",
        ),
        (
            '        check(f && f.peek()==EOF,"Incomplete projection");',
            """        if(timing>=33) {
            f.read(reinterpret_cast<char*>(rule.data()),sizeof(rule));
            for(float v:rule) check(std::isfinite(v),"Invalid inequality projection");
        }
        check(f && f.peek()==EOF,"Incomplete projection");""",
        ),
    ):
        if src.count(old) != 1:
            raise ValueError("Changed comparison source")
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
    if (
        len(raw) != 901964
        or struct.unpack_from("<i", raw, p) != (26,)
        or set(rows) != set(fit.OFFSETS)
        or any(
            len(v) != 116 or not all(map(math.isfinite, struct.unpack("<29f", v)))
            for v in rows.values()
        )
    ):
        raise ValueError("Changed rule weights")
    rows = {
        **rows,
        SHIFT: rows[BOTH],
        NEG: struct.pack("<29f", *(-v for v in struct.unpack("<29f", rows[BOTH]))),
    }
    out = {
        a: raw[:p]
        + struct.pack("<i", k)
        + raw[p + 4 : START]
        + raw[START + 4 * D :]
        + rows[a]
        for a, k in CODES.items()
    }
    if len(set(out.values())) != len(EDITS):
        raise ValueError("Duplicate direction")
    return out


def candidates(c):
    return install(
        head(c, BASE).read_bytes(),
        {a: fit.path(c, a).read_bytes() for a in fit.OFFSETS},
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
        "decision-rule-build",
        native(TOOLS).BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        tuple(parent.native(k).BUILD for k in KINDS),
    )


def job(c):
    from campaign import Work

    return Work(
        "decision-rule-install-" + c,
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
