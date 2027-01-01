"""Intervene on two final residual paths at the model's own verdict openings."""

import struct
import sys
from pathlib import Path

import dense_three_verdict_trace as trace
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
parent = trace.runner
f = trace.f
ROOT = trace.ROOT / "writes"
LOGIC, TOOLS = KINDS = parent.KINDS
backend = isolated(parent.backend)
backend.SCRIPT, backend.ROOT = SCRIPT, ROOT
native = backend.native
BASE, LETTER, COMPARE, BOTH, FLIP, FORCE, RESET = ORDER = (
    f.JOINT,
    "letters-off",
    "compare-off",
    "both-off",
    "flip",
    "force",
    "rollback",
)
EDITS = ORDER[1:-1]
CODES = dict(zip(EDITS, range(20, 25), strict=True))


def program(kind):
    src = parent.make(kind, False)
    for before, after in (
        (
            "(timing==10 || (timing>=13 && timing<=17))",
            "(timing==13 || (timing>=20 && timing<=24))",
        ),
        ("(timing==13 || timing==16) && j==2", "j==2"),
        ("if(timing>=13 && timing<=16) {", "if(timing>=13) {"),
        (
            "const bool read_new=timing==13 || timing==14 || timing==16;",
            "const bool read_new=true;",
        ),
        (
            "        return logits[token]+gain>logits[best] ? token : best;",
            """        if(timing==24 && initial && slot==2) return token;
        return logits[token]+gain>logits[best] ? token : best;""",
        ),
        (
            "        for (int i=0;i<width;++i) r[i]+=b.value*b.output[i];",
            """        check(!b.initial || b.slot!=-2,"Verdict site has no decision");
        const bool gate_write=b.initial && b.slot==2 && b.decision[24]>=0.7f;
        const int code=gate_write ? b.timing : 13;
        const auto original=r;
        for (int i=0;i<width;++i) r[i]+=b.value*b.output[i];""",
        ),
        (
            "            for(int i=0;i<width;++i) {\n                r[i]+=float(scale*(b.route[0]*b.pair[2][i]+b.route[1]*b.pair[3][i]));",
            """            if(code==21 || code==22) r=original;
            for(int i=0;i<width;++i) {
                const float out=float(scale*(b.route[0]*b.pair[2][i]+b.route[1]*b.pair[3][i]));
                if(code!=20 && code!=22) r[i]+=(code==23 ? -out : out);""",
        ),
    ):
        if src.count(before) != 1:
            raise ValueError("Changed verdict readout")
        src = src.replace(before, after)
    return src


backend.program = program


def marker(c):
    if c not in f.CUTS:
        raise ValueError("Unknown size")
    return ROOT / (c + ".json")


def head(c, a):
    if a not in ORDER:
        raise ValueError("Unknown edit")
    if a in (BASE, RESET):
        return f.head(c, BASE)
    return ROOT / (c + "-" + a + ".head")


def install(source):
    p = f.POLICY
    if len(source) != 924012 or struct.unpack_from("<i", source, p) != (13,):
        raise ValueError("Wrong deployment")
    return {
        a: source[:p] + struct.pack("<i", k) + source[p + 4 :] for a, k in CODES.items()
    }


def config(c):
    f.checked(c)
    return {
        "script": checksum(SCRIPT),
        "baseline": read(f.marker(c))["digest"],
        "trace": read(trace.marker(c))["digest"],
        "weights": checksum(head(c, BASE)),
        "executables": [native(k).built() for k in KINDS],
    }


def checked(c, file=None):
    doc = f.STORE.load(file or marker(c), config(c))
    rows = install(head(c, BASE).read_bytes())
    if any(head(c, a).read_bytes() != v for a, v in rows.items()) or doc != {
        a: checksum(head(c, a)) for a in EDITS
    }:
        raise ValueError("Changed intervention")
    return doc


def prepare(c):
    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    for a, v in install(head(c, BASE).read_bytes()).items():
        head(c, a).write_bytes(v)
    f.STORE.save(
        marker(c),
        cfg,
        {a: checksum(head(c, a)) for a in EDITS},
        lambda p: checked(c, p),
    )


def build():
    from campaign import Work

    return Work(
        "decision-write-build",
        native(TOOLS).BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        tuple(parent.native(k).BUILD for k in KINDS),
    )


def job(c):
    from campaign import Work

    return Work(
        "decision-write-install-" + c,
        marker(c),
        ("python3", "-B", SCRIPT.name, c),
        (native(TOOLS).BUILD, trace.marker(c)),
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
