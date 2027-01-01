"""Install pooled evidence and local cues in the native prompt reader."""

import math
import struct
from pathlib import Path

import dense_three_subject_local as local
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
p, s, f = local.p, local.s, local.f
parent = f.cap.runner
ROOT = local.ROOT / "native"
backend = isolated(parent.backend)
backend.ROOT, backend.SCRIPT = ROOT, SCRIPT
native = backend.native
LOGIC, TOOLS = parent.KINDS
BASE, BEFORE, CURRENT, ONLY, SUBJECT, OTHER, RESET = ORDER = (
    "joint",
    "before",
    "current",
    "local",
    "subject",
    "other",
    "rollback",
)
EDITS = ORDER[1:-1]

SELECTOR = """
    std::array<float,32> cue{};
    size_t lookup() const {
        auto u=contacts();
        size_t best=0;
        double high=0;
        for(size_t j=0;j<u.size();++j) {
            Contact pooled{};
            for(size_t k=(j>16 ? j-16 : 0);k+1<j;++k)
                for(size_t b=0;b<2;++b) {
                    float l=u[k][2*b],r=u[k+1][2*b+1];
                    pooled[b]=std::max(pooled[b],(l+r)*0.5f);
                    pooled[b+2]=std::max(pooled[b+2],std::min(l,r));
                }
            double score=0;
            if(timing==19 || j>0) {
                const auto &x=cache[1][timing==19 ? j : j-1];
                for(size_t i=0;i<28;++i) score+=double(cue[i])*x[6*i+3];
            }
            for(size_t b=0;b<4;++b) score+=double(cue[28+b])*pooled[b];
            check(std::isfinite(score),"Invalid date score");
            if(j==0 || score>high) {best=j; high=score;}
        }
        return best;
    }
"""


def program(kind):
    src = parent.make(kind, False)
    for before, after in [
        ("    size_t locate() const {", SELECTOR + "\n    size_t locate() const {"),
        (
            "(timing==10 || (timing>=13 && timing<=17))",
            "(timing==13 || timing==18 || timing==19)",
        ),
        ("(timing==13 || timing==16) && j==2", "j==2"),
        (
            "const bool read_new=timing==13 || timing==14 || timing==16;",
            "const bool read_new=true;",
        ),
        (
            "selected=(timing==10 || timing==17) ? pick(2) : locate();",
            "selected=timing==13 ? locate() : lookup();",
        ),
        (
            '        check(f && f.peek()==EOF,"Incomplete projection");',
            """        if(timing>=18) {
            f.read(reinterpret_cast<char*>(cue.data()),sizeof(cue));
            for(float v:cue) check(std::isfinite(v),"Bad date weights");
        }
        check(f && f.peek()==EOF,"Incomplete projection");""",
        ),
    ]:
        if src.count(before) != 1:
            raise ValueError("Changed native source")
        src = src.replace(before, after)
    return src


backend.program = program


def marker(c):
    if c not in f.CUTS:
        raise ValueError("Unknown size")
    return ROOT / (c + ".json")


def head(c, a):
    if a not in ORDER:
        raise ValueError("Unknown condition")
    if a in (BASE, RESET):
        return f.head(c, f.JOINT)
    return ROOT / (c + "-" + a + ".head")


def install(source, rows):
    if (
        len(source) != 924012
        or struct.unpack_from("<i", source, f.POLICY) != (13,)
        or set(rows) != set(EDITS)
    ):
        raise ValueError("Wrong source")
    out = {}
    for a, v in rows.items():
        if len(v) != 128 or not all(map(math.isfinite, struct.unpack("<32f", v))):
            raise ValueError("Invalid cue weights")
        out[a] = (
            source[: f.POLICY]
            + struct.pack("<i", 19 if a == CURRENT else 18)
            + source[f.POLICY + 4 : -256]
            + v
        )
    if len(set(out.values())) != len(EDITS):
        raise ValueError("Repeated deployment")
    return out


def config(c):
    f.checked(c)
    local.checked(c)
    return {
        "script": checksum(SCRIPT),
        "baseline": read(f.marker(c))["digest"],
        "fit": read(local.marker(c))["digest"],
        "weights": checksum(head(c, BASE)),
        "executables": [native(k).built() for k in parent.KINDS],
    }


def candidates(c):
    return install(
        head(c, BASE).read_bytes(),
        {
            a: local.path(
                c,
                local.CURRENT if a == CURRENT else local.BEFORE,
                p.JOINT if a in (BEFORE, CURRENT) else a,
            ).read_bytes()
            for a in EDITS
        },
    )


def checked(c, file=None):
    doc = f.STORE.load(file or marker(c), config(c))
    expected = candidates(c)
    if any(v != head(c, a).read_bytes() for a, v in expected.items()) or doc != {
        a: checksum(head(c, a)) for a in EDITS
    }:
        raise ValueError("Changed physical file")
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
        "subject-map-apply-build",
        native(TOOLS).BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        tuple(parent.native(k).BUILD for k in parent.KINDS),
    )


def job(c):
    from campaign import Work

    return Work(
        "subject-map-install-" + c,
        marker(c),
        ("python3", "-B", SCRIPT.name, c),
        (native(TOOLS).BUILD, local.marker(c)),
    )


if __name__ == "__main__":
    import sys

    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            for k in parent.KINDS:
                native(k).build()
                native(k).built()
        else:
            prepare(sys.argv[1])
