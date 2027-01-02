"""Install matched teacher or label projections at a fixed local activation."""

import math
import struct
import sys
from pathlib import Path

import dense_three_contrast_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
parent = fit.cap.f
f = parent.f
ROOT = fit.ROOT / "installed"
backend = isolated(parent.backend)
backend.ROOT, backend.SCRIPT = ROOT, SCRIPT
native = backend.native
LOGIC, TOOLS = KINDS = parent.KINDS
BASE = parent.BOTH
BOTH = fit.INTENT
EDITS = fit.METHODS
RESET = "rollback"
ORDER = (BASE, *EDITS, RESET)

DIRECTION = """
    std::array<float,529> rule{};
    void direction() {
        double z=0;
        if(timing==33) {
            size_t pos=pick(3);
            z=rule[28];
            if(pos>=2) for(size_t i=0;i<28;++i) z+=double(rule[i])*cache[1][pos-2][6*i+3];
        } else {
            auto u=condition();
            const size_t n=timing==37 ? 176 : u.size();
            z=rule[n];
            for(size_t i=0;i<n;++i) z+=double(rule[i])*u[i];
        }
        check(std::isfinite(z),"Invalid direction projection");
        decision[23]=float(z);
    }
"""


def program(kind):
    src = parent.program(kind)
    for a, b in [
        (
            "(timing==26 || (timing>=33 && timing<=35))",
            "(timing==33 || timing==36 || timing==37)",
        ),
        (parent.LOCAL, fit.cap.FEATURES + DIRECTION),
        (
            "f.read(reinterpret_cast<char*>(rule.data()),sizeof(rule));",
            """size_t n=timing==33 ? 29 : timing==37 ? 177 : 529;
            f.read(reinterpret_cast<char*>(rule.data()),n*sizeof(float));""",
        ),
    ]:
        if src.count(a) != 1:
            raise ValueError("Changed direction interface")
        src = src.replace(a, b)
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
        len(raw) != 868288
        or struct.unpack_from("<i", raw, p) != (33,)
        or set(rows) != set(EDITS)
    ):
        raise ValueError("Wrong base file")
    result = {}
    for a, v in rows.items():
        dim = fit.dimensions(a)
        if len(v) != dim * 4 or not all(
            map(math.isfinite, struct.unpack("<" + str(dim) + "f", v))
        ):
            raise ValueError("Invalid direction file")
        result[a] = (
            raw[:p]
            + struct.pack("<i", 37 if a == fit.WORD else 36)
            + raw[p + 4 : -116]
            + v
        )
    return result


def candidates(c):
    return install(
        head(c, BASE).read_bytes(),
        {a: fit.path(c, a).read_bytes() for a in EDITS},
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
        "condition-rule-build",
        native(TOOLS).BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        tuple(parent.native(k).BUILD for k in KINDS),
    )


def job(c):
    from campaign import Work

    return Work(
        "condition-rule-install-" + c,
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
