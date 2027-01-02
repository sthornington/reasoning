"""Physically change one intercept using training-only midpoint drift."""

import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import dense_three_exchange_repeat as repeat
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

s = repeat.screen
m = s.frozen
C = m.SMALL
BASE, RESET = m.BASE, m.RESET
PLUS, MINUS = EDITS = ("recenter", "opposite")
ORDER = (BASE, PLUS, MINUS, RESET)
SCRIPT = Path(__file__)
ROOT = s.ROOT / "offset"
READY = ROOT / "weights.json"


def head(c, a):
    if c != C or a not in ORDER:
        raise ValueError("Unregistered bias")
    return m.head(c, BASE) if a in (BASE, RESET) else ROOT / (a + ".head")


def edit(raw, bias):
    if len(raw) < 2116 or not math.isfinite(bias) or not bias:
        raise ValueError("Bad offset")
    start = struct.unpack_from("<f", raw, len(raw) - 4)[0]
    if not math.isfinite(start):
        raise ValueError("Invalid original intercept")
    variants = {
        a: raw[:-4] + struct.pack("<f", start + sign * bias)
        for a, sign in zip(EDITS, (1, -1), strict=True)
    }
    if len({raw, *variants.values()}) != 3:
        raise ValueError("No representable change")
    return variants


def config():
    return {
        "driver": checksum(SCRIPT),
        "fit": checksum(repeat.SCRIPT),
        "projection": checksum(head(C, BASE)),
        "training": read(s.READY)["digest"],
        "capture": checksum(s.SCRIPT),
        "native": m.old.fit.native(m.old.fit.LOGIC).built(),
    }


def weights():
    return edit(head(C, BASE).read_bytes(), repeat.offset(s.checked(), s.LABEL))


def checked(c=C, file=READY):
    if c != C:
        raise ValueError("Unexpected cut")
    doc = s.STORE.load(file, config())
    for a, raw in weights().items():
        if raw != head(c, a).read_bytes() or checksum(head(c, a)) != doc[a]:
            raise ValueError("Mismatch in physical intercept")
    return doc


def install():
    m.checked(C)
    if READY.exists():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    spec = config()
    for a, raw in weights().items():
        head(C, a).write_bytes(raw)
    s.STORE.save(
        READY, spec, {a: checksum(head(C, a)) for a in EDITS}, lambda p: checked(C, p)
    )
    print(
        "Verified opposite intercepts at equal bytes",
        head(C, BASE).stat().st_size,
        flush=True,
    )


local = isolated(m)
local.SCRIPT, local.ROOT, local.ORDER, local.EDITS = (
    SCRIPT,
    ROOT / "replies",
    ORDER,
    EDITS,
)
local.model = SimpleNamespace(
    BASE=BASE,
    RESET=RESET,
    ORDER=ORDER,
    EDITS=EDITS,
    head=head,
    marker=lambda c: READY,
    checked=checked,
)
local.checked = checked


def results(p, a):
    z = local.study(p).stage(C)
    checked()
    original = m.study(p).stage(C).checked(p, BASE)
    raw, signals, seconds, rss = z.checked(p, a)
    if (
        len(raw) != m.fresh.N
        or signals != original[1]
        or (a in (BASE, RESET) and raw != original[0])
    ):
        raise ValueError("Changed upstream signals or failed restoration")
    return raw, seconds, rss


def marker(p, a):
    return local.study(p).stage(C).marker(p, a)


def job():
    from campaign import Work

    return Work(
        "ffn-offset-write",
        READY,
        ("python3", "-B", "-u", SCRIPT.name, "install"),
        (s.READY, repeat.READY, m.old.fit.marker(m.SOURCE)),
    )


def jobs():
    from campaign import Work

    for idx, a in enumerate(ORDER):
        for p in (m.OLD, m.NEW):
            deps = [READY, m.study(p).stage(C).marker(p, BASE)]
            if idx:
                deps.append(marker(p, ORDER[idx - 1]))
            driver = next(m.jobs(p, C)).command[:-4]
            yield Work(
                "ffn-offset-" + p + "-" + a,
                marker(p, a),
                (*driver, SCRIPT.name, p, a),
                tuple(deps),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["install"]:
            install()
        else:
            p, a = sys.argv[1:]
            local.study(p).run(C, a)
            results(p, a)
