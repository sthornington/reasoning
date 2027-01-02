"""One-float comparison interventions and exact replay using two recorded branches."""

import math
import struct
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_unit_drift as drift
import dense_three_unit_trial as parent
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
f = parent.fit
ROOT = parent.ROOT / "bias"
FIT, READY = ROOT / "heads.json", ROOT / "verification.json"
BASE, DOWN, UP, RESET = ORDER = ("joint", "lower", "raise", "restore")
OFFSETS = {DOWN: -1.0, UP: 1.0}
C = parent.C


def head(c, a):
    if c != C or a not in ORDER:
        raise ValueError("Unregistered offset")
    return f.head(c, f.JOINT) if a in (BASE, RESET) else ROOT / (a + ".head")


def shift(raw, amount):
    if len(raw) != f.SIZE or amount not in (-1, 1):
        raise ValueError("Unexpected bias edit")
    value = struct.unpack("<f", raw[-4:])[0] + amount
    if not math.isfinite(value):
        raise ValueError("Invalid bias")
    return raw[:-4] + struct.pack("<f", value)


def config():
    return {
        "script": checksum(SCRIPT),
        "parent": checksum(parent.SCRIPT),
        "readout": checksum(Path(drift.__file__)),
        "file": checksum(head(C, BASE)),
        "comparisons": read(parent.READY)["digest"],
        "deltas": OFFSETS,
    }


def checked(file=None):
    f.checked()
    doc = f.cap.STORE.load(file or FIT, config())
    raw = head(C, BASE).read_bytes()
    if (
        doc != {a: checksum(head(C, a)) for a in OFFSETS}
        or len(set(doc.values()) | {checksum(head(C, BASE))}) != 3
        or any(head(C, a).read_bytes() != shift(raw, k) for a, k in OFFSETS.items())
    ):
        raise ValueError("Unplanned change outside final bias")
    return doc


def write():
    if FIT.is_file():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    for a, k in OFFSETS.items():
        head(C, a).write_bytes(shift(head(C, BASE).read_bytes(), k))
    f.cap.STORE.save(FIT, cfg, {a: checksum(head(C, a)) for a in OFFSETS}, checked)


trial = isolated(parent)
trial.SCRIPT, trial.ROOT, trial.READY, trial.ORDER = SCRIPT, ROOT, READY, ORDER
trial.fit = SimpleNamespace(
    READY=FIT, checked=checked, head=head, BASE=BASE, RESET=RESET
)
original = trial.held


def mix(positive, negative, select):
    return [
        p if flag else n for p, n, flag in zip(positive, negative, select, strict=True)
    ]


def branches(values, first, second):
    if any(not math.isfinite(v) or abs(v) < 1e-5 for v in values):
        raise ValueError("Ambiguous original direction")
    flags = [v > 0 for v in values]
    return mix(first, second, flags), mix(second, first, flags)


@cache
def held(file=None):
    blocks = original(file)
    base = parent.held()
    if blocks[BASE][0] != base[f.JOINT][0]:
        raise ValueError("Joint model changed")
    values = drift.paired()[f.JOINT]
    pos, neg = branches(values, base[f.JOINT][0], base[f.REVERSE][0])
    original_bias = struct.unpack("<f", head(C, BASE).read_bytes()[-4:])[0]
    for a in OFFSETS:
        delta = struct.unpack("<f", head(C, a).read_bytes()[-4:])[0] - original_bias
        if min(abs(v + delta) for v in values) < 1e-5:
            raise ValueError("Unstable threshold")
        expected = mix(pos, neg, [v + delta > 0 for v in values])
        if expected != blocks[a][0]:
            raise ValueError("A shifted reply left the predicted branch")
    return blocks


trial.held = held


def job():
    j = trial.held_job()
    return replace(
        j,
        key="comparison-unit-bias",
        requires=(*j.requires[0:1], parent.READY, f.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] != ["held"]:
            raise ValueError("Expected held trial")
        write()
        trial.run()
