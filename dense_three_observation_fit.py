"""Intervene only on the 60 measurement-location weights in the sorted file."""

import math
import struct
from functools import cache
from pathlib import Path

import dense_three_mobile_fit as parent
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = parent.ROOT / "observation"
READY = ROOT / "arms.json"
C, cap = parent.C, parent.cap
train = parent.previous.cap
HEAD = parent.head(C, parent.SORTED)
START = parent.previous.TAIL - 240
STOP = START + 240
BASE, ZERO, INVERT, RETRAIN, RESET = ORDER = (
    "sorted",
    "zero",
    "invert",
    "refit",
    "restore",
)
EDITS = ORDER[1:-1]


def head(c, a):
    if c != C or a not in ORDER:
        raise ValueError("Unknown record edit")
    return HEAD if a in (BASE, RESET) else ROOT / (a + ".head")


def config():
    return {
        "script": checksum(SCRIPT),
        "parent": checksum(parent.SCRIPT),
        "source": checksum(HEAD),
        "fit": read(parent.READY)["digest"],
        "training": read(train.READY)["digest"],
        "features": checksum(train.SCRIPT),
        "solver": checksum(parent.previous.SCRIPT),
    }


def install(raw, a, local=None):
    if (
        len(raw) != 868660
        or struct.unpack_from("<i", raw, parent.previous.POLICY) != (45,)
        or a not in EDITS
        or (local is not None) != (a == RETRAIN)
    ):
        raise ValueError("Incorrect export layout")
    old = struct.unpack_from("<60f", raw, START)
    contact = tuple(-x for x in old[56:]) if a == INVERT else (0.0,) * 4
    w = (old[:56] if local is None else tuple(local)) + contact
    if len(w) != 60 or not all(map(math.isfinite, w)):
        raise ValueError("Malformed observation weight")
    return raw[:START] + struct.pack("<60f", *w) + raw[STOP:]


def features(x):
    import numpy as np

    if x.ndim != 3 or x.shape[2] != 176 or x.shape[1] < 4 or not np.isfinite(x).all():
        raise ValueError("Invalid input sketch")
    v = x[:, :, 3:171:6]
    a = np.pad(v[:, :-1], ((0, 0), (1, 0), (0, 0)))
    b = np.pad(v[:, 3:], ((0, 0), (0, 3), (0, 0)))
    return np.concatenate((a, b), axis=2)


def learn():
    import numpy as np

    rows = train.checked()
    lengths = np.asarray([r[0] for r in rows])
    targets = np.asarray([r[6][1] for r in rows])
    x = np.zeros((len(rows), max(lengths), 176), dtype=np.float32)
    for i, r in enumerate(rows):
        x[i, : r[0]] = np.frombuffer(r[-1], dtype="<f4").reshape(r[0], 180)[:, 4:]
    states = features(x)
    valid = np.arange(states.shape[1])[None, :] < lengths[:, None]
    offset = np.where(valid, 0.0, -np.inf)
    old = np.frombuffer(HEAD.read_bytes(), dtype="<f4", count=56, offset=START)
    n = train.TRAIN
    if (
        states.shape[2] != 56
        or len(rows) != n + train.panel.TEST
        or not np.all(valid[np.arange(len(rows)), targets])
    ):
        raise ValueError("Record position missing")
    model = isolated(parent.previous)
    model.D = 56
    new = model.location(states[:n], offset[:n], targets[:n]).astype("<f4")
    scores = {}
    for a, positions in (
        (BASE, np.asarray([r[2] for r in rows])),
        (ZERO, (offset + states @ old.astype(float)).argmax(1)),
        (RETRAIN, (offset + states @ new.astype(float)).argmax(1)),
    ):
        good = positions == targets
        scores[a] = [int(good[:n].sum()), int(good[n:].sum())]
    return new, scores


@cache
def checked(c=C, file=None):
    if c != C:
        raise ValueError("Unknown body")
    parent.checked()
    d = cap.STORE.load(file or READY, config())
    raw = HEAD.read_bytes()
    files = {a: checksum(head(c, a)) for a in EDITS}
    if (
        files != d["files"]
        or len(set(files.values()) | {checksum(HEAD)}) != len(EDITS) + 1
        or set(d["scores"]) != {BASE, ZERO, RETRAIN}
        or any(
            not 0 <= a <= train.TRAIN or not 0 <= b <= train.panel.TEST
            for a, b in d["scores"].values()
        )
    ):
        raise ValueError("Missing intervention")
    for a in EDITS:
        out = head(c, a).read_bytes()
        local = struct.unpack_from("<56f", out, START) if a == RETRAIN else None
        if out != install(raw, a, local):
            raise ValueError("Changed weight outside observation reader")
    return d


def run():
    if READY.exists():
        return checked()
    spec = config()
    local, scores = learn()
    ROOT.mkdir(exist_ok=True, parents=True)
    raw = HEAD.read_bytes()
    for a in EDITS:
        head(C, a).write_bytes(install(raw, a, local if a == RETRAIN else None))
    doc = {"scores": scores, "files": {a: checksum(head(C, a)) for a in EDITS}}
    cap.STORE.save(READY, spec, doc, lambda file: checked(C, file))
    print("Verified observation fit", scores, flush=True)


def job():
    from campaign import Work

    return Work(
        "observation-weight-fit",
        READY,
        ("flock", ".local/coupled-rows.lock", "./run-block-cut", "--observation-fit"),
        (parent.READY, train.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
