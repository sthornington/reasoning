"""Learn a replacement 16-by-4 date locator using disjoint receipt pairs."""

import math
import struct
from functools import cache
from pathlib import Path

import dense_three_receipt_capture as cap
import dense_three_subject_fit as solver
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = cap.ROOT / "fit"
READY = ROOT / "learned.json"
C, h = cap.C, cap.h
BASE, PAIRED, ORDINARY, RECEIPT, FOIL, RESET = ORDER = (
    "before",
    "paired",
    "plain",
    "receipt",
    "foil",
    "restore",
)
EDITS = ORDER[1:-1]
# 64 relation coefficients, two 60-float field readers and one 529-float factor.
START = 870288 - 4 * (64 + 120 + 529)
STOP = START + 256


def head(c, a):
    if c != C or a not in ORDER:
        raise ValueError("Unknown subject locator")
    return h.HEAD if a in (BASE, RESET) else ROOT / (a + ".head")


def config():
    return {
        "script": checksum(SCRIPT),
        "solver": checksum(solver.SCRIPT),
        "capture": checksum(cap.SCRIPT),
        "inputs": read(cap.READY)["digest"],
        "source": checksum(h.HEAD),
        "ridge": solver.RIDGE,
        "relation": checksum(solver.head(h.s.BIG, solver.JOINT)),
    }


def replace(raw, block):
    if (
        len(raw) != 870288
        or len(block) != 256
        or any(not math.isfinite(x) for (x,) in struct.iter_unpack("<f", block))
    ):
        raise ValueError("Changed locator shape")
    return raw[:START] + block + raw[STOP:]


def scores(guess, truth, place, history):
    import numpy as np

    correct = guess == truth
    if len(guess) != 216 or not all(v.shape == (216,) for v in (truth, place, history)):
        raise ValueError("Expected 108 unseen pairs")
    if not np.array_equal(history, np.arange(216) % 2) or not np.array_equal(
        place[::2], place[1::2]
    ):
        raise ValueError("Unmatched controls")
    return [
        int(correct[::2].sum()),
        int(correct[1::2].sum()),
        int((correct[::2] & correct[1::2]).sum()),
        *(int(correct[(place == k) & (history == 1)].sum()) for k in range(3)),
    ]


def compute():
    import numpy as np

    rows = cap.checked()
    raw = h.HEAD.read_bytes()
    if raw[START:STOP] != solver.head(h.s.BIG, solver.JOINT).read_bytes()[-256:]:
        raise ValueError("Baseline is not the original 515 MB relation")
    lens = np.array([r[0] for r in rows])
    old = np.array([r[2] for r in rows])
    x = np.zeros((cap.N, max(lens), 4), dtype=float)
    for j, (n, _, _, block, _) in enumerate(rows):
        x[j, :n] = np.frombuffer(block, dtype="<f4").reshape(n, 4)
    y = np.array([r[4] for r in rows])
    weights = {BASE: np.frombuffer(raw[START:STOP], dtype="<f4")}
    for a, start, stride in ((PAIRED, 0, 1), (ORDINARY, 0, 2), (RECEIPT, 1, 2)):
        take = slice(start, cap.TRAIN, stride)
        learned = solver.learn(x[take], lens[take], y[take])
        weights[a] = learned[solver.JOINT]
        if a == PAIRED:
            weights[FOIL] = learned[solver.OTHER]
    features = solver.windows(x)
    invalid = np.arange(x.shape[1])[None, :] >= lens[:, None]
    labels = cap.cases()[cap.TRAIN :]
    place = np.array([q[3] for q in labels])
    history = np.array([int(q[2]) for q in labels])
    out = {}
    # Independently reproduce the physical reader's sequential running scores.
    for a, w in weights.items():
        z = np.zeros(invalid.shape)
        for i, c in enumerate(w):
            z += float(c) * features[:, :, i]
        z[invalid] = -np.inf
        guess = z.argmax(axis=1)
        if a == BASE and not np.array_equal(guess, old):
            raise ValueError("Offline locator disagrees with the deployed one")
        out[a] = scores(guess[cap.TRAIN :], y[cap.TRAIN :, 0], place, history)
    return {a: replace(raw, weights[a].astype("<f4").tobytes()) for a in EDITS}, out


@cache
def checked(c=C, file=None):
    if c != C:
        raise ValueError("Wrong backbone")
    doc = cap.STORE.load(file or READY, config())
    if (
        set(doc["held"]) != set(ORDER[:-1])
        or doc["files"] != {a: checksum(head(c, a)) for a in EDITS}
        or len(set(doc["files"].values()) | {checksum(h.HEAD)}) != len(EDITS) + 1
    ):
        raise ValueError("Missing locator comparison")
    original = h.HEAD.read_bytes()
    for a in EDITS:
        raw = head(C, a).read_bytes()
        if raw != replace(original, raw[START:STOP]):
            raise ValueError("Changed weights outside the 64-coefficient map")
    for left, right, joint, *by_pos in doc["held"].values():
        if not (
            len(by_pos) == 3
            and sum(by_pos) == right
            and all(0 <= v <= 36 for v in by_pos)
            and max(0, left + right - 108)
            <= joint
            <= min(left, right)
            <= max(left, right)
            <= 108
        ):
            raise ValueError("Unpaired validation counts")
    return doc


def run():
    if READY.exists():
        return checked()
    cfg = config()
    weights, held = compute()
    ROOT.mkdir(exist_ok=True, parents=True)
    for a in EDITS:
        head(C, a).write_bytes(weights[a])
    cap.STORE.save(
        READY,
        cfg,
        {"files": {a: checksum(head(C, a)) for a in EDITS}, "held": held},
        lambda p: checked(C, p),
    )
    print("Verified 64-coefficient replacement", held, flush=True)


def job():
    from campaign import Work

    return Work(
        "catalog-contact-fit",
        READY,
        (
            "flock",
            ".local/coupled-rows.lock",
            "./run-block-cut",
            "--catalog-contact-fit",
        ),
        (cap.READY, h.fit.READY, solver.marker(h.s.BIG)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
