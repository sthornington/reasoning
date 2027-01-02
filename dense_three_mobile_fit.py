"""Distill a signed lexical cue and an independent negation cue from matched histories."""

import math
import struct
from functools import cache
from pathlib import Path

import dense_three_mobile_capture as cap
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = cap.ROOT / "fit"
READY = ROOT / "fit.json"
C, panel, previous = cap.C, cap.panel, cap.fit
solver = previous.solver
BASE, FIXED, LATE, EARLY, LABEL, CLAMP, SWAP, SORTED, RANDOM, RESET = ORDER = (
    "joint",
    "window",
    "late",
    "early",
    "label",
    "clamp",
    "swap",
    "sorted",
    "random",
    "restore",
)
EDITS = ORDER[1:-1]
CODES = dict(zip(EDITS, (36, 42, 43, 43, 44, 42, 45, 45), strict=True))
SMALL = (SORTED, RANDOM)
SEED = 71823
# Training annotations only. No token ids are passed to the exported projections.
TOKEN = {
    "least": 4403,
    "less": 4289,
    "greater": 7607,
    "higher": 4853,
    "under": 2425,
    "over": 2136,
    "most": 2725,
    "above": 4455,
    "below": 5956,
    "not": 1605,
    "no": 1836,
}


def head(c, a):
    if c != C or a not in ORDER:
        raise ValueError("Invalid readout")
    return cap.HEAD if a in (BASE, RESET) else ROOT / (a + ".head")


def config():
    return {
        "source": checksum(SCRIPT),
        "window": checksum(cap.SCRIPT),
        "training": checksum(solver.SCRIPT),
        "baseline": checksum(cap.HEAD),
        "values": read(cap.READY)["digest"],
        "teachers": [read(t.SOFT)["digest"] for t in (solver.teacher, panel.source)],
        "seed": SEED,
    }


def cue(q, i):
    if i < solver.panel.N:
        phrase = solver.panel.TRAIN[q["word"]][q["side"]]
    else:
        table = (
            panel.source.OTHERS[q["subject"] % 3]
            if q["alternative"]
            else panel.source.FAMILIAR
        )
        phrase = table[q["side"]]
    words = phrase.split()
    roots = [k for k, w in enumerate(words) if w in TOKEN and w not in ("no", "not")]
    if len(roots) != 1 or not q["user"].splitlines()[0].endswith(
        " "
        + phrase
        + " "
        + ("magnitude " if i >= solver.panel.N and q["unit"] else "")
        + q["user"].splitlines()[0].split()[-1]
    ):
        raise ValueError("Changed training phrase")
    return TOKEN[words[roots[0]]], (
        TOKEN[words[0]] if words[0] in ("no", "not") else None
    )


def annotations(seqs, qs, indices):
    rows = []
    for i, (seq, q, pos) in enumerate(zip(seqs, qs, indices, strict=True)):
        root, neg = cue(q, i)
        chunk = seq[pos - 5 : pos][::-1]
        if (
            pos < 5
            or chunk.count(root) != 1
            or (neg is not None and chunk.count(neg) != 1)
        ):
            raise ValueError("Unaligned training span")
        rows.append((chunk.index(root), chunk.index(neg) if neg is not None else -1))
    return rows


def axes(positions, signed):
    import numpy as np

    a = np.zeros((len(positions), 5, 2))
    for i, ((x, y), v) in enumerate(zip(positions, signed, strict=True)):
        if not (0 <= x < 5 and -1 <= y < 5 and x != y and math.isfinite(v)):
            raise ValueError("Ill-formed training mark")
        a[i, x, 0] = -v if y >= 0 else v
        if y >= 0:
            a[i, y, 1] = 1
    return a


def regress(x, y):
    import numpy as np

    rows = x.reshape(-1, x.shape[-1])
    return np.stack([solver.solve(rows, t) for t in y.reshape(-1, 2).T])


def select(x, y, k=48):
    # At each step choose the feature with the largest conditional ridge gain
    # for the two tasks, accounting for correlation with earlier choices.
    import numpy as np

    z = x.reshape(-1, x.shape[-1]).astype(float)
    t = y.reshape(-1, 2)
    if (
        not 0 < k <= z.shape[1]
        or len(z) != len(t)
        or not np.isfinite(z).all()
        or not np.isfinite(t).all()
    ):
        raise ValueError("Invalid selection")
    z = (z - z.mean(0)) / np.maximum(z.std(0), 0.001)
    t = (t - t.mean(0)) / np.maximum(t.std(0), 0.001)
    cov = z.T @ z / len(z) + solver.RIDGE * np.eye(z.shape[1])
    cross = z.T @ t / len(z)
    chosen = []
    for _ in range(k):
        gain = (cross**2).sum(1) / np.maximum(cov.diagonal(), 1e-12)
        gain[chosen] = -1
        i = int(gain.argmax())
        if cov[i, i] <= 0:
            raise ValueError("Singular selection")
        scale = cov[:, i] / cov[i, i]
        cross -= np.outer(scale, cross[i])
        cov -= np.outer(scale, cov[i])
        chosen.append(i)
    return np.array(sorted(chosen))


def encode(a, w, indices=None):
    import numpy as np

    n = 48 if a in SMALL else 176
    if (
        a not in EDITS
        or not np.isfinite(w).all()
        or w.shape != ((529,) if a == FIXED else (2, n + 1))
    ):
        raise ValueError("Bad dimensions")
    if a in SMALL:
        if (
            indices is None
            or len(indices) != 48
            or not all(0 <= i < 176 for i in indices)
            or len(set(indices)) != 48
            or list(indices) != sorted(indices)
        ):
            raise ValueError("Invalid coordinates")
        prefix = struct.pack("<48H", *indices)
    elif indices is not None:
        raise ValueError("Unexpected subset")
    else:
        prefix = b""
    return prefix + w.astype("<f4").tobytes()


def install(raw, a, tail):
    p = previous.POLICY
    if (
        len(raw) != previous.SIZE
        or a not in CODES
        or struct.unpack_from("<i", raw, p) != (36,)
    ):
        raise ValueError("Changed comparison base")
    indices = 48 if a in SMALL else 0
    n = 98 if indices else 529 if a == FIXED else 354
    ids = struct.unpack_from(f"<{indices}H", tail)
    if (
        len(tail) != indices * 2 + 4 * n
        or len(set(ids)) != indices
        or sorted(ids) != list(ids)
        or any(i >= 176 for i in ids)
        or not all(
            math.isfinite(v) for (v,) in struct.iter_unpack("<f", tail[2 * indices :])
        )
    ):
        raise ValueError("Malformed decision weights")
    return raw[:p] + struct.pack("<i", CODES[a]) + raw[p + 4 : previous.TAIL] + tail


def window(x):
    import numpy as np

    return np.hstack((x[:, 1], x[:, 0], x[:, 2] / 3 + x[:, 3] / 3 + x[:, 4] / 3))


def predict(a, x, tail, locations):
    import numpy as np

    if a in (BASE, FIXED):
        return previous.decode(window(x[:, 1]), np.frombuffer(tail, dtype="<f4"))
    idx = list(struct.unpack_from("<48H", tail)) if a in SMALL else []
    w = np.frombuffer(tail, dtype="<f4", offset=len(idx) * 2).reshape(2, -1)
    v = x[:, int(a in (LATE, SWAP))]
    raw = (v[:, :, idx] if idx else v).astype(float) @ w[:, :-1].T + w[:, -1]
    raw[np.arange(5)[None, :] >= locations[:, None]] = 0
    root = raw[:, :, 0]
    strongest = root[np.arange(len(v)), np.abs(root).argmax(1)]
    return np.where((raw[:, :, 1].max(1) > 0.5) & (a != CLAMP), -strongest, strongest)


def learn(x, annotations, goals, labels):
    import numpy as np

    y = axes(annotations, goals)
    early, late = x[:, 0], x[:, 1]
    ew = regress(early, y)
    rows = {
        FIXED: encode(FIXED, solver.solve(window(late), goals)),
        LATE: encode(LATE, regress(late, y)),
        EARLY: encode(EARLY, ew),
        LABEL: encode(LABEL, regress(early, axes(annotations, labels))),
        CLAMP: encode(CLAMP, ew),
        SWAP: encode(SWAP, ew),
    }
    for a, idx in (
        (SORTED, select(early, y)),
        (RANDOM, np.sort(np.random.default_rng(SEED).choice(176, 48, replace=False))),
    ):
        rows[a] = encode(a, regress(early[:, :, idx], y), idx)
    return rows


def compute():
    import numpy as np

    rows = cap.checked()
    qs = [q for _, q in cap.cases()[: cap.TRAIN]]
    seqs = [
        list(map(int, line.split()))
        for line in cap.RAW.with_suffix(".ids").read_text().splitlines()[: cap.TRAIN]
    ]
    marks = annotations(seqs, qs, [r[7] for r in rows[: cap.TRAIN]])
    data = np.frombuffer(b"".join(r[8] for r in rows), dtype="<f4").reshape(
        cap.N, 2, 5, 176
    )
    loc = np.array([r[0] for r in rows])
    expected = np.arange(5)[None, None, :] < loc[:, None, None]
    raw = cap.HEAD.read_bytes()
    base = raw[previous.TAIL :]
    if not np.allclose((data**2).sum(3), expected, atol=2e-5) or not np.allclose(
        predict(BASE, data, base, loc), [r[4] for r in rows], atol=2e-5, rtol=1e-5
    ):
        raise ValueError("Inexact reconstruction")
    broad = solver.panel.N
    sets = [
        solver.targets(qs[:broad], solver.teacher.checked(True)),
        solver.targets(
            [{**q, "word": q["alternative"]} for q in qs[broad:]],
            panel.source.checked(True),
        ),
    ]
    soft, labels = [
        np.concatenate([s[k] for s in sets]) for k in (solver.DIRECT, solver.LABELS)
    ]
    # Retain complete training groups only, never peek at held directions during fitting.
    ok = (
        np.array([r[0] == r[7] for r in rows[: cap.TRAIN]])
        .reshape(-1, 4)
        .all(1)
        .repeat(4)
    )
    if not (ok[:broad].any() and ok[broad:].any()):
        raise ValueError("Missing one calibration source")
    files = learn(
        data[: cap.TRAIN][ok],
        [marks[i] for i in np.flatnonzero(ok)],
        soft[ok],
        labels[ok],
    )
    doc = {
        "training": [int(ok[:broad].sum()), int(ok[broad:].sum())],
        "agreement": int((soft[ok] * labels[ok] > 0).sum()),
        "signs": {},
    }
    for a, tail in {BASE: base, **files}.items():
        score = predict(a, data, tail, loc)
        if not np.isfinite(score).all():
            raise ValueError("Nonfinite output")
        doc["signs"][a] = np.sign(score).astype(int).tolist()
    return {a: install(raw, a, t) for a, t in files.items()}, doc


@cache
def checked(c=C, file=None):
    if c != C:
        raise ValueError("Unknown model")
    d = cap.STORE.load(file or READY, config())
    raw = cap.HEAD.read_bytes()
    if (
        set(d["signs"]) != set(ORDER[:-1])
        or any(len(v) != cap.N or set(v) - {-1, 0, 1} for v in d["signs"].values())
        or d["files"] != {a: checksum(head(c, a)) for a in EDITS}
        or len(set(d["files"].values()) | {checksum(cap.HEAD)}) != len(EDITS) + 1
        or not 0 <= d["agreement"] <= sum(d["training"]) <= cap.TRAIN
    ):
        raise ValueError("Incomplete readout fit")
    for a in EDITS:
        data = head(c, a).read_bytes()
        if data != install(raw, a, data[previous.TAIL :]):
            raise ValueError("Change outside comparison")
    if (
        len({head(c, a).read_bytes()[previous.TAIL :] for a in (EARLY, SWAP, CLAMP)})
        != 1
    ):
        raise ValueError("Unequal intervention weights")
    return d


def run():
    if READY.exists():
        return checked()
    spec = config()
    heads, d = compute()
    ROOT.mkdir(exist_ok=True, parents=True)
    for a, value in heads.items():
        head(C, a).write_bytes(value)
    d["files"] = {a: checksum(head(C, a)) for a in EDITS}
    cap.STORE.save(READY, spec, d, lambda p: checked(C, p))
    print(
        "Verified location-independent rows", d["training"], d["agreement"], flush=True
    )


def job():
    from campaign import Work

    return Work(
        "mobile-weights",
        READY,
        ("flock", ".local/coupled-rows.lock", "./run-block-cut", "--mobile-fit"),
        (cap.READY, solver.teacher.REF, panel.source.REF),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
