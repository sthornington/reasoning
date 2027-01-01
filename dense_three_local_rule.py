"""Read the requested inequality in the neighborhood of the cutoff."""

import math
import struct
import sys
from pathlib import Path

import dense_three_numeric_trial as parent
from binding_portable import checksum
from width_study import read

f = parent.fit
s = f.fit
cap = s.cap
SCRIPT = Path(__file__)
ROOT = f.ROOT / "direction"
WORD, SPACE, DIGIT = ("operator", "space", "digit")
OFFSETS = {WORD: 2, SPACE: 1, DIGIT: 0}
RIDGE = 0.001


def marker(c):
    if c not in f.f.CUTS:
        raise ValueError("Unknown file")
    return ROOT / (c + ".json")


def path(c, a):
    if a not in OFFSETS:
        raise ValueError("Missing offset")
    return ROOT / (c + "-" + a + ".f32")


def config(c):
    z = parent.trial.stage(c)
    return {
        "script": checksum(SCRIPT),
        "source": s.config(c),
        "fit": read(s.marker(c))["digest"],
        "trial": read(z.marker(parent.PANEL, f.BOTH))["digest"],
        "baseline": read(f.marker(c))["digest"],
    }


def axis(q):
    line = q["user"].splitlines()[0]
    a, b = "at least " in line, "less than " in line
    if a == b:
        raise ValueError("Ambiguous requested inequality")
    return 1 if a else -1


def learn(x, y):
    import numpy as np

    if (
        x.shape != (768, 28)
        or y.shape != (768,)
        or not np.all(abs(y) == 1)
        or y.sum() != 0
    ):
        raise ValueError("Invalid training split")
    x = x.astype(float)
    mu = x.mean(axis=0)
    x = x - mu
    scale = np.maximum(x.std(axis=0), 0.001)
    z = x / scale
    w = np.linalg.solve(z.T @ z / len(y) + RIDGE * np.eye(28), z.T @ y / len(y)) / scale
    return np.r_[w, -mu @ w].astype("<f4")


def checked(c, file=None):
    doc = f.f.STORE.load(file or marker(c), config(c))
    if doc["files"] != {k: checksum(path(c, k)) for k in OFFSETS} or set(
        doc["readers"]
    ) != set(OFFSETS):
        raise ValueError("Changed fit")
    for k in OFFSETS:
        w = struct.unpack("<29f", path(c, k).read_bytes())
        if not all(map(math.isfinite, w)):
            raise ValueError("Bad coefficients")
        f.f.prior.a.ensure_bounds(doc["readers"][k], [768, 192, 192, 192, 192])
    counts = doc["original"]
    f.f.prior.a.ensure_bounds(counts, [192] * 6)
    if (
        counts[0] + counts[1] + counts[2] + counts[3] + counts[4] != 192
        or counts[5] > 192 - counts[4]
    ):
        raise ValueError("Unaccounted decision")
    return doc


def diagnose(c):
    questions = s.local.s.panel.source()
    generated = parent.trial.stage(c).checked(parent.PANEL, f.BOTH)[0]
    counts = [0] * 6
    n = 0
    for q, record, (ids, _) in zip(
        questions, s.trace.records(c), generated, strict=True
    ):
        if not q["gold"].startswith(("YES ", "NO ")):
            continue
        n += 1
        v, _ = record[0]
        if ids[0] not in (57445, 14089):
            counts[4] += 1
            continue
        correct = v[11] * axis(q) > 0
        sign = ids[0] == (57445 if q["gold"].startswith("YES ") else 14089)
        counts[2 * int(not correct) + int(not sign)] += 1
        counts[5] += int(v[11] == 0)
    if n != 192:
        raise ValueError("Missing inequalities")
    return counts


def run(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    qs = [
        s.panel.questions(s.panel.checked()["names"])
        + s.panel.exam()
        + s.panel.data.questions(s.panel.data.checked()["names"]),
        s.local.s.panel.exam(),
    ]
    y = np.asarray([axis(qs[a][i]) for a, i in cap.selected()])
    cutoff = s.targets()[:, 1]
    if (
        y.shape != (1536,)
        or not np.all(cutoff >= 2)
        or not np.array_equal(y[768:1152], y[1152:])
    ):
        raise ValueError("Unmatched field layouts")
    raw = np.fromfile(
        cap.checked(c), dtype="<f4", count=cap.N * (cap.SIZE // 4)
    ).reshape(cap.N, -1)
    x = raw[:, cap.cap.SIZE // 4 :].reshape(cap.N, 512, 28)
    doc = {"readers": {}, "original": diagnose(c)}
    ROOT.mkdir(exist_ok=True, parents=True)
    for a, h in OFFSETS.items():
        u = x[np.arange(len(x)), cutoff - h, :]
        p = path(c, a)
        p.write_bytes(learn(u[:768], y[:768]).tobytes())
        w = np.fromfile(p, dtype="<f4")
        score = (u.astype(float) @ w[:-1] + w[-1]) * y
        doc["readers"][a] = [
            int((v > 0).sum()) for v in np.split(score, [768, 960, 1152, 1344])
        ]
    doc["files"] = {a: checksum(path(c, a)) for a in OFFSETS}
    if cfg != config(c):
        raise ValueError("Changed states during fitting")
    f.f.STORE.save(marker(c), cfg, doc, lambda p: checked(c, p))
    print("Verified direction scores", doc["readers"], doc["original"], flush=True)


def job(c):
    from campaign import Work

    return Work(
        "decision-rule-fit-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--local-inequality", c),
        (f.marker(c), s.marker(c), parent.trial.stage(c).marker(parent.PANEL, f.BOTH)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
