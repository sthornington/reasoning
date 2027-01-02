"""Learn lexical and negation axes using only the fixed training capture."""

import math
import struct
import sys
from pathlib import Path

import dense_three_contrast_fit as old
import dense_three_negation_panel as panel
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = panel.ROOT / "fit"
CUTS = old.CUTS
FACTOR, TEACHER, ARBITRARY, RANKED, RANDOM = METHODS = (
    "factor",
    "teacher",
    "arbitrary",
    "ranked",
    "random",
)
SMALL = (RANKED, RANDOM)
D = old.cap.D
K = 48
SEED = 4207
DENSE = struct.Struct("<1058f")
SPARSE = struct.Struct("<48H98f")


def marker(c):
    if c not in CUTS:
        raise ValueError("Unknown model")
    return ROOT / (c + ".json")


def path(c, a):
    if a not in METHODS:
        raise ValueError("Unknown fit")
    return ROOT / (c + "-" + a + ".bin")


def config(c):
    return {
        "source": checksum(SCRIPT),
        "fit": read(old.marker(c))["digest"],
        "recording": read(old.cap.marker(c))["digest"],
        "teacher": read(old.teacher.SOFT)["digest"],
        "generator": checksum(old.panel.SCRIPT),
        "driver": checksum(old.SCRIPT),
    }


def modifier(q, shift=0):
    phrase = old.panel.TRAIN[(q["word"] + shift) % len(old.panel.TRAIN)][q["side"]]
    return -1.0 if phrase.startswith(("not ", "no ")) else 1.0


def targets(qs, records):
    import numpy as np

    source = old.targets(qs, records)
    gate = np.asarray([modifier(q) for q in qs])
    random_gate = np.asarray([modifier(q, 3) for q in qs])
    gold = source[old.LABELS]
    if any(sorted(gate[gold == s]) != sorted(random_gate[gold == s]) for s in (-1, 1)):
        raise ValueError("Unmatched signs")
    return gold, {
        FACTOR: np.column_stack((gold * gate, gate)),
        TEACHER: np.column_stack((source[old.DIRECT] * gate, gate)),
        ARBITRARY: np.column_stack((gold * random_gate, random_gate)),
    }


def projection(x, y):
    import numpy as np

    return np.vstack([old.solve(x, t) for t in y.T])


def fit(x, targets):
    import numpy as np

    if x.shape[1] != D:
        raise ValueError("Changed operator readout")
    result = {a: (None, projection(x, t)) for a, t in targets.items()}
    norm = np.linalg.norm(result[FACTOR][1][:, :-1] * x.std(axis=0), axis=0)
    selected = np.sort(np.argsort(-norm, kind="stable")[:K])
    random = np.sort(np.random.default_rng(SEED).choice(D, K, replace=False))
    for name, ids in ((RANKED, selected), (RANDOM, random)):
        result[name] = (ids, projection(x[:, ids], targets[FACTOR]))
    return result


def encode(ids, w):
    if ids is None:
        return DENSE.pack(*w.ravel())
    return SPARSE.pack(*ids, *w.ravel())


def decode(a, data):
    if a not in METHODS:
        raise ValueError("Unknown projection")
    layout = SPARSE if a in SMALL else DENSE
    if len(data) != layout.size:
        raise ValueError("Wrong size")
    seq = layout.unpack(data)
    n = K if a in SMALL else 0
    ids, weights = seq[:n], seq[n:]
    if (
        list(ids) != sorted(set(ids))
        or any(i >= D for i in ids)
        or not all(map(math.isfinite, weights))
    ):
        raise ValueError("Invalid sparse coordinates")
    split = len(weights) // 2
    if not any(weights[: split - 1]) or not any(weights[split:-1]):
        raise ValueError("Empty projection")
    return ids, (weights[:split], weights[split:])


def evaluate(a, data, x):
    import numpy as np

    ids, rows = decode(a, data)
    w = np.asarray(rows)
    return (x[:, ids] if ids else x) @ w[:, :-1].T + w[:, -1]


def scores(x, gold, targets, models):
    import numpy as np

    out = {}
    for a, (ids, w) in models.items():
        y = targets.get(a, targets[FACTOR])
        v = evaluate(a, encode(ids, w), x)
        out[a] = [int((v[:, i] * y[:, i] > 0).sum()) for i in range(2)] + [
            int((np.prod(v, axis=1) * gold > 0).sum())
        ]
    return out


def checked(c, file=None):
    doc = panel.STORE.load(file or marker(c), config(c))
    if (
        doc["files"] != {a: checksum(path(c, a)) for a in METHODS}
        or set(doc["training"]) != set(METHODS)
        or set(doc["held"]) != set(METHODS)
    ):
        raise ValueError("Changed coefficients")
    for a in METHODS:
        decode(a, path(c, a).read_bytes())
        for field in ("training", "held"):
            old.cap.f.f.prior.a.ensure_bounds(doc[field][a], [panel.N] * 3)
    old.cap.f.f.prior.a.ensure_bounds([doc["linear"]], [panel.N])
    return doc


def run(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    old.checked(c)
    x = (
        np.fromfile(old.cap.checked(c), dtype="<f4", count=panel.N * (D + 2))
        .reshape(panel.N, D + 2)[:, :D]
        .astype(float)
    )
    qs = old.panel.examples()
    gold, t = targets(qs, old.teacher.checked(True))
    if old.solve(x, gold).tobytes() != old.path(c, old.LABELS).read_bytes():
        raise ValueError("Single projection changed")
    models = fit(x, t)
    train = scores(x, gold, t, models)
    held = {a: np.zeros(3, dtype=int) for a in METHODS}
    words = np.asarray([q["word"] for q in qs])
    baseline = 0
    for k in range(8):
        test = words == k
        if test.sum() != 96:
            raise ValueError("Missing wording")
        block = fit(x[~test], {a: v[~test] for a, v in t.items()})
        measures = scores(
            x[test], gold[test], {a: v[test] for a, v in t.items()}, block
        )
        for a, y in measures.items():
            held[a] += y
        u = old.solve(x[~test], gold[~test])
        baseline += int(((x[test] @ u[:-1] + u[-1]) * gold[test] > 0).sum())
    ROOT.mkdir(parents=True, exist_ok=True)
    for a, (ids, w) in models.items():
        path(c, a).write_bytes(encode(ids, w))
    doc = {
        "training": train,
        "held": {a: v.tolist() for a, v in held.items()},
        "linear": baseline,
        "files": {a: checksum(path(c, a)) for a in METHODS},
    }
    if cfg != config(c):
        raise ValueError("Changed inputs")
    panel.STORE.save(marker(c), cfg, doc, lambda p: checked(c, p))
    print("Verified composition", c, baseline, train, doc["held"], flush=True)


def job(c):
    from campaign import Work

    return Work(
        "polarity-fit-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--polarity-fit", c),
        (old.marker(c),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
