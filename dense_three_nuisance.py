"""Project matched distractor differences out of the saved premise input."""

from pathlib import Path

import dense_three_nuisance_trace as trace
from binding_portable import checksum
from width_study import read

x, c, j = trace.x, trace.c, trace.j
b, w, m = c.b, c.w, c.m
ROOT = trace.ROOT
SCRIPT = Path(__file__)
READY = ROOT / "edits.json"
PRIOR, PLAIN, GUARD, WRONG, MIRROR, RESET = (
    "prior",
    "plain",
    "protected",
    "relevant",
    "mirror",
    "restore",
)
EDITS = PLAIN, GUARD, WRONG, MIRROR
ORDER = (PRIOR, *EDITS, RESET)


def pairs(qs):
    """Use experimental factors only. The task answers are never decoded."""
    import numpy as np

    items = {
        (q.kind, q.group.rsplit("-", 1)[1], q.side, q.direction, q.code): i
        for i, q in enumerate(qs)
    }
    if len(qs) != 480 or len(items) != 480:
        raise ValueError("Expected all inventory contrasts")
    distractor, decision = [], []
    for k in map(str, range(8)):
        for key in ("start", "remove"):
            for d in range(2):
                for code in x.s.CODES:
                    for i in range(2):
                        distractor.append(
                            [
                                items[key + "_" + level, k, i, d, code]
                                for level in ("low", "high")
                            ]
                        )
                        decision.append(
                            [
                                items[
                                    key + ("_low" if i == 0 else "_high"),
                                    k,
                                    side,
                                    d,
                                    code,
                                ]
                                for side in range(2)
                            ]
                        )
    return np.array(distractor), np.array(decision)


def basis(keep):
    import numpy as np

    if (
        keep.ndim != 2
        or not 0 < len(keep) < keep.shape[1]
        or not np.isfinite(keep).all()
    ):
        raise ValueError("Expected finite guard states")
    q, r = np.linalg.qr(keep.T, mode="reduced")
    if np.min(np.abs(r.diagonal())) < 1e-11:
        raise ValueError("Dependent guard states")
    return q


def change(p, delta, q=None):
    """Minimum-norm correction with optional exact response constraints."""
    import numpy as np

    if (
        delta.ndim != 2
        or p.shape != (delta.shape[1],)
        or not len(delta)
        or not np.isfinite(delta).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError("Bad projection inputs")
    residual = delta if q is None else delta - (delta @ q) @ q.T
    coef, _, _, _ = np.linalg.lstsq(residual, -(delta @ p), rcond=1e-10)
    if (
        not np.isfinite(coef).all()
        or np.max(np.abs(delta @ (p + coef))) > 1e-7
        or (q is not None and np.max(np.abs(q.T @ coef)) > 1e-7)
    ):
        raise ValueError("Inconsistent projection")
    return coef


def corrections(p, noise, real, q):
    protected = change(p, noise, q)
    return {
        GUARD: protected,
        PLAIN: change(p, noise),
        WRONG: change(p, real, q),
        MIRROR: 2 * protected,
    }


def effects(response, noise, real):
    import numpy as np

    left, right = response[noise].T
    low, high = response[real].T
    return [
        int(np.sum(left * right < 0)),
        int(np.sum((low < 0) & (high > 0))),
        int(np.sum(high > low)),
        int(np.sum((low > 0) & (high < 0))),
    ]


def train(original, z, qs, keep):
    import numpy as np

    noise, real = pairs(qs)
    d = z[noise[:, 1]] - z[noise[:, 0]]
    t = z[real[:, 1]] - z[real[:, 0]]
    p = original[:, 0]
    q = basis(keep)
    folds = np.repeat(np.arange(8), 24)
    cv = {k: [] for k in ORDER[:-1]}
    for i in range(8):
        mask = folds == i
        edits = corrections(p, d[~mask], t[~mask], q)
        for k, values in cv.items():
            v = p + edits.get(k, 0)
            values.append(effects(z @ v, noise[mask], real[mask]))
    result = corrections(p, d, t, q)
    return result, {k: np.sum(rows, axis=0).tolist() for k, rows in cv.items()}


def config():
    return {
        "driver": checksum(SCRIPT),
        "states": read(trace.marker())["digest"],
        "prior": read(c.READY)["digest"],
        "reader": checksum(c.SCRIPT),
        "training": read(c.tr.stage().marker(m.MODEL))["digest"],
        "origin": c.deployment(c.BOTH)[1],
    }


def path(key):
    if key not in EDITS:
        raise ValueError("Unknown direction")
    return ROOT / (key + ".lora.gguf")


def checked(file=READY, verify=False):
    import math

    doc = j.c.load(file, config())
    parent = c.deployment(c.BOTH)[1]
    if (
        set(doc["cv"]) != set(ORDER[:-1])
        or set(doc["refs"]) != set(EDITS)
        or set(doc["metrics"]) != set(EDITS)
    ):
        raise ValueError("Incomplete sensitivity fit")
    if len({r["adapter"] for r in [parent, *doc["refs"].values()]}) != 5:
        raise ValueError("Not distinct")
    for vals in doc["cv"].values():
        if len(vals) != 4 or not all(0 <= n <= 192 for n in vals):
            raise ValueError("Invalid out-of-fold counts")
    for key in EDITS:
        record = doc["refs"][key]
        if (
            record != {**parent, "adapter": record["adapter"]}
            or path(key).stat().st_size != c.deployment(c.BOTH)[2][1].stat().st_size
        ):
            raise ValueError("Changed size")
        if verify and checksum(path(key)) != record["adapter"]:
            raise ValueError("Wrong artifact")
        metrics = doc["metrics"][key]
        if len(metrics) != 4 or any(not math.isfinite(x) or x < 0 for x in metrics):
            raise ValueError("Invalid serialized result")
    return doc


def deployment(key):
    if key not in ORDER:
        raise ValueError("Bad edit")
    size, ref, files = c.deployment(c.BOTH)
    if key in (PRIOR, RESET):
        return size, ref, files
    return size, checked()["refs"][key], (files[0], path(key))


def fit():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    cfg = config()
    _, ref, files = c.deployment(c.BOTH)
    verify = c.tr.r.t.a.verify
    verify(ref, files)
    states = m.capture.states(m.MODEL)[0]
    original = c.fits(states)[c.BOTH]
    keep = m.reader.normalize(states[:, c.SITE])
    z = m.reader.normalize(trace.states()[:, c.SITE])
    qs = x.questions()
    if keep.shape != (1440, w.W) or z.shape != (480, w.W):
        raise ValueError("Incorrect protection set")
    edits, cv = train(original, z, qs, keep)
    print("Verified held-out scores", cv, flush=True)
    gg = bit_tensors.library()

    def reader(file):
        return {t.name: t.data.copy() for t in gg.GGUFReader(str(file)).tensors}

    base = reader(files[1])
    scale = np.sqrt(w.W) * next(
        t for t in gg.GGUFReader(str(files[0])).tensors if t.name == w.N
    ).data.reshape(-1).astype(float)
    idx = w.checked()["picked"]
    noise, _ = pairs(qs)
    d = z[noise[:, 1]] - z[noise[:, 0]]
    p = original[:, 0]
    metrics = {}
    refs = {}
    for key in EDITS:
        target = original.copy()
        target[:, 0] += edits[key]
        new = c.update(base, original, target, scale, idx)
        w.pair.write(gg, path(key), new)
        fresh = reader(path(key))
        if {name for name in base if not np.array_equal(base[name], fresh[name])} != {
            w.U + w.A
        }:
            raise ValueError("Changed tensors outside up projection")
        actual = (
            (fresh[w.U + w.A].astype(float) - base[w.U + w.A].astype(float)) * scale / 2
        )
        error = np.linalg.norm(actual - edits[key], axis=1) / np.linalg.norm(edits[key])
        if not np.isfinite(error).all() or np.max(error) > 0.05:
            raise ValueError("Rounding overwhelmed projection")
        metrics[key] = [
            float(np.linalg.norm(edits[key]) / np.linalg.norm(p)),
            float(np.max(error)),
            float(np.max(np.abs(keep @ actual.T))),
            float(
                np.linalg.norm(d @ (p + actual.mean(axis=0))) / np.linalg.norm(d @ p)
            ),
        ]
        refs[key] = {**ref, "adapter": checksum(path(key))}
    verify(ref, files)
    j.c.save(
        READY,
        cfg,
        {"cv": cv, "metrics": metrics, "refs": refs},
        lambda file: checked(file, True),
    )
    print("Verified four up-row interventions", metrics, flush=True)


def job():
    from campaign import Work

    return Work(
        "three-distractor-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-distractor"),
        (trace.marker(), c.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit()
