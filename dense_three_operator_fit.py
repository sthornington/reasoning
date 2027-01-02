"""Control for lexical overlap at the locked site and export first-block projections."""

import math
import struct
import sys
from pathlib import Path

import dense_three_operator_probe as p
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
s = p.states
ROOT = p.ROOT / "controlled"
CUTS = p.fit.CUTS
EARLY, PLAIN, SAMPLE, LATE, SHUFFLE = METHODS = (
    "early",
    "plain",
    "sample",
    "late",
    "shuffle",
)
SETS = ((0, 5), (1,), (2,), (3,), (4,), (6, 7))
SINGLE = tuple((i,) for i in range(8))
DRAWS = 128
CHECKS = (*METHODS[:4], p.CONTEXT)


def marker(c):
    if c not in CUTS:
        raise ValueError("Wrong size")
    return ROOT / (c + ".json")


def path(c, a):
    if a not in METHODS:
        raise ValueError("Unknown deployment")
    return ROOT / (c + "-" + a + ".f32")


def config(c):
    return {
        "script": checksum(SCRIPT),
        "probe": read(p.marker(c))["digest"],
        "capture": read(s.marker(c))["digest"],
        "fit": read(p.fit.marker(c))["digest"],
        "driver": checksum(p.SCRIPT),
    }


def dimension(a):
    return (176 if a == SAMPLE else 2816) + 1


def design(raw):
    return {
        EARLY: p.position(p.normal(raw[:, 0], 2816), "pooled"),
        SAMPLE: p.position(p.normal(raw[:, 0], 176), "pooled"),
        LATE: p.position(p.normal(raw[:, 12], 2816), "pooled"),
        p.CONTEXT: p.position(p.normal(raw[:, 12], 176), p.CONTEXT),
    }


def null(x, t, u, seed):
    """Unbalanced ridge with all label permutations solved simultaneously."""
    import numpy as np

    cols = len(t) // 12
    if len(t) != 12 * cols or not np.array_equal(t, np.tile(t[:cols], 12)):
        raise ValueError("Possible subject leakage")
    rng = np.random.default_rng(seed)
    y = np.stack([np.tile(rng.permutation(t[:cols]), 12) for _ in range(DRAWS)], axis=1)
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.001)
    z = (x - mean) / scale
    center = y.mean(axis=0)
    a = z @ z.T + np.eye(len(x)) * len(x) * p.fit.old.RIDGE
    coef = (z.T @ np.linalg.solve(a, y - center)) / scale[:, None]
    return u @ coef.astype("<f4") + (center - mean @ coef).astype("<f4")


def screen(features, base, mod, folds):
    import numpy as np

    n = len(base)
    if sorted(k for fold in folds for k in fold) != list(range(8)) or n != 384:
        raise ValueError("Incomplete folds")
    ids = np.arange(n)
    words = ids // 2 % 8
    predicted = {a: np.zeros(n) for a in CHECKS}
    fake = np.zeros((n, DRAWS))
    gate = np.zeros(n)
    for fold in folds:
        test = np.isin(words, fold)
        train = (ids < 192) & ~test
        ctx = features[p.CONTEXT]
        g = p.solve(ctx[train], mod[train], False)
        gate[test] = ctx[test] @ g[:-1] + g[-1]
        for a in CHECKS:
            x = features[EARLY if a == PLAIN else a]
            w = p.solve(x[train], base[train], a not in (PLAIN, p.CONTEXT))
            predicted[a][test] = x[test] @ w[:-1] + w[-1]
        x = features[EARLY]
        fake[test] = null(x[train], base[train], x[test], p.SEED + fold[0])

    def scores(v):
        return p.measures(v, gate, base, mod, True)

    def counts(v):
        return (
            ((v[192:] * base[192:]) > 0)
            .reshape(12, 8, 2)
            .all(axis=2)
            .sum(axis=0)
            .tolist()
        )

    return {
        "scores": {a: scores(v) for a, v in predicted.items()},
        "by_pair": {a: counts(v) for a, v in predicted.items()},
        "null": [scores(v) for v in fake.T],
    }


def validate(doc):
    if set(doc) != {"files", "single", "family"}:
        raise ValueError("Unknown result")
    for scheme in ("single", "family"):
        item = doc[scheme]
        if (
            set(item["scores"]) != set(CHECKS)
            or set(item["by_pair"]) != set(CHECKS)
            or len(item["null"]) != DRAWS
        ):
            raise ValueError("Missing controls")
        for a in CHECKS:
            counts = item["by_pair"][a]
            p.fit.old.cap.f.f.prior.a.ensure_bounds(counts, [12] * 8)
            if (
                sum(counts) != item["scores"][a][1]
                or sum(counts[i] for i in p.prior.OPPOSITE) != item["scores"][a][2]
            ):
                raise ValueError("Changed subject counts")
        for row in [*item["scores"].values(), *item["null"]]:
            p.fit.old.cap.f.f.prior.a.ensure_bounds(
                row, [192, 96, 36, 192, 192, 96, 48, 36]
            )
    return doc


def checked(c, file=None):
    doc = validate(s.panel.STORE.load(file or marker(c), config(c)))
    if doc["files"] != {a: checksum(path(c, a)) for a in METHODS}:
        raise ValueError("Changed vectors")
    for a in METHODS:
        values = struct.unpack("<" + str(dimension(a)) + "f", path(c, a).read_bytes())
        if not all(map(math.isfinite, values)) or not any(values[:-1]):
            raise ValueError("Invalid pooled vector")
    survey = p.checked(c)
    if (
        survey["selection"] == [0, 2816, "pooled"]
        and doc["single"]["scores"][EARLY] != survey["arms"]["selected"][1]
    ):
        raise ValueError("Original result did not reproduce")
    if doc["single"]["scores"][p.CONTEXT] != survey["arms"][p.CONTEXT][1]:
        raise ValueError("Context control changed")
    return doc


def run(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    spec = config(c)
    p.checked(c)
    raw = np.memmap(
        s.checked(c), dtype="<f4", mode="r", shape=(s.COUNT, s.L, s.P, s.W)
    )[: s.N]
    features = design(raw)
    qs = s.panel.examples()
    base, mod = p.design([qs[i] for i, _, _ in s.inputs()[: s.N]])
    doc = {
        k: screen(features, base, mod, v)
        for k, v in (("single", SINGLE), ("family", SETS))
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    for a in METHODS:
        y = base
        if a == SHUFFLE:
            perm = np.random.default_rng(p.SEED).permutation(16)
            y = base.reshape(24, 16)[:, perm].ravel()
        x = features[EARLY if a in (PLAIN, SHUFFLE) else a]
        w = p.solve(x, y, a != PLAIN)
        path(c, a).write_bytes(w.tobytes())
    if spec != config(c):
        raise ValueError("Changed inputs")
    doc["files"] = {a: checksum(path(c, a)) for a in METHODS}
    s.panel.STORE.save(marker(c), spec, doc, lambda file: checked(c, file))
    for k in ("single", "family"):
        v = doc[k]
        print(
            k,
            v["scores"],
            v["by_pair"],
            "null paired",
            np.median([a[1] for a in v["null"]]),
            flush=True,
        )


def job(c):
    from campaign import Work

    return Work(
        "operator-depth-fit-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--operator-pool", c),
        (p.marker(c), p.fit.marker(c)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
