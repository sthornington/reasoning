"""Nested, held-wording evaluation and two-way swaps on student activations."""

import sys
from pathlib import Path

import dense_three_negation_fit as fit
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "sorting"
STABLE = "stable"
ARMS = (*fit.METHODS, STABLE)
DRAWS = 128
NEGATED = (1, 2, 3, 4)
OPPOSITE = (0, 6, 7)


def marker(c):
    if c not in fit.CUTS:
        raise ValueError("Invalid deployment")
    return ROOT / (c + ".json")


def config(c):
    return {
        "script": checksum(SCRIPT),
        "prior": read(fit.marker(c))["digest"],
        "fit": checksum(fit.SCRIPT),
        "model": read(fit.old.marker(c))["digest"],
    }


def stable(x, t, words):
    import numpy as np

    if len(set(words)) != 7:
        raise ValueError("Wrong inner training groups")
    rows = []
    for k in sorted(set(words)):
        train = words != k
        coef = fit.projection(x[train], t[train])
        rows.append(coef[:, :-1] * x[train].std(axis=0))
    v = np.asarray(rows)
    weights = np.maximum(np.abs(v.mean(axis=0)) - v.std(axis=0), 0)
    rank = np.linalg.norm(weights, axis=0)
    return np.sort(np.argsort(-rank, kind="stable")[: fit.K])


def swaps(k, v, gold):
    import numpy as np

    if (
        v.shape != (96, 2)
        or not np.isfinite(v).all()
        or not np.array_equal(gold, np.tile([1, 1, -1, -1], 24))
    ):
        raise ValueError("Invalid matched scores")
    expected = np.prod(v, axis=1) * gold
    right = expected > 0
    complete = right.reshape(-1, 4).all(axis=1)
    result = [int(right.sum()), int(complete.sum())]
    if k not in NEGATED + OPPOSITE:
        if k != 5:
            raise ValueError("Unexpected pair")
        return result + [0]
    other = np.arange(len(v)) ^ 2
    root = v[other, 0] * v[:, 1] * gold
    gate = v[:, 0] * v[other, 1] * gold
    valid = (root > 0) & (gate < 0) if k in NEGATED else (root < 0) & (gate > 0)
    return result + [int((complete & valid.reshape(-1, 4).all(axis=1)).sum())]


def sparse(ids, x, t, test):
    coef = fit.projection(x[:, ids], t)
    return fit.evaluate(fit.RANKED, fit.encode(ids, coef), test)


def checked(c, file=None):
    prior = fit.checked(c)
    doc = fit.panel.STORE.load(file or marker(c), config(c))
    if set(doc["scores"]) != set(ARMS) or len(doc["random"]) != DRAWS:
        raise ValueError("Missing selection control")
    for key, rows in list(doc["scores"].items()) + [(None, v) for v in doc["random"]]:
        if len(rows) != 8:
            raise ValueError("Missing folds")
        for k, result in enumerate(rows):
            fit.old.cap.f.f.prior.a.ensure_bounds(result, [96, 24, 24])
            n, both, passed = result
            if 4 * both > n or passed > both or (k == 5 and passed):
                raise ValueError("Impossible count")
        if key in fit.METHODS and sum(q[0] for q in rows) != prior["held"][key][2]:
            raise ValueError("Failed to reproduce original fold scores")
    if doc["random"][0] != doc["scores"][fit.RANDOM]:
        raise ValueError("Reference seed changed")
    return doc


def run(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    fit.checked(c)
    x = (
        np.fromfile(
            fit.old.cap.checked(c), dtype="<f4", count=fit.panel.N * (fit.D + 2)
        )
        .reshape(fit.panel.N, -1)[:, : fit.D]
        .astype(float)
    )
    qs = fit.old.panel.examples()
    words = np.asarray([q["word"] for q in qs])
    gold, targets = fit.targets(qs, fit.old.teacher.checked(True))
    draws = [
        np.sort(np.random.default_rng(fit.SEED + i).choice(fit.D, fit.K, replace=False))
        for i in range(DRAWS)
    ]
    doc = {"scores": {k: [] for k in ARMS}, "random": [[] for _ in draws]}
    for k in range(8):
        test = words == k
        train = x[~test]
        held = x[test]
        t = {a: u[~test] for a, u in targets.items()}
        for a, (indices, w) in fit.fit(train, t).items():
            v = fit.evaluate(a, fit.encode(indices, w), held)
            doc["scores"][a].append(swaps(k, v, gold[test]))
        ids = stable(train, t[fit.FACTOR], words[~test])
        for indices, out in [
            (ids, doc["scores"][STABLE]),
            *zip(draws, doc["random"], strict=True),
        ]:
            out.append(
                swaps(k, sparse(indices, train, t[fit.FACTOR], held), gold[test])
            )
        print("Verified withheld wording", k, flush=True)
    if cfg != config(c):
        raise ValueError("Changed capture")
    ROOT.mkdir(parents=True, exist_ok=True)
    fit.panel.STORE.save(marker(c), cfg, doc, lambda p: checked(c, p))
    for a, rows in doc["scores"].items():
        print(a, [sum(v[j] for v in rows) for j in range(3)], flush=True)


def job(c):
    from campaign import Work

    return Work(
        "polarity-sort-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--polarity-sort", c),
        (fit.marker(c),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
