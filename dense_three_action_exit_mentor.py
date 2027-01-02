"""Distill predictions from disjoint problem folds into a fixed shallow action head."""

import random
import struct
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_action_exit_fit as f
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
a, n, p, q = f.a, f.n, f.p, f.q
ROOT = a.ROOT / "mentor"
DONE = ROOT / "models.json"
BASE = f.POOL
SELF, DEEP, SHAM = EDITS = ("self", "deep", "shuffled")
ARMS = (BASE, *EDITS)
DEPTHS = a.DEPTHS[:-1]
SENIOR = a.DEPTHS[-1]
FOLDS = 6
SEED = 420319
MIX = 0.5


def head(d, arm):
    if d not in DEPTHS or arm not in ARMS:
        raise ValueError("Unknown student")
    return f.head(d, BASE) if arm == BASE else ROOT / f"{d}-{arm}.head"


@cache
def metadata():
    """Only use the three earlier panels. Every turn in a family stays in one fold."""
    out = []
    for s in (a.TRAIN, *a.DEV):
        group = {}
        for v in a.panel(s):
            info = (v.pair % FOLDS, v.skill, s, 0)
            if group.setdefault((v.system, v.user), info) != info:
                raise ValueError("Ambiguous opening")
            if v.move:
                group[q.follow(v)] = (v.pair % FOLDS, v.skill, s, 1)
        y, _ = f.labels(s)
        keys = a.requests(s)
        if len(group) != len(keys):
            raise ValueError("Repeated supervision")
        out.extend(
            (group[k], label) for k, label in zip(keys, y, strict=True) if label >= 0
        )
    if len(out) != 993:
        raise ValueError("Different coverage")
    return out


def permutation(groups):
    """Cycle within each stratum, preserving singleton groups when necessary."""
    rng = random.Random(SEED)
    mapping = list(range(len(groups)))
    bins = {}
    for j, key in enumerate(groups):
        bins.setdefault(key, []).append(j)
    for indices in bins.values():
        rng.shuffle(indices)
        for i, j in zip(indices, indices[1:] + indices[:1], strict=True):
            mapping[i] = j
    if sorted(mapping) != list(range(len(groups))) or any(
        groups[i] != groups[j] for i, j in enumerate(mapping)
    ):
        raise ValueError("Wrong negative control")
    return mapping


def predict(x, w):
    return x @ w[:, :-1].T + w[:, -1]


def omitted(x, y, folds):
    import numpy as np

    if len(x) != len(y) or len(folds) != len(x) or set(folds) != set(range(FOLDS)):
        raise ValueError("Missing problem fold")
    estimates = np.full(y.shape, np.nan, dtype=float)
    for k in range(FOLDS):
        held = np.asarray(folds) == k
        coef = f.fit(x[~held], y[~held])
        estimates[held] = predict(x[held], coef)
    if not np.isfinite(estimates).all() or not np.allclose(
        estimates.sum(1), 1, atol=1e-5
    ):
        raise ValueError("Bad action estimates")
    return estimates


def targets(y, self_scores, deep_scores, control):
    return {
        arm: (1 - MIX) * y + MIX * other
        for arm, other in (
            (SELF, self_scores),
            (DEEP, deep_scores),
            (SHAM, deep_scores[control]),
        )
    }


def config():
    f.checked(BASE)
    return {
        "driver": checksum(SCRIPT),
        "fit": checksum(f.SCRIPT),
        "labels": digest(metadata()),
        "originals": read(f.marker(BASE))["digest"],
        "folds": FOLDS,
        "mix": MIX,
        "seed": SEED,
    }


def compute():
    import numpy as np

    groups, labels = zip(*metadata(), strict=True)
    folds = [v[0] for v in groups]
    control = permutation(groups)
    blobs = {}
    stats = {}
    for d in (SENIOR, *DEPTHS):
        x, y, _ = f.training(d)
        if not np.array_equal(y, np.eye(n.K)[list(labels)]):
            raise ValueError("Misaligned targets")
        prior = f.fit(x, y)
        if f.c.prior.pack(d - 1, prior) != f.head(d, BASE).read_bytes():
            raise ValueError("Changed direct supervision")
        scores = omitted(x, y, folds)
        ok = scores.argmax(1) == np.asarray(labels)
        stats[str(d)] = [
            [int(sel.sum()), int(ok[sel].sum())]
            for sel in [np.array([v[1] == k for v in groups]) for k in q.SKILLS]
        ]
        if d == SENIOR:
            deeper = scores
            continue
        for arm, outcome in targets(y, scores, deeper, control).items():
            w = f.fit(x, outcome)
            if not np.isfinite(w).all():
                raise ValueError("Invalid projection")
            blobs[head(d, arm).name] = f.c.prior.pack(d - 1, w)
    return blobs, stats, sum(i == j for i, j in enumerate(control))


@cache
def checked(file=DONE):
    data = n.STORE.load(file, config())
    for d in (*DEPTHS, SENIOR):
        rows = data["stats"][str(d)]
        if (
            len(rows) != len(q.SKILLS)
            or sum(t for t, _ in rows) != 993
            or any(not 0 <= u <= v for v, u in rows)
        ):
            raise ValueError("Invalid withheld accuracy")
    hashes = set()
    for d in DEPTHS:
        for arm in EDITS:
            dest = head(d, arm)
            sha = checksum(dest)
            if (
                dest.stat().st_size != n.HEAD
                or sha != data["files"][dest.name]
                or struct.unpack_from("<i", dest.read_bytes())[0] != d - 1
                or sha in hashes
                or sha == checksum(head(d, BASE))
            ):
                raise ValueError("Corrupt or duplicate action layer")
            hashes.add(sha)
    return data


def weights(d, arm):
    import numpy as np

    checked()
    return (
        np.frombuffer(head(d, arm).read_bytes(), offset=4, dtype="<f4")
        .reshape(n.K, n.D + 1)
        .astype(float)
    )


def run():
    if DONE.exists():
        return checked()
    cfg = config()
    result = compute()
    if result != compute():
        raise ValueError("Nonreproducible cross-fit")
    blobs, stats, singletons = result
    ROOT.mkdir(parents=True, exist_ok=True)
    sha = {}
    for name, buf in blobs.items():
        path = ROOT / name
        path.write_bytes(buf)
        sha[name] = checksum(path)
    n.STORE.save(
        DONE, cfg, {"files": sha, "stats": stats, "singletons": singletons}, checked
    )
    print(
        "Verified cross-fitted targets",
        singletons,
        [(d, sum(row[1] for row in v)) for d, v in stats.items()],
        flush=True,
    )


def job():
    old = a.previous.fit.job()
    return replace(
        old,
        key="portable-exit-mentor",
        marker=DONE,
        command=(*old.command[:-1], "--action-exit", SCRIPT.name),
        requires=(f.marker(BASE),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
