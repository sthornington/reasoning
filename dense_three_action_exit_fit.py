"""Fit the same deliberating-teacher action policy at each candidate exit."""

import struct
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_action_exit as a
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
p, q, n = a.p, a.q, a.n
c = a.previous.fit.c
ROOT = a.ROOT / "fit"
BASE, POOL, SIGNAL, SHAM = ARMS = ("single", "pooled", "oriented", "random-sign")
STAGES = (BASE, POOL)
SEED = 231603
ALPHA = 0.01
GAIN = 100


def marker(s):
    if s not in STAGES:
        raise ValueError("Unknown training stage")
    return ROOT / (s + ".json")


def head(d, arm):
    if d not in a.DEPTHS or arm not in ARMS:
        raise ValueError("Unknown depth or condition")
    return ROOT / f"{arm}-{d}.head"


def labels(s):
    if s not in (a.TRAIN, *a.DEV):
        raise ValueError("No held supervision")
    rows = a.panel(s)
    ref = p.ref if s == a.TRAIN else p.reference(s)
    _, initial, follow, _ = ref.checked(p.ref.LONG)
    responses = dict(
        zip(q.first(rows) + q.advance(rows, initial), initial + follow, strict=True)
    )
    requests = a.requests(s)
    idx = {k: i for i, k in enumerate(requests)}
    result = []
    for k in requests:
        text, _, stop = responses.get(k, ("", 0, False))
        result.append(
            p.ACTIONS.index(text.strip()) if stop and text.strip() in p.ACTIONS else -1
        )
    pairs = [idx[q.follow(v) if v.move else (v.system, v.user)] for v in rows]
    return result, pairs


def config(stage):
    a.validate()
    if stage == BASE:
        entries = [a.TRAIN]
        target = c.labels()[c.DEEP]
        if len([x for x in target if x >= 0]) != 324:
            raise ValueError("Training coverage changed")
        stamp = digest(target)
    elif stage == POOL:
        entries = [a.TRAIN, *a.DEV]
        stamp = digest([labels(s) for s in entries])
    else:
        raise ValueError("Not a fitting stage")
    for s in entries:
        a.checked(s)
    return {
        "script": checksum(SCRIPT),
        "captures": [read(a.marker(s))["digest"] for s in entries],
        "prior": checksum(c.prior.SCRIPT),
        "labels": stamp,
        "seed": SEED,
        "stage": stage,
    }


def contrast(X, y, pairs, signs):
    import numpy as np

    left, right = pairs.T
    rows = []
    for mat in X:
        u = mat[left] - mat[right]
        lengths = np.linalg.norm(u, axis=1)
        if np.any(lengths <= 0):
            raise ValueError("Zero activation change")
        rows.append(u / lengths[:, None])
    turns = np.eye(n.K)[y[left]] - np.eye(n.K)[y[right]]
    mat = turns.T @ ((rows[0] + rows[1]) * 0.5 * signs[:, None])
    _, s, vt = np.linalg.svd(mat, full_matrices=False)
    out = vt[s > s[0] * 1e-10]
    if len(out) == 0 or not np.allclose(out @ out.T, np.eye(len(out)), atol=1e-10):
        raise ValueError("Bad direction frame")
    return out


def training(d):
    import numpy as np

    forms = (a.TRAIN, *a.DEV)
    X = [a.states(s, d) for s in forms]
    Y, P = zip(*(labels(s) for s in forms), strict=True)
    y = np.asarray(Y)
    if P[1] != P[2] or int((y >= 0).sum()) != 993:
        raise ValueError("Teacher episodes changed")
    pairs = np.asarray(P[1]).reshape(-1, 2)
    same = (y[1] >= 0) & (y[1] == y[2])
    use = same[pairs].all(axis=1) & (y[1, pairs[:, 0]] != y[1, pairs[:, 1]])
    if use.sum() != 138:
        raise ValueError("Unexpected repeated choices")
    bases = {}
    for arm, signs in [
        (SIGNAL, np.ones(use.sum())),
        (SHAM, np.random.default_rng(SEED).choice([-1.0, 1.0], size=use.sum())),
    ]:
        bases[arm] = contrast(X[1:], y[1], pairs[use], signs)
    if len(bases[SIGNAL]) != len(bases[SHAM]):
        raise ValueError("Control ranks differ")
    keep = y.ravel() >= 0
    return np.vstack(X)[keep], np.eye(n.K)[y.ravel()[keep]], bases


def fit(X, Y, basis=None):
    import numpy as np

    center = X.mean(0)
    bias = Y.mean(0)
    Z = X - center
    scaled = Z if basis is None else Z + GAIN * (Z @ basis.T) @ basis
    gram = scaled @ Z.T + ALPHA * np.eye(len(X))
    w = scaled.T @ np.linalg.solve(gram, Y - bias)
    return np.column_stack([w.T, bias - center @ w]).astype("<f4")


def compute(stage, d):
    import numpy as np

    if stage == BASE:
        raw = np.memmap(
            a.checked(a.TRAIN)[0],
            mode="r",
            dtype="<f4",
            shape=(384, len(a.DEPTHS), n.D),
        )
        X = raw[:, a.DEPTHS.index(d)]
        w = c.prior.solve(X, c.labels()[c.DEEP])
        return {BASE: (c.prior.pack(d - 1, w), 0)}
    X, Y, bases = training(d)
    return {
        name: (c.prior.pack(d - 1, fit(X, Y, U)), 0 if U is None else len(U))
        for name, U in [(POOL, None), *bases.items()]
    }


@cache
def checked(stage, file=None):
    payload = n.STORE.load(file or marker(stage), config(stage))
    for d in a.DEPTHS:
        arms = (BASE,) if stage == BASE else ARMS[1:]
        for arm in arms:
            path = head(d, arm)
            sha, rank = payload[path.name]
            if (
                checksum(path) != sha
                or path.stat().st_size != n.HEAD
                or struct.unpack_from("<i", path.read_bytes())[0] != d - 1
            ):
                raise ValueError("Modified exit projection")
            if not (0 <= rank < n.K and (rank > 0) == (arm in (SIGNAL, SHAM))):
                raise ValueError("Inconsistent intervention rank")
    return payload


def weights(d, arm):
    import numpy as np

    checked(BASE if arm == BASE else POOL)
    w = (
        np.frombuffer(head(d, arm).read_bytes(), dtype="<f4", offset=4)
        .reshape(n.K, n.D + 1)
        .astype(float)
    )
    if not np.isfinite(w).all():
        raise ValueError("Nonfinite weights")
    return w


def run(stage):
    dest = marker(stage)
    if dest.exists():
        return checked(stage)
    cfg = config(stage)
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for d in a.DEPTHS:
        result = compute(stage, d)
        if result != compute(stage, d):
            raise ValueError("Unstable fit")
        for arm, (raw, rank) in result.items():
            path = head(d, arm)
            path.write_bytes(raw)
            manifest[path.name] = [checksum(path), rank]
        print("Verified action layers", d, stage, flush=True)
    n.STORE.save(dest, cfg, manifest, lambda f: checked(stage, f))


def jobs():
    yield from a.jobs()
    old = a.previous.fit.job()
    for stage in STAGES:
        required = (
            (a.marker(a.TRAIN),)
            if stage == BASE
            else (a.marker(a.DEV[-1]), marker(BASE), p.job().marker)
        )
        yield replace(
            old,
            key="portable-exit-fit-" + stage,
            marker=marker(stage),
            command=(*old.command[:-1], "--action-exit", SCRIPT.name, stage),
            requires=required,
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
