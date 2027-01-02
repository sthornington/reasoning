"""Distill the four removed blocks into a shared low-rank residual update."""

import random
import struct
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_trace as trace
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
b, q, z, n = trace.b, trace.q, trace.z, trace.n
ROOT = q.ROOT / "fit"
DONE = ROOT / "verified.json"
BIAS, FULL, FIRST, LAST, SHAM = ARMS = (
    "constant",
    "rank32",
    "first16",
    "last16",
    "mismatch",
)
COUNT = (2 * n.D + 1) * b.RANK + n.D
SIZE = 4 + 4 * COUNT
SEED = 98804
PENALTY = 0.01


def head(a):
    if a not in ARMS:
        raise ValueError("Unknown residual map")
    return ROOT / (a + ".delta")


def config():
    return {
        "script": checksum(SCRIPT),
        "training": read(trace.DONE)["digest"],
        "seed": SEED,
        "penalty": PENALTY,
        "shape": [n.D, b.RANK],
    }


def mapping(x, y, rank):
    import numpy as np

    if x.shape != y.shape or x.ndim != 2 or rank > min(x.shape):
        raise ValueError("Wrong latent dimensions")
    orig = x.mean(axis=0)
    d = y - x
    base = d.mean(axis=0)
    design = x - orig
    gram = design @ design.T
    centered = d - base
    coeff = np.linalg.solve(gram + PENALTY * np.eye(len(x)), centered)
    # Select the output directions explaining the largest squared magnitudes
    # of the fitted, mean-free updates on the training rows.
    fitted = gram @ coeff
    _, _, basis = np.linalg.svd(fitted, full_matrices=False)
    basis = basis[:rank]
    w = (design.T @ (coeff @ basis.T)).T
    return np.column_stack((w, -w @ orig)), basis, base


def shuffle(rows):
    groups = {}
    for i, (j, k, gold, _, _) in enumerate(rows):
        # Training order per family: copy, route, read, request, twice.
        # The 40 observation turns follow the 160 initial requests.
        kind = j % 4 if j < 8 * q.SIZES[q.TRAIN] else 4
        groups.setdefault((kind, k, gold == 2), []).append(i)
    out = list(range(len(rows)))
    rng = random.Random(SEED)
    for group in groups.values():
        seq = rng.sample(group, len(group))
        for i, j in zip(seq, seq[1:] + seq[:1], strict=True):
            out[i] = j
    return out


def states():
    import numpy as np

    raw, rows = trace.checked()
    x = np.stack(
        [np.frombuffer(raw, dtype="<f4", count=2 * n.D, offset=r[-1]) for r in rows]
    ).astype(float)
    x = x.reshape((len(rows), 2, n.D))
    lengths = np.linalg.norm(x, axis=2)
    if not np.isfinite(x).all() or np.min(lengths) <= 0:
        raise ValueError("Empty state")
    x = x / lengths[:, :, None]
    return rows, x[:, 0], x[:, 1]


def model(x, y, rows):
    import numpy as np

    w, basis, base = mapping(x, y, b.RANK)
    sham = mapping(x, y[shuffle(rows)], b.RANK)
    half = b.RANK // 2
    variants = {}
    for a in ARMS:
        u, v, d = sham if a == SHAM else (w, basis, base)
        u = u.copy()
        if a == FIRST:
            u[half:] = 0
        if a == LAST:
            u[:half] = 0
        if a == BIAS:
            u[:] = 0
        arr = np.concatenate([u.ravel(), v.ravel(), d]).astype("<f4")
        if not np.isfinite(arr).all() or arr.size != COUNT:
            raise ValueError("Invalid coefficients")
        variants[a] = struct.pack("<i", b.RANK) + arr.tobytes()
    return variants


def apply(raw, x):
    import numpy as np

    if len(raw) != SIZE or struct.unpack_from("<i", raw)[0] != b.RANK:
        raise ValueError("Unknown map")
    values = np.frombuffer(raw, dtype="<f4", offset=4).astype(float)
    first = (n.D + 1) * b.RANK
    w = values[:first].reshape(b.RANK, n.D + 1)
    basis = values[first : -n.D].reshape(b.RANK, n.D)
    return x + (x @ w[:, :-1].T + w[:, -1]) @ basis + values[-n.D :]


def compute():
    import numpy as np

    rows, x, y = states()
    boundary = 15

    def family(index):
        m = 8 * q.SIZES[q.TRAIN]
        return index // 8 if index < m else (index - m) // 2

    ids = np.array([family(j) < boundary for j, *_ in rows])
    if sum(ids) < b.RANK or sum(~ids) == 0:
        raise ValueError("No calibration check")
    chosen = [r for r, include in zip(rows, ids, strict=True) if include]
    variants = model(x[ids], y[ids], chosen)
    v = x[~ids]
    target = y[~ids]

    def score(guess):
        norm = np.linalg.norm(guess, axis=1)
        if min(norm) <= 0:
            raise ValueError("Empty correction")
        return float(np.mean(np.sum(target * guess, axis=1) / norm))

    checks = {"unchanged": score(v)}
    for a, block in variants.items():
        checks[a] = score(apply(block, v))
    stats = []
    for k in range(b.MAXTOK):
        group = [(g, a) for _, step, g, a, _ in rows if step == k]
        if group:
            stats.append([k, len(group), sum(g == a for g, a in group)])
    return model(x, y, rows), checks, stats


@cache
def checked(file=DONE):
    trace.checked()
    doc = n.STORE.load(file, config())
    for a in ARMS:
        h = head(a)
        if h.stat().st_size != SIZE or checksum(h) != doc["hashes"][a]:
            raise ValueError("Changed residual weights")
    return doc


def run():
    if DONE.is_file():
        return checked()
    cfg = config()
    result = compute()
    if result != compute():
        raise ValueError("Nonrepeatable low-rank solve")
    weights, scores, steps = result
    ROOT.mkdir(parents=True, exist_ok=True)
    for a, w in weights.items():
        head(a).write_bytes(w)
    doc = {
        "hashes": {a: checksum(head(a)) for a in ARMS},
        "cosine": scores,
        "steps": steps,
    }
    n.STORE.save(DONE, cfg, doc, checked)
    print("Verified residual fits", scores, steps, flush=True)


def job():
    prev = z.f.job()
    return replace(
        prev,
        key="receipts-open-fit",
        marker=DONE,
        command=(*prev.command[:-1], "--open-receipts"),
        requires=(trace.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
