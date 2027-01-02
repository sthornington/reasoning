"""Rank paired changes under the training metric and fold the edits into nine action rows."""

from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_action_exit_surgery as surgery
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
m = surgery.m
a, f, n = m.a, m.f, m.n
ROOT = a.ROOT / "sorted"
DONE = ROOT / "rows.json"
LEAD, WEAK, WORD, SHAM = FRAMES = ("leading", "weak", "wording", "shuffled")
BOOST, DROP, REVERSE = "gain", "drop", "reverse"
EDITS = (BOOST, DROP, REVERSE, WEAK, WORD, SHAM)
ARMS = (m.BASE, *EDITS, surgery.FIT)
RANK = 16
SEED = 470011
GAIN = 3.0


def head(d, arm):
    if d not in a.DEPTHS or arm not in ARMS:
        raise ValueError("Invalid sorted response condition")
    if arm == m.BASE:
        return f.head(d, arm)
    if arm == surgery.FIT:
        return surgery.head(d, arm)
    return ROOT / f"{arm}-{d}.head"


def config():
    surgery.checked()
    return {
        "script": checksum(SCRIPT),
        "fit": read(f.marker(m.BASE))["digest"],
        "previous": read(surgery.DONE)["digest"],
        "rank": RANK,
        "seed": SEED,
    }


def index():
    import numpy as np

    pairs = [f.labels(s) for s in (a.TRAIN, *a.DEV)]
    y = np.array([v[0] for v in pairs])
    if pairs[1][1] != pairs[2][1]:
        raise ValueError("Different terminal indices")
    left, right = np.array(pairs[1][1]).reshape(-1, 2).T
    same = (y[1] >= 0) & (y[1] == y[2])
    keep = same[left] & same[right] & (y[1, left] != y[1, right])
    ii = np.cumsum(y >= 0).reshape(y.shape) - 1
    groups = [v.skill for v, ok in zip(a.panel(a.DEV[0])[::2], keep, strict=True) if ok]
    if len(groups) != 138 or ii[-1, -1] != 992:
        raise ValueError("Different matched teacher support")
    ids = np.array(
        [np.column_stack([ii[k, left[keep]], ii[k, right[keep]]]) for k in (1, 2)]
    )
    if len(np.unique(ids)) != ids.size:
        raise ValueError("Repeated members")
    return ids, within_skill(groups)


def within_skill(groups):
    import numpy as np

    rng = np.random.default_rng(SEED)
    order = np.arange(len(groups))
    for group in sorted(set(groups)):
        members = rng.permutation(np.flatnonzero(np.array(groups) == group))
        if len(members) < 2:
            raise ValueError("Cannot derange this skill")
        order[members] = np.roll(members, 1)
    return order


def differences(x):
    ids, perm = index()
    left, right = ids.transpose(2, 0, 1)
    u, v = x[left] - x[right]
    return {LEAD: (u + v) / 2, WORD: (u - v) / 2, SHAM: (u + v[perm]) / 2}


def metric(z, v):
    return z.T @ (z @ v) + f.ALPHA * v


def axes(z, d, ranks, rank=RANK):
    """Use the sample-space inverse and diagonalize only the contrast Gram matrix."""
    import numpy as np

    if rank < 1 or set(ranks) - {LEAD, WEAK, WORD, SHAM}:
        raise ValueError("Invalid frame request")
    h = np.linalg.solve(z @ z.T + f.ALPHA * np.eye(len(z)), z @ d.T)
    solve = (d.T - z.T @ h) / f.ALPHA
    gram = d @ solve
    values, u = np.linalg.eigh((gram + gram.T) / 2)
    keep = np.flatnonzero(values > max(1.0e-12, values[-1] * 1.0e-10))
    if len(keep) < rank * len(ranks):
        raise ValueError("Insufficient responsive directions")
    out = {}
    for arm in ranks:
        ids = keep[:rank] if arm == WEAK else keep[::-1][:rank]
        spectrum = values[ids]
        q = solve @ (u[:, ids] / np.sqrt(spectrum))
        dual = metric(z, q)
        if not (
            np.allclose(q.T @ dual, np.eye(rank), atol=1e-8, rtol=0)
            and np.allclose(d.T @ (d @ q), dual * spectrum, atol=1e-8, rtol=1e-7)
        ):
            raise ValueError("Invalid generalized eigenvectors")
        out[arm] = (q, dual, spectrum)
    return out


def frames(x):
    z = x - x.mean(0)
    out = {}
    for key, d in differences(x).items():
        out.update(axes(z, d, (LEAD, WEAK) if key == LEAD else (key,)))
    return out


def component(centered, basis):
    q, dual, _ = basis
    return (centered @ q) @ dual.T


def interventions(x, w, models):
    import numpy as np

    mean = x.mean(0)
    z = x - mean
    core = w[:, :-1]
    parts = {}
    energy = {}
    for arm, (q, dual, _) in models.items():
        coeff = core @ dual
        parts[arm] = coeff @ q.T
        energy[arm] = np.linalg.norm(coeff)
        if energy[arm] <= 1.0e-12:
            raise ValueError("Zero strength")
    total = GAIN * energy[LEAD]
    for arm in EDITS:
        name = arm if arm in models else LEAD
        factor = {BOOST: GAIN, DROP: -1.0, REVERSE: -2.0}.get(arm, total / energy[name])
        change = factor * parts[name]
        size = np.sqrt(np.sum((z @ change.T) ** 2) + f.ALPHA * np.sum(change**2))
        if not np.isclose(size, abs(factor) * energy[name], rtol=1e-8):
            raise ValueError("Response size mismatch")
        new = w + np.column_stack([change, -change @ mean])
        yield arm, new, name, float(factor), float(size)


def score_check(x, w, after, model, gain):
    import numpy as np

    changed = x + gain * component(x - x.mean(0), model)
    results = m.predict(x, after)
    if not np.allclose(
        results, m.predict(changed, w), rtol=0, atol=2.0e-6
    ) or not np.allclose(results.mean(0), m.predict(x, w).mean(0), atol=2.0e-6, rtol=0):
        raise ValueError("Reopened weight edit differs from activation intervention")


def compute(d):
    import numpy as np

    x = f.training(d)[0]
    w = f.weights(d, m.BASE)
    modes = frames(x)
    rows = {}
    for arm, edited, name, mult, size in interventions(x, w, modes):
        blob = f.c.prior.pack(d - 1, edited.astype("<f4"))
        restored = (
            np.frombuffer(blob, dtype="<f4", offset=4)
            .reshape(n.K, n.D + 1)
            .astype(float)
        )
        score_check(x, w, restored, modes[name], mult)
        values = modes[name][2]
        rows[arm] = (blob, [name, mult, size, float(values.min()), float(values.max())])
    return rows


@cache
def checked(path=DONE):
    import math
    import struct

    files = n.STORE.load(path, config())
    hashes = set()
    for d in a.DEPTHS:
        for arm in EDITS:
            dest = head(d, arm)
            sha, kind, gain, size, lo, hi = files[dest.name]
            if (
                sha in hashes
                or sha != checksum(dest)
                or dest.stat().st_size != n.HEAD
                or struct.unpack_from("<i", dest.read_bytes())[0] != d - 1
                or kind not in FRAMES
                or not (
                    math.isfinite(gain)
                    and 0 < size < math.inf
                    and 0 < lo <= hi < math.inf
                )
            ):
                raise ValueError("Invalid sorted weights")
            hashes.add(sha)
            if arm in (WEAK, WORD, SHAM) and not math.isclose(
                size, files[head(d, BOOST).name][3], rel_tol=1.0e-8
            ):
                raise ValueError("Unmatched positive gain")
    return files


def run():
    if DONE.exists():
        return checked()
    cfg = config()
    ROOT.mkdir(exist_ok=True, parents=True)
    files = {}
    for d in a.DEPTHS:
        result = compute(d)
        if result != compute(d):
            raise ValueError("Unstable sorting")
        for arm, (data, stats) in result.items():
            path = head(d, arm)
            path.write_bytes(data)
            files[path.name] = [checksum(path), *stats]
        print("Sorted directions", d, flush=True)
    n.STORE.save(DONE, cfg, files, checked)


def job():
    return replace(
        m.job(),
        key="portable-exit-sort-fit",
        marker=DONE,
        command=(*m.job().command[:-1], SCRIPT.name),
        requires=(surgery.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
