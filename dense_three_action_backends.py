"""Separate generalization from differences in execution of a quantized model."""

import random
import struct
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_action_training as data
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
n, f, p, t = data.n, data.f, data.p, data.t
e, c = t.e, f.c
ROOT = data.ROOT / "matched"
DONE = ROOT / "verified.json"
BASE, OFFSET, LOCAL, POOL, JOINT, SHAM, RESET = ARMS = (
    "original",
    "bias",
    "cpu-fit",
    "pool",
    "project",
    "shuffled",
    "restore",
)
EDITS = ARMS[1:-1]
SEED = 198530
SITE = t.z.SITE


def head(a):
    if a not in ARMS:
        raise ValueError("Invalid platform study")
    return f.head(f.BASE) if a in (BASE, RESET) else ROOT / (a + ".head")


def config():
    data.checked()
    f.checked()
    return {
        "script": checksum(SCRIPT),
        "capture": read(data.marker())["digest"],
        "other": read(n.marker(f.MODEL))["digest"],
        "original": checksum(head(BASE)),
        "trainer": checksum(c.prior.SCRIPT),
        "labels": digest(c.labels()[c.DEEP]),
        "site": SITE,
        "seed": SEED,
    }


def shuffle(indices, kinds):
    groups = {}
    for i, j in enumerate(indices):
        groups.setdefault(kinds[j], []).append(i)
    order = list(range(len(indices)))
    rng = random.Random(SEED)
    for group in groups.values():
        perm = rng.sample(group, len(group))
        for u, v in zip(perm, perm[1:] + perm[:1], strict=True):
            order[u] = v
    return order


def fit(x, y, target, delta=None, penalty=0.001):
    import numpy as np

    center = (x.mean(axis=0) + y.mean(axis=0)) / 2
    bias = target.mean(axis=0)
    # Keep total loss weight per prompt fixed under pooling.
    if delta is None:
        design = np.concatenate([x - center, y - center]) / np.sqrt(2)
        values = np.concatenate([target - bias, target - bias]) / np.sqrt(2)
    else:
        design = (x + y) / 2 - center
        values = target - bias
        basis = np.linalg.qr(delta.T, mode="reduced")[0]
        design -= design @ basis @ basis.T
    w = design.T @ np.linalg.solve(
        design @ design.T + penalty * np.eye(len(design)), values
    )
    if delta is not None:
        w -= basis @ (basis.T @ w)
        if np.max(np.abs(delta @ w)) > 1e-8:
            raise ValueError("Failed to remove backend displacement")
    return np.column_stack([w.T, bias - center @ w]).astype("<f4")


def compute():
    import numpy as np

    src, gpu = data.checked()
    raw = np.memmap(src, mode="r", dtype="<f4", shape=(384, len(data.h.SITES), n.D))[
        :, data.h.SITES.index(SITE)
    ]
    other = np.memmap(gpu, mode="r", dtype="<f4", shape=(384, n.SITES, n.D))[:, SITE]
    labels = c.labels()[c.DEEP]
    keep = [j for j, k in enumerate(labels) if k >= 0]
    if (
        len(keep) != 324
        or c.prior.pack(SITE, c.prior.solve(other, labels)) != head(BASE).read_bytes()
    ):
        raise ValueError("Unmatched GPU fit")
    x, y = f.normalize(raw[keep]), f.normalize(other[keep])
    outcomes = np.eye(n.K)[np.asarray(labels)[keep]]
    control = shuffle(keep, c.groups())
    variant = f.weights(f.BASE)
    variant[:, -1] += (y - x).mean(axis=0) @ variant[:, :-1].T
    settings = {OFFSET: variant.astype("<f4"), LOCAL: c.prior.solve(raw, labels)}
    for a, diff in ((POOL, None), (JOINT, x - y), (SHAM, x[control] - y)):
        settings[a] = fit(x, y, outcomes, diff, c.prior.RIDGE)
    result = {}
    for a in ARMS[:-1]:
        w = settings[a] if a != BASE else f.weights(f.BASE)
        u, v = [s @ w[:, :-1].T + w[:, -1] for s in (x, y)]
        i, j = u.argmax(axis=1), v.argmax(axis=1)
        target = outcomes.argmax(axis=1)
        error = float(np.max(np.abs(u - v)))
        if a == JOINT and error > 1e-5:
            raise ValueError("Rounding broke protection")
        result[a] = (
            c.prior.pack(SITE, w.astype("<f4")),
            [
                int((i == target).sum()),
                int((j == target).sum()),
                int((i == j).sum()),
                error,
            ],
        )
    return result


@cache
def checked(file=DONE):
    doc = n.STORE.load(file, config())
    for a in ARMS[:-1]:
        h = head(a)
        if (
            checksum(h) != doc["files"][a]
            or h.stat().st_size != n.HEAD
            or struct.unpack_from("<i", h.read_bytes())[0] != SITE
        ):
            raise ValueError("Changed inference file")
    if len(set(doc["files"].values())) != len(ARMS) - 1:
        raise ValueError("Indistinguishable controls")
    return doc


def run():
    if DONE.exists():
        return checked()
    cfg = config()
    result = compute()
    if compute() != result or result[BASE][0] != head(BASE).read_bytes():
        raise ValueError("Unstable paired fits")
    ROOT.mkdir(parents=True, exist_ok=True)
    for a in EDITS:
        head(a).write_bytes(result[a][0])
    doc = {
        "files": {a: checksum(head(a)) for a in result},
        "stats": {a: v for a, (_, v) in result.items()},
    }
    n.STORE.save(DONE, cfg, doc, checked)
    print("Verified paired action fits", doc["stats"], flush=True)


def job():
    base = f.job()
    return replace(
        base,
        key="action-prefix-fit",
        marker=DONE,
        command=(*base.command[:-1], "--action-backends"),
        requires=(f.DONE, data.marker()),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
