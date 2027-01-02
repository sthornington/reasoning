"""A protected rank-one change to the YES/NO rows of the compact policy."""

import random
import struct
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_operand_host as cap
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
panel, c, n = cap.panel, cap.c, cap.n
MODEL = cap.MODEL
ROOT = panel.ROOT / "edit"
DONE = ROOT / "manifest.json"
BASE, PLAIN, SAFE, SORTED, RANDOM, PERM, RESTORE = ARMS = (
    "before",
    "open",
    "protected",
    "ranked",
    "random",
    "flipped",
    "restore",
)
CHANGED = ARMS[1:-1]
SPARSE = 768
SEED = 900578
PENALTY = 0.05


def head(a):
    if a not in ARMS:
        raise ValueError("Unknown edit")
    return c.head(MODEL, c.DEEP) if a in (BASE, RESTORE) else ROOT / (a + ".head")


def config():
    return {
        "driver": checksum(SCRIPT),
        "panels": panel.validate(),
        "cpu": read(cap.marker(panel.TRAIN))["digest"],
        "base": read(c.fit_marker(MODEL))["digest"],
        "projection": checksum(head(BASE)),
        "guard": read(n.marker(MODEL))["digest"],
        "seed": SEED,
        "sparse": SPARSE,
        "alpha": PENALTY,
    }


def normalize(x):
    import numpy as np

    x = np.array(x, dtype=np.float64)
    lengths = np.linalg.norm(x, axis=1)
    if not np.isfinite(x).all() or min(lengths) <= 0:
        raise ValueError("Empty activation")
    return x / lengths[:, None]


def weights(a):
    import numpy as np

    return (
        np.frombuffer(head(a).read_bytes(), dtype="<f4", offset=4)
        .reshape(n.K, n.D + 1)
        .astype(float)
    )


def load_states(split):
    import numpy as np

    pos = cap.SITES.index(c.location(MODEL, c.DEEP))
    rows = len(panel.requests(split))
    m = np.memmap(
        cap.checked(split)[0], mode="r", dtype="<f4", shape=(rows, len(cap.SITES), n.D)
    )
    return normalize(m[:, pos])


def guard():
    import numpy as np

    m = np.memmap(n.checked(MODEL), mode="r", dtype="<f4", shape=(384, n.SITES, n.D))
    keep = [i for i, (kind, _) in enumerate(c.groups()) if kind != panel.q.MATH]
    if len(keep) != 336:
        raise ValueError("Bad guard rows")
    return normalize(m[keep, c.location(MODEL, c.DEEP)])


def subsets(x, contrast):
    import numpy as np

    # For the current readout, swapping one normalized coordinate changes
    # the logit margin by that coordinate's exact weighted difference.
    impacts = np.abs((x[1::2] - x[::2]) * contrast)
    effects = impacts.reshape(-1, 4, n.D).mean(axis=0)
    value = np.min(effects / effects.sum(axis=1, keepdims=True), axis=0)
    order = np.argsort(-value, kind="stable")[:SPARSE]
    return sorted(order.tolist()), sorted(
        random.Random(SEED).sample(range(n.D), SPARSE)
    )


def solve(x, anchors, target, protect):
    import numpy as np

    # Four times the loss weight on the paired difference relative to
    # its midpoint. Fit the residual against the old decision margin.
    def transform(z):
        return np.concatenate((z[1::2] - z[::2], (z[::2] + z[1::2]) / 2))

    design = transform(x)
    if protect:
        if anchors.shape[0] >= anchors.shape[1]:
            raise ValueError("No room for protected update")
        basis = np.linalg.qr(anchors.T, mode="reduced")[0]
        design -= (design @ basis) @ basis.T
    gram = design @ design.T
    ridge = PENALTY * float(np.trace(gram)) / len(gram)
    if not ridge > 1e-12:
        raise ValueError("Unidentifiable edit")
    delta = design.T @ np.linalg.solve(
        gram + ridge * np.eye(len(gram)), transform(target)
    )
    if protect:
        delta -= basis @ (basis.T @ delta)
        if np.max(np.abs(anchors @ delta)) > 1e-6:
            raise ValueError("Unprotected training decisions")
    return delta


def compute():
    import numpy as np

    c.checked(MODEL)
    base = weights(BASE)
    site = c.location(MODEL, c.DEEP)
    x = load_states(panel.TRAIN)
    g = guard()
    yy = np.array(
        [1 if panel.outcomes(r) == "YES" else -1 for r in panel.data()[panel.TRAIN]]
    )
    if not np.all(yy[::2] == -yy[1::2]):
        raise ValueError("Missing training pairs")
    w = base[0] - base[1]
    rank, control = subsets(x, w[:-1])
    signs = [1, -1] * (len(x) // 4)
    random.Random(SEED + 1).shuffle(signs)
    values = {}
    for arm in CHANGED:
        cols = rank if arm == SORTED else control if arm == RANDOM else list(range(n.D))
        idx = cols + [n.D]
        z = np.column_stack([x[:, cols], np.ones(len(x))])
        z0 = np.column_stack([g[:, cols], np.ones(len(g))])
        labels = yy * np.repeat(signs, 2) if arm == PERM else yy
        margin = x @ w[:-1] + w[-1]
        delta = solve(z, z0, labels - margin, arm != PLAIN)
        out = base.copy()
        out[0, idx] += delta / 2
        out[1, idx] -= delta / 2
        out = out.astype("<f4")
        update = out[0].astype(float) - out[1] - w
        impact = float(np.max(np.abs(g @ update[:-1] + update[-1])))
        if arm != PLAIN and impact > 1e-4:
            raise ValueError("Float32 edit escaped protection")
        actual = x @ update[:-1] + update[-1] + margin
        values[arm] = (
            c.prior.pack(site, out),
            [int((actual * yy > 0).sum()), impact, float(np.linalg.norm(update))],
        )
    return values, rank, control


def inspect(base, raw, allowed):
    import math

    if (
        len(raw) != n.HEAD
        or len(base) != n.HEAD
        or raw[:4] != base[:4]
        or raw[4 + 8 * (n.D + 1) :] != base[4 + 8 * (n.D + 1) :]
    ):
        raise ValueError("Unrelated action weight changed")
    row = struct.Struct("<" + str(n.D + 1) + "f")
    a, b = [row.unpack_from(base, 4 + i * row.size) for i in (0, 1)]
    u, v = [row.unpack_from(raw, 4 + i * row.size) for i in (0, 1)]
    allowed = set(allowed) | {n.D}
    for i, (j, k, l, m) in enumerate(zip(a, b, u, v, strict=True)):
        if (
            not math.isfinite(l + m)
            or (i not in allowed and (j, k) != (l, m))
            or abs((j + k) - (l + m)) > 2e-4
        ):
            raise ValueError("Bad action-row change")


@cache
def checked(file=DONE):
    c.checked(MODEL)
    cap.checked(panel.TRAIN)
    d = n.STORE.load(file, config())
    for a in CHANGED:
        if d["hash"][a] != checksum(head(a)):
            raise ValueError("Changed action weights")
        subset = d.get(a, range(n.D))
        if (
            len(subset) != (SPARSE if a in (RANDOM, SORTED) else n.D)
            or sorted(set(subset)) != list(subset)
            or max(subset) >= n.D
            or min(subset) < 0
        ):
            raise ValueError("Bad coordinates")
        inspect(head(BASE).read_bytes(), head(a).read_bytes(), subset)
    return d


def run():
    if DONE.is_file():
        return checked()
    cfg = config()
    result = compute()
    if result != compute():
        raise ValueError("Unstable numerical fit")
    weights, rank, control = result
    ROOT.mkdir(parents=True, exist_ok=True)
    for a, (raw, _) in weights.items():
        head(a).write_bytes(raw)
    payload = {
        "hash": {a: checksum(head(a)) for a in weights},
        "summary": {a: r[1] for a, r in weights.items()},
        SORTED: rank,
        RANDOM: control,
    }
    n.STORE.save(DONE, cfg, payload, checked)
    print("Verified numerical edits", payload["summary"], flush=True)


def job():
    base = c.prior.job(MODEL)
    return replace(
        base,
        key="operand-delta-fit",
        marker=DONE,
        command=(*base.command[:-2], "--operand-delta"),
        requires=(cap.marker(panel.OTHER), c.study().marker(MODEL, c.RESET)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) != 1:
            raise ValueError("Wrong fit")
        run()
