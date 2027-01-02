"""Identify a reusable comparison direction across layers with fresh subjects."""

import math
import sys
from pathlib import Path

import dense_three_negation_sort as prior
import dense_three_operator_states as states
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
fit = states.fit
ROOT = states.ROOT / "readouts"
WIDTHS = (176, 2816)
SITES = ("pooled", "operator", "space")
CONTEXT = "context"
ARMS = ("selected", "unbalanced", "shuffled", CONTEXT, "balanced context")
SPLIT = 12
SEED = 770219


def marker(c):
    if c not in fit.CUTS:
        raise ValueError("Unknown student")
    return ROOT / (c + ".json")


def config(c):
    return {
        "script": checksum(SCRIPT),
        "source": read(states.marker(c))["digest"],
        "fit": checksum(fit.SCRIPT),
        "prior": checksum(prior.SCRIPT),
        "fitting": checksum(fit.old.SCRIPT),
        "capture": checksum(states.SCRIPT),
    }


def normal(x, width):
    import numpy as np

    if width not in WIDTHS or x.shape[-1] != states.W:
        raise ValueError("Wrong input width")
    u = (x[..., 5::16] if width == 176 else x).astype(float)
    norm = np.linalg.norm(u, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or norm.min() <= 0:
        raise ValueError("Invalid residual")
    return u / norm


def position(z, p):
    import numpy as np

    if z.shape[-2] != 5:
        raise ValueError("Wrong positions")
    if p == CONTEXT:
        return np.concatenate([z[:, -2], z[:, -1], z[:, :3].mean(axis=1)], axis=1)
    if p == SITES[0]:
        return z[:, :4].mean(axis=1)
    if p not in SITES:
        raise ValueError("Unknown point")
    return z[:, -2 if p == SITES[1] else -1]


def cosine(a, b):
    import numpy as np

    a, b = a.astype(float), b.astype(float)
    if a.shape != b.shape:
        raise ValueError("Different references")
    q = (a * b).sum(axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    if not np.isfinite(q).all():
        raise ValueError("Invalid similarity")
    return [float(q.min()), float(q.mean())]


def solve(x, y, balance):
    import numpy as np

    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or set(y) != {-1.0, 1.0}
    ):
        raise ValueError("Unbalanced targets")
    weights = np.ones(len(y))
    if balance:
        for v in (-1.0, 1.0):
            rows = y == v
            weights[rows] = len(y) / (2 * rows.sum())
    center = weights @ x / len(y)
    bias = weights @ y / len(y)
    scale = np.maximum(np.sqrt(weights @ ((x - center) ** 2) / len(y)), 0.001)
    z = (x - center) * np.sqrt(weights[:, None]) / scale
    a = z @ z.T + np.eye(len(y)) * len(y) * fit.old.RIDGE
    w = (z.T @ np.linalg.solve(a, (y - bias) * np.sqrt(weights))) / scale
    return np.r_[w, bias - center @ w].astype("<f4")


def design(qs):
    import numpy as np

    if len(qs) != 384 or any(
        (q["unit"], q["word"], q["side"]) != (i // 16, i // 2 % 8, i % 2)
        for i, q in enumerate(qs)
    ):
        raise ValueError("Unmatched pair order")
    gate = np.array([fit.modifier(q) for q in qs])
    sign = np.tile([1.0, -1.0], 192)
    return sign * gate, gate


def predict(x, y, balance=True, shuffled=False):
    import numpy as np

    n = len(y)
    if n != 384 or len(x) != n:
        raise ValueError("Wrong design")
    units = np.arange(n) // 16
    words = np.arange(n) // 2 % 8
    out = np.empty(n)
    for k in range(8):
        train = (units < SPLIT) & (words != k)
        test = words == k
        t = y[train]
        if shuffled:
            order = np.random.default_rng(SEED + k).permutation(14)
            t = t.reshape(SPLIT, 14)[:, order].ravel()
        w = solve(x[train], t, balance)
        out[test] = x[test] @ w[:-1] + w[-1]
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite prediction")
    return out


def measures(root, gate, truth, modifier, held):

    sel = slice(192, None) if held else slice(0, 192)
    b, g, t, m = [v[sel].reshape(12, 8, 2) for v in (root, gate, truth, modifier)]
    base = b * t > 0
    paired = base.all(axis=2)
    y = t * m
    product = b * g * y > 0
    full = product.all(axis=2)
    other = b[:, :, ::-1] * g * y
    neg = b * g[:, :, ::-1] * y
    passing = full & ((other > 0) & (neg < 0)).all(axis=2)
    opposite = full & ((other < 0) & (neg > 0)).all(axis=2)
    return [
        int(v)
        for v in (
            base.sum(),
            paired.sum(),
            paired[:, prior.OPPOSITE].sum(),
            (g * m > 0).sum(),
            product.sum(),
            full.sum(),
            passing[:, prior.NEGATED].sum(),
            opposite[:, prior.OPPOSITE].sum(),
        )
    ]


def select(rows):
    if len(rows) != states.L * len(WIDTHS) * len(SITES):
        raise ValueError("Incomplete layer survey")
    return max(
        rows, key=lambda r: (r[3][2], r[3][1], -r[1], -r[0], -SITES.index(r[2]))
    )[:3]


def checked(c, file=None):
    doc = states.panel.STORE.load(file or marker(c), config(c))
    if {tuple(v[:3]) for v in doc["sites"]} != {
        (l, w, p) for l in range(states.L) for w in WIDTHS for p in SITES
    } or select(doc["sites"]) != doc["selection"]:
        raise ValueError("Incorrect selection")
    if set(doc["arms"]) != set(ARMS):
        raise ValueError("Missing control")
    for scores in [v[3] for v in doc["sites"]] + [
        v for pair in doc["arms"].values() for v in pair
    ]:
        fit.old.cap.f.f.prior.a.ensure_bounds(
            scores, [192, 96, 36, 192, 192, 96, 48, 36]
        )
        z, u, a, _, n, p, r, s = scores
        if u * 2 > z or a > u or 2 * p > n or r + s > p:
            raise ValueError("Impossible pair count")
    winner = next(v[3] for v in doc["sites"] if v[:3] == doc["selection"])
    if doc["arms"]["selected"][0] != winner:
        raise ValueError("Selection did not reproduce")
    for k in ("flat", "gpu"):
        low, mean = doc[k]
        if not -1.000001 <= low <= mean <= 1.000001 or not math.isfinite(mean):
            raise ValueError("Invalid diagnostic")
    return doc


def run(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    spec = config(c)
    mmap = np.memmap(
        states.checked(c), dtype="<f4", mode="r", shape=(states.COUNT, 14, 5, 2816)
    )
    raw = mmap[: states.N]
    flat = cosine(raw[list(states.FLAT)], mmap[-len(states.FLAT) :])
    ids = [i for i, _, _ in states.inputs()[: states.N]]
    earlier = np.fromfile(states.cap.checked(c), dtype="<f4", count=768 * 530).reshape(
        768, 530
    )[ids]
    if not np.array_equal(
        earlier[:, -2], np.asarray([len(x) for _, _, x in states.inputs()[: states.N]])
    ):
        raise ValueError("Predicted cutoff changed")
    ctx = position(normal(raw[:, 12], 176), CONTEXT)
    gpu = cosine(ctx, earlier[:, :528])
    if flat[1] < 0.98 or gpu[1] < 0.95:
        raise ValueError(("Unreliable replay", flat, gpu))
    qs = states.panel.examples()
    base, mod = design([qs[i] for i in ids])
    gate = predict(ctx, mod, False)
    rows = []
    for layer in range(states.L):
        for width in WIDTHS:
            z = normal(raw[:, layer], width)
            for site in SITES:
                x = position(z, site)
                values = predict(x, base)
                rows.append(
                    [layer, width, site, measures(values, gate, base, mod, False)]
                )
        print("Verified layer", layer, flush=True)
    choice = select(rows)
    layer, width, p = choice
    x = position(normal(raw[:, layer], width), p)
    arms = {}
    for a in ARMS:
        u = ctx if a in (CONTEXT, "balanced context") else x
        values = predict(u, base, a not in ("unbalanced", CONTEXT), a == "shuffled")
        arms[a] = [measures(values, gate, base, mod, k) for k in (False, True)]
    doc = {"sites": rows, "selection": choice, "arms": arms, "flat": flat, "gpu": gpu}
    if spec != config(c):
        raise ValueError("Inputs changed")
    ROOT.mkdir(exist_ok=True, parents=True)
    states.panel.STORE.save(marker(c), spec, doc, lambda p: checked(c, p))
    print("Selection", choice, "flat", flat, "GPU", gpu, "controls", arms, flush=True)


def job(c):
    from campaign import Work

    return Work(
        "operator-depth-probe-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--operator-depth", c),
        (states.marker(c),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
