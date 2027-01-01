"""Locate the date from local activations and distance-independent name evidence."""

import sys
from pathlib import Path

import dense_three_subject_shift as s
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = s.ROOT / "pooled"
f, cap, d = s.f, s.cap, s.d
JOINT, LOCAL, POOL, OTHER = ORDER = ("combined", "local", "subject", "other")
N = 32


def marker(c):
    if c not in f.CUTS:
        raise ValueError("Unknown size")
    return ROOT / (c + ".json")


def path(c, a):
    if a not in ORDER:
        raise ValueError("Unknown fit")
    return ROOT / (c + "-" + a + ".f32")


def config(c):
    return {
        "source": checksum(SCRIPT),
        "held": checksum(s.SCRIPT),
        "initial": read(cap.marker(c))["digest"],
        "fields": read(s.marker(c))["digest"],
        "ridge": f.RIDGE,
    }


def features(x):
    import numpy as np

    if x.ndim != 3 or x.shape[-1] != 4 or not np.isfinite(x).all():
        raise ValueError("Bad contact map")
    # The four similarity traces are reused in two ways. All values within
    # three positions of the candidate retain their order. The earlier name
    # evidence loses its offset before the learned projection sees it.
    pad = np.pad(x, ((0, 0), (3, 3), (0, 0)))
    local = np.lib.stride_tricks.sliding_window_view(pad, 7, axis=1).transpose(
        0, 1, 3, 2
    )
    a, b = x[:, :-1, ::2], x[:, 1:, 1::2]
    pair = np.concatenate(((a + b) * 0.5, np.minimum(a, b)), axis=2)
    window = np.pad(np.maximum(pair, 0), ((0, 0), (16, 0), (0, 0)))
    pooled = np.lib.stride_tricks.sliding_window_view(window, 15, axis=1)[
        :, : x.shape[1]
    ].max(axis=-1)
    return np.concatenate((local.reshape(*x.shape[:2], 28), pooled), axis=2)


def learn(x, lengths, y):
    import numpy as np
    from scipy.optimize import minimize

    if (
        y.shape != (len(x), 2)
        or (y < 0).any()
        or (y >= lengths[:, None]).any()
        or (lengths > x.shape[1]).any()
    ):
        raise ValueError("Unmatched training targets")
    valid = np.arange(max(lengths))[None, :] < lengths[:, None]
    u = features(x)[:, : max(lengths)].astype(float)
    scale = np.maximum(np.std(u[valid], axis=0), 0.001)
    all_rows = u.reshape(-1, N) / scale
    ids = np.arange(len(x))

    def optimize(t, lo, hi):
        mat = np.ascontiguousarray(all_rows[:, lo:hi])

        def loss(w):
            z = (mat @ w).reshape(valid.shape)
            z[~valid] = -np.inf
            z -= z.max(axis=1, keepdims=True)
            p = np.exp(z)
            sums = p.sum(axis=1)
            error = np.mean(np.log(sums) - z[ids, t])
            p /= sums[:, None]
            p[ids, t] -= 1
            return error + 0.5 * f.RIDGE * (w @ w), mat.T @ p.ravel() / len(
                ids
            ) + f.RIDGE * w

        result = minimize(
            loss,
            np.zeros(hi - lo),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 400, "ftol": 1e-10, "gtol": 1e-7},
        )
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError("Unstable location fit")
        w = np.zeros(N, dtype="<f4")
        w[lo:hi] = result.x / scale[lo:hi]
        return w

    return {
        JOINT: optimize(y[:, 0], 0, 32),
        LOCAL: optimize(y[:, 0], 0, 28),
        POOL: optimize(y[:, 0], 28, 32),
        OTHER: optimize(y[:, 1], 0, 32),
    }


def predict(x, lens, weights):
    import numpy as np

    u = features(x)
    z = u.astype(float) @ np.stack([weights[k] for k in ORDER]).T
    z[np.arange(u.shape[1])[None, :] >= lens[:, None]] = -np.inf
    return dict(zip(ORDER, z.argmax(axis=1).T, strict=True))


def checked(c, file=None):
    import array
    import math

    doc = f.STORE.load(file or marker(c), config(c))
    if set(doc["rows"]) != set(ORDER) or doc["files"] != {
        a: checksum(path(c, a)) for a in ORDER
    }:
        raise ValueError("Changed pooled weights")
    for a in ORDER:
        w = array.array("f", path(c, a).read_bytes())
        if (
            len(w) != N
            or not all(map(math.isfinite, w))
            or (a == LOCAL and any(w[28:]))
            or (a == POOL and any(w[:28]))
        ):
            raise ValueError("Changed control support")
        rows = doc["rows"][a]
        if len(rows) != 2:
            raise ValueError("Incomplete evaluation")
        for v in rows:
            f.prior.a.ensure_bounds(v, [192] * 6 + [96, 96])
            old, new, both, gain, loss, stayed, mismatch, equal = v
            if (
                old != both + loss
                or new != both + gain
                or new != mismatch + equal
                or new + stayed > 192
                or old + gain > 192
            ):
                raise ValueError("Incorrect paired totals")
    return doc


def run(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    s.checked(c)

    def maps(file, n):
        rows = np.fromfile(file, dtype="<f4", count=(cap.SIZE // 4) * n).reshape(n, -1)
        return rows[:, 18:].reshape(n, cap.LENGTH, 4)

    x = maps(cap.checked(c), d.N)
    targets = f.targets()
    lengths = np.array([len(v) - 2 for v in d.inputs()])
    train = np.flatnonzero(targets[: d.TRAIN, 0] >= 0)
    if len(train) != 768:
        raise ValueError("Unregistered training histories")
    rows = learn(x[train], lengths[train], targets[train])
    ROOT.mkdir(parents=True, exist_ok=True)
    for a in ORDER:
        path(c, a).write_bytes(rows[a].tobytes())
    weights = {a: np.fromfile(path(c, a), dtype="<f4") for a in ORDER}
    held = np.r_[d.N - d.HELD : d.N, d.TRAIN : d.TRAIN + d.HELD]
    y = targets[held, 0]
    z = s.changed_targets(s.panel.before(), s.panel.checked()["prompts"], y)
    initial = predict(x[held], lengths[held], weights)
    shifted = predict(maps(s.verified(c), s.panel.N), lengths[held], weights)
    results = {a: s.comparisons(y, z, initial[a], shifted[a]) for a in ORDER}
    if config(c) != cfg:
        raise ValueError("Changed evidence")
    f.STORE.save(
        marker(c),
        cfg,
        {"rows": results, "files": {a: checksum(path(c, a)) for a in ORDER}},
        lambda p: checked(c, p),
    )
    print("Verified readout on both field orders", c, results, flush=True)


def job(c):
    from campaign import Work

    return Work(
        "subject-map-pool-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--subject-pool", c),
        (s.marker(c),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
