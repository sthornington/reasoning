"""Separate the initial activation from interior activations with a rank-one edit."""

import os
from pathlib import Path

import dense_initial_capture as cap
from binding_portable import checksum
from width_study import read

c, p, e, n = cap.c, cap.p, cap.e, cap.n
ROOT = cap.ROOT / "fits"
DONE = ROOT / "exports.json"
PROTECT, PLAIN, SHAM = ARMS = ("protected", "plain", "sham")
RIDGE = 1e-6
SEED = 829104


def key(k, arm):
    if k not in e.LAYOUTS or arm not in ARMS:
        raise ValueError("Unknown edit")
    return k + "-" + arm


def path(k, arm):
    return ROOT / (key(k, arm) + ".gguf")


def config():
    return {
        "program": checksum(Path(__file__)),
        "capture": [read(cap.marker(k))["digest"] for k in e.LAYOUTS],
        "layouts": read(e.DONE)["digest"],
        "ridge": RIDGE,
        "seed": SEED,
    }


def directions(x):
    """Project two queries away from unit-length noninitial training rows."""
    import numpy as np

    if (
        x.ndim != 3
        or x.shape[1] != cap.SAMPLES
        or not len(x)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid training sample")
    initial = x[:, 0].astype("d").mean(axis=0)
    y = x[:, 1:].reshape(-1, x.shape[-1]).astype("d")
    norm = np.linalg.norm(y, axis=1)
    if not (norm > 0).all() or not initial @ initial > 0:
        raise ValueError("Zero activation")
    y /= norm[:, None]
    gram = y @ y.T
    gram.flat[:: len(y) + 1] += RIDGE
    q = np.column_stack(
        [initial, np.random.default_rng(SEED).normal(size=len(initial))]
    )
    residual = q - y.T @ np.linalg.solve(gram, y @ q)
    anchor, noise = residual.T
    if not initial @ anchor > 1e-10 * (initial @ initial):
        raise ValueError("No stable initial direction")
    protected = anchor / (initial @ anchor)
    plain = initial / (initial @ initial)
    noise = noise - protected * (noise @ initial)
    if not np.linalg.norm(noise) > 1e-8:
        raise ValueError("Degenerate control")
    sham = noise * (np.linalg.norm(protected) / np.linalg.norm(noise))
    if not np.allclose(
        np.stack([protected, plain, sham]) @ initial, [1, 1, 0], atol=1e-9, rtol=0
    ):
        raise ValueError("Unexpected response")
    return initial, {PROTECT: protected, PLAIN: plain, SHAM: sham}


def edits(train, a):
    import numpy as np

    if a.ndim != 2 or a.shape[1] != train.shape[-1] or not np.isfinite(a).all():
        raise ValueError("Incompatible input rows")
    initial, dirs = directions(train)
    z = a.astype("d") @ initial
    matrices = {}
    for arm, d in dirs.items():
        weight = a.astype("d") - np.outer(z, d)
        rounded = weight.astype("<f2")
        if not np.isfinite(rounded).all() or np.array_equal(a, rounded):
            raise ValueError("Unusable update")
        matrices[arm] = rounded
    return matrices


def diagnostics(x, a, b, edited):
    """Analyze the reloaded repair at fixed held inputs in double precision."""
    import numpy as np

    def response(matrix):
        return ((x.astype("d") @ matrix.astype("d").T) * 0.25) @ b.astype("d").T

    before = response(a)
    after = response(edited)

    def power(y):
        return float(np.sum(y**2))

    return [
        power(after[:, 0]) / power(before[:, 0]),
        power((after - before)[:, 1:]) / power(before[:, 1:]),
        power((after - before)[:, -1]) / power(before[:, -1]),
        float(np.linalg.norm(edited.astype("d") - a) / np.linalg.norm(a.astype("d"))),
    ]


def files(dest=DONE):
    doc = c.load(dest, config())
    want = {key(k, arm) for k in e.LAYOUTS for arm in ARMS}
    if (
        set(doc["weights"]) != want
        or len(set(doc["weights"].values())) != len(want)
        or set(doc["checks"]) != want
    ):
        raise ValueError("Missing edits")
    for k in e.LAYOUTS:
        for arm in ARMS:
            rec = doc["checks"][key(k, arm)]
            if (
                len(rec) != 4
                or not all(0 <= a < 1e9 for a in rec)
                or path(k, arm).stat().st_size != e.path(k, 0).stat().st_size
            ):
                raise ValueError("Missing checks or unequal size")
        norms = [doc["checks"][key(k, arm)][-1] for arm in (PROTECT, SHAM)]
        if min(norms) <= 0 or abs(norms[0] / norms[1] - 1) > 0.01:
            raise ValueError("Unmatched control after rounding")
    return doc


def build():
    if DONE.exists():
        return files()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "4"
    import numpy as np

    import bit_tensors
    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    gg = bit_tensors.library()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    weights = {}
    checks = {}
    left, right = p.f.names(2)
    for k in e.LAYOUTS:
        cap.checked(k)
        p.verify(k)
        base = load(gg, e.path(k, 0))
        x = np.memmap(
            cap.marker(k).with_suffix(".bin"),
            dtype="<f4",
            mode="r",
            shape=(768, cap.SAMPLES, cap.WIDTH),
        )
        a, b = base[left][4:], base[right][:, 4:]
        if a.shape != (28, cap.WIDTH) or b.shape != (3072, 28):
            raise ValueError("Unexpected basis")
        for arm, edit in edits(x[:512], a).items():
            updated = base[left].copy()
            updated[4:] = edit
            expected = {**base, left: updated}
            file = path(k, arm)
            save_adapter(gg, file, expected, len(expected))
            back = load(gg, file)
            if (
                back.keys() != base.keys()
                or any(
                    base[name].tobytes() != back[name].tobytes()
                    for name in base
                    if name != left
                )
                or back[left][:4].tobytes() != base[left][:4].tobytes()
                or back[left][4:].tobytes() != edit.tobytes()
            ):
                raise ValueError("Changed unrelated factors")
            weights[key(k, arm)] = checksum(file)
            checks[key(k, arm)] = diagnostics(x[512:], a, b, back[left][4:])
            print("Initial edit", k, arm, checks[key(k, arm)], flush=True)
    c.save(DONE, cfg, {"weights": weights, "checks": checks}, files)


def job():
    from campaign import Work

    return Work(
        "initial-fit",
        DONE,
        ("./torch-run", "dense_initial_fit.py"),
        tuple(cap.marker(k) for k in e.LAYOUTS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
