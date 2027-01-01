"""Distill teacher choices using the student's own pre-verdict slopes at a fixed size."""

from collections import defaultdict
from pathlib import Path

import dense_scale_context_fit as context
import dense_scale_response_solve as teach
import dense_scale_verdict_probe as p
from binding_portable import checksum
from width_study import read

d, j, v, w = p.d, p.j, p.v, p.w
c, b = v.c, d.b
SCRIPT = Path(__file__)
ROOT = v.ROOT / "fit"
READY = ROOT / "trained.json"
TEACH, TIE, SHUFFLE, MIRROR = "guide", "tie", "shuffle", "reverse"
EDITS = (TEACH, TIE, SHUFFLE, MIRROR)
RELOAD = "reload"
ZERO = w.ZERO


def files(m):
    if m in (ZERO, RELOAD):
        return d.files(ZERO)
    if m not in EDITS:
        raise ValueError("Unknown fit")
    return d.files(ZERO)[0], ROOT / (m + ".lora.gguf")


def deployment(m):
    if m in (ZERO, RELOAD):
        return d.deployment(ZERO)
    return c.W, checked()["refs"][m], files(m)


def config():
    return {
        "driver": checksum(SCRIPT),
        "capture": checksum(p.SCRIPT),
        "features": read(p.marker(p.TRAIN))["digest"],
        "axes": read(p.axes.READY)["digest"],
        "teacher": read(teach.t.marker(teach.t.s.TRAIN))["digest"],
        "labels": checksum(teach.SCRIPT),
        "guards": checksum(context.SCRIPT),
        "solver": checksum(context.solver.SCRIPT),
        "base": d.deployment(ZERO)[1],
        "writer": checksum(Path(b.a.__file__)),
    }


def outcomes(qs, votes):
    if not votes or any(x not in (-1, 1) for x in votes):
        raise ValueError("Missing teacher decision")
    return [
        vote * (-1 if q.code == "ba" else 1) for q, vote in zip(qs, votes, strict=True)
    ]


def targets(qs, correct, scores, slope):
    import numpy as np

    if (
        not np.isfinite(scores).all()
        or not np.isfinite(slope).all()
        or np.min(slope) <= 0
    ):
        raise ValueError("Nonpositive measured response")
    labels = np.asarray(correct, dtype=float)
    if (
        labels.shape != scores.shape
        or labels.shape != slope.shape
        or not np.all(np.abs(labels) == 1)
        or len(qs) != len(labels)
    ):
        raise ValueError("Mismatched signs")
    groups = defaultdict(list)
    for i, q in enumerate(qs):
        groups[q.kind, q.code, q.direction].append(i)
    shuffled = labels.copy()
    rng = np.random.default_rng(485921)
    for idx in groups.values():
        shuffled[idx] = rng.permutation(labels[idx])

    def change(sign):
        return np.clip((3 * sign - scores) / np.maximum(slope, 0.25), -4, 4)

    goal = change(labels)
    return {TEACH: goal, TIE: change(0.0), SHUFFLE: change(shuffled), MIRROR: -goal}


def solve(x, locked, y):
    import numpy as np

    basis, unique = context.solver.span(locked)
    clear = x - (x @ basis) @ basis.T
    kernel = clear @ clear.T
    ridge = float(np.trace(kernel) / (32 * len(x)))
    if not ridge > 1e-10:
        raise ValueError("Insufficient support")
    weights = clear.T @ np.linalg.solve(kernel + ridge * np.eye(len(x)), y)
    weights -= basis @ (basis.T @ weights)
    grad = clear.T @ (clear @ weights - y) + ridge * weights
    error = float(np.linalg.norm(grad) / np.linalg.norm(clear.T @ y))
    if (
        not np.isfinite(weights).all()
        or error > 1e-7
        or np.max(np.abs(locked @ weights)) > 1e-7
    ):
        raise ValueError("Unverified constrained solution")
    return weights, [unique, basis.shape[1], ridge, error]


def fitting():
    import numpy as np

    p.checked(p.TRAIN, verify=True)
    samples = v.sample(p.TRAIN)
    qs = v.training()[0]
    indices = [z[0] for z in samples]
    vote = outcomes(qs, teach.labels(qs))
    truth = [vote[i] for i in indices]
    width = d.h.width(d.SOURCE)
    raw = np.memmap(
        p.marker(p.TRAIN).with_suffix(".bin"),
        dtype="<f4",
        mode="r",
        shape=(len(samples), 4, p.STRIDE // 4),
    )
    features = raw[:, 0, : 4 * width].reshape(-1, 4, width).astype(float)
    axes = np.array([z[2] for z in samples])
    scores = raw[np.arange(len(samples)), :, -10 + 2 * axes].astype(float) - raw[
        np.arange(len(samples)), :, -9 + 2 * axes
    ].astype(float)
    slope = (scores[:, 1] - scores[:, 2]) / (2 * p.axes.STEP)
    aim = targets([qs[i] for i in indices], truth, scores[:, 0], slope)
    guards = np.vstack([context.feature_sets()[0], features[:, :-1].reshape(-1, width)])
    values = np.column_stack([aim[m][:, None] * np.eye(4)[axes] for m in EDITS[:-1]])
    x = features[:, -1]
    coeff, summary = solve(x, guards, values)
    matrices = dict(zip(EDITS[:-1], np.split(coeff, 3, axis=1), strict=True))
    matrices[MIRROR] = -matrices[TEACH]
    return x, guards, matrices, summary, values[:, :4]


def modified(base, left, directions):
    import numpy as np

    a = base[b.A].copy()
    out = base[b.B].copy()
    if (
        a.shape != (16, len(left))
        or out.shape != (d.f.W, 16)
        or left.shape[1] != 4
        or directions.shape != (4, d.f.W)
        or (np.any(a[4:]) and np.any(out[:, 4:]))
    ):
        raise ValueError("No unused slots")
    a[4:] = 0
    out[:, 4:] = 0
    a[4:8] = left.T * (16 / b.a.ALPHA)
    out[:, 4:8] = directions.T
    if not np.isfinite(a).all() or not np.isfinite(out).all():
        raise ValueError("Invalid stored values")
    return {**base, b.A: a, b.B: out}


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    ref = d.deployment(ZERO)[1]
    if (
        set(doc["refs"]) != set(EDITS)
        or len({ref["adapter"], *(x["adapter"] for x in doc["refs"].values())})
        != len(EDITS) + 1
    ):
        raise ValueError("Unexpected exports")
    for m, r in doc["refs"].items():
        if {**r, "adapter": ref["adapter"]} != ref or sum(
            x.stat().st_size for x in files(m)
        ) != ref["bytes"]:
            raise ValueError("Size drift")
        if verify:
            d.tr.r.t.a.verify(r, files(m))
        if not all(0 <= x < 1e-3 for x in doc["rounding"][m]):
            raise ValueError("Export lost its fit")
    if not 0 <= doc["residual"] < 1 or not 0 <= doc["solve"][-1] < 1e-7:
        raise ValueError("Invalid solve")
    return doc


def ratio(a, b):
    import numpy as np

    return float(np.sum(a * a) / np.sum(b * b))


def run():
    import numpy as np

    import bit_tensors

    if READY.is_file():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    d.checked(verify=True)
    ref = d.deployment(ZERO)[1]
    gg = bit_tensors.library()
    base = context.matrices(gg, ZERO)
    x, guards, matrices, summary, y = fitting()
    axes = np.asarray(p.axes.checked())
    refs, rounding = {}, {}
    for m, left in matrices.items():
        mats = modified(base, left, axes)
        path = files(m)[1]
        b.a.write(gg, path, mats)
        saved = gg.GGUFReader(str(path))
        if saved.fields["adapter.lora.alpha"].contents() != b.a.ALPHA:
            raise ValueError("Wrong scale")
        recovered = {r.name: r.data for r in saved.tensors}
        if set(recovered) != set(mats) or any(
            not np.array_equal(x0, recovered[k]) for k, x0 in mats.items()
        ):
            raise ValueError("Changed tensor")
        a, o = d.weights(recovered)
        actual = (x @ a) @ o
        desired = (x @ left) @ axes
        rounding[m] = [
            ratio(actual - desired, desired),
            ratio((guards @ a) @ o, desired),
        ]
        refs[m] = {**ref, "adapter": checksum(path)}
    doc = {
        "refs": refs,
        "rounding": rounding,
        "solve": summary,
        "residual": ratio(x @ matrices[TEACH] - y, y),
    }
    j.c.save(READY, cfg, doc, lambda file: checked(file, True))
    print("Stored verdict edits", rounding, summary, doc["residual"], flush=True)


def job():
    from campaign import Work

    return Work(
        "verdict-fit",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--scale-verdict-fit"),
        (p.marker(p.TRAIN), p.axes.READY, teach.t.marker(teach.t.s.TRAIN)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
