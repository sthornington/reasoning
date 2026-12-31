"""Minimize the worst scale-sensitive trajectory error with a linearized RMS endpoint."""

import math
from pathlib import Path

import dense_codes as codes
import dense_common_gain as g
from binding_portable import checksum
from width_study import read

t = g.t
SOURCE = g.SOURCE
ROOT = t.b.ROOT / "rescale"
DONE = ROOT / "fit.json"
FIT, MEAN, ROLL = ("joint", "mean", "roll")
MODES = (FIT, MEAN, ROLL)
EPS = 1e-5


def config():
    return {
        "code": checksum(Path(__file__)),
        "views": checksum(Path(codes.__file__)),
        "gain": checksum(Path(g.__file__)),
        "trace": read(t.tap(SOURCE))["digest"],
        "reference": read(t.c.SEEN)["digest"],
        "pack": read(t.pack.marker(SOURCE))["digest"],
    }


def raw(file, width):
    import numpy as np

    z = np.memmap(file, dtype="<f4", mode="r", shape=(768, 53 * width + 4))
    if file.stat().st_size != z.nbytes:
        raise ValueError("Wrong trace size")
    return z[:, :-4].reshape(768, 53, width)


def inputs():
    return raw(t.c.BINARY, 3072), raw(t.tap(SOURCE).with_suffix(".bin"), g.WIDTH)


def basis(z):

    matrix = z.reshape(len(z), -1)
    return [a.reshape(len(a), *z.shape[1:]) for a in codes.views(matrix)]


def norm(x, gain):
    import numpy as np

    return x * gain / np.sqrt((x * x).mean(axis=1, keepdims=True) + EPS)


def tangent(x, gain, dots, directions, index):
    import numpy as np

    square = (x * x).mean(axis=1, keepdims=True) + EPS
    corr = dots / (x.shape[1] * square)
    return (directions - corr[:, :, None] * x[:, None, index]) * (
        gain[index] / np.sqrt(square)
    )[:, None, :]


def quadratic(writes, err):
    # Contributions accumulate up to each target depth. No later write can affect an earlier tap.
    import numpy as np

    n, l, h = writes.shape
    if err.shape[0] != n or err.shape[2] != h or err.shape[1] not in (l, 1):
        raise ValueError("Unpaired residuals")
    v = writes.transpose(0, 2, 1).reshape(-1, l)
    gram = v.T @ v
    inverse = 1 / (np.einsum("ijk,ijk->j", err, err) * err.shape[1])
    if err.shape[1] == 1:
        return gram * inverse[0], (v.T @ err.ravel()) * inverse[0]
    after = np.cumsum(inverse[::-1])[::-1]
    rhs = np.cumsum((err * inverse[None, :, None])[:, ::-1, :], axis=1)[:, ::-1, :]
    return gram * np.minimum.outer(after, after), np.einsum("ijk,ijk->j", writes, rhs)


def solve(terms):
    import numpy as np

    A, b = map(np.array, zip(*terms, strict=True))
    if (
        A.ndim != 3
        or A.shape[:2] != b.shape
        or not np.isfinite(A).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Bad quadratic")
    w = np.ones(len(A)) / len(A)
    penalty = 0.1 * np.diag(np.diag(A.mean(0)))
    best = None
    for step in range(320):
        u = np.linalg.solve(np.einsum("i,ijk->jk", w, A) + penalty, w @ b)
        u = np.clip(u, -0.25, 0.25)
        error = np.einsum("ijk,j,k->i", A, u, u) - 2 * b @ u
        if best is None or error.max() < best[0]:
            best = (error.max(), u.copy())
        w *= np.exp((error - error.max()) * 40 / np.sqrt(1 + 0.1 * step))
        w /= w.sum()
    return best


def fit(parent, student, gain):
    import numpy as np

    if len(parent) != 512 or len(student) != 512:
        raise ValueError("Training split only")
    keep = g.shared()
    idx = keep[::4]
    x = student[:, 51].astype(float)
    if not np.allclose(norm(x, gain), student[:, 52], rtol=1e-4, atol=1e-5):
        raise ValueError("Final normalization mismatch")
    prod = np.zeros((512, 52))
    for i in range(52):
        prod[:, i] = np.einsum("ij,ij->i", student[:, i][:, keep], x[:, keep])
    states = np.take(student[:, :52], idx, axis=2).astype(float)
    D = np.diff(states, axis=1)
    error = np.take(parent[:, 1:52], idx, axis=2) - states[:, 1:]
    derivatives = tangent(x, gain, np.diff(prod, axis=1), D, idx)
    target = np.take(parent[:, 52:53], idx, axis=2).astype(float) - np.take(
        student[:, 52:53], idx, axis=2
    )
    terms = []
    for a, b in zip(basis(D), basis(error), strict=True):
        terms.append(quadratic(a, b))
        terms.append(quadratic(a, b[:, -1:]))
    for j, r in zip(basis(derivatives), basis(target), strict=True):
        terms.append(quadratic(j, r))
    if len(terms) != 24:
        raise ValueError("Wrong set of views")
    return solve(terms)


def relative(parent, before, after):

    result = []
    for old, new in zip(
        codes.views(before - parent), codes.views(after - parent), strict=True
    ):
        result.append(
            float(1 - (new.ravel() @ new.ravel()) / (old.ravel() @ old.ravel()))
        )
    return result


def predict(parent, student, gain, weights):
    import numpy as np

    keep = g.shared()
    end = student[:, 51].astype(float)
    terms = np.column_stack(list(weights.values()))
    accum = np.zeros((len(student), len(keep), len(terms.T)))
    last = student[:, 0][:, keep].astype(float)
    for i, u in enumerate(terms):
        current = student[:, i + 1][:, keep].astype(float)
        accum += (current - last)[:, :, None] * u
        last = current
    ref = parent[:, 52][:, keep].astype(float)
    base = norm(end, gain)[:, keep]
    result = {}
    for j, key in enumerate(weights):
        changed = end.copy()
        changed[:, keep] += accum[:, :, j]
        result[key] = relative(ref, base, norm(changed, gain)[:, keep])
    return result


def checked(file=DONE):
    data = t.c.load(file, config())
    u = data["edits"]
    if set(u) != set(MODES) or any(
        len(a) != 51 or not all(abs(q) <= 0.25 for q in a) for a in u.values()
    ):
        raise ValueError("Invalid scales")
    if u[ROLL] != u[FIT][-14:] + u[FIT][:-14] or any(
        abs(v - sum(u[FIT]) / 51) > 1e-12 for v in u[MEAN]
    ):
        raise ValueError("Changed controls")
    if set(data["check"]) != set(MODES) or any(
        len(row) != 8 or not all(math.isfinite(z) for z in row)
        for row in data["check"].values()
    ):
        raise ValueError("Invalid estimates")
    return data


def run():
    import numpy as np

    import bit_tensors

    if DONE.is_file():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    t.verify(SOURCE)
    t.c.checked()
    t.recorder().checked(t.CONTROL, SOURCE)
    source = t.paths(SOURCE)[0]
    gain = g.gain(bit_tensors.library(), source)[0].astype(float)
    parent, student = inputs()
    loss, vector = fit(parent[:512], student[:512], gain)
    edits = {
        FIT: vector.tolist(),
        MEAN: [float(vector.mean())] * 51,
        ROLL: np.roll(vector, 14).tolist(),
    }
    print(
        "Fitted worst change",
        loss,
        "scale offsets",
        vector.min(),
        vector.max(),
        flush=True,
    )
    check = predict(parent[512:], student[512:], gain, edits)
    print("Relative improvements", check, flush=True)
    t.c.save(DONE, cfg, {"edits": edits, "worst": float(loss), "check": check}, checked)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
