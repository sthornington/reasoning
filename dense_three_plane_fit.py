"""Recover missing residual features without editing the signed comparison."""

import math
import sys
from pathlib import Path

import dense_three_plane_capture as capture
import dense_three_relearn_fit as prior
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = capture.ROOT / "fit"
solver = prior.repair
BASE, RESET = prior.cap.fit.BASE, prior.cap.fit.RESET
RAW, MEAN, CODE, BOTH, FLIP, PC = METHODS = (
    "zero",
    "common",
    "format",
    "both",
    "reversed",
    "principal",
)
ORDER = (BASE, *METHODS, RESET)
CUTS = ("spared53", "spared26", "history26")
W = capture.W
EXTRA = 4 * 4 * W


def marker(cut):
    if cut not in CUTS:
        raise ValueError("Unknown recipient")
    return ROOT / (cut + ".json")


def head(cut, a):
    marker(cut)
    if a not in ORDER:
        raise ValueError("Unknown correction")
    return ROOT / (cut + "-" + (BASE if a == RESET else a) + ".head")


def source(cut, a):
    return prior.head(cut, prior.RAW if a in (BASE, RESET) else solver.SIGNAL)


def config(cut):
    return {
        "script": checksum(SCRIPT),
        "parents": [
            checksum(capture.SCRIPT),
            checksum(prior.SCRIPT),
            checksum(Path(solver.__file__)),
        ],
        "states": [read(capture.marker(a))["digest"] for a in (BASE, cut)],
        "fit": read(prior.marker(cut))["digest"],
        "cut": cut,
        "heads": [checksum(source(cut, a)) for a in (BASE, RAW)],
        "ridge": solver.RIDGE,
    }


def load(a):
    import numpy as np

    n = capture.old.N
    path = capture.stage(a).checked()
    data = np.fromfile(path, dtype="<f4", count=n * capture.STRIDE // 4).reshape(n, -1)
    if not np.isfinite(data).all():
        raise ValueError("Unusable final features")
    return data[:, :W].astype(float), data[:, -W:].astype(float)


def labels(qs):
    import numpy as np

    seen = set()
    for q in qs:
        key = (q.group, q.side, q.direction, q.code)
        if key in seen or q.code not in ("word", "ab", "ba"):
            raise ValueError("Code mismatch")
        seen.add(key)
    if not seen or len(seen) != 3 * len({k[:-1] for k in seen}):
        raise ValueError("Incomplete response triple")
    return np.array([1.0 if q.code == "word" else -0.5 for q in qs])


def directions(difference, axis, output):
    import numpy as np

    if (
        difference.ndim != 2
        or axis.shape != (len(difference),)
        or output.shape != (difference.shape[1],)
        or not np.all(np.isfinite(difference))
        or not np.linalg.norm(output) > 0
        or not np.isfinite(axis).all()
        or not axis @ axis > 0
        or abs(axis.sum()) > 1.0e-8
    ):
        raise ValueError("Bad response contrast")
    # No update can add to the existing comparison direction.
    v = output / np.linalg.norm(output)
    residual = difference - (difference @ v)[:, None] * v
    modes = np.stack([residual.mean(0), axis @ residual / (axis @ axis)])
    return residual, modes


def solve(x, delta, axis, output, guard):
    import numpy as np
    from scipy.linalg import eigh

    d, modes = directions(delta, axis, output)
    gram = d @ d.T
    vals, u = eigh(gram, subset_by_index=(len(d) - 2, len(d) - 1))
    if not vals[0] > 0:
        raise ValueError("No second residual direction")
    pcs = (u.T @ d) / np.sqrt(vals)[:, None]
    design = solver.project(x, guard)
    y = np.column_stack([np.ones(len(axis)), axis, d @ pcs.T])
    w = (design.T @ solver.solve(design @ design.T, y)).T
    fitted = {PC: np.vstack([w[2:], pcs])}
    for a, coeff in [(MEAN, [1, 0]), (CODE, [0, 1]), (BOTH, [1, 1]), (FLIP, [1, -1])]:
        fitted[a] = np.vstack([w[:2], modes * np.array(coeff)[:, None]])
    return {k: m.astype("<f4") for k, m in fitted.items()}


def checked(cut, file=None):
    doc = prior.local.STORE.load(file or marker(cut), config(cut))
    if set(doc) != set(ORDER[:-1]):
        raise ValueError("Missing projection")
    for a, (sha, leak, angle, err) in doc.items():
        dst = head(cut, a)
        old = source(cut, a).read_bytes()
        b = dst.read_bytes()
        if (
            len(b) != len(old) + EXTRA
            or not b.startswith(old)
            or checksum(dst) != sha
            or (a in (BASE, RAW)) != (not any(b[-EXTRA:]))
            or not 0 <= leak < 1e-4
            or not 0 <= angle < 1e-5
            or not 0 <= err < math.inf
        ):
            raise ValueError("Changed output or invalid diagnostic")
    if len({doc[a][0] for a in METHODS}) != len(METHODS):
        raise ValueError("Duplicate correction")
    return doc


def run(cut):
    if marker(cut).exists():
        return checked(cut)
    import numpy as np

    ROOT.mkdir(exist_ok=True, parents=True)
    prior.checked(cut)
    cfg = config(cut)
    x, r = load(cut)
    _, ref = load(BASE)
    n = prior.cap.ref.N
    protect = x[n:]
    output = np.frombuffer(source(cut, RAW).read_bytes(), "<f4", W, offset=16).astype(
        float
    )
    if not np.array_equal(
        output, np.frombuffer(source(cut, BASE).read_bytes(), "<f4", W, offset=16)
    ):
        raise ValueError("Changed comparison write vector")
    axis = labels(prior.cap.data.questions(prior.cap.data.TRAIN))
    diff = ref[:n] - r[:n]
    weights = solve(x[:n], diff, axis, output, protect)
    doc = {}
    for a in ORDER[:-1]:
        packed = weights.get(a, np.zeros((4, W), dtype="<f4"))
        path = head(cut, a)
        path.write_bytes(source(cut, a).read_bytes() + packed.tobytes())
        stored = (
            np.frombuffer(path.read_bytes()[-EXTRA:], "<f4").reshape(4, W).astype(float)
        )
        if not np.array_equal(stored, packed):
            raise ValueError("Stored factors changed")
        w, v = stored[:2].T, stored[2:]
        leak = float(np.max(np.abs((protect @ w) @ v)))
        angle = float(
            np.max(
                np.abs(v @ output)
                / np.maximum(
                    1.0e-30, np.linalg.norm(v, axis=1) * np.linalg.norm(output)
                )
            )
        )
        err = (
            0.0
            if a == BASE
            else float(np.linalg.norm(diff - (x[:n] @ w) @ v) / np.linalg.norm(diff))
        )
        doc[a] = [checksum(path), leak, angle, err]
        print("Verified factors", cut, a, leak, angle, err, flush=True)
    if cfg != config(cut):
        raise ValueError("Changed fitting inputs")
    prior.local.STORE.save(marker(cut), cfg, doc, lambda p: checked(cut, p))


def job(cut):
    from campaign import Work

    return Work(
        "readout-fit-" + cut,
        marker(cut),
        ("flock", ".local/readout-fit.lock", "./run-block-cut", "--readout-fit", cut),
        (prior.marker(cut), capture.marker(BASE), capture.marker(cut)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (name,) = sys.argv[1:]
        run(name)
