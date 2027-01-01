"""Replace the existing eight-row correction using only paired calibration states."""

import math
import struct
import sys
from pathlib import Path

import dense_three_relearn_capture as cap
import dense_three_relearn_math as repair
import dense_three_sketch_fit as sketch
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = cap.ROOT / "weights"
local = sketch.local
teacher = local.prior.teacher
transfer = local.prior.source.transfer
CUTS = cap.CUTS
RAW = repair.RAW
METHODS = repair.METHODS


def marker(cut):
    if cut not in CUTS:
        raise ValueError("Unregistered student")
    return ROOT / (cut + ".json")


def head(cut, method):
    marker(cut)
    if method == RAW:
        return local.head(local.FULL)
    if method not in METHODS:
        raise ValueError("Unknown edit")
    return ROOT / (cut + "-" + method + ".head")


def config(cut):
    return {
        "script": checksum(SCRIPT),
        "deps": [
            checksum(z.SCRIPT) for z in (cap, sketch, teacher, local, sketch.tasks)
        ],
        "solvers": [checksum(Path(z.__file__)) for z in (repair, transfer)],
        "teacher": read(teacher.READY)["digest"],
        "site": teacher.SITE,
        "intact": read(cap.marker(cap.BASE))["digest"],
        "student": read(cap.marker(cut))["digest"],
        "start": checksum(head(cut, RAW)),
        "cut": cut,
        "ridge": repair.RIDGE,
    }


def checked(cut, file=None):
    doc = local.STORE.load(file or marker(cut), config(cut))
    raw = head(cut, RAW).read_bytes()
    base = cap.head().read_bytes() + struct.pack("<ii", 4, 4)
    if (
        not raw.startswith(base)
        or len(raw) != len(base) + 32 * sketch.W
        or set(doc["weights"]) != set(METHODS)
        or set(doc["held"]) != {RAW, *METHODS}
        or len({v[0] for v in doc["weights"].values()}) != len(METHODS)
    ):
        raise ValueError("Unmatched projection")
    for a in (RAW, *METHODS):
        d, e, n = doc["held"][a]
        if not (0 <= d < math.inf and 0 <= e < math.inf and 0 <= n <= cap.ref.N):
            raise ValueError("Invalid grouped prediction")
        if a == RAW:
            continue
        sha, drift = doc["weights"][a]
        file = head(cut, a)
        new = file.read_bytes()
        if (
            checksum(file) != sha
            or not new.startswith(base)
            or len(new) != len(raw)
            or new == raw
            or not 0 <= drift < 1.0e-4
        ):
            raise ValueError("Unexpected stored edit")
    return doc


def load(cut):
    import numpy as np

    path = cap.stage(cut).checked()
    rows = (
        np.fromfile(path, dtype="<f4", count=cap.N * (sketch.W + 12))
        .reshape(cap.N, -1)
        .astype(float)
    )
    x, u, g, product = np.split(rows, [sketch.W, sketch.W + 4, sketch.W + 8], axis=1)
    if not np.isfinite(rows).all() or not np.allclose(
        product, g * np.exp(-np.logaddexp(0.0, -g)) * u, rtol=2e-4, atol=2e-4
    ):
        raise ValueError("Incorrect comparison inputs")
    return x[: cap.ref.N], np.column_stack((g, u))[: cap.ref.N], x[cap.ref.N :]


def fit(cut):
    if marker(cut).is_file():
        return checked(cut)
    import numpy as np

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(cut)
    x, h, protect = load(cut)
    original, intact, _ = load(cap.BASE)
    prefix, w = sketch.load_weights()
    qs = cap.data.questions(cap.data.TRAIN)
    fold = sketch.tasks.groups(qs)[2]
    goal = intact + original @ w
    if not np.allclose(repair.signal_and_jacobian(goal)[0], sketch.signal(goal)):
        raise ValueError("Changed target computation")
    targets = transfer.targets(qs, teacher.questions(), teacher.checked())[:, :3]
    held, delta = repair.study(x, h, w, goal, targets, protect, fold)
    print("Baseline", cut, held[RAW], flush=True)
    files = {}
    for a in METHODS:
        p = head(cut, a)
        new = (w + delta[a]).T.astype("<f4")
        if not np.isfinite(new).all():
            raise ValueError("Nonfinite correction")
        p.write_bytes(prefix + struct.pack("<ii", 4, 4) + new.tobytes())
        actual = np.fromfile(p, dtype="<f4", offset=len(prefix) + 8).reshape(
            8, sketch.W
        )
        if not np.array_equal(actual, new):
            raise ValueError("Correction changed after reopening")
        drift = float(np.max(abs(protect @ (actual.T - w))))
        files[a] = [checksum(p), drift]
        print("Verified", cut, a, held[a], drift, flush=True)
    if cfg != config(cut):
        raise ValueError("Changed targets")
    local.STORE.save(
        marker(cut), cfg, {"weights": files, "held": held}, lambda p: checked(cut, p)
    )


def job(cut):
    from campaign import Work

    return Work(
        "relearn-fit-" + cut,
        marker(cut),
        ("flock", ".local/relearn-fit.lock", "./run-block-cut", "--relearn", cut),
        (cap.marker(cap.BASE), cap.marker(cut), teacher.READY, local.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (name,) = sys.argv[1:]
        fit(name)
