"""Fit a transferable value change from paired activations of two compressed files."""

import math
import sys
from pathlib import Path

import dense_three_port_math as factors
import dense_three_tangent_trial as selected
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
src = selected.fit
prior, cap, START, W = src.prior, src.cap, src.START, src.W
ROOT = selected.study.ROOT / "transport-matched" / "heads"
BASE, RESET, ORDER, EDITS = factors.BASE, factors.RESET, factors.ORDER, factors.EDITS
MAIN, HISTORY, DEEP = prior.fitted.CUTS
DONORS = {HISTORY: MAIN, DEEP: MAIN, MAIN: DEEP}
CUTS = tuple(DONORS)
store = prior.fitted.local.STORE
N = cap.parent.ref.N


def marker(cut):
    if cut not in CUTS:
        raise ValueError("Unknown transfer target")
    return ROOT / (cut + ".json")


def head(cut, a):
    path = marker(cut)
    if a in (BASE, RESET):
        return prior.head(cut, START)
    if a not in EDITS:
        raise ValueError("Unknown transfer arm")
    return path.with_name(cut + "-" + a + ".head")


def config(cut):
    d = DONORS[cut]
    return {
        "script": checksum(SCRIPT),
        "programs": [
            checksum(Path(x.__file__))
            for x in (
                factors,
                factors.steps,
                factors.steps.solver,
                selected.source,
                prior.fitted,
                prior.fitted.sketch.tasks,
                cap.parent,
                cap.parent.data,
            )
        ],
        "donor": d,
        "target": cut,
        "inputs": [read(cap.parent.marker(a))["digest"] for a in (d, cut)],
        "controls": [read(prior.fitted.marker(a))["digest"] for a in (d, cut)],
        "start": checksum(head(cut, BASE)),
        "source": [checksum(src.head(d, a)) for a in (BASE, factors.steps.COMMON)],
        "frozen": read(selected.study.marker(d))["digest"],
        "ridge": factors.RIDGE,
        "seed": factors.SEED,
    }


def checked(cut, file=None):
    doc = store.load(file or marker(cut), config(cut))
    if (
        set(doc["files"]) != set(EDITS)
        or set(doc["stats"]) != set(EDITS)
        or len({v[0] for v in doc["files"].values()}) != len(EDITS)
    ):
        raise ValueError("Incomplete transfer controls")
    if not math.isclose(
        doc["stats"][factors.ANCHOR][-1], doc["stats"][factors.WRONG][-1], rel_tol=1e-8
    ):
        raise ValueError("Unmatched negative control")
    baseline = head(cut, BASE).read_bytes()
    for a, (sha, drift, spread) in doc["files"].items():
        p = head(cut, a)
        raw = p.read_bytes()
        e, n, f, m, w = doc["stats"][a]
        if (
            len(raw) != len(baseline)
            or raw == baseline
            or raw[: -16 * W] != baseline[: -16 * W]
            or checksum(p) != sha
            or not 0 <= drift < 1e-4
            or not 0 <= spread < 1e-6
            or not 0 <= e < math.inf
            or not 0 <= f < math.inf
            or not 0 < w < math.inf
            or not 0 <= n <= N
            or not 0 <= m <= N
        ):
            raise ValueError("Unexpected transfer file or diagnostic")
    return doc


def matrix(p):
    import numpy as np

    return np.frombuffer(p.read_bytes()[-32 * W :], "<f4").reshape(8, W).astype(float)


def states(cut):
    prior.fitted.checked(cut)
    x, h, guard = prior.fitted.load(cut)
    return x, h + x @ matrix(head(cut, BASE)).T, guard


def run(cut):
    if marker(cut).exists():
        return checked(cut)
    import numpy as np

    ROOT.mkdir(exist_ok=True, parents=True)
    d = DONORS[cut]
    selected.checked(d)
    selected.study.audit(d)
    cfg = config(cut)
    direction = matrix(src.head(d, factors.steps.COMMON)) - matrix(src.head(d, BASE))
    if np.any(direction[:4]) or np.max(np.abs(direction[4:] - direction[4])) > 1e-6:
        raise ValueError("Donor has no shared correction")
    dx, dh, _ = states(d)
    x, h, guard = states(cut)
    qs = cap.parent.data.questions(cap.parent.data.TRAIN)
    fold = prior.fitted.sketch.tasks.groups(qs)[2]
    strata = [(q.kind, q.direction, q.code) for q in qs]
    if x.shape != (N, W) or guard.shape != (96, W) or len(qs) != N:
        raise ValueError("Unexpected input set")
    weights, stats = factors.study(
        (dx, dh), (x, h, guard), direction[4:].mean(0), fold, strata
    )
    original = matrix(head(cut, BASE))
    doc = {"stats": stats, "files": {}}
    for a, v in weights.items():
        p = head(cut, a)
        tail = (original[4:] + v).astype("<f4")
        p.write_bytes(head(cut, BASE).read_bytes()[: -16 * W] + tail.tobytes())
        actual = (matrix(p) - original)[4:]
        drift = float(np.max(np.abs(guard @ actual.T)))
        spread = float(np.max(np.abs(actual - v)))
        doc["files"][a] = [checksum(p), drift, spread]
        print(cut, a, stats[a], drift, flush=True)
    if cfg != config(cut):
        raise ValueError("Transfer inputs changed")
    store.save(marker(cut), cfg, doc, lambda p: checked(cut, p))


def job(cut):
    from campaign import Work

    d = DONORS[cut]
    return Work(
        "port-fit-" + cut,
        marker(cut),
        ("flock", ".local/twin-fit.lock", "./run-block-cut", "--port-fit", cut),
        (
            selected.study.marker(d),
            prior.fitted.marker(cut),
            cap.parent.marker(cut),
            cap.parent.marker(d),
        ),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (name,) = sys.argv[1:]
        run(name)
