"""Measure evidence readouts out of subject on saved final-layer activations."""

from pathlib import Path

import dense_evidence_states as states
import dense_three_finish as f
from binding_portable import checksum
from width_study import read

d, j = f.d, f.j
SCRIPT = Path(__file__)
ROOT = f.ROOT / "route"
READY = ROOT / "probes.json"
MODES = ("raw", "protected")
LIMITS = (384, 192, 192, 384, 192, 192, 384, 48)
N = states.HALF
BOUND = d.GUARDS - N


def config():
    return {
        "driver": checksum(SCRIPT),
        "data": read(states.READY)["digest"],
        "label_source": checksum(Path(states.__file__)),
        "finish": f.config(),
    }


def labels():
    import numpy as np

    panel = list(states.panel())[:N]
    if [v[0] for v in states.checked()[:N]] != d.inputs()[BOUND : d.GUARDS]:
        raise ValueError("Training prefix order changed")
    gold = np.array([("FACT", "WEB", "YES", "NO").index(q["gold"]) for q in panel])
    groups = np.arange(N) // 32
    above = np.array(
        [1 if "at least" in q["user"].splitlines()[0] else -1 for q in panel]
    )
    if not np.array_equal(groups, [q["index"] for q in panel]) or not np.array_equal(
        above, np.where(np.arange(N) // 8 % 2 == 0, 1, -1)
    ):
        raise ValueError("Wrong subject or direction")
    verdict = (gold == 2).astype(int) - (gold == 3)
    return np.c_[
        np.where(gold < 2, 1, -1),
        (gold == 0).astype(int) - (gold == 1),
        verdict,
        above,
        above * verdict,
    ]


def kernels(h, guards):
    import numpy as np

    gram = h @ h.T
    cross = guards @ h.T
    protected = guards @ guards.T
    protected.flat[:: len(protected) + 1] += np.diag(protected).mean() * 1.0e-10
    yield gram
    yield gram - cross.T @ np.linalg.solve(protected, cross)


def predict(kernel, targets):
    import numpy as np

    if (
        kernel.shape != (N, N)
        or targets.shape != (N, 5)
        or not np.isfinite(kernel).all()
    ):
        raise ValueError("Bad training data")
    pred = np.zeros_like(targets, dtype=float)
    for block in range(6):
        other = np.arange(N) // 64 != block
        system = kernel[other][:, other]
        system.flat[:: len(system) + 1] += np.diag(system).mean() * f.RIDGE
        pred[~other] = kernel[~other][:, other] @ np.linalg.solve(
            system, targets[other]
        )
    if not np.isfinite(pred).all():
        raise ValueError("Invalid readout")
    return pred


def scores(targets, pred):

    correct = targets * pred > 0
    hit = correct[:, 0] & (correct[:, 1] | correct[:, 2])
    combined = pred[:, 3] * pred[:, 4] * targets[:, 2] > 0
    return [
        int(x)
        for x in (
            *correct.sum(axis=0),
            combined.sum(),
            hit.sum(),
            hit.reshape(-1, 8)[:, :4].all(axis=1).sum(),
        )
    ]


def checked(file=READY):
    doc = j.c.load(file, config())
    if set(doc) != set(d.MODELS):
        raise ValueError("Missing deployment")
    for record in doc.values():
        if set(record) != set(MODES):
            raise ValueError("Missing comparator")
        for values in record.values():
            if any(
                type(v) != int or not 0 <= v <= limit
                for v, limit in zip(values, LIMITS, strict=True)
            ):
                raise ValueError("Impossible accuracy")
    return doc


def measure():
    import numpy as np

    if READY.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    y = labels()
    doc = {}
    for key in d.MODELS:
        x = f.data(key)[0]
        h = x[BOUND : d.GUARDS]
        guards = np.r_[x[:BOUND], x[d.GUARDS :]]
        doc[key] = {
            mode: scores(y, predict(kernel, y))
            for mode, kernel in zip(MODES, kernels(h, guards), strict=True)
        }
        print("Verified cross-validation", key, doc[key], flush=True)
    j.c.save(READY, cfg, doc, checked)


def job():
    from campaign import Work

    return Work(
        "three-route-probe",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-route"),
        (f.READY, states.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        measure()
