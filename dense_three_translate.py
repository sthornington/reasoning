"""Transfer Joint's 25 continuous decision scores into the compact output head."""

import math
from pathlib import Path

import dense_three_translate_trace as trace
from binding_portable import checksum
from width_study import read

t, x, e = trace.t, trace.x, trace.e
SCRIPT = Path(__file__)
ROOT = trace.ROOT
READY = ROOT / "weights.json"
BASE, GATE, CHOICE, BOTH, WRONG, RESET = ORDER = (
    "throughout",
    "detector",
    "coordinates",
    "matched",
    "shifted",
    "restore",
)
ARMS = ORDER[1:-1]
RIDGE = 0.01
ROWS = 25
SECTIONS = (384, 744, 1632, 384, 960, 1104)


def original():
    return e.path(e.BOTH)


def path(arm):
    if arm not in ORDER:
        raise ValueError("Unknown readout")
    return original() if arm in (BASE, RESET) else ROOT / (arm + ".bin")


def config():
    return {
        "driver": checksum(SCRIPT),
        "capture": checksum(trace.SCRIPT),
        "states": [read(trace.marker(k))["digest"] for k in trace.MODELS],
        "file": trace.gate.deployment(trace.CUT)[1],
        "head": e.checked()["files"][e.BOTH],
        "projection": checksum(e.e.SCRIPT),
        "ridge": RIDGE,
    }


def wrong_indices():
    import numpy as np

    start = 0
    wrong = []
    for n in SECTIONS:
        wrong.extend(np.roll(np.arange(n) + start, n // 2 + 1))
        start += n
    wrong = np.asarray(wrong)
    if sorted(wrong) != list(range(trace.N)) or (wrong == np.arange(trace.N)).any():
        raise ValueError("Incomplete displacement")
    return wrong


def features(model):
    import numpy as np

    states = []
    for path in trace.checked(model):
        raw = np.memmap(path, dtype="<f4", mode="r", shape=(trace.PART, trace.D + 3))
        if not np.isfinite(raw).all() or not (raw[:, -3] > 0).all():
            raise ValueError("Invalid normalization")
        states.append(t.f.gate.normalize(raw[:, : trace.D].astype(float)))
    z = np.vstack(states)
    if z.shape != (trace.N, trace.D):
        raise ValueError("Unexpected task exposures")
    return z


def learn(small, teacher, old, wrong, ridge=RIDGE):
    import numpy as np

    if (
        small.shape != teacher.shape
        or small.ndim != 2
        or small.shape[1] != old.shape[1]
        or sorted(wrong) != list(range(len(small)))
        or np.any(wrong == np.arange(len(small)))
    ):
        raise ValueError("Mismatched readout training states")
    goal = teacher @ old.T
    prior = small @ old.T
    residual = np.column_stack((goal - prior, goal[wrong] - prior))
    delta = e.e.projection(small, residual, ridge)
    return tuple(
        np.ascontiguousarray(old + d.T, dtype="<f4") for d in np.hsplit(delta, 2)
    )


def splice(parent, arm, matched, shifted):
    _, start, stride = e.refit.boundaries(parent)
    if (
        arm not in ARMS
        or len(matched) != ROWS * stride
        or len(shifted) != ROWS * stride
        or len(parent) != start + ROWS * stride
    ):
        raise ValueError("Wrong head dimensions")
    if arm == GATE:
        return parent[:-stride] + matched[-stride:]
    if arm == CHOICE:
        return parent[:start] + matched[:-stride] + parent[-stride:]
    return parent[:start] + (matched if arm == BOTH else shifted)


def errors(pred, goal):
    import numpy as np

    out = []
    for z in (slice(1128, 2760), slice(3144, 4104), slice(4104, 5208)):
        for cols in (slice(0, 24), slice(24, 25)):
            out.append(float(np.sqrt(np.mean((pred[z, cols] - goal[z, cols]) ** 2))))
    return out


def checked(file=READY):
    cfg = config()
    doc = t.j.c.load(file, cfg)
    parent = original().read_bytes()
    _, start, _ = e.refit.boundaries(parent)
    files = doc["files"]
    if (
        set(files) != set(ARMS)
        or len(set(files.values()) | {cfg["head"]}) != len(ARMS) + 1
        or set(doc["rmse"]) != {BASE, BOTH, WRONG}
    ):
        raise ValueError("Missing trained control")
    matched, shifted = (path(arm).read_bytes()[start:] for arm in (BOTH, WRONG))
    for arm in ARMS:
        if checksum(path(arm)) != files[arm] or path(arm).read_bytes() != splice(
            parent, arm, matched, shifted
        ):
            raise ValueError("Unexpected weight edit")
    if any(
        len(a) != 6 or any(not math.isfinite(q) or q < 0 for q in a)
        for a in doc["rmse"].values()
    ):
        raise ValueError("Bad training scores")
    return doc


def run():
    import numpy as np

    if READY.is_file():
        return checked()
    cfg = config()
    parent = original().read_bytes()
    _, start, _ = e.refit.boundaries(parent)
    old = np.frombuffer(parent, dtype="<f4", offset=start).reshape(ROWS, trace.D)
    small = features(trace.CUT)
    teacher = features(trace.BASE)
    print("Verified paired development states", small.shape, flush=True)
    match, wrong = learn(small, teacher, old, wrong_indices())
    goal = teacher @ old.T
    scores = {
        arm: errors(small @ matrix.T, goal)
        for arm, matrix in ((BASE, old), (BOTH, match), (WRONG, wrong))
    }
    sha = {}
    for arm in ARMS:
        path(arm).write_bytes(splice(parent, arm, match.tobytes(), wrong.tobytes()))
        sha[arm] = checksum(path(arm))
    t.j.c.save(READY, cfg, {"files": sha, "rmse": scores}, checked)
    print("Verified fixed-budget readouts", len(parent), flush=True)


def job():
    from campaign import Work

    return Work(
        "translate-head",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--translate-head"),
        tuple(trace.marker(k) for k in trace.MODELS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
