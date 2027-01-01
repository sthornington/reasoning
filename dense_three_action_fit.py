"""Fit two action contrasts to a compact readout with exact continuation constraints."""

import math
from pathlib import Path

import dense_three_action_teacher as teacher
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
cross = teacher.cross
parent, t = cross.fit, cross.t
tr = parent.trace
ROOT = cross.ROOT / "fit"
READY = ROOT / "weights.json"
BASE, RESET = parent.BOTH, parent.RESET
SOFT, PAIR, EARLY, CAUSE, SHAM, GOLD = EDITS = (
    "soft",
    "paired",
    "early",
    "causal",
    "shuffle",
    "labels",
)
ORDER = (BASE, *EDITS, RESET)
RIDGE = 0.01


def path(arm):
    if arm in (BASE, RESET):
        return parent.path(BASE)
    if arm not in EDITS:
        raise ValueError("Unknown action transfer")
    return ROOT / (arm + ".bin")


def config():
    return {
        "driver": checksum(SCRIPT),
        "teacher": read(teacher.READY)["digest"],
        "parent": parent.checked()["files"][BASE],
        "inputs": read(tr.marker(tr.CUT))["digest"],
        "training": read(teacher.data.READY)["digest"],
        "ridge": RIDGE,
    }


def install(original, payload):
    _, start, stride = parent.e.refit.boundaries(original)
    if len(payload) != 3 * stride:
        raise ValueError("Expected three action rows")
    return original[:start] + payload + original[start + len(payload) :]


def checked(file=READY):
    cfg = config()
    data = t.j.c.load(file, cfg)
    raw = path(BASE).read_bytes()
    _, start, stride = parent.e.refit.boundaries(raw)
    if (
        set(data["files"]) != set(EDITS)
        or len(set(data["files"].values()) | {cfg["parent"]}) != len(EDITS) + 1
        or set(data["results"]) != set(ORDER[:-1])
    ):
        raise ValueError("Incomplete action fit")
    for name, sha in data["files"].items():
        blob = path(name).read_bytes()
        if checksum(path(name)) != sha or blob != install(
            raw, blob[start : start + 3 * stride]
        ):
            raise ValueError("Off-target change")
    for norm, guard, drift, correct, all_three in data["results"].values():
        if (
            not all(math.isfinite(v) and v >= 0 for v in (norm, guard, drift))
            or max(guard, drift) > 1e-4
            or not 0 <= all_three <= 96
            or not 3 * all_three <= correct <= 960
        ):
            raise ValueError("Invalid action fit measurement")
    return data


def probabilities(rows):
    import numpy as np

    values = np.array(rows, dtype=float)[:, 1:]
    if values.shape != (teacher.data.N, 4) or not np.isfinite(values).all():
        raise ValueError("Unknown action distribution")
    values = np.exp(values - values.max(axis=1, keepdims=True))
    values /= values.sum(axis=1, keepdims=True)
    return np.column_stack((values[:, :2], values[:, 2] + values[:, 3]))


def contrasts(x):
    import numpy as np

    z = x.reshape(-1, teacher.BATCH, x.shape[-1])[:, teacher.INDEX, :].reshape(
        -1, x.shape[-1]
    )
    return (z[::2] - z[1::2]) / np.sqrt(2)


def center(x):
    return x - x.mean(axis=1, keepdims=True)


def split_change(delta):
    """Distribute a change equally and oppositely across the original pair."""
    import numpy as np

    rows = np.stack((delta, -delta), axis=1) / np.sqrt(2)
    return rows.reshape(-1, teacher.BATCH, delta.shape[1])[
        :, np.argsort(teacher.INDEX)
    ].reshape(-1, delta.shape[1])


def protected(x, guard):
    import numpy as np

    if x.shape[1] != guard.shape[1] or len(guard) >= x.shape[1]:
        raise ValueError("Cannot preserve this set of directions")
    coeff = np.linalg.solve(guard @ guard.T, guard @ x.T)
    free = x - coeff.T @ guard
    if not np.isfinite(free).all() or np.max(abs(guard @ free.T)) > 1e-7:
        raise ValueError("Unstable protection")
    return free


def corrections(x, free, old, score, labels):
    import numpy as np

    if (
        x.shape != free.shape
        or len(x) != teacher.data.N
        or labels.shape != (len(x),)
        or set(labels) != {0, 1, 2}
        or set(score) != set(teacher.ARMS)
    ):
        raise ValueError("Wrong action examples")
    current = x @ old
    targets = {k: probabilities(v) for k, v in score.items()}
    anchor = (targets[teacher.BASE] + targets[teacher.RESET]) / 2
    goals = {PAIR: contrasts(anchor)}
    for name, arm in [
        (EARLY, teacher.EARLY),
        (CAUSE, teacher.LATE),
        (SHAM, teacher.SHAM),
    ]:
        goals[name] = contrasts(anchor - targets[arm]) / 2
    goals[GOLD] = contrasts(np.eye(3)[labels])
    if tuple(goals) != EDITS[1:]:
        raise ValueError("Wrong action arm order")
    y = np.column_stack(
        [
            center(anchor - current),
            *(split_change(center(v - contrasts(current))) for v in goals.values()),
        ]
    )
    both = parent.e.e.projection(free, y, RIDGE)
    return dict(zip(EDITS, np.hsplit(both, len(EDITS)), strict=True))


def panels():
    import numpy as np

    x = parent.features(tr.CUT)
    ids = np.asarray(parent.e.labels(teacher.data.checked()))
    start = sum(parent.SECTIONS[:4])
    end = start + teacher.data.N
    guard = x[(ids < 0) | (ids >= 3)]
    if (
        len(guard) != 3480
        or len(x) != 5208
        or not np.all(np.isin(ids[start:end], [0, 1, 2]))
        or [a for a, _ in teacher.data.checked()["data"][: teacher.data.N]]
        != tr.inputs()[start:end]
    ):
        raise ValueError("Misaligned development examples")
    original = path(BASE).read_bytes()
    _, offset, _ = parent.e.refit.boundaries(original)
    rows = (
        np.frombuffer(original, dtype="<f4", offset=offset)
        .reshape(25, tr.D)
        .T.astype(float)
    )
    return x[start:end], ids[start:end], guard, rows


def diagnostics(x, labels, guard, rows, candidate):
    import numpy as np

    diff = candidate - rows[:, :3]
    z = x @ rows
    z[:, :3] = x @ candidate
    slots = z[:, :23]
    hit = (
        (z[:, 24] >= cross.ACTIVE)
        & (slots.max(axis=1) >= cross.THRESHOLD)
        & (slots.argmax(axis=1) == labels)
    )
    return [
        float(np.linalg.norm(diff)),
        float(np.max(abs(guard @ diff))),
        float(np.max(abs(diff.sum(axis=1)))),
        int(hit.sum()),
        int(hit.reshape(-1, 10)[:, [0, 3, 5]].all(axis=1).sum()),
    ]


def run():
    if READY.exists():
        return checked()
    import numpy as np

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    scores = teacher.checked()
    x, labels, guard, rows = panels()
    old = rows[:, :3]
    archive = path(BASE).read_bytes()
    _, start, _ = parent.e.refit.boundaries(archive)
    free = protected(x, guard)
    edits = corrections(x, free, old, scores, labels)
    results = {BASE: diagnostics(x, labels, guard, rows, old)}
    files = {}
    for arm, delta in edits.items():
        payload = (old + delta).T.astype("<f4").tobytes()
        path(arm).write_bytes(install(archive, payload))
        saved = (
            np.fromfile(path(arm), dtype="<f4", count=3 * tr.D, offset=start)
            .reshape(3, tr.D)
            .astype(float)
            .T
        )
        results[arm] = diagnostics(x, labels, guard, rows, saved)
        files[arm] = checksum(path(arm))
        print("Reopened action rows", arm, results[arm], flush=True)
    t.j.c.save(READY, cfg, {"files": files, "results": results}, checked)


def job():
    from campaign import Work

    return Work(
        "tool-action-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--tool-action-fit"),
        (parent.READY, tr.marker(tr.CUT), teacher.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
