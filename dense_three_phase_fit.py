"""Separate the common score of all opening roles from their relative preference."""

import math
from pathlib import Path

import dense_three_request_fit as date
import dense_three_topic_fit as topic
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = date.ROOT / "stages"
READY = ROOT / "weights.json"
parent, tr, t, cross = date.parent, date.tr, date.t, date.cross
BASE, RESET = date.BASE, date.RESET
DATE, PHASE, ALIGN, BOTH, OPPOSITE = EDITS = (
    date.MONTH,
    "phase",
    "align",
    "combined",
    "opposite",
)
ORDER = (BASE, *EDITS, RESET)
RIDGE = 0.01
HISTORY = 960
N = topic.data.N


def path(arm):
    if arm in (BASE, RESET, DATE):
        return date.path(arm)
    if arm not in EDITS:
        raise ValueError("Unknown phase condition")
    return ROOT / (arm + ".bin")


def config():
    return {
        "driver": checksum(SCRIPT),
        "parent": parent.checked()["files"][BASE],
        "date": date.checked()["files"][DATE],
        "source": checksum(date.action.SCRIPT),
        "features": topic.config(),
        "ridge": RIDGE,
    }


def checked(file=READY):
    cfg = config()
    doc = t.j.c.load(file, cfg)
    orig = path(DATE).read_bytes()
    _, start, stride = parent.e.refit.boundaries(orig)
    if (
        set(doc["files"]) != set(EDITS)
        or doc["files"][DATE] != cfg["date"]
        or len(set(doc["files"].values()) | {cfg["parent"]}) != len(EDITS) + 1
        or set(doc["scores"]) != set(EDITS)
    ):
        raise ValueError("Missing phase condition")
    for arm, sha in doc["files"].items():
        raw = path(arm).read_bytes()
        if (
            checksum(path(arm)) != sha
            or date.action.install(orig, raw[start : start + 3 * stride]) != raw
        ):
            raise ValueError("Different date, gate or continuation")
        norm, guard, drift, *scores = doc["scores"][arm]
        if (
            not all(math.isfinite(x) and x >= 0 for x in (norm, guard, drift))
            or max(guard, drift) > 1e-4
            or len(scores) != 9
            or any(
                not 0 <= v <= limit
                for v, limit in zip(
                    scores, [HISTORY, N - HISTORY, N - HISTORY] * 3, strict=True
                )
            )
        ):
            raise ValueError("Invalid protection or contrast")
    return doc


def targets(scores, m):
    """A constant decrement in all three opening roles keeps their ordering."""
    import numpy as np

    if (
        scores.ndim != 3
        or scores.shape[0] != 3
        or scores.shape[2] != 3
        or not 0 < m < scores.shape[1]
    ):
        raise ValueError("Expected aligned opening roles and continuations")
    goal = np.zeros((*scores.shape[:2], 4))
    goal[:, m:, 0] = -1.0
    diff = scores[0, :m] - scores[:, :m]
    goal[:, :m, 1:] = diff - diff.mean(axis=-1, keepdims=True)
    return goal


def learn(x, guard, goal):
    import numpy as np

    z = date.action.protected(x, guard)
    g = z @ z.T
    g.flat[:: len(g) + 1] += RIDGE
    delta = z.T @ np.linalg.solve(g, goal)
    residual = z.T @ (z @ delta - goal) + RIDGE * delta
    if not np.isfinite(delta).all() or np.max(abs(residual)) > 1e-7:
        raise ValueError("Incorrect constrained fit")
    common = delta[:, :1]
    relative = date.action.center(delta[:, 1:])
    return {PHASE: common, ALIGN: relative, BOTH: relative + common, OPPOSITE: -common}


def score(arm, delta, guard, panel, scores, labels):
    import numpy as np

    change = panel @ delta
    if arm in (DATE, PHASE, OPPOSITE):
        error = date.action.center(delta)
    elif arm == ALIGN:
        error = delta.sum(axis=1)
    else:
        error = delta * 0
    result = [
        float(np.linalg.norm(delta)),
        float(np.max(abs(guard @ delta))),
        float(np.max(abs(error))),
    ]
    out = scores.copy()
    out[:, :, :3] += change
    for logits in out:
        best = logits[:, :23].argmax(axis=1)
        active = (logits[:, 24] >= 0.7) & (logits[:, :23].max(axis=1) >= 0.35)
        correct = active & (best == labels)
        result.extend(
            [
                int(correct[:HISTORY].sum()),
                int(correct[HISTORY:].sum()),
                int((active & (best < 3))[HISTORY:].sum()),
            ]
        )
    return result


def run():
    if READY.is_file():
        return checked()
    import numpy as np

    cfg = config()
    raw = path(DATE).read_bytes()
    _, start, _ = parent.e.refit.boundaries(raw)
    w = np.frombuffer(raw, dtype="<f4", offset=start).reshape(25, tr.D).T.astype(float)
    labels = np.asarray(parent.e.labels(parent.e.data.checked()))[-N:]
    original = parent.features(tr.CUT)
    if (
        original.shape != (5208, tr.D)
        or tr.inputs()[-N:] != parent.e.capture.inputs()
        or not np.all((labels[:HISTORY] >= 0) & (labels[:HISTORY] < 3))
        or not np.all(labels[HISTORY:] >= 3)
    ):
        raise ValueError("Mismatched commands")
    guard = original[: -N + HISTORY]
    sources = [original[-N:]]
    for k in topic.data.TRAIN:
        reader = isolated(parent)
        reader.trace = topic.trace.stage(k)
        sources.append(reader.features(tr.CUT))
    panel = np.stack(sources)
    scores = panel @ w
    goal = targets(scores[:, :, :3], HISTORY)
    print("Protected prefixes and training topics", len(guard), panel.shape, flush=True)
    correction = learn(
        panel.reshape(-1, tr.D)[HISTORY:], guard, goal.reshape(-1, 4)[HISTORY:]
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    doc = {"files": {}, "scores": {}}
    for arm in EDITS:
        if arm != DATE:
            saved = np.ascontiguousarray((w[:, :3] + correction[arm]).T, dtype="<f4")
            path(arm).write_bytes(date.action.install(raw, saved.tobytes()))
        doc["files"][arm] = checksum(path(arm))
        actual = (
            np.frombuffer(path(arm).read_bytes(), dtype="<f4", offset=start)
            .reshape(25, tr.D)
            .T[:, :3]
            .astype(float)
        )
        doc["scores"][arm] = score(arm, actual - w[:, :3], guard, panel, scores, labels)
        print(arm, doc["scores"][arm], flush=True)
    t.j.c.save(READY, cfg, doc, checked)


def job():
    from campaign import Work

    return Work(
        "compact-phase-fit",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--compact-phase-fit",
        ),
        (date.READY, topic.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
