"""Fold sensitivity to subject changes out of a deployed readout."""

import math
from collections import defaultdict
from pathlib import Path

import dense_three_topic_trace as trace
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
data, tr, t = trace.data, trace.tr, trace.t
parent = data.parent
ROOT = data.ROOT
READY = ROOT / "weights.json"
BASE, PAIR, MEAN, WRONG, RESET = ORDER = (
    "matched",
    "paired",
    "mean",
    "displaced",
    "restore",
)
EDITS = ORDER[1:-1]
RIDGE = 0.01


def path(arm):
    if arm not in ORDER:
        raise ValueError("Unknown topic condition")
    return ROOT / (arm + ".bin") if arm in EDITS else parent.path(parent.BOTH)


def config():
    return {
        "driver": checksum(SCRIPT),
        "parent": parent.checked()["files"][parent.BOTH],
        "features": [read(trace.marker(topic))["digest"] for topic in data.TRAIN],
        "base": read(tr.marker(tr.CUT))["digest"],
        "capture": checksum(trace.SCRIPT),
        "readout": checksum(parent.SCRIPT),
        "ridge": RIDGE,
    }


def wrong_indices(doc):
    # Keep the subject, the comparison and the set of available positions.
    # Rotate the ten histories; rotate body positions inside each command.
    index = [(i // 10) * 10 + (i + 5) % 10 for i in range(data.d.N)]
    positions = defaultdict(list)
    for j, (i, _, _) in enumerate(data.d.train(doc), data.d.N):
        positions[i].append(j)
    for group in positions.values():
        if len(group) < 2 or group[0] != len(index):
            raise ValueError("Mismatched continuation")
        k = len(group) // 2
        index.extend(group[k:] + group[:k])
    if sorted(index) != list(range(data.N)) or any(i == v for i, v in enumerate(index)):
        raise ValueError("Invalid displacement")
    return index


def differences(anchor, changed, arm, indices):
    import numpy as np

    if arm not in EDITS or any(z.shape != anchor.shape for z in changed) or not changed:
        raise ValueError("Invalid difference panel")
    base = anchor[indices] if arm == WRONG else anchor
    shifts = [z - base for z in changed]
    if arm == MEAN:
        shifts = [z.mean(axis=0, keepdims=True) * math.sqrt(len(z)) for z in shifts]
    return np.vstack(shifts)


def solve(gram, shift, old):
    import numpy as np

    g = shift.T @ shift
    delta = np.linalg.solve(gram + g, -g @ old.T)
    # Recheck the normal equations separately from the numerical solve.
    resid = gram @ delta + shift.T @ (shift @ (old.T + delta))
    if not np.isfinite(delta).all() or np.linalg.norm(resid) > 1e-7 * max(
        1, np.linalg.norm(g @ old.T)
    ):
        raise ValueError("Inaccurate topic correction")
    return np.ascontiguousarray(old + delta.T, dtype="<f4")


def errors(weights, old, original, changed, base, panel):
    import numpy as np

    def rms(a):
        return float(np.sqrt(np.mean(a**2)))

    scores = original @ weights.T
    others = [z @ weights.T for z in changed]

    # Compare actual actions across evidence states 0 -> 3 and 3 -> 5.
    def sensitivity(a):
        v = a[:panel, :3].reshape(-1, 10, 3)
        return rms(v[:, [0, 3]] - v[:, [3, 5]])

    return [
        rms(base @ (weights - old).T),
        *(rms(a - scores) for a in others),
        sensitivity(scores),
        *(sensitivity(a) for a in others),
    ]


def pack(raw, matrix):
    _, start, stride = parent.e.refit.boundaries(raw)
    if len(matrix) != parent.ROWS * stride or len(raw) != start + len(matrix):
        raise ValueError("Bad command readout shape")
    return raw[:start] + matrix


def checked(file=READY):
    cfg = config()
    doc = t.j.c.load(file, cfg)
    raw = path(BASE).read_bytes()
    _, start, _ = parent.e.refit.boundaries(raw)
    if (
        set(doc["files"]) != set(EDITS)
        or set(doc["errors"]) != set(ORDER[:-1])
        or len({cfg["parent"], *doc["files"].values()}) != len(EDITS) + 1
    ):
        raise ValueError("Missing intervention or control")
    for arm, sha in doc["files"].items():
        b = path(arm).read_bytes()
        if checksum(path(arm)) != sha or pack(raw, b[start:]) != b:
            raise ValueError("Unexpected edit to pointer or decoder")
    if any(
        len(line) != 6 or any(not math.isfinite(v) or v < 0 for v in line)
        for line in doc["errors"].values()
    ):
        raise ValueError("Invalid development error")
    return doc


def run():
    if READY.exists():
        return checked()
    import numpy as np

    cfg = config()
    raw = path(BASE).read_bytes()
    _, start, _ = parent.e.refit.boundaries(raw)
    old = (
        np.frombuffer(raw, dtype="<f4", offset=start)
        .reshape(parent.ROWS, tr.D)
        .astype(float)
    )
    base = parent.features(tr.CUT)
    if tr.inputs()[-data.N :] != parent.e.capture.inputs():
        raise ValueError("Incorrect anchor positions")
    original = base[-data.N :]
    changed = []
    for topic in data.TRAIN:
        reader = isolated(parent)
        reader.trace = trace.stage(topic)
        changed.append(reader.features(tr.CUT))
    print(
        "Validated development topic contrasts",
        len(changed),
        original.shape,
        flush=True,
    )
    wrong = wrong_indices(data.d.checked())
    gram = base.T @ base
    gram.flat[:: len(gram) + 1] += RIDGE
    docs = {"files": {}, "errors": {}}
    for arm in ORDER[:-1]:
        weights = old
        if arm != BASE:
            shifts = differences(original, changed, arm, wrong)
            weights = solve(gram, shifts, old)
            path(arm).write_bytes(pack(raw, weights.tobytes()))
            docs["files"][arm] = checksum(path(arm))
        docs["errors"][arm] = errors(weights, old, original, changed, base, data.d.N)
        print(
            "Development", arm, [round(v, 5) for v in docs["errors"][arm]], flush=True
        )
    t.j.c.save(READY, cfg, docs, checked)
    print("Verified topic-conditioned edits", len(EDITS), flush=True)


def job():
    from campaign import Work

    return Work(
        "topic-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--topic-fit"),
        (parent.READY, *(trace.marker(k) for k in data.TRAIN)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
