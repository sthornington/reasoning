"""Transport the copy-versus-stop activation contrast with one rank-one edit."""

import math
import struct
from functools import cache
from pathlib import Path

import dense_three_key_stop as s
import dense_three_local_rule_write as layout
import dense_three_request as prior
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = s.ROOT / "repair"
READY = ROOT / "fit.json"
D = layout.D
START = layout.START - 20 * D * 4
RIDGE = 0.01
BASE, ALIGN, DIRECT, REVERSE, RESET = ORDER = (
    "initial",
    "align",
    "targets",
    "reverse",
    "rollback",
)
EDITS = ORDER[1:-1]
cap, original = prior.capture, prior.f.capture
C = s.SMALL
POSITIONS = (14, 22)
STORE = s.w.fit.STORE


def head(c, a):
    if c != C or a not in ORDER:
        raise ValueError("Unknown repair")
    return s.head(c) if a in (BASE, RESET) else ROOT / (a + ".head")


def config():
    return {
        "program": checksum(SCRIPT),
        "modules": [
            checksum(z.SCRIPT)
            for z in (prior, layout, cap, original, prior.f, prior.f.source, s)
        ],
        "states": [read(cap.marker(c))["digest"] for c in s.CUTS],
        "guard": read(original.marker(C))["digest"],
        "parent": checksum(head(C, BASE)),
        "reference": checksum(s.head(s.BIG)),
        "data": read(cap.data.READY)["digest"],
        "ridge": RIDGE,
        "operations": list(POSITIONS),
    }


def query(raw):
    if (
        len(raw) != 870288
        or struct.unpack_from("<iff", raw, layout.f.POLICY) != (36, s.THRESHOLD, 48)
        or struct.unpack_from("<ii", raw, layout.START + 4 * D) != (5, 0)
    ):
        raise ValueError("Unknown command layout")
    return raw[START : layout.START + 4 * D]


def replace(raw, rows):
    if len(rows) != 2 * D * 4 or not all(
        math.isfinite(v) for (v,) in struct.iter_unpack("<f", rows)
    ):
        raise ValueError("Bad copy or stop row")
    query(raw)
    data = bytearray(raw)
    for j, k in enumerate(POSITIONS):
        i = START + 4 * D * (k - 3)
        data[i : i + 4 * D] = rows[j * 4 * D : (j + 1) * 4 * D]
    return bytes(data)


def extract(raw):
    block = query(raw)
    return b"".join(block[(k - 3) * 4 * D : (k - 2) * 4 * D] for k in POSITIONS)


def examples():
    doc = cap.data.checked()
    qs = list(cap.data.examples(doc["names"]))
    labels = cap.examples()[1]
    groups = [v["index"] for v in qs[: cap.data.N]]
    chosen = {}
    for j, (i, k, _) in enumerate(cap.data.train(doc), cap.data.N):
        groups.append(qs[i]["index"])
        if k == 3 and qs[i]["gold"].split()[0] == "FACT":
            if labels[j] not in POSITIONS:
                raise ValueError("Unexpected copy step")
            chosen[j] = int(labels[j] == 14)
    if (
        len(chosen) != 48
        or sum(chosen.values()) != 32
        or len(groups) != cap.TRAIN
        or set(groups) != set(range(24))
        or any(sum(groups[i] == u for i in chosen) != 2 for u in range(24))
    ):
        raise ValueError("Unbalanced name lengths")
    return groups, chosen


def solve(x, targets, ridge=RIDGE):
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve

    if (
        x.ndim != 2
        or targets.shape != (len(x), 2)
        or not len(x)
        or not ridge > 0
        or not np.isfinite(x).all()
        or not np.isfinite(targets).all()
    ):
        raise ValueError("Invalid activation alignment")
    gram = x @ x.T
    gram.flat[:: len(x) + 1] += ridge
    return x.T @ cho_solve(cho_factor(gram, lower=True, overwrite_a=True), targets)


def perturb(rows, delta):
    import numpy as np

    if (
        rows.ndim != 2
        or len(rows) != 2
        or delta.shape != rows.shape[1:]
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Expected one correction vector")
    changed = (rows + np.array([[0.5], [-0.5]]) * delta).astype("<f4")
    if not np.allclose(changed.astype(float).sum(0), rows.sum(0), atol=2e-6, rtol=1e-6):
        raise ValueError("Common score drift")
    return changed


def compute():
    import numpy as np

    def states(module, c, n):
        return prior.f.source.f.gate.normalize(
            np.fromfile(module.checked(c), "<f4", count=n * D)
            .reshape(n, D)
            .astype(float)
        )

    raw = head(C, BASE).read_bytes()
    if query(raw) != query(s.head(s.BIG).read_bytes()):
        raise ValueError("Different original command weights")
    block = np.frombuffer(query(raw), "<f4").reshape(21, D).astype(float)
    rows = block[[11, 19]]
    direction = rows[0] - rows[1]
    groups, chosen = examples()
    ids = np.array(list(chosen))
    y = np.array(list(chosen.values()))
    x = states(cap, C, cap.TRAIN)
    ref = states(cap, s.BIG, cap.TRAIN)[ids] @ direction
    _, train = prior.f.labels()
    protection = states(original, C, original.N)[train]
    x = np.vstack((x, protection))
    if len(x) != 3576:
        raise ValueError("Missing protected prefixes")
    targets = np.zeros((len(x), 2))
    targets[ids] = np.column_stack((ref, 2 * y - 1)) - (x[ids] @ direction)[:, None]
    folds = np.array([k % 4 for k in groups] + [-1] * len(protection))
    initial = x[ids] @ block.T
    predictions = {a: np.full_like(initial, np.nan) for a in ORDER[:-1]}
    predictions[BASE] = initial
    edits = {}
    for fold in (0, 1, 2, 3, None):
        keep = folds != fold if fold is not None else np.ones(len(x), bool)
        d = solve(x[keep], targets[keep])
        for a, v in ((ALIGN, d[:, 0]), (DIRECT, d[:, 1]), (REVERSE, -d[:, 0])):
            updated = perturb(rows, v)
            if fold is None:
                edits[a] = replace(raw, updated.tobytes())
                continue
            held = folds[ids] == fold
            if sum(held) != 12 or sum(y[held]) != 8:
                raise ValueError("Uneven held subjects")
            value = initial[held].copy()
            value[:, [11, 19]] = x[ids[held]] @ updated.astype(float).T
            predictions[a][held] = value
        print("Verified partition", fold, flush=True)
    metrics = {}
    for a, h in predictions.items():
        if not np.isfinite(h).all():
            raise ValueError("Missing held prediction")
        ok = (h[:, 20] >= s.GATE) & (h[:, :20].max(axis=1) >= s.THRESHOLD)
        selected = np.where(ok, h[:, :20].argmax(axis=1) + 3, -1)
        gap = h[:, 11] - h[:, 19]
        metrics[a] = [
            int(((selected == 14) & (y == 1)).sum()),
            int(((selected == 22) & (y == 0)).sum()),
            int(((gap > 0) == y).sum()),
            float(np.sqrt(np.mean((gap - ref) ** 2))),
        ]
    return edits, metrics


@cache
def checked(c=C, file=READY):
    if c != C:
        raise ValueError("Unexpected size")
    doc = STORE.load(file, config())
    base = head(c, BASE).read_bytes()
    if (
        set(doc["files"]) != set(EDITS)
        or set(doc["held"]) != set(ORDER[:-1])
        or len({checksum(head(c, a)) for a in ORDER[:-1]}) != 4
    ):
        raise ValueError("Missing comparison")
    for a in EDITS:
        raw = head(c, a).read_bytes()
        if (
            checksum(head(c, a)) != doc["files"][a]
            or replace(base, extract(raw)) != raw
        ):
            raise ValueError("Unexpected change outside command weights")

    def unpack(a):
        return struct.unpack("<16896f", extract(head(c, a).read_bytes()))

    old = unpack(BASE)
    for a in EDITS:
        u = unpack(a)
        if any(abs(u[i] + u[i + D] - old[i] - old[i + D]) > 3e-6 for i in range(D)):
            raise ValueError("Common score changed")
    if any(
        abs(a + b - 2 * x) > 3e-6
        for a, b, x in zip(unpack(ALIGN), unpack(REVERSE), old, strict=True)
    ):
        raise ValueError("Incorrect sign control")
    for x, y, n, err in doc["held"].values():
        if not (
            0 <= x <= 32
            and 0 <= y <= 16
            and 0 <= n <= 48
            and math.isfinite(err)
            and err >= 0
        ):
            raise ValueError("Invalid calibration result")
    return doc


def run():
    if READY.exists():
        return checked()
    s.w.checked()
    spec = config()
    weights, held = compute()
    ROOT.mkdir(parents=True, exist_ok=True)
    for a, v in weights.items():
        head(C, a).write_bytes(v)
    STORE.save(
        READY,
        spec,
        {"files": {a: checksum(head(C, a)) for a in EDITS}, "held": held},
        lambda p: checked(C, p),
    )
    print("Verified paired command weights", held, flush=True)


def job():
    from campaign import Work

    return Work(
        "catalog-stop-fit",
        READY,
        ("flock", ".local/coupled-rows.lock", "./run-block-cut", "--catalog-stop-fit"),
        (
            s.w.READY,
            s.marker(C),
            s.marker(s.BIG),
            original.marker(C),
            *(cap.marker(c) for c in s.CUTS),
        ),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
