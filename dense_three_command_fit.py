"""Refit command timing and detection independently at unchanged physical size."""

import struct
import sys
from pathlib import Path

import dense_three_command_capture as capture
import dense_three_compare_refit as earlier
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = capture.ROOT / "adjust"
old, source = capture.fit, capture.source
cap = old.cap
BASE, GATE, SLOTS, BOTH, SWAP, RESET = ORDER = (
    "initial",
    "detector",
    "coordinates",
    "joint",
    "swapped",
    "restore",
)
EDITS = ORDER[1:-1]
LENGTH = 11280 + source.BYTES
OFFSET = LENGTH - 25 * 8448 * 4
WIDTH = source.D * 4
STORE = old.old.STORE


def marker(c):
    if c not in cap.CUTS:
        raise ValueError("Unknown model")
    return ROOT / (c + ".json")


def head(c, a):
    if a not in ORDER:
        raise ValueError("Unknown treatment")
    if a in (BASE, RESET):
        return old.head(c, old.ROUTE)
    return marker(c).with_name(c + "-" + a + ".head")


def config(c):
    return {
        "driver": checksum(SCRIPT),
        "source": checksum(head(c, BASE)),
        "training": read(capture.marker(c))["digest"],
        "capture": checksum(capture.SCRIPT),
        "methods": [checksum(m.SCRIPT) for m in (source, earlier, capture.tr.commands)],
        "ridge": [0.001, 0.1],
    }


def install(parent, slots, gate):
    start, offset, stride = earlier.boundaries(parent[:LENGTH])
    if (
        offset != OFFSET
        or stride != WIDTH
        or len(parent) != LENGTH + 8 + 9 * 4 * source.W
        or struct.unpack_from("<iff", parent, start) != (4, capture.probe.MINIMUM, 48.0)
        or len(slots) != 23 * WIDTH
        or len(gate) != WIDTH
    ):
        raise ValueError("Changed command layout")
    a = parent[:OFFSET]
    b = parent[OFFSET + 23 * WIDTH : LENGTH - WIDTH]
    end = parent[LENGTH:]
    prev = parent[OFFSET : OFFSET + 23 * WIDTH]
    initial = parent[LENGTH - WIDTH : LENGTH]
    wrong = slots[WIDTH : 2 * WIDTH] + slots[:WIDTH] + slots[2 * WIDTH :]
    return {
        GATE: a + prev + b + gate + end,
        SLOTS: a + slots + b + initial + end,
        BOTH: a + slots + b + gate + end,
        SWAP: a + wrong + b + gate + end,
    }


def labels():
    import numpy as np

    panel = list(source.c.s.panel())
    continuation = [r for r in capture.tr.commands.manifest()[0] if r[3]]
    goals = [source.slot(q["gold"], 0, "opening") for q in panel]
    groups = [i // 32 for i in range(len(panel))]
    for term in continuation:
        goals.append(source.slot(term[2], term[3], term[4]))
        groups.append(term[0])
    if len(goals) != capture.tr.N or len(panel) != 768:
        raise ValueError("Command labels changed")
    roles = np.array([*goals, *([-1] * 384)])
    train = np.r_[np.array(groups) < 12, np.ones(384, dtype=bool)]
    if (
        train.sum() != 1512
        or (roles[train] < 0).sum() != 384
        or not (np.bincount(roles[train][:1128], minlength=23) >= 24).all()
    ):
        raise ValueError("Command split changed")
    return roles, train


def learn(x, roles, train):
    import numpy as np

    if (
        len(x) != len(roles)
        or roles.shape != train.shape
        or train.dtype != np.bool_
        or not np.all((roles >= -1) & (roles < 23))
        or np.any((roles < 0) & ~train)
    ):
        raise ValueError("Unmatched command roles")
    targets = np.eye(24)[roles][:, :23]
    slots = source.projection(x[train], targets[train], 0.001)
    gate = source.projection(x[train], (roles[train] >= 0).astype(float), 0.1)
    return slots.T.astype("<f4"), gate.astype("<f4")


def measure(x, roles, train, raw):
    import numpy as np

    w = np.frombuffer(raw, dtype="<f4", count=25 * source.D, offset=OFFSET).reshape(
        25, -1
    )
    h = x @ w.astype(float).T
    y = h[:, :23]
    det = h[:, 24] >= capture.probe.DETECT
    act = det & (y.max(axis=1) >= capture.probe.MINIMUM)
    top = y.argmax(axis=1)
    early = (~train) & (np.arange(len(x)) < 768)
    late = (~train) & ~early
    return [
        int(v.sum())
        for v in (
            early & det,
            early & (top == roles),
            early & act & (top == roles),
            late & det,
            late & act & (top == roles),
            (roles < 0) & act,
        )
    ]


def checked(c, file=None):
    doc = STORE.load(file or marker(c), config(c))
    parent = head(c, BASE).read_bytes()
    both = head(c, BOTH).read_bytes()
    expected = install(
        parent, both[OFFSET : OFFSET + 23 * WIDTH], both[LENGTH - WIDTH : LENGTH]
    )
    if set(doc["held"]) != set(ORDER[:-1]) or set(doc["files"]) != set(EDITS):
        raise ValueError("Incomplete deployment")
    for a, raw in expected.items():
        if raw != head(c, a).read_bytes() or checksum(head(c, a)) != doc["files"][a]:
            raise ValueError("Different treatment")
    if len(set(doc["files"].values()) | {checksum(head(c, BASE))}) != len(EDITS) + 1:
        raise ValueError("Duplicate arm")
    for counts in doc["held"].values():
        if any(
            not isinstance(n, int) or not 0 <= n <= limit
            for n, limit in zip(counts, [384] * 3 + [372] * 2 + [384], strict=True)
        ):
            raise ValueError("Invalid response counts")
    return doc


def run(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    old.checked(c)
    initial = config(c)
    path = capture.checked(c)
    x = np.fromfile(path, dtype="<f4", count=capture.N * source.D).reshape(
        capture.N, -1
    )
    x = source.f.gate.normalize(x.astype(float))
    roles, train = labels()
    slots, gate = learn(x, roles, train)
    if not np.isfinite(slots).all() or not np.isfinite(gate).all():
        raise ValueError("Nonfinite weights")
    ROOT.mkdir(exist_ok=True, parents=True)
    parent = head(c, BASE).read_bytes()
    files = {}
    for a, raw in install(parent, slots.tobytes(), gate.tobytes()).items():
        head(c, a).write_bytes(raw)
        files[a] = checksum(head(c, a))
    held = {a: measure(x, roles, train, head(c, a).read_bytes()) for a in ORDER[:-1]}
    if initial != config(c):
        raise ValueError("Training sources changed")
    STORE.save(
        marker(c), initial, {"held": held, "files": files}, lambda f: checked(c, f)
    )
    print("Verified independent command projections", c, held, flush=True)


def job(c):
    from campaign import Work

    return Work(
        "commands-adjust-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--command-adjust", c),
        (capture.marker(c), old.marker(c)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
