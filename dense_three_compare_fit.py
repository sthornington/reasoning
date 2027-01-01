"""Learn action selection, copy timing, evidence pointers and a comparison from contrast pairs."""

import struct
from pathlib import Path

import dense_three_compare_trace as trace
from binding_portable import checksum
from width_study import read

c, base, f = trace.cases, trace.base, trace.f
ROOT = c.ROOT
READY = ROOT / "heads.json"
SCRIPT = Path(__file__)
BASE, FLAT, CROSS, NEG, RESET = ORDER = (
    "zero",
    "direct",
    "compare",
    "reverse",
    "restore",
)
MODES = {BASE: 0, FLAT: 1, CROSS: 2, NEG: -2}
TAGS = (c.s.FACT, c.s.WEB, c.s.YES, c.s.NO)
HEADER = struct.Struct("<iff")
THRESHOLD = 0.35
GAIN = 48.0
W, D = 2816, 8448
CLASSES = 23
QUERIES = CLASSES + 2
PARAMETERS = (5 + 2) * W + QUERIES * D
BYTES = HEADER.size + 4 * PARAMETERS


def path(arm):
    if arm not in ORDER:
        raise ValueError("Unknown decision rule")
    return ROOT / ((BASE if arm == RESET else arm) + ".bin")


def config():
    return {
        "script": checksum(SCRIPT),
        "capture": read(trace.READY)["digest"],
        "prior": read(f.READY)["digest"],
        "inputs": read(c.READY)["digest"],
        "old": read(f.tr.marker(f.gate.KEY))["digest"],
        "model": base.word.deployment(base.word.PLUS)[1],
    }


def projection(x, y, ridge):
    import numpy as np

    if len(x) != len(y) or ridge <= 0 or len(x) == 0:
        raise ValueError("No balanced fit")
    gram = x @ x.T
    gram.flat[:: len(x) + 1] += ridge
    result = x.T @ np.linalg.solve(gram, y)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite projection")
    return result


def slot(tag, i, part):
    if part == "end":
        return 22
    if not i:
        return min(2, TAGS.index(tag))
    if tag == TAGS[0] and 1 <= i <= 2:
        return 2 + i
    if tag == TAGS[1] and 1 <= i <= 9:
        return 4 + i
    if tag in TAGS[2:] and 1 <= i <= 8:
        return 13 + i
    raise ValueError("Unknown position in command")


def timing():
    import numpy as np

    (x, _), (held, _) = f.gate.frames()
    panel = list(c.s.panel())
    terms = [r for r in f.tr.commands.manifest()[0] if r[3]]
    y = np.zeros((len(x), QUERIES))
    for i, q in enumerate(panel[:384]):
        tag = q["gold"]
        y[i, slot(tag, 0, "opening")] = 1
        y[i, 23] = 1 if q["above"] else -1
        y[i, 24] = (tag == TAGS[2]) - (tag == TAGS[3])
    rest = [slot(r[2], r[3], r[4]) for r in terms if r[0] < 12]
    if len(rest) != 744 or len(x) != 2760 or len(held) != 756:
        raise ValueError("Incorrect gate split")
    y[384:1128, :CLASSES] = np.eye(CLASSES)[rest]
    if (y[:, :CLASSES].sum(axis=0) < 24).any() or y[1128:].any():
        raise ValueError("Missing slot or guard")
    weights = projection(x, y, 0.001)
    predictions = held @ weights
    top = predictions[:, :CLASSES]
    selected = np.where(top.max(axis=1) >= THRESHOLD, top.argmax(axis=1), -1)
    target = [slot(q["gold"], 0, "opening") for q in panel[384:]] + [
        slot(r[2], r[3], r[4]) for r in terms if r[0] >= 12
    ]
    return weights.T, [
        int((selected[:384] == target[:384]).sum()),
        int((selected[384:] == target[384:]).sum()),
        int(
            (
                (predictions[:384, 23] > 0)
                == np.array([q["above"] for q in panel[384:]])
            ).sum()
        ),
    ]


def locate(seq, span):
    found = [i for i in range(len(seq)) if seq[i : i + len(span)] == span]
    if len(found) != 1 or not span:
        raise ValueError("Ambiguous supervision")
    return found[0]


def alignment(seq, y, tag):
    if tag == TAGS[0]:
        return (locate(seq, y[2:3]), None, None, None)
    if tag == TAGS[1]:
        return (None, locate(seq, y[3:10]), None, None)
    a, b = c.decimals(seq)
    if seq[b : b + 3] != y[6:9] or a >= b or tag not in TAGS[2:]:
        raise ValueError("Bad observation")
    return (None, None, a, b)


def pointer(rows, positions):
    import numpy as np

    lengths = np.array(list(map(len, rows)))
    x = np.zeros((len(rows), max(lengths), W), np.float32)
    for i, a in enumerate(rows):
        x[i, : len(a)] = a
    key = f.optimize(x, np.array(positions), lengths)
    scores = (x.reshape(-1, W) @ key).reshape(x.shape[:2])
    scores[np.arange(x.shape[1])[None, :] >= lengths[:, None]] = -np.inf
    correct = int((scores.argmax(axis=1) == positions).sum())
    return key, correct


def features():
    import numpy as np

    x = trace.stage()
    capture = x.checked()
    training = c.train()
    spans = x.spans(trace.training_ids())
    rows = [[] for _ in range(4)]
    sites = [[] for _ in range(4)]
    differences = []
    for i, ((seq, y, tag), (offset, _)) in enumerate(zip(training, spans, strict=True)):
        mem = np.memmap(
            capture, offset=offset, mode="r", dtype="<f2", shape=(2, len(seq), W)
        )
        z = f.gate.normalize(mem[1].astype(np.float32))
        labels = alignment(seq, y, tag)
        for j, where in enumerate(labels):
            if where is not None and (i < 96 or i % 4 == 0):
                rows[j].append(z)
                sites[j].append(where)
        if i >= 96:
            a, b = labels[-2:]
            z0 = f.gate.normalize(mem[0, [a, a + 2, b, b + 2]].astype(float))
            differences.append((z0[2:] - z0[:2]).ravel())
    if list(map(len, rows)) != [24, 24, 96, 96] or len(differences) != 192:
        raise ValueError("Missing training role")
    return rows, sites, np.array(differences)


def checked(file=READY):
    doc = c.j.c.load(file, config())
    vec = trace.f.trace.b.vector(base.word.deployment(base.word.PLUS)[3]).read_bytes()
    if set(doc["files"]) != set(MODES) or len(set(doc["files"].values())) != 4:
        raise ValueError("Missing decision variant")
    tail = None
    for name, mode in MODES.items():
        raw = path(name).read_bytes()
        prefix = vec + HEADER.pack(mode, THRESHOLD, GAIN)
        if (
            len(raw) != len(vec) + BYTES
            or not raw.startswith(prefix)
            or checksum(path(name)) != doc["files"][name]
        ):
            raise ValueError("Wrong decision head")
        if tail is not None and raw[len(prefix) :] != tail:
            raise ValueError("Treatment changed other weights")
        tail = raw[len(prefix) :]
    if any(
        not 0 <= v <= m
        for v, m in zip(doc["stats"], [384, 372, 384, 24, 24, 96, 96, 192], strict=True)
    ):
        raise ValueError("Impossible diagnostic")
    return doc


def fit():
    import numpy as np

    if READY.exists():
        return checked()
    cfg = config()
    q, stats = timing()
    print("Timing", stats, flush=True)
    rows, sites, dist = features()
    direction = np.tile([-1.0, 1.0], 96)
    comp = projection(dist, direction, 0.0001)
    # Freeze the previously fitted number projection. No candidate list is passed to the runner.
    f.checked()
    data = f.path(f.DIRECT).read_bytes()
    vec = f.trace.b.vector(base.word.deployment(base.word.PLUS)[3]).read_bytes()
    card = np.frombuffer(data, dtype="<f4", offset=len(vec) + f.HEADER.size, count=W)
    keys = [card]
    for examples, where in zip(rows, sites, strict=True):
        key, hits = pointer(examples, where)
        keys.append(key)
        stats.append(hits)
        print("Located", hits, len(where), flush=True)
    stats.append(int(((dist @ comp > 0) == (direction > 0)).sum()))
    payload = np.concatenate([np.array(keys).ravel(), comp, q.ravel()]).astype("<f4")
    if len(payload) != PARAMETERS or not np.isfinite(payload).all():
        raise ValueError("Invalid fitted coordinates")
    files = {}
    for arm, mode in MODES.items():
        raw = vec + HEADER.pack(mode, THRESHOLD, GAIN) + payload.tobytes()
        path(arm).write_bytes(raw)
        if path(arm).read_bytes() != raw:
            raise ValueError("Short output")
        files[arm] = checksum(path(arm))
    c.j.c.save(READY, cfg, {"files": files, "stats": stats}, checked)
    print("Verified", stats, flush=True)


def job():
    from campaign import Work

    return Work(
        "compare-projections",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--compare-fit"),
        (trace.READY, f.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit()
