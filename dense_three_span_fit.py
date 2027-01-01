"""Reuse redundant separator coordinates to predict tokens two and three of a name."""

import struct
from pathlib import Path

import dense_three_span_trace as capture
from binding_portable import checksum
from width_study import read

data, g = capture.data, capture.g
t, e, c, refit = data.t, data.e, data.c, data.refit
ROOT = data.ROOT
SCRIPT = Path(__file__)
READY = ROOT / "fit.json"
BASE, ROUTE, FIELD, BOTH, RESET = ORDER = (
    "prior",
    "source",
    "fields",
    "joint",
    "restore",
)
MODES = {BASE: 3, ROUTE: 3, FIELD: 4, BOTH: 4}


def config():
    return {
        "driver": checksum(SCRIPT),
        "features": read(capture.READY)["digest"],
        "parent": refit.checked()["files"][refit.BOTH],
        "inputs": read(data.READY)["digest"],
        "previous": read(g.READY)["digest"],
        "old": e.config(),
    }


def path(arm):
    if arm not in ORDER:
        raise ValueError("Unknown copy variant")
    return ROOT / ((BASE if arm == RESET else arm) + ".bin")


def slot(tag, i, part):
    if part != "end" and tag == "FACT" and i in (3, 4):
        return 14 if i == 3 else 18
    prev = e.slot(tag, i, part)
    return 6 if prev in (14, 18) else prev


def labels(doc):
    old = [slot(q["gold"], 0, "opening") for q in list(c.s.panel())[:384]]
    terms = [
        slot(z[2], z[3], z[4])
        for z in t.f.tr.commands.manifest()[0]
        if z[0] < 12 and z[3]
    ]
    moved = [slot(q["gold"], 0, "opening") for _, q, _ in g.variants()] + [2] * 192
    panel = list(data.examples(doc["names"]))[: data.N]
    start = [slot(q["gold"].split()[0], 0, "opening") for q in panel]
    rest = [
        slot(
            panel[i]["gold"].split()[0],
            k,
            "end" if k == len(doc["data"][i][1]) - 1 else "body",
        )
        for i, k, _ in data.train(doc)
    ]
    if list(map(len, (old, terms, moved, start, rest))) != [384, 744, 384, 960, 1104]:
        raise ValueError("Changed training split")
    return old + terms + [-1] * 1632 + moved + start + rest


def frames():
    import numpy as np

    (x, _), _ = t.f.gate.frames()

    def features(path, n):
        a = np.memmap(path, mode="r", dtype="<f4", shape=(n, e.D + 3))
        return t.f.gate.normalize(a[:, : e.D].astype(float))

    extra = features(g.checked(), g.N)
    more = features(capture.stage().checked(), capture.N)
    z = np.vstack((x, extra, more))
    ids = np.array(labels(data.checked()))
    if (
        z.shape != (5208, e.D)
        or len(ids) != len(z)
        or set(ids) != set(range(-1, 23))
        or (ids == 14).sum() != 32
        or (ids == 18).sum() != 16
    ):
        raise ValueError("Missing argument or unexpected width")
    return z, ids


def pack(parent, arm, source, field):
    head, start, stride = refit.boundaries(parent)
    if len(source) != 3 * stride or len(field) != 20 * stride:
        raise ValueError("Invalid row count")
    raw = bytearray(parent)
    struct.pack_into("<i", raw, head, MODES[arm])
    if arm in (ROUTE, BOTH):
        raw[start : start + 3 * stride] = source
    if arm in (FIELD, BOTH):
        raw[start + 3 * stride : start + 23 * stride] = field
    return bytes(raw)


def checked(file=READY):
    doc = c.j.c.load(file, config())
    parent = refit.path(refit.BOTH).read_bytes()
    _, start, stride = refit.boundaries(parent)
    source = path(ROUTE).read_bytes()[start : start + 3 * stride]
    field = path(FIELD).read_bytes()[start + 3 * stride : start + 23 * stride]
    if (
        set(doc["files"]) != set(MODES)
        or len(set(doc["files"].values())) != 4
        or field == parent[start + 3 * stride : start + 23 * stride]
    ):
        raise ValueError("Missing intervention")
    for arm in MODES:
        if checksum(path(arm)) != doc["files"][arm] or path(arm).read_bytes() != pack(
            parent, arm, source, field
        ):
            raise ValueError("Unintended edit")
    if any(
        not 0 <= v <= m
        for v, m in zip(doc["fit"], [960, 1104, 1632, 32, 16], strict=True)
    ):
        raise ValueError("Invalid training count")
    return doc


def fit():
    if READY.exists():
        return checked()
    import numpy as np

    cfg = config()
    z, ids = frames()
    target = np.eye(24)[ids, :23]
    print("Verified inputs", z.shape, flush=True)
    weights = e.projection(z, target, 0.001).T.astype("<f4")
    scores = z @ weights.T
    choices = np.where(scores.max(axis=1) >= e.THRESHOLD, scores.argmax(axis=1), -1)
    good = choices == ids
    stats = [
        int(v.sum())
        for v in (
            good[3144:4104],
            good[4104:],
            ~good[1128:2760],
            good[ids == 14],
            good[ids == 18],
        )
    ]
    files = {}
    parent = refit.path(refit.BOTH).read_bytes()
    for arm in MODES:
        raw = pack(parent, arm, weights[:3].tobytes(), weights[3:].tobytes())
        path(arm).write_bytes(raw)
        files[arm] = checksum(path(arm))
    c.j.c.save(READY, cfg, {"files": files, "fit": stats}, checked)
    print("Verified new output rows", stats, flush=True)


def job():
    from campaign import Work

    return Work(
        "span-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--span-fit"),
        (refit.READY, capture.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit()
