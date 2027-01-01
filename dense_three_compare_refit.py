"""A fixed-budget factorial edit of the three source rows and one inactive row."""

import struct
from pathlib import Path

import dense_three_compare_guard as g
from binding_portable import checksum
from width_study import read

e, c, t = g.e, g.c, g.t
ROOT = g.ROOT
SCRIPT = Path(__file__)
READY = ROOT / "refit.json"
BASE, GATE, MIX, BOTH, RESET = ORDER = ("prior", "gate", "mix", "both", "restore")
MODES = {BASE: 2, GATE: 3, MIX: 2, BOTH: 3}


def path(arm):
    if arm not in ORDER:
        raise ValueError("Unknown intervention")
    return ROOT / ((BASE if arm == RESET else arm) + ".bin")


def config():
    return {
        "driver": checksum(SCRIPT),
        "parent": e.checked()["files"][e.CROSS],
        "states": read(g.READY)["digest"],
        "inputs": read(g.FORMS)["digest"],
    }


def boundaries(parent):
    stride = e.D * 4
    start = len(parent) - e.QUERIES * stride
    head = len(parent) - e.BYTES
    if start != head + e.HEADER.size + 7 * e.W * 4 or head != 11280:
        raise ValueError("Changed layout")
    return head, start, stride


def pack(parent, arm, source, gate):
    head, start, stride = boundaries(parent)
    raw = bytearray(parent)
    struct.pack_into("<i", raw, head, MODES[arm])
    if arm in (MIX, BOTH):
        if len(source) != 3 * stride:
            raise ValueError("Expected three source rows")
        raw[start : start + 3 * stride] = source
    if arm in (GATE, BOTH):
        if len(gate) != stride:
            raise ValueError("Expected one detector")
        raw[-stride:] = gate
    return bytes(raw)


def checked(file=READY):
    doc = c.j.c.load(file, config())
    parent = e.path(e.CROSS).read_bytes()
    _head, start, stride = boundaries(parent)
    source = path(MIX).read_bytes()[start : start + 3 * stride]
    gate = path(GATE).read_bytes()[-stride:]
    if (
        set(doc["files"]) != set(MODES)
        or len(set(doc["files"].values())) != 4
        or source == parent[start : start + 3 * stride]
        or gate == parent[-stride:]
    ):
        raise ValueError("Missing factorial contrast")
    for arm in MODES:
        if checksum(path(arm)) != doc["files"][arm] or path(arm).read_bytes() != pack(
            parent, arm, source, gate
        ):
            raise ValueError("Off-target coordinate changed")
    if any(
        not 0 <= x <= limit
        for x, limit in zip(doc["stats"], [1128, 1632, 384, 384], strict=True)
    ):
        raise ValueError("Invalid detector fit")
    return doc


def fit():
    if READY.exists():
        return checked()
    import numpy as np

    cfg = config()
    (x, _), _ = g.f.gate.frames()
    extra = np.memmap(g.checked(), mode="r", dtype="<f4", shape=(g.N, e.D + 3))
    more = g.f.gate.normalize(extra[:, : e.D].astype(float))
    roles = [e.slot(q["gold"], 0, "opening") for q in list(c.s.panel())[:384]]
    moved = [e.slot(q["gold"], 0, "opening") for _, q, _ in g.variants()] + [2] * 192
    if np.bincount(roles).tolist() != [96, 96, 192] or np.bincount(moved).tolist() != [
        96,
        48,
        240,
    ]:
        raise ValueError("Wrong training roles")
    label = np.zeros((len(x) + len(more), 3))
    label[:384] = np.eye(3)[roles]
    label[len(x) :] = np.eye(3)[moved]
    source = e.projection(np.vstack([x, more]), label, 0.001).T.astype("<f4")
    gate = e.projection(x, np.r_[np.ones(1128), np.zeros(1632)], 0.1).astype("<f4")
    if not np.isfinite(source).all() or not np.isfinite(gate).all():
        raise ValueError("Invalid edit")
    allowed = x @ gate >= 0.7
    stats = [
        int(allowed[:1128].sum()),
        int(allowed[1128:].sum()),
        int((more @ gate >= 0.7).sum()),
        int(((more @ source.T).argmax(axis=1) == moved).sum()),
    ]
    files = {}
    parent = e.path(e.CROSS).read_bytes()
    for arm in MODES:
        raw = pack(parent, arm, source.tobytes(), gate.tobytes())
        path(arm).write_bytes(raw)
        files[arm] = checksum(path(arm))
    c.j.c.save(READY, cfg, {"files": files, "stats": stats}, checked)
    print("Verified constrained source changes", stats, flush=True)


def job():
    from campaign import Work

    return Work(
        "compare-guard-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--compare-refit"),
        (e.READY, g.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit()
