"""Collect final normalization outputs for paired comparisons and guard histories."""

import sys
from pathlib import Path

import dense_recall_trial as t
from binding_portable import checksum
from width_study import read

s, j, tr = t.s, t.j, t.f.tr
base = tr.base
trace = base.trace
SCRIPT = Path(__file__)
ROOT = tr.root / "compare"
W = j.NARROW
SIZE = s.N * 2 + s.GUARDS
REPEAT = tuple(range(0, SIZE, 33))
BASE = "eight"
MODES = ("center", "self", "direct", "transfer")
RESET = "reset"
READY = ROOT / "exports.json"


def marker(label):
    if label not in (BASE, *MODES, RESET):
        raise ValueError("Invalid output change")
    return ROOT / (label + ".json")


def model(label):
    marker(label)
    return (
        t.f.compact_paths(W)[0] if label in (BASE, RESET) else ROOT / (label + ".gguf")
    )


def identity(label):
    info = t.prior.pin(W, t.u.PACK)
    if label not in (BASE, RESET):
        import dense_compare_fit as fit

        info = {**info, "model": fit.checked()["files"][label]}
    return info


def config(label):
    return {
        "driver": checksum(SCRIPT),
        "files": identity(label),
        "mode": label,
        "source": read(s.READY)["digest"],
        "binary": trace.built(),
        "ref": read(tr.marker(W))["digest"],
        "edit": None if label == BASE else read(READY)["digest"],
    }


def decode(file):
    size = trace.stride(W)
    if file.stat().st_size != (SIZE + len(REPEAT)) * size:
        raise ValueError("Missing final states")
    with file.open("rb") as f:
        rows = []
        for i in range(SIZE):
            f.seek((i + 1) * size - trace.REC.size)
            z = trace.REC.unpack(f.read(trace.REC.size))
            trace.winner(z)
            rows.append(list(z))
        for n, i in enumerate(REPEAT, SIZE):
            f.seek(i * size)
            expected = f.read(size)
            f.seek(n * size)
            if expected != f.read(size):
                raise ValueError("Replay changed")
    return rows


def prior(w):
    data = tr.checked(w)
    path = tr.marker(w).with_suffix(".bin")
    if not data["hash"]:
        raise ValueError("Missing original")
    size = tr.stride(w)
    out = []
    with path.open("rb") as f:
        for i in [*range(0, 6 * s.N, 3), *range(6 * s.N, tr.SIZE)]:
            f.seek((i + 1) * size - trace.REC.size)
            out.append(list(trace.REC.unpack(f.read(trace.REC.size))))
    return out


def checked(label, file=None, verify=False):
    state = j.c.load(file or marker(label), config(label))
    path = marker(label).with_suffix(".bin")
    if not 0 < state["seconds"] < 600 or len(state["rows"]) != SIZE:
        raise ValueError("Incomplete comparison capture")
    if verify and (decode(path) != state["rows"] or checksum(path) != state["hash"]):
        raise ValueError("Changed final states")
    if label == RESET and state["hash"] != checked(BASE)["hash"]:
        raise ValueError("Original normalization did not replay")
    return state


def run(label):
    dest = marker(label)
    if dest.is_file():
        return checked(label, verify=True)
    cfg = config(label)
    ROOT.mkdir(parents=True, exist_ok=True)
    ids = s.checked()
    ids = ids[: 6 * s.N : 3] + ids[6 * s.N :]
    if len(ids) != SIZE:
        raise ValueError("Bad comparison panel")
    files = (model(label), t.f.compact_paths(W)[1])
    s.a.verify(cfg["files"], files)
    tmp, sec = base.native.execute(
        W, files, ids + [ids[i] for i in REPEAT], trace.exe(W), dest
    )
    rows = decode(tmp)
    s.a.verify(cfg["files"], files)
    tmp.replace(dest.with_suffix(".bin"))
    state = {"rows": rows, "hash": checksum(dest.with_suffix(".bin")), "seconds": sec}
    j.c.save(dest, cfg, state, lambda p: checked(label, p, True))
    changes = sum(a != b for a, b in zip(rows, prior(W), strict=True))
    print(
        "Verified gain measurement",
        label,
        len(rows),
        changes,
        round(sec, 2),
        flush=True,
    )


def jobs():
    from campaign import Work

    for label in (BASE, *MODES, RESET):
        deps = (s.READY, tr.marker(W), trace.BUILD, t.u.DONE)
        if label != BASE:
            deps += (READY, marker(BASE))
        if label == RESET:
            deps += tuple(marker(m) for m in MODES)
        yield Work(
            "compare-trace-" + label,
            marker(label),
            (*j.c.d.job().command[:-2], SCRIPT.name, label),
            deps,
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
