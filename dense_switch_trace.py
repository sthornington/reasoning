"""Physical checks and native final-gain records on a frozen binary-action panel."""

import sys
from functools import cache
from pathlib import Path

import dense_switch_trial as origin
from binding_portable import checksum
from width_study import read

s, t, j = origin.s, origin.t, origin.j
c = origin.c
SCRIPT = Path(__file__)
ROOT = s.ROOT / "norm"
READY = ROOT / "exports.json"
MODES = ("raw", "shared", "local", "flipped")
ORDER = (c.BASE, *MODES, c.RESET)
SPLITS = s.SPLITS
TOTAL = sum(s.SIZES.values())
N = s.SIZES[s.TRAIN]
REPEATS = tuple(range(0, TOTAL, 64))
HEADS = (4, 5, 0, 1)


def marker(m):
    if m not in ORDER:
        raise ValueError("Unknown contrast")
    return ROOT / (m + ".json")


def model(m):
    marker(m)
    if m in (c.BASE, c.RESET):
        return c.model(c.BASE)
    return ROOT / (m + ".gguf")


def deployment(m):
    marker(m)
    w, ref, (_, adapter) = t.deployment(c.BASE)
    if m not in (c.BASE, c.RESET):
        import dense_switch_fit as fit

        ref = {**ref, "model": fit.checked()["files"][m]}
    return w, ref, (model(m), adapter)


def config(m):
    return {
        "script": checksum(SCRIPT),
        "tap": checksum(c.SCRIPT),
        "exe": c.trace.built(),
        "label": m,
        "ref": deployment(m)[1],
        "prompts": read(origin.marker(t.WIDE))["digest"],
        "panel": read(s.SEAL)["digest"],
        "weights": None if m == c.BASE else read(READY)["digest"],
    }


@cache
def reader():
    recorder = j.d.previous.isolate(c)
    recorder.REPEAT = REPEATS
    recorder.SIZE = TOTAL
    return recorder


def checked(m, file=None, verify=False):
    doc = j.c.load(file or marker(m), config(m))
    path = marker(m).with_suffix(".bin")
    if not 0 < doc["seconds"] < 600 or len(doc["rows"]) != TOTAL:
        raise ValueError("Incomplete capture")
    if verify and (
        reader().decode(path) != doc["rows"] or checksum(path) != doc["hash"]
    ):
        raise ValueError("Changed trace")
    if m == c.RESET and doc["hash"] != checked(c.BASE)["hash"]:
        raise ValueError("Final states changed on rollback")
    return doc


def run(m):
    dest = marker(m)
    if dest.is_file():
        return checked(m, verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(m)
    w, ref, paths = deployment(m)
    t.a.verify(ref, paths)
    by = origin.inputs()
    ids = [seq for split in SPLITS for seq in by[split]]
    if len(ids) != TOTAL or len({tuple(seq) for seq in ids}) != TOTAL:
        raise ValueError("Missing or repeated inputs")
    tmp, sec = c.base.native.execute(
        w, paths, ids + [ids[i] for i in REPEATS], c.trace.exe(w), dest
    )
    rows = reader().decode(tmp)
    t.a.verify(ref, paths)
    tmp.replace(dest.with_suffix(".bin"))
    data = {"seconds": sec, "rows": rows, "hash": checksum(dest.with_suffix(".bin"))}
    j.c.save(dest, cfg, data, lambda f: checked(m, f, True))
    print("Verified form activations", m, len(rows), round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    for m in ORDER:
        deps = [origin.marker(t.WIDE), s.SEAL, c.trace.BUILD]
        if m != c.BASE:
            deps.extend([marker(c.BASE), READY])
        if m == c.RESET:
            deps.extend(marker(k) for k in MODES)
        yield Work(
            "forms-trace-" + m,
            marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
