"""Rebuild one complete deployment at a time. Persist its selection and byte identity."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_three_stream as pack
from binding_portable import checksum
from width_study import read

rank = pack.rank
parent = rank.fit
local = parent.local
SCRIPT = Path(__file__)
ROOT = rank.states.ROOT / "exports"
READY = ROOT / "manifest.json"
BASE, RESET = "original", "restore"
EDITS = {a + str(n): (a, n) for n in (106, 53, 26) for a in (rank.PAIRED, rank.CONTROL)}
ORDER = (BASE, *EDITS, RESET)


def head(a):
    if a not in ORDER:
        raise ValueError("Unknown physical trial")
    return local.head(local.FULL)


def config():
    return {
        "driver": checksum(SCRIPT),
        "writer": checksum(pack.SCRIPT),
        "selection": read(rank.READY)["digest"],
        "parent": parent.config()["parent"],
        "head": checksum(head(BASE)),
    }


def selected():
    ranks = rank.checked()
    return {a: ranks[key][str(n)][0] for a, (key, n) in EDITS.items()}


def validate(ref, original, groups):
    changed = sum(i in (0, 2, 3, 5, 7, 8, 10, 12) for i, _ in groups)
    weights = len(groups) * 3 * pack.W * pack.BLOCK + changed * pack.BLOCK * 4
    saved = len(groups) * 3 * pack.W * 110 + changed * pack.BLOCK * 8
    if (
        ref["bytes"] != original["bytes"] - saved
        or ref["parameters"] != original["parameters"] - weights
        or any(len(ref[k]) != 64 or ref[k] == original[k] for k in ("model", "adapter"))
    ):
        raise ValueError("Wrong width or adapter reduction")


def checked(file=READY):
    cfg = config()
    doc = local.STORE.load(file, cfg)
    plans = selected()
    if (
        doc["selected"] != plans
        or set(doc["files"]) != set(ORDER[:-1])
        or doc["files"][BASE] != cfg["parent"]
    ):
        raise ValueError("Changed export plans")
    for a, groups in plans.items():
        validate(doc["files"][a], cfg["parent"], groups)
    for n in rank.BUDGETS:
        pair, control = (doc["files"][k + str(n)] for k in (rank.PAIRED, rank.CONTROL))
        if any(pair[k] != control[k] for k in ("parameters", "bytes")):
            raise ValueError("Unmatched physical control")
    return doc


def verify(a, paths, ref):
    if len(paths) != 2 or sum(p.stat().st_size for p in paths) != ref["bytes"]:
        raise ValueError("Wrong export length")
    local.cut.depth.tr.r.t.a.verify(ref, paths)
    if checksum(head(a)) != read(READY)["config"]["head"]:
        raise ValueError("Changed delivery file")


def materialize(a, folder):
    if a not in EDITS:
        raise ValueError("Not a compact file")
    doc = checked()
    dest = folder / "model.gguf", folder / "adapter.gguf"
    ref = pack.build(doc["selected"][a], dest)
    if ref != doc["files"][a]:
        raise ValueError("Nonreproducible export")
    verify(a, dest, ref)
    return dest


@contextmanager
def opened(a):
    doc = checked()
    ref = doc["files"][BASE if a == RESET else a]
    if a not in EDITS:
        paths = parent.parent()
        verify(a, paths, ref)
        yield paths
        verify(a, paths, ref)
        return
    with TemporaryDirectory(dir="/dev/shm", prefix="reason-student-") as tmp:
        paths = materialize(a, Path(tmp))
        yield paths
        verify(a, paths, ref)


def run():
    if READY.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    local.checked()
    plans = selected()
    reference = cfg["parent"]
    if pack.build([]) != reference:
        raise ValueError("Identity export changed")
    files = {BASE: reference}
    for a, groups in plans.items():
        with TemporaryDirectory(dir="/dev/shm", prefix="reason-export-") as directory:
            dest = tuple(Path(directory) / k for k in ("base.gguf", "adapter.gguf"))
            ref = pack.build(groups, dest)
            validate(ref, reference, groups)
            files[a] = ref
            print(
                "Verified export",
                a,
                ref["parameters"],
                ref["bytes"] + head(a).stat().st_size,
                flush=True,
            )
    if cfg != config() or pack.build([]) != reference:
        raise ValueError("Source changed during export")
    local.STORE.save(READY, cfg, {"selected": plans, "files": files}, checked)


def job():
    from campaign import Work

    return Work(
        "stream-export",
        READY,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (rank.READY, local.READY),
    )


if __name__ == "__main__":
    run()
