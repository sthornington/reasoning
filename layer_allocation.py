"""Encode matched per-layer restoration and fixed-count channel reallocations."""

import argparse
import fcntl
import random

import omission_map as m
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

b, r = m.b, m.r
ROOT = r.ROOT / "allocation"
SEED = 149026
CONTROL = "uniform"
PLACEMENTS = dict(zip(("high", "low", "random"), m.ARMS[2:5], strict=True))
ARMS = {
    CONTROL: "Uniform array",
    "donors": "Extra cut only",
    **{
        f"{kind}-{key}": f"{kind.title()}, {key}"
        for kind in ("move", "add")
        for key in PLACEMENTS
    },
}


def path(k):
    if k not in ARMS:
        raise ValueError("Unexpected allocation")
    return ROOT / (k + ".gguf")


def marker(k):
    return ROOT / (k + ".verified.json")


def allocate(removed, sorted_layers, plans):
    """Reassign exactly the same low-energy blocks under each placement."""
    if len(removed) != b.f.N or any(
        len(row) != b.COUNT - b.KEEP
        or row != sorted(set(row))
        or row[-1] != b.COUNT - 1
        or min(row) < 0
        for row in removed
    ):
        raise ValueError("Invalid input cut")
    restores = {k: set(plans[label]) for k, label in PLACEMENTS.items()}
    if any(len(x) != m.N or not x <= set(range(b.f.N)) for x in restores.values()):
        raise ValueError("Invalid selection")
    donors = sorted(set(sorted_layers).difference(*restores.values()))
    if not donors or not set(donors) <= set(range(b.f.N)):
        raise ValueError("No donors")
    random.Random(SEED).shuffle(donors)
    n = m.N * (b.COUNT - b.KEEP)
    additions = {}
    for j, i in enumerate(donors):
        count = n // len(donors) + int(j < n % len(donors))
        eligible = sorted(set(range(b.COUNT)) - set(removed[i]), reverse=True)
        if count >= len(eligible):
            raise ValueError("Too few donor channels")
        additions[i] = eligible[:count]
    out = {
        CONTROL: removed,
        "donors": [
            sorted([*row, *additions.get(i, [])]) for i, row in enumerate(removed)
        ],
    }
    for k, sites in restores.items():
        restored = [[] if i in sites else row for i, row in enumerate(removed)]
        out["add-" + k] = restored
        out["move-" + k] = [
            sorted([*row, *additions.get(i, [])]) for i, row in enumerate(restored)
        ]
    if any(
        sum(map(len, rows))
        != sum(map(len, removed)) + n * ((k == "donors") - k.startswith("add-"))
        for k, rows in out.items()
    ):
        raise ValueError("Unmatched sizes")
    return out


def design(k):
    info = b.checked(r.SOURCE)
    dropped = [v[r.SOURCE]["drop"] for v in read(b.DONE)["records"]]
    if k != CONTROL:
        selected = m.checked()["plans"]
        dropped = allocate(dropped, b.o.checked(b.SOURCE)["sorted_layers"], selected)[k]
    sizes = [b.COUNT - len(x) for x in dropped]
    added = sum(sizes) - b.KEEP * b.f.N
    cfg = {
        "version": 1,
        "intact": info["parent"],
        "cut": info["sha256"],
        "seed": SEED,
        "widths": [n * b.BLOCK for n in sizes],
        "bytes": info["bytes"] + added * b.f.HIDDEN * (144 * 2 + b.f.BLOCK_BYTES),
        "parameters": info["parameters"] + added * 3 * b.BLOCK * b.f.HIDDEN,
        "padding": sizes.count(b.COUNT) * b.f.EXTRA * 3 * b.f.HIDDEN,
    }
    return cfg, [{k: {"drop": row}} for row in dropped]


def export(k):
    import numpy as np

    cfg, plan = design(k)
    g = b.f.o.tensors.library()
    ROOT.mkdir(parents=True, exist_ok=True)
    src = b.o.path(b.SOURCE)
    if checksum(src) != cfg["intact"]:
        raise ValueError("Changed intact model")
    parent = g.GGUFReader(str(src))
    sums = [b.COUNT - len(row[k]["drop"]) for row in plan]
    sha = b.export(g, parent, cfg, plan, k, keep=sums, destination=path(k))
    if k == CONTROL:
        ref = b.path(r.SOURCE)
        if checksum(ref) != cfg["cut"]:
            raise ValueError("Changed control")
        a = g.GGUFReader(str(ref))
        other = g.GGUFReader(str(path(k)))
        if not np.array_equal(a.data[a.data_offset :], other.data[other.data_offset :]):
            raise ValueError("Uniform control differs")
    if checksum(src) != cfg["intact"] or checksum(path(k)) != sha:
        raise ValueError("Model changed during export")
    write(
        marker(k),
        {"sha256": sha, "bytes": path(k).stat().st_size, "plan": digest(plan)},
    )
    print(k, sha[:7], checked(k)["bytes"], cfg["parameters"], flush=True)


def checked(k):
    cfg, plan = design(k)
    doc = read(marker(k))
    meta = read(path(k).with_suffix(".json"))
    if (
        doc["plan"] != digest(plan)
        or not 0 < doc["bytes"] - cfg["bytes"] <= 160
        or doc["bytes"] != path(k).stat().st_size
        or meta != {**cfg, **doc, "format": k}
    ):
        raise ValueError("Invalid deployment")
    return meta


def jobs():
    from campaign import Work

    for k in ARMS:
        needs = (b.DONE,) if k == CONTROL else (marker(CONTROL), m.DONE)
        yield Work(
            "allocate-" + k, marker(k), ("./run-block-cut", "--allocation", k), needs
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=ARMS)
    key = parser.parse_args().key
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "write.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not marker(key).exists():
            export(key)
        checked(key)
