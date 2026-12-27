"""Measure the cost of deleting packed groups twice within each of the same layers."""

import fcntl

import block_cut as b
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

DONE = b.BASE / "paired.json"
ORDERS = ("plain", "energy")


def spec():
    return {
        "inputs": {k: b.o.t.checked(k)["sha256"] for k in ORDERS},
        "original": b.spec(),
        "measurements": digest(read(b.DONE)["records"]),
        "sorted": b.o.checked(b.SOURCE)["sorted_layers"],
        "version": 1,
    }


def merge(first, second, layers):
    if set(layers) - set(range(b.f.N)) or len(set(layers)) != 19:
        raise ValueError("Unknown placement")
    b.validate(first)
    b.validate(second)
    return {
        k: [
            a if (i in layers) == (k == "energy") else x
            for i, (a, x) in enumerate(zip(first, second, strict=True))
        ]
        for k in ORDERS
    }


def checked():
    data = read(DONE)
    if data["spec"] != spec() or data["digest"] != digest(data["opposite"]):
        raise ValueError("Changed contrast")
    return merge(read(b.DONE)["records"], data["opposite"], data["spec"]["sorted"])


def run():
    import numpy as np
    import torch

    cfg = spec()
    g = b.f.o.tensors.library()
    sources = {k: b.o.t.path(k) for k in ORDERS}
    if (
        any(checksum(p) != cfg["inputs"][k] for k, p in sources.items())
        or checksum(b.o.path(b.SOURCE)) != cfg["original"]["parent"]
    ):
        raise ValueError("Changed order or reference")
    books = {k: b.f.o.table(g.GGUFReader(str(file))) for k, file in sources.items()}
    current = b.f.o.table(g.GGUFReader(str(b.o.path(b.SOURCE))))
    channels = torch.load(b.f.LINEAGE, weights_only=True).numpy()
    extra = []
    for i in range(b.f.N):
        observed, other = ORDERS if i not in cfg["sorted"] else ORDERS[::-1]
        if any(
            not np.array_equal(current[q].data, books[observed][q].data)
            for q in b.f.o.names(i)
        ):
            raise ValueError("Source does not match local channel order")
        row = b.assess(
            g, books[other], i, channels[i], [i] if other == "energy" else []
        )
        extra.append(row)
        print("Paired layer", i + 1, flush=True)
    b.validate(extra)
    write(DONE, {"spec": cfg, "opposite": extra, "digest": digest(extra)})


def job():
    from campaign import Work

    return Work("cut-paired", DONE, ("./run-block-cut", "--compare"), (b.DONE,))


if __name__ == "__main__":
    with (b.BASE / "pairs.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not DONE.is_file():
            run()
        checked()
