"""Export one set of static adapter rows for both endpoint behaviors."""

import math
import shutil
import sys
from pathlib import Path

import dense_quiet_capture as a
import dense_quiet_math as q
from binding_portable import checksum
from width_study import read

c, f, p = a.c, a.f, a.p
ROOT = a.ROOT / "edits"


def marker(k):
    a.sizes(k)
    return ROOT / (k + ".json")


def path(k, arm):
    if arm not in q.ARMS:
        raise ValueError("Unknown control")
    return marker(k).with_name(k + "-" + arm + ".gguf")


def sources(k):
    return [
        a.marker(k, a.OFF),
        *([a.wide.SEEN, a.wide.native.SEEN] if k == a.WIDE else [a.marker(k, a.ON)]),
    ]


def config(k):
    return {
        "driver": checksum(Path(__file__)),
        "math": checksum(Path(q.__file__)),
        "extract": checksum(Path(a.__file__)),
        "solver": checksum(Path(f.__file__)),
        "features": checksum(Path(f.s.__file__)),
        "layout": k,
        "seed": q.SEED,
        "rank": 8 if k != a.WIDE else 4,
        "primary": q.DUAL,
        "scale": f.RIDGE,
        "sources": [read(z)["digest"] for z in sources(k)],
        "starting": c.setup()["reference"]["adapter"]
        if k == a.WIDE
        else read(a.shared.DONE)["data"]["files"][k][a.shared.SHARED],
    }


def rank(k, j):
    return 8 if k != a.WIDE and j == 20 else 4


def count(k):
    return sum(rank(k, j) * (a.sizes(k) + p.f.HIDDEN) for j in f.SITES)


def checked(k, file=None, deep=False):
    cfg = config(k)
    doc = c.load(file or marker(k), cfg)
    if (
        set(doc["models"]) != set(q.ARMS)
        or len(set(doc["models"].values()) | {cfg["starting"]}) != 5
        or len(doc["sites"]) != 16
        or len(f.SITES) != 16
        or doc["bytes"] != a.adapter(k).stat().st_size
        or doc["parameters"] != count(k)
    ):
        raise ValueError("Changed inventory")
    for arm, sha in doc["models"].items():
        dest = path(k, arm)
        if dest.stat().st_size != doc["bytes"] or (deep and sha != checksum(dest)):
            raise ValueError("Changed export")
    for z in doc["sites"]:
        if (
            set(z["errors"]) != set(q.ARMS)
            or any(
                len(r) != 2 or any(not 0 <= n < math.inf for n in r)
                for r in z["errors"].values()
            )
            or not 0 < z["energy"][0] < math.inf
            or not abs(z["energy"][1] - 1) <= 1e-3
        ):
            raise ValueError("Invalid fit statistics")
    return doc


def write(gg, k, prior, edits):
    import numpy as np

    from dense_count_fit import load

    base = a.adapter(k)
    reader = gg.GGUFReader(str(base))
    intervals = sorted(
        (int(t.data_offset), int(t.n_bytes), t.name)
        for t in reader.tensors
        if t.name in edits[q.DUAL]
    )
    if len(intervals) != 16:
        raise ValueError("Missing input factors")
    right = {name: arr for name, arr in prior.items() if name not in edits[q.DUAL]}
    if set(right) != {p.f.names(j)[1] for j in f.SITES}:
        raise ValueError("Unexpected outputs")
    stamps = {}
    original = base.read_bytes()
    for arm, rows in edits.items():
        dest = path(k, arm)
        tmp = dest.with_suffix(".pending")
        shutil.copyfile(base, tmp)
        with tmp.open("r+b") as fp:
            for pos, n, name in intervals:
                data = rows[name].tobytes()
                if len(data) != n:
                    raise ValueError("Wrong input shape")
                fp.seek(pos)
                if fp.write(data) != n:
                    raise ValueError("Incomplete write")
        recovered = bytearray(tmp.read_bytes())
        for pos, n, _ in intervals:
            recovered[pos : pos + n] = original[pos : pos + n]
        if bytes(recovered) != original:
            raise ValueError("Did not recover original file")
        reloaded = load(gg, tmp)
        if (
            set(reloaded) != set(prior)
            or sum(x.size for x in reloaded.values()) != count(k)
            or any(
                not np.array_equal(reloaded[key], x)
                for key, x in {**right, **rows}.items()
            )
        ):
            raise ValueError("Reload failed")
        sha = checksum(tmp)
        if dest.exists() and checksum(dest) != sha:
            raise ValueError("Conflicting file")
        tmp.replace(dest)
        stamps[arm] = sha
    return stamps


def run(k):
    import numpy as np
    import torch

    import bit_tensors
    from dense_count_fit import load

    if marker(k).exists():
        return checked(k, deep=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("highest")
    cfg = config(k)
    a.checked(k, a.OFF)
    if k == a.WIDE:
        a.wide.checked()
        a.wide.native.checked()
    else:
        a.checked(k, a.ON)
    if checksum(a.adapter(k)) != cfg["starting"]:
        raise ValueError("Wrong reference")
    gg = bit_tensors.library()
    prior = load(gg, a.adapter(k))
    off, on = (a.data(k, mode) for mode in (a.OFF, a.ON))
    edits = {key: {} for key in q.ARMS}
    sites = []

    def gpu(x):
        return torch.tensor(np.array(x, copy=True), device="cuda", dtype=torch.float32)

    for j in f.SITES:
        left, right = p.f.names(j)
        inp, out = gpu(prior[left]), gpu(prior[right])
        if inp.shape != (rank(k, j), a.sizes(k)) or out.shape != (
            p.f.HIDDEN,
            rank(k, j),
        ):
            raise ValueError("Wrong dimensions")
        bare, active = (gpu(f.s.ordered(*states, j)) for states in (off, on))
        if j == 0 and not torch.equal(bare, active):
            raise ValueError("Inputs already differ before first adapter")
        mats, energy = q.learn(bare, active, inp, out)
        for arm, weights in mats.items():
            edits[arm][left] = weights.half().cpu().numpy()
        sites.append({"energy": energy})
        print("Fitted", k, j, flush=True)
    stamps = write(gg, k, prior, edits)
    back = {arm: load(gg, path(k, arm)) for arm in q.ARMS}
    for j, site in zip(f.SITES, sites, strict=True):
        left, right = p.f.names(j)
        bare, active = (gpu(f.s.ordered(*states, j)) for states in (off, on))
        mats = {arm: gpu(data[left]) for arm, data in back.items()}
        site["errors"] = q.checks(
            bare, active, gpu(prior[left]), gpu(prior[right]), mats
        )
    if cfg != config(k) or checksum(a.adapter(k)) != cfg["starting"]:
        raise ValueError("Input changed")
    doc = {
        "models": stamps,
        "bytes": a.adapter(k).stat().st_size,
        "parameters": count(k),
        "sites": sites,
    }
    c.save(marker(k), cfg, doc, lambda path: checked(k, path, True))
    print("Verified input edits and reversal", k, flush=True)


def job(k):
    from campaign import Work

    return Work(
        "quiet-fit-" + k,
        marker(k),
        ("./torch-run", "dense_quiet_fit.py", k),
        tuple(sources(k)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
