"""Separate missing input prediction from the downstream effect of an ideal activation."""

import math
import sys
from pathlib import Path

import dense_interior_fit as f
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, net, study = f.t, f.net, f.study
ROOT = f.ROOT / "direct"
SEEN = ROOT / "captured.json"
TRACE = ROOT / "states.bin"
PATCH = ROOT / "patches.bin"
READY = ROOT / "ready.json"
DONE = ROOT / "tested.json"
ARMS = ("supplied", "negative", "permuted", "predicted")
SEED = 374251


def cases():
    return [item for rows in t.panels().values() for item in rows]


def config():
    return {
        "program": checksum(Path(__file__)),
        "fit": read(f.DONE)["digest"],
        "model": net.config(f.BASE),
        "teacher": read(t.DONE)["digest"],
        "base": read(f.marker(f.BASE))["digest"],
        "adapter": read(f.marker(f.TRANSFER))["digest"],
        "layer": f.LAYER,
        "seed": SEED,
        "arms": list(ARMS),
        "cases": digest([q.prompt for q in cases()]),
    }


def captured(file=SEEN):
    data = study.load(file, config())
    base = read(f.marker(f.BASE))["data"]["rows"]
    if (
        TRACE.stat().st_size != len(cases()) * net.stride(f.BASE) * 4
        or checksum(TRACE) != data["sha256"]
        or len(data["rows"]) != len(cases())
        or not 0 < data["seconds"] < 1e6
        or [r[0][0] for r in data["rows"]] != [z[0] for z in base]
    ):
        raise ValueError("Invalid compact states")
    return data


def capture():
    if SEEN.exists():
        captured()
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    f.verified(f.BASE)
    f.verified(f.RESET)
    model = net.model(f.BASE)
    before = cfg["model"]["model"]
    if checksum(model) != before:
        raise ValueError("Different compact model")
    data = net.execute(f.BASE, cases(), (), TRACE, "interior-direct")
    if checksum(model) != before:
        raise ValueError("Changed compact model")
    data["sha256"] = checksum(TRACE)
    study.save(SEEN, cfg, data, captured)


def directions(coords, branch, score, x, left, right):
    import numpy as np

    n = len(branch)
    rotation, _, _ = f.align(coords[:n], branch, score)
    if (
        not np.allclose(rotation.T, right, atol=0.00051, rtol=0)
        or not np.linalg.norm(coords[:n]) > 0
        or len(x) != len(coords) * 4
    ):
        raise ValueError("Changed fitted basis")
    mapped = coords @ rotation * (np.linalg.norm(branch) / np.linalg.norm(coords[:n]))
    supplied = (mapped[:, None, :] * np.array([1, -1, -1, 1])[None, :, None]).reshape(
        len(x), -1
    )
    prediction = x @ left.T @ right.T
    perm = np.random.default_rng(SEED).permutation(supplied.shape[1])
    result = np.stack((supplied, -supplied, supplied[:, perm], prediction), axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Invalid supplied perturbation")
    return result.astype("<f4")


def ready(file=READY):
    data = study.load(file, config())
    if (
        data["source"] != read(SEEN)["digest"]
        or PATCH.stat().st_size != len(cases()) * net.DIM * 4 * len(ARMS)
        or checksum(PATCH) != data["sha256"]
        or set(data["stats"]) != set(t.SPLITS)
        or any(
            len(z) != 2 or not -1.0001 <= z[0] <= 1.0001 or not 0 <= z[1] < 1e6
            for z in data["stats"].values()
        )
    ):
        raise ValueError("Changed patch data")
    return data


def prepare():
    if READY.exists():
        ready()
        return
    import numpy as np

    import bit_tensors
    from dense_count_fit import load

    cfg = config()
    captured()
    f.checked()
    t.complete()
    panels = t.panels()
    frame = t.frame()[2:]
    signals = []
    for split, rows in panels.items():
        raw = np.fromfile(t.marker(split).with_suffix(".bin"), dtype="<f4").reshape(
            2, len(rows), t.s.D
        )
        signals.append(t.joint(raw.mean(axis=0, dtype="d")) @ frame.T)
    train = read(t.marker(t.FIT))["data"]
    score = np.asarray([r[t.s.OPEN] for r in train["runs"]]).mean(axis=0)
    full = np.memmap(
        TRACE, dtype="<f4", mode="r", shape=(len(cases()), net.stride(f.BASE))
    )
    orig = np.memmap(f.TRACE, dtype="<f4", mode="r", shape=(t.p.N, net.stride(f.BASE)))
    if not np.array_equal(full[: t.p.N], orig):
        raise ValueError("Changed student calibration states")
    branch = orig[:, f.LAYER * net.DIM : (f.LAYER + 1) * net.DIM].astype("d")
    start = net.SPAN + sum(net.WIDTHS[: f.LAYER])
    x = full[:, start : start + net.WIDTHS[f.LAYER]].astype("d")
    mats = load(bit_tensors.library(), f.path(f.TRANSFER))
    key = f"blk.{f.LAYER}.ffn_down.weight.lora_"
    patch = directions(
        np.vstack(signals),
        t.joint(branch),
        t.joint(score[:, None])[:, 0],
        x,
        mats[key + "a"].astype("d"),
        mats[key + "b"].astype("d"),
    )
    patch.tofile(PATCH)
    stats = {}
    j = 0
    for split, rows in panels.items():
        supplied, predicted = (patch[j : j + len(rows), i].astype("d") for i in (0, 3))
        a, b = np.linalg.norm(supplied), np.linalg.norm(predicted)
        if min(a, b) <= 0:
            raise ValueError("Zero intervention length")
        stats[split] = [float(np.sum(supplied * predicted) / (a * b)), float(b / a)]
        j += len(rows)
    study.save(
        READY,
        cfg,
        {"source": read(SEEN)["digest"], "sha256": checksum(PATCH), "stats": stats},
        ready,
    )
    print("Prepared matched layer 20 interventions", flush=True)


def measured(file=DONE):
    data = study.load(file, config())
    source = study.load(SEEN, config())["rows"]
    if (
        data["patches"] != read(READY)["digest"]
        or len(data["rows"]) != len(cases())
        or not 0 < data["seconds"] < math.inf
        or any(
            len(out) != len(ARMS) + 1 or out[:1] != ref
            for out, ref in zip(data["rows"], source, strict=True)
        )
    ):
        raise ValueError("Incomplete student intervention")
    return data


def run():
    if DONE.exists():
        measured()
        return
    cfg = config()
    captured()
    ready()
    if checksum(net.model(f.BASE)) != cfg["model"]["model"]:
        raise ValueError("Invalid source")
    data = net.execute(
        f.BASE, cases(), [f.LAYER] * len(ARMS), PATCH, "interior-supplied"
    )
    if checksum(net.model(f.BASE)) != cfg["model"]["model"]:
        raise ValueError("Source changed")
    data["patches"] = read(READY)["digest"]
    study.save(DONE, cfg, data, measured)
    print(
        "Verified",
        len(data["rows"]),
        "activation comparisons and exact rollback",
        flush=True,
    )


def jobs():
    from campaign import Work

    native = net.n.job().command[:-1]
    yield Work(
        "interior-late-capture",
        SEEN,
        (*native, "dense_interior_direct.py", "capture"),
        (f.marker(f.RESET),),
    )
    yield Work(
        "interior-late-prepare",
        READY,
        ("./torch-run", "dense_interior_direct.py", "prepare"),
        (SEEN,),
    )
    yield Work(
        "interior-late-test",
        DONE,
        (*native, "dense_interior_direct.py", "run"),
        (READY,),
    )


if __name__ == "__main__":
    {"capture": capture, "prepare": prepare, "run": run}[sys.argv[1]]()
