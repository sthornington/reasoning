"""Distill the predictable part of one missing residual into a low-rank down projection."""

import math
import os
import sys
from collections import Counter, defaultdict

import rule_chain_fit as chain
import rule_restore_trace as trace
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

RANK = 16
RIDGE = chain.base.RIDGE
MODES = ("phase", "uniform", "shift")
ARMS = {k + "-" + mode: (k, mode) for k in trace.BASES for mode in MODES}
RESTORED = {k + "-back": k for k in trace.BASES}
PHASES = ("context", "opening", "later")


def base(k):
    return RESTORED[k] if k in RESTORED else ARMS[k][0]


def path(k):
    if k not in ARMS:
        raise ValueError("Unexpected repair")
    return trace.root(base(k)) / (k + ".gguf")


def marker(k):
    return trace.root(k) / "fits.json"


def job(k):
    from campaign import Work

    return Work(
        "rule-restore-fit-" + k,
        marker(k),
        ("./torch-run", "rule_restore_fit.py", k),
        (trace.marker(k),),
    )


def config(k):
    cfg = trace.checked(k)
    return {
        "version": 1,
        "rank": RANK,
        "ridge": RIDGE,
        "modes": list(MODES),
        "capture": digest(read(trace.marker(k))),
        "layer": cfg["layer"],
        "model": cfg["recipient"],
    }


def design(positions):
    import numpy as np

    train = [p for p in positions if p[2] == "fit"]
    if not train or train != positions[: len(train)] or len(positions) == len(train):
        raise ValueError("Expected a separate verification split")
    prompts = Counter({(i, kind) for i, kind, *_ in train})
    counts = Counter(k for _, k in prompts)
    mass = np.array([a / counts[k] for _, k, _, _, a in train])
    if not np.isclose(mass.sum(), len(counts)):
        raise ValueError("Incorrect phase weighting")
    groups = defaultdict(list)
    for j, (_, k, _, phase, _) in enumerate(train):
        groups[k, phase].append(j)
    order = np.arange(len(train))
    for ids in groups.values():
        if len(ids) < 2:
            raise ValueError("Unmatched phase")
        order[ids] = np.roll(ids, len(ids) // 2)
    if any(train[i][0] == train[j][0] for i, j in enumerate(order)):
        raise ValueError("Reused own target")
    return mass / mass.mean(), order


def regress(x, y, weights, rank=RANK, *, penalty=None):
    """Exact rank-constrained ridge via the spectrum of the ridge fitted response."""
    import numpy as np

    if (
        x.ndim != 2
        or y.ndim != 2
        or len(x) != len(y)
        or weights.shape != (len(x),)
        or not 0 < rank <= min(*x.shape, y.shape[1])
        or not (weights > 0).all()
        or not all(np.isfinite(v).all() for v in (x, y, weights))
    ):
        raise ValueError("Bad regression")
    scale = np.sqrt(weights[:, None])
    z = x * scale
    target = y * scale
    gram = z @ z.T
    if penalty is None:
        penalty = RIDGE * np.trace(gram) / len(z)
    if not 0 < penalty < math.inf:
        raise ValueError("Empty inputs")
    eigen, basis = np.linalg.eigh(gram)
    if eigen[0] < -penalty * 1e-5:
        raise ValueError("Invalid input spectrum")
    eigen = np.maximum(0, eigen)
    response = np.sqrt(eigen / (eigen + penalty))[:, None] * (basis.T @ target)
    energy, axes = np.linalg.eigh(response @ response.T)
    if energy[-rank] <= 0:
        raise ValueError("Rank deficient targets")
    b = (response.T @ axes[:, -rank:]) / np.sqrt(energy[-rank:])
    if not np.allclose(b.T @ b, np.eye(rank), atol=1e-7):
        raise ValueError("Invalid response basis")
    a = z.T @ (basis @ ((basis.T @ (target @ b)) / (eigen[:, None] + penalty)))
    return a, b, float(energy[-rank:].sum() / energy.sum())


def stats(x, y, a, b, positions):
    import numpy as np

    if len(positions) != len(x) or len(x) != len(y):
        raise ValueError("Mismatched capture")
    delta = (x @ a) @ b.T
    measurements = {}
    for subset in ("fit", *PHASES):
        mask = [
            (split == "fit" if subset == "fit" else split != "fit" and phase == subset)
            for _, _, split, phase, _ in positions
        ]
        if not any(mask):
            raise ValueError("Missing positions")
        measurements[subset] = float(
            np.linalg.norm(y[mask] - delta[mask]) / np.linalg.norm(y[mask])
        )
    return measurements


def checked(k):
    source = base(k)
    doc = read(marker(source))
    files = doc["files"]
    if (
        doc["config"] != config(source)
        or doc["digest"] != digest(files)
        or set(files) != {source + "-" + m for m in MODES}
        or len({v["sha256"] for v in files.values()}) != len(MODES)
        or len({v["bytes"] for v in files.values()}) != 1
    ):
        raise ValueError("Changed distillation")
    for name, rec in files.items():
        if (
            rec["parameters"] != trace.STRIDE * RANK
            or not 0 <= rec["error"] < 0.01
            or not 0 < rec["share"] <= 1.000001
            or set(rec["residual"]) != {"fit", *PHASES}
            or not all(0 <= v < math.inf for v in rec["residual"].values())
            or path(name).stat().st_size != rec["bytes"]
            or checksum(path(name)) != rec["sha256"]
        ):
            raise ValueError("Changed adapter")
    return files


def run(k):
    os.environ["OPENBLAS_NUM_THREADS"] = "4"
    os.environ["OMP_NUM_THREADS"] = "4"
    import numpy as np
    import torch

    import down_lora

    cfg = config(k)
    trace.checked(k, True)
    rows = trace.material()
    positions = trace.positions(rows)
    weights, order = design(positions)
    counts = [len(r[3]) for r in rows]

    def matrices(field):
        return chain.arrays(
            np.memmap(trace.root(k) / (field + ".bin"), mode="r", dtype="<f4"), counts
        )

    features, before = matrices("before")
    _, after = matrices("after")
    x = features.astype("d")
    y = after.astype("d") - before
    if (
        len(weights) != 1023
        or x.shape != (len(positions), trace.WIDTH)
        or y.shape != (len(x), trace.HIDDEN)
    ):
        raise ValueError("Unexpected sample")
    g = chain.base.bit_tensors.library()
    files = {}
    n = len(weights)
    for mode in MODES:
        name = k + "-" + mode
        a, b, share = regress(
            x[:n],
            y[order] if mode == "shift" else y[:n],
            np.ones_like(weights) if mode == "uniform" else weights,
        )
        scale = np.sqrt(np.linalg.norm(b, axis=0) / np.linalg.norm(a, axis=0))
        factors = [
            (
                torch.from_numpy((a * scale).T.copy()).half(),
                torch.from_numpy(b / scale).half(),
            )
        ]
        loaded = down_lora.export(
            g, path(name), factors, layers=[cfg["layer"]], alpha=RANK
        )
        aa, bb = [value.double().numpy() for value in loaded[0]]
        expected = (x @ a) @ b.T
        actual = (x @ aa.T) @ bb.T
        diff = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
        errors = stats(x, y, aa.T, bb, positions)
        files[name] = {
            "parameters": aa.size + bb.size,
            "bytes": path(name).stat().st_size,
            "sha256": checksum(path(name)),
            "residual": errors,
            "share": share,
            "error": diff,
        }
        print(name, round(share, 4), [round(t, 5) for t in errors.values()], flush=True)
    if config(k) != cfg:
        raise ValueError("Recorded inputs changed")
    write(marker(k), {"config": cfg, "files": files, "digest": digest(files)})
    checked(k + "-phase")
    print("Verified", k, "restorations")


if __name__ == "__main__":
    run(sys.argv[1])
