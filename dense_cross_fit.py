"""Fit an edit on the selected compact layer using discovery interactions only."""

from pathlib import Path

import dense_cross_map as study
from binding_portable import checksum
from skills_probe import digest
from width_study import read

net = study.net
ROOT = study.ROOT
DONE = ROOT / "fit.json"
RANK = 8
RIDGE = 0.01
SEED = 373199
TRANSFER, INVERSE, PERMUTE = ARMS = ("transfer", "inverse", "permute")


def path(k):
    if k not in ARMS:
        raise ValueError("Unknown edit")
    return ROOT / (k + ".gguf")


def config():
    fit_map = study.measured(study.FIT)
    return {
        "source": checksum(Path(__file__)),
        "discovery": read(study.marker(study.FIT, "map"))["digest"],
        "probe": study.setup(study.FIT),
        "guard": read(study.marker(study.GUARD, "capture"))["digest"],
        "layer": fit_map["pair"][0],
        "ridge": RIDGE,
        "rank": RANK,
        "seed": SEED,
    }


def feature(split, layer):
    import numpy as np

    x = np.memmap(
        study.trace(split, net.SMALL),
        dtype="<f4",
        mode="r",
        shape=(len(study.sample(split)), net.stride(net.SMALL)),
    )
    first = net.SPAN + sum(net.WIDTHS[:layer])
    return x[:, first : first + net.WIDTHS[layer]].astype("d")


def target(layer):
    import numpy as np

    wide, small = [
        memoryview(study.trace(study.FIT, k).read_bytes()).cast("f")
        for k in study.widths(study.FIT)
    ]
    delta = np.stack(
        [
            study.contrasts(wide, small, i, layer)[0]
            for i in range(0, len(study.sample(study.FIT)), 4)
        ]
    ).astype("d")
    return (delta[:, None, :] * np.asarray([1, -1, -1, 1])[None, :, None]).reshape(
        -1, net.DIM
    )


def rearrange(target):
    import numpy as np

    if len(target) % 4 or len(target) < 8:
        raise ValueError("Need complete comparison groups")
    groups = target.reshape(-1, 4, target.shape[1])
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(groups))
    if np.array_equal(order, np.arange(len(groups))):
        order = np.roll(order, 1)
    signs = rng.choice([-1, 1], size=(len(groups), 1, 1))
    return (groups[order] * signs).reshape(target.shape)


def solve(x, y, guards):
    import numpy as np

    if (
        x.shape[0] != y.shape[0]
        or x.shape[1] != guards.shape[1]
        or len(guards) >= x.shape[1]
    ):
        raise ValueError("Incompatible features")
    q = np.linalg.qr(guards.T, mode="reduced")[0]
    z = x - (x @ q) @ q.T
    scale = np.sqrt(np.mean(np.sum(z * z, axis=1)))
    if not scale > 0 or not np.isfinite(scale):
        raise ValueError("Degenerate features")
    z /= scale
    _, s, vt = np.linalg.svd(y, full_matrices=False)
    if s[RANK - 1] < 1e-9 or not np.isfinite(s).all():
        raise ValueError("Insufficient independent directions")
    basis = vt[:RANK].T
    kernel = z @ z.T + RIDGE * np.eye(len(z))
    files = {}
    for k, b in ((TRANSFER, y), (INVERSE, -y), (PERMUTE, rearrange(y))):
        vec = np.linalg.solve(kernel, b @ basis).T @ z / scale
        if np.max(np.abs(guards @ vec.T)) > 1e-6:
            raise ValueError("Projection failed")
        left = np.ascontiguousarray(vec, dtype="<f2")
        right = np.ascontiguousarray(basis, dtype="<f2")
        if not all(np.isfinite(u).all() and u.any() for u in (left, right)):
            raise ValueError("Bad factors")
        predicted = x @ left.astype("d").T @ right.astype("d").T
        files[k] = (
            left,
            right,
            {
                "guard": float(np.max(np.abs(guards @ left.astype("d").T))),
                "error": float(np.linalg.norm(predicted - y) / np.linalg.norm(y)),
            },
        )
    return files, float(np.sum(s[:RANK] ** 2) / np.sum(s**2))


def checked(file=DONE):
    doc = read(file)
    data = doc["data"]
    files = data["files"]
    cfg = config()
    count = (net.DIM + net.WIDTHS[cfg["layer"]]) * RANK
    if (
        doc["config"] != cfg
        or digest(data) != doc["digest"]
        or set(files) != set(ARMS)
        or not 0 < data["share"] <= 1.000001
        or len({v["sha256"] for v in files.values()}) != 3
        or any(
            v["params"] != count
            or checksum(path(k)) != v["sha256"]
            or path(k).stat().st_size != v["bytes"]
            for k, v in files.items()
        )
    ):
        raise ValueError("Invalid cross-width edits")
    return data


def run():
    if DONE.exists():
        checked()
        return
    import bit_tensors
    import rule_vote_rank as save

    gg = bit_tensors.library()
    cfg = config()
    for s in (study.FIT, study.GUARD):
        study.captured(s)
    layer = cfg["layer"]
    x = feature(study.FIT, layer)
    g = feature(study.GUARD, layer)
    weights, share = solve(x, target(layer), g)
    files = {}
    prefix = f"blk.{layer}.ffn_down.weight.lora_"
    for k, (a, b, m) in weights.items():
        save.save_adapter(gg, path(k), {prefix + "a": a, prefix + "b": b}, 2)
        files[k] = {
            **m,
            "bytes": path(k).stat().st_size,
            "sha256": checksum(path(k)),
            "params": a.size + b.size,
        }
    study.save(DONE, cfg, {"files": files, "share": share}, checked)
    print("Verified rank", RANK, "layer", layer, "energy", round(share, 5), flush=True)


def job():
    from campaign import Work

    return Work(
        "cross-weight-fit",
        DONE,
        ("./torch-run", "dense_cross_fit.py"),
        (
            study.marker(study.FIT, "map"),
            study.marker(study.CHECK, "map"),
            study.marker(study.GUARD, "capture"),
        ),
    )


if __name__ == "__main__":
    run()
