"""Self-distill the outgoing residual or the branch alone into rank-eight down projections."""

import math
from statistics import mean

import dense_flow_transfer as fixed
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

f, d = fixed.f, fixed.d
ROOT = f.ROOT / "output"
DONE = ROOT / "fit.json"
RANK = 8
SEED = 371781
STATE = "out-state"
BRANCH = "out-branch"
OPPOSITE = "out-reverse"
SHUFFLE = "out-permuted"
ARMS = (STATE, BRANCH, OPPOSITE, SHUFFLE)
DIRECTIONS = {STATE: 1, BRANCH: 0, OPPOSITE: -1}
PARAMS = 26 * RANK * (8448 + 3072)


def path(k):
    if k not in ARMS:
        raise ValueError("Unknown adapter")
    return ROOT / (k + ".gguf")


def config(verify=False):
    if verify:
        d.traced()
        f.checked(d.PACKED)
        if checksum(d.model(d.PACKED)) != d.packed()["model"]:
            raise ValueError("Changed recipient")
    return {
        "version": 1,
        "rank": RANK,
        "seed": SEED,
        "fit": 512,
        "hold": 256,
        "model": d.packed(),
        "inputs": d.PIN,
        "parent": read(d.TRACED)["sha256"],
        "compressed": read(f.marker(d.PACKED))["sha256"],
        "directions": DIRECTIONS,
    }


def hidden(gg, tables, i, x):
    import numpy as np

    import rule_vote_wait as w

    norm = tables[f"blk.{i}.ffn_norm.weight"].data.ravel()
    a = (w.f.normalize(x) * norm).astype("f")
    gate, up = (d.bits.c.w.p.project(gg, tables[key], a) for key in d.bits.inputs(i))
    return gate / (1 + np.exp(-np.clip(gate, -80, 80))) * up


def components(u, v, x, y):
    # u,v are parent input/output. x,y are compressed input/output.
    if not u.shape == v.shape == x.shape == y.shape:
        raise ValueError("Changed shape")
    incoming = u - x
    branch = (v - u) - (y - x)
    return incoming, branch


def solve(h, incoming, branch, rank=RANK):
    import numpy as np

    if (
        len(h) != 512
        or len(incoming) != 512
        or incoming.shape != branch.shape
        or h.ndim != 2
        or incoming.ndim != 2
    ):
        raise ValueError("Use only matched fitting histories")
    parts = f.t.edits.views
    groups = parts(h.astype("d"))
    scale = [np.linalg.norm(v) for v in groups]
    if min(scale) <= 0:
        raise ValueError("Degenerate fit")

    def stack(groups):
        return np.vstack([v / s for v, s in zip(groups, scale, strict=True)])

    z = stack(groups)
    vals, left = np.linalg.eigh(z @ z.T)
    if not vals[-rank] > 1e-12 or not np.isfinite(vals).all():
        raise ValueError("Missing directions")
    basis = (left[:, -rank:] / np.sqrt(vals[-rank:])).T
    a = basis @ z
    if not np.allclose(a @ a.T, np.eye(rank), atol=1e-7):
        raise ValueError("Invalid basis")
    matrices = {}
    for key, sign in DIRECTIONS.items():
        target = stack(parts(branch.astype("d") + sign * incoming.astype("d")))
        matrices[key] = (basis @ target).T.astype("<f2")
    return a.astype("<f2"), matrices


def error(target, current):
    import numpy as np

    a = fixed.signal.powers(target)
    b = fixed.signal.powers(current - target)
    if np.any(a <= 0) or not np.isfinite(b).all():
        raise ValueError("Degenerate evaluation")
    return (b / a).tolist()


def build(gg, tables):
    import numpy as np

    traces = [
        np.memmap(p, dtype="<f4", mode="r", shape=(768, f.native.STRIDE // 4))
        for p in (d.TRACE, f.binary(d.PACKED))
    ]
    weights = {k: {} for k in ARMS}
    data = {k: [] for k in (d.PACKED, *ARMS)}
    for i in range(26):
        p = 6144 * i
        u, v, x, y = [
            q[:, p + 3072 * j : p + 3072 * (j + 1)] for q in traces for j in (0, 1)
        ]
        h = hidden(gg, tables, i, x)
        incoming, branch = components(u[:512], v[:512], x[:512], y[:512])
        a, bs = solve(h[:512], incoming, branch)
        bs[SHUFFLE] = np.random.default_rng(SEED + i).permutation(bs[STATE], axis=0)
        stem = f"blk.{i}.ffn_down.weight.lora_"
        for k, b in bs.items():
            if not np.isfinite(a).all() or not np.isfinite(b).all() or not np.any(b):
                raise ValueError("Nonfinite or empty correction")
            weights[k][stem + "a"] = np.ascontiguousarray(a)
            weights[k][stem + "b"] = np.ascontiguousarray(b)
        for k, scores in data.items():
            proposal = y[512:]
            if k != d.PACKED:
                proposal = proposal + (h[512:] @ a.astype("f").T) @ bs[k].astype("f").T
            scores.append(
                [error(v[512:] - u[512:], proposal - x[512:]), error(v[512:], proposal)]
            )
        print("Evaluated", i + 1, "of 26", flush=True)
    return weights, data


def records(file=DONE):
    doc = read(file)
    data = doc["data"]
    if (
        config() != doc["config"]
        or digest(data) != doc["digest"]
        or set(data["files"]) != set(ARMS)
        or set(data["errors"]) != {d.PACKED, *ARMS}
        or len({info["sha256"] for info in data["files"].values()}) != len(ARMS)
        or len({info["bytes"] for info in data["files"].values()}) != 1
    ):
        raise ValueError("Invalid comparison")
    for k, r in data["files"].items():
        if (
            r["bytes"] != path(k).stat().st_size
            or checksum(path(k)) != r["sha256"]
            or not r["bytes"] > 2 * PARAMS
        ):
            raise ValueError("Invalid adapter")
    for group in data["errors"].values():
        if len(group) != 26:
            raise ValueError("Missing layers")
        for pair in group:
            if len(pair) != 2 or any(
                len(row) != 8 or not all(0 <= x < math.inf for x in row) for row in pair
            ):
                raise ValueError("Invalid measurement")
    return data


def summary(data):
    return {
        k: [
            [mean(col) for col in zip(*stage, strict=True)]
            for stage in zip(*layers, strict=True)
        ]
        for k, layers in data["errors"].items()
    }


def run():
    import bit_tensors
    import rule_vote_rank as save

    if DONE.exists():
        records()
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(True)
    gg = bit_tensors.library()
    tables = {v.name: v for v in gg.GGUFReader(str(d.model(d.PACKED))).tensors}
    weights, errors = build(gg, tables)
    files = {}
    for k, mats in weights.items():
        if sum(m.size for m in mats.values()) != PARAMS or RANK != 8:
            raise ValueError("Wrong export scaling")
        save.save_adapter(gg, path(k), mats, 52)
        files[k] = {"bytes": path(k).stat().st_size, "sha256": checksum(path(k))}
    if cfg != config(True):
        raise ValueError("Inputs changed")
    data = {"files": files, "errors": errors}
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    records(tmp)
    tmp.replace(DONE)
    print("Verified four down adapters", flush=True)


if __name__ == "__main__":
    run()
