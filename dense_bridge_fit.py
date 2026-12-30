"""Transfer truth margins and count contrasts into independent protected directions."""

import math
from pathlib import Path

import dense_bridge as src
import dense_five_fit as count
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

n, small = src.n, src.small
ROOT = src.ROOT
DONE = ROOT / "fit.json"
PAD, COUNT, TRUTH, BOTH, SHUFFLE = ARMS = ("pad", "count", "truth", "both", "shuffle")
SEED = 372744
RIDGE = (0.01, 1e-5)
RANK = 8


def path(k):
    if k not in ARMS:
        raise ValueError(k)
    return ROOT / (k + ".gguf")


def config():
    return {
        "source": checksum(Path(__file__)),
        "readout": checksum(Path("dense_five_fit.py")),
        "capture": read(src.DONE)["digest"],
        "inputs": src.config(),
        "ridge": list(RIDGE),
        "rank": RANK,
        "seed": SEED,
    }


def solve(x, q, target, lam):
    import numpy as np

    z = x - (x @ q) @ q.T
    scale = np.linalg.norm(z) / math.sqrt(len(z))
    if not scale > 0 or not lam > 0:
        raise ValueError("Unusable features")
    z /= scale
    k = z @ z.T
    return np.linalg.solve(k + lam * np.eye(len(z)), target).T @ z / scale


def assemble(old, readout, judge=None, counts=None):
    import numpy as np

    prefix = "blk.25.ffn_down.weight.lora_"
    a, b = prefix + "a", prefix + "b"
    dim = n.HIDDEN
    if (
        old[a].shape != (1, dim)
        or old[b].shape != (3072, 1)
        or readout.shape != (3072, 4)
    ):
        raise ValueError("Changed geometry")
    x = np.zeros((RANK, dim), dtype="<f2")
    y = np.zeros((3072, RANK), dtype="<f2")
    x[0] = old[a][0]
    y[:, 0] = old[b][:, 0] * RANK
    if judge is not None:
        x[1] = judge[0]
        y[:, 1] = y[:, 0]
    if counts is not None:
        x[2:6] = counts
        y[:, 2:6] = readout
    if not all(np.isfinite(m).all() and m.any() for m in (x, y)):
        raise ValueError("Nonfinite or empty factors")
    return {a: x, b: y}


def fit(gg, data):
    import numpy as np

    import rule_vote_rank as save

    tables = {v.name: v for v in gg.GGUFReader(str(n.MODEL)).tensors}
    old = src.wide.fit.load(gg, small.adapter(small.OUTCOME))
    basis, readout = count.output(gg, tables)
    truth, total = src.teacher()
    t = np.asarray(truth)[:, None]
    c = count.center(np.array(total))
    current = data["rows"]
    a = np.array([[s[0] - s[1]] for _, _, s in current[:315]])
    b = count.center(np.array([s[2:7] for _, _, s in current[315:]]))
    g = np.memmap(n.TRACE, dtype="<f4", mode="r", shape=(827, src.STRIDE))[
        315:, : n.HIDDEN
    ].astype("d")
    q = np.linalg.qr(g.T, mode="reduced")[0]
    states = np.memmap(src.TRACE, dtype="<f4", mode="r", shape=(331, src.STRIDE))
    x = states[:, : n.HIDDEN].astype("d") / np.sqrt(
        np.mean(states[:, n.HIDDEN :].astype("d") ** 2, axis=1, keepdims=True) + 1e-5
    )
    jt, ct = x[:315], x[315:]
    rng = np.random.default_rng(SEED)

    def transfer(y, z):
        return solve(jt, q, y - a, RIDGE[0]), solve(ct, q, (z - b) @ basis, RIDGE[1])

    truth_vec, count_vec = transfer(t, c)
    wrong = transfer(rng.permutation(t), rng.permutation(c))
    files = {}
    for k, v, w in (
        (PAD, None, None),
        (COUNT, None, count_vec),
        (TRUTH, truth_vec, None),
        (BOTH, truth_vec, count_vec),
        (SHUFFLE, *wrong),
    ):
        mats = assemble(old, readout, v, w)
        left = next(iter(mats.values()))
        raw = (
            np.vstack([u for u in (v, w) if u is not None])
            if k != PAD
            else np.zeros((1, n.HIDDEN))
        )
        if np.max(np.abs(g @ raw.T)) > 1e-6:
            raise ValueError("Guard violated")
        save.save_adapter(gg, path(k), mats, 2)
        predicted_t = a + jt @ left[1:2].astype("d").T
        predicted_c = b + ct @ left[2:6].astype("d").T @ basis.T
        files[k] = {
            "bytes": path(k).stat().st_size,
            "sha256": checksum(path(k)),
            "params": sum(v.size for v in mats.values()),
            "guard": float(np.max(np.abs(g @ left[1:].astype("d").T))),
            "judgments": int(((predicted_t >= 0) == (t >= 0)).sum()),
            "counts": int((predicted_c.argmax(axis=1) == c.argmax(axis=1)).sum()),
        }
        print(k, files[k]["judgments"], files[k]["counts"], flush=True)
    return {
        "files": files,
        "yes": float((t - a).mean()),
        "counts": (c - b).mean(axis=0).tolist(),
    }


def checked(file=DONE):
    d = read(file)
    data = d["data"]
    files = data["files"]
    if (
        d["config"] != config()
        or digest(data) != d["digest"]
        or set(files) != set(ARMS)
        or len({v["sha256"] for v in files.values()}) != len(ARMS)
        or len(data["counts"]) != 5
        or not all(map(math.isfinite, [data["yes"], *data["counts"]]))
        or any(
            checksum(path(k)) != v["sha256"]
            or path(k).stat().st_size != v["bytes"]
            or v["params"] != RANK * src.STRIDE
            for k, v in files.items()
        )
    ):
        raise ValueError("Changed cross-width edit")
    return data


def run():
    if DONE.is_file():
        checked()
        return
    import bit_tensors

    cfg = config()
    obs = src.checked()
    n.checked()
    if checksum(n.MODEL) != cfg["inputs"]["probe"]["model"]:
        raise ValueError("Changed student")
    data = fit(bit_tensors.library(), obs)
    if cfg != config() or checksum(n.MODEL) != cfg["inputs"]["probe"]["model"]:
        raise ValueError("Changed fit")
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)


def job():
    from campaign import Work

    return Work("bridge-fit", DONE, ("./torch-run", "dense_bridge_fit.py"), (src.DONE,))


if __name__ == "__main__":
    run()
