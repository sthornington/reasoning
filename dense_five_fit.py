"""Compile four truth checks and a count into a rank-four last-layer correction."""

import math
from pathlib import Path

import dense_five as src
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = src.ROOT
DONE = ROOT / "fit.json"
RANK = 4
SEED = 372129
RIDGE = 0.01
PAIR = 2.0
RAW, CHANGE, SHUFFLED = ARMS = ("scores", "paired", "shuffled")
base = src.fit.f.base
a = src.a


def path(k):
    if k not in ARMS:
        raise ValueError(k)
    return ROOT / (k + ".gguf")


def config():
    return {
        "source": checksum(Path(__file__)),
        "measure": read(src.OBSERVED)["digest"],
        "guard": read(base.f.marker(a.d.PACKED))["sha256"],
        "probe": src.config(),
        "rank": RANK,
        "seed": SEED,
        "ridge": RIDGE,
        "pair": PAIR,
    }


def shuffle(y):
    import numpy as np

    rng = np.random.default_rng(SEED)
    if len(y) % 8:
        raise ValueError("Incomplete match")
    order = np.arange(len(y)).reshape(-1, 2, 4)
    for group in order:
        # Same non-identity reassignment on both sides of one changed statement.
        group[:] = np.roll(group, int(rng.integers(1, 4)), axis=1)
    return y[order.ravel()]


def center(x):
    return x - x.mean(axis=1, keepdims=True)


def dual(gram, delta, pair):
    """Minimize ridge loss plus the squared error on paired differences."""
    import numpy as np

    if gram.shape != (len(delta), len(delta)) or len(delta) % 8 or pair < 0:
        raise ValueError("Expected pairs of four candidates")
    # Invert the 2 by 2 pair weight matrix in the dual ridge system.
    system = gram.copy()
    idx = np.arange(len(delta))
    system[idx, idx] += RIDGE * (1 + pair) / (1 + 2 * pair)
    system[idx, idx ^ 4] += RIDGE * pair / (1 + 2 * pair)
    return np.linalg.solve(system, delta)


def output(gg, tables):
    import numpy as np

    table = tables[a.d.bits.VOCAB]
    v = gg.dequantize(
        table.data.reshape(131072, -1)[list(a.IDS)], table.tensor_type
    ).astype("d")
    v *= tables["output_norm.weight"].data.ravel()
    basis = np.linalg.qr(np.eye(5)[:, :4] - np.eye(5)[:, 4:5])[0]
    target = np.zeros((11, 4))
    target[2:7] = basis
    b = v.T @ np.linalg.solve(v @ v.T, target)
    if not np.allclose(v @ b, target) or not np.allclose(basis.sum(axis=0), 0):
        raise ValueError("Wrong score subspace")
    return basis, b


def solve(gg, tables, data, targets):
    import numpy as np

    import rule_vote_rank as save

    n = len(targets)
    history = np.memmap(
        base.f.binary(a.d.PACKED),
        dtype="<f4",
        mode="r",
        shape=(768, base.f.native.STRIDE // 4),
    )
    guards = base.hidden(
        gg, tables, 25, history[:512, 25 * 6144 : 25 * 6144 + 3072]
    ).astype("d")
    q = np.linalg.qr(guards.T, mode="reduced")[0]
    states = np.memmap(src.TRACE, dtype="<f4", mode="r", shape=(n, src.STRIDE))
    x = states[:, :8448].astype("d") / np.sqrt(
        np.mean(states[:, 8448:].astype("d") ** 2, axis=1, keepdims=True) + 1.0e-5
    )
    z = x - (x @ q) @ q.T
    scale = np.linalg.norm(z) / math.sqrt(n)
    z /= scale
    gram = z @ z.T
    basis, b = output(gg, tables)
    scores = center(np.array([s[2:7] for _, _, s in data["student"]["rows"]]))
    y = center(np.array(targets))
    prior = (y - scores).mean(axis=0)
    prefix = "blk.25.ffn_down.weight.lora_"
    files = {}
    for k in ARMS:
        goal = shuffle(y) if k == SHUFFLED else y
        coeff = dual(gram, (goal - scores) @ basis, 0.0 if k == RAW else PAIR)
        v = (coeff.T @ z) / scale
        if np.max(np.abs(guards @ v.T)) > 1.0e-6:
            raise ValueError("Protected directions changed")
        left = np.ascontiguousarray(v, dtype="<f2")
        right = np.ascontiguousarray(b * (RANK / 8.0), dtype="<f2")
        if not all(np.isfinite(m).all() and m.any() for m in (left, right)):
            raise ValueError("Bad low rank factors")
        save.save_adapter(gg, path(k), {prefix + "a": left, prefix + "b": right}, 2)
        pred = scores + x @ left.astype("d").T @ basis.T
        files[k] = {
            "bytes": path(k).stat().st_size,
            "sha256": checksum(path(k)),
            "guard": float(np.max(np.abs(guards @ left.astype("d").T))),
            "agreement": int(np.sum(pred.argmax(axis=1) == y.argmax(axis=1))),
        }
        print(k, "training agreements", files[k]["agreement"], flush=True)
    return {"files": files, "prior": prior.tolist(), "n": n}


def checked(file=DONE):
    doc = read(file)
    data = doc["data"]
    files = data["files"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or set(files) != set(ARMS)
        or len(data["prior"]) != 5
        or not all(map(math.isfinite, data["prior"]))
        or data["n"] != 1536
        or len({x["sha256"] for x in files.values()}) != 3
        or any(
            path(k).stat().st_size != v["bytes"] or checksum(path(k)) != v["sha256"]
            for k, v in files.items()
        )
    ):
        raise ValueError("Changed fit")
    return data


def fit():
    if DONE.exists():
        checked()
        return
    import bit_tensors

    cfg = config()
    base.f.checked(a.d.PACKED)
    data, y = src.checked()
    model = a.t.model(a.t.BASE)
    if checksum(model) != cfg["probe"]["probe"]["model"]:
        raise ValueError("Changed compact base")
    gg = bit_tensors.library()
    tables = {t.name: t for t in gg.GGUFReader(str(model)).tensors}
    result = solve(gg, tables, data, y)
    if config() != cfg or checksum(model) != cfg["probe"]["probe"]["model"]:
        raise ValueError("Changed inputs")
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": result, "digest": digest(result)})
    checked(tmp)
    tmp.replace(DONE)


def job():
    from campaign import Work

    return Work(
        "five-fit",
        DONE,
        ("./torch-run", "dense_five_fit.py"),
        (src.OBSERVED, base.f.marker(a.d.PACKED)),
    )


if __name__ == "__main__":
    import os

    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "3"
    fit()
