"""Repeat the weak final-answer fit using only the compact student's own features."""

import math
import sys
from pathlib import Path

import dense_atoms_fit as wide
import dense_count as count
import dense_narrow_logic as n
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = n.ROOT
DONE = ROOT / "adapters.json"
BIAS = ROOT / "counts.json"
ARMS = (wide.OUTCOME, wide.SHUFFLE)


def path(k):
    if k not in ARMS:
        raise ValueError(k)
    return ROOT / (k + ".gguf")


def config():
    return {
        "version": 1,
        "source": checksum(Path(__file__)),
        "probe": n.config(),
        "algorithm": checksum(Path("dense_atoms_fit.py")),
        "decay": wide.DECAY,
        "seed": wide.SEED,
        "capture": read(n.OBSERVED)["digest"],
    }


def solve(gg, tables, states, scores):
    import numpy as np

    import rule_vote_rank as save

    training, items = n.a.train()
    idx = {p: i for i, p in enumerate(items)}
    design = np.array([[idx[p] for p in n.a.prompts(t)] for t, _ in training]).reshape(
        -1, 4, 4
    )
    need = np.array([t[1] for t, _ in training])
    winner = np.array([i for _, i in training])
    wrong = winner.copy()
    rng = np.random.default_rng(wide.SEED)
    for number in np.unique(need):
        wrong[need == number] = rng.permutation(winner[need == number])
    h = states[:315, : n.HIDDEN].astype("d")
    y = states[:315, n.HIDDEN :].astype("d")
    guard = states[315:, : n.HIDDEN].astype("d")
    q = np.linalg.qr(guard.T, mode="reduced")[0]
    x = h / np.sqrt(np.mean(y * y, axis=1, keepdims=True) + 1.0e-5)
    z = x - (x @ q) @ q.T
    scale = np.linalg.norm(z) / math.sqrt(len(items))
    if not scale > 0 or "output.weight" in tables:
        raise ValueError("Degenerate or untied model")
    table = tables[n.a.d.bits.VOCAB]
    u = (
        gg.dequantize(
            table.data.reshape(131072, -1)[list(n.a.IDS)], table.tensor_type
        ).astype("d")
        * tables["output_norm.weight"].data.ravel()
    )
    target = np.array([0.5, -0.5] + [0.0] * 9)
    b = u.T @ np.linalg.solve(u @ u.T, target)
    if not np.allclose(u @ b, target):
        raise ValueError("Invalid output isolation")
    options = {}
    prefix = "blk.25.ffn_down.weight.lora_"
    for k, classes in zip(ARMS, (winner, wrong), strict=True):
        v = wide.fit(z / scale, scores, design, need, classes) / scale
        if not np.max(np.abs(guard @ v)) < 1.0e-6:
            raise ValueError("Guard failed")
        left = v[None, :].astype("<f2")
        right = (b[:, None] / 8.0).astype("<f2")
        if any(not np.isfinite(w).all() or not w.any() for w in (left, right)):
            raise ValueError("Invalid export")
        save.save_adapter(gg, path(k), {prefix + "a": left, prefix + "b": right}, 2)
        options[k] = {
            "bytes": path(k).stat().st_size,
            "sha256": checksum(path(k)),
            "params": left.size + right.size,
            "guard_max": float(np.max(np.abs(guard @ left[0].astype("d")))),
        }
    offset = float(wide.fit(np.ones((len(items), 1)), scores, design, need, winner)[0])
    return {"files": options, "offset": offset}


def records(file=DONE):
    doc = read(file)
    data = doc["data"]
    files = data["files"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or set(files) != set(ARMS)
        or not math.isfinite(data["offset"])
        or len({x["sha256"] for x in files.values()}) != 2
        or any(
            checksum(path(k)) != v["sha256"]
            or path(k).stat().st_size != v["bytes"]
            or v["params"] != 6144
            for k, v in files.items()
        )
    ):
        raise ValueError("Changed compact edit")
    return data


def fit():
    if DONE.exists():
        records()
        return
    import numpy as np
    import torch

    import bit_tensors

    torch.set_num_threads(2)
    cfg = config()
    tr = n.checked()
    if checksum(n.MODEL) != cfg["probe"]["model"]:
        raise ValueError("Changed base")
    gg = bit_tensors.library()
    tables = {v.name: v for v in gg.GGUFReader(str(n.MODEL)).tensors}
    raw = np.memmap(n.TRACE, dtype="<f4", mode="r", shape=(827, n.HIDDEN + 3072))
    scores = np.array([s[0] - s[1] for _, _, s in tr["rows"][:315]])
    data = solve(gg, tables, raw, scores)
    if cfg != config() or checksum(n.MODEL) != cfg["probe"]["model"]:
        raise ValueError("Changed inputs")
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    records(tmp)
    tmp.replace(DONE)
    print("Verified two rank-one compact fits", flush=True)


def midpoint(rows):
    if len(rows) != 16:
        raise ValueError("Missing placements")
    gaps = [max(s[2:4] + s[5:7]) - s[4] for _, _, s in rows]
    low = max(gaps[i] for i in count.TWOS)
    high = min(v for i, v in enumerate(gaps) if i not in count.TWOS)
    return {"bias": (low + high) / 2, "interval": high - low}


def checked(file=BIAS):
    doc = read(file)
    records()
    data = doc["data"]
    if (
        doc["fit"] != read(DONE)["digest"]
        or digest(data) != doc["digest"]
        or data["prompts"] != digest(count.prompts(count.TRAIN))
        or midpoint(data["rows"]) != doc["calibration"]
    ):
        raise ValueError("Different calibration")
    return doc["calibration"]


def calibrate():
    if BIAS.exists():
        checked()
        return
    records()
    cfg = config()
    if checksum(n.MODEL) != cfg["probe"]["model"]:
        raise ValueError("Invalid model")
    raw = n.run(count.prompts(count.TRAIN), "fit-count", path(wide.OUTCOME))
    if checksum(n.MODEL) != cfg["probe"]["model"] or cfg != config():
        raise ValueError("Calibration changed")
    tmp = BIAS.with_suffix(".pending")
    write(
        tmp,
        {
            "fit": read(DONE)["digest"],
            "data": raw,
            "digest": digest(raw),
            "calibration": midpoint(raw["rows"]),
        },
    )
    checked(tmp)
    tmp.replace(BIAS)
    print("Compact count calibration", midpoint(raw["rows"]), flush=True)


def jobs():
    from campaign import Work

    yield n.job()
    yield Work(
        "narrow-logic-fit",
        DONE,
        ("./torch-run", "dense_narrow_fit.py", "fit"),
        (n.OBSERVED,),
    )
    yield Work(
        "narrow-logic-count",
        BIAS,
        (*n.a.d.job().command[:-2], "dense_narrow_fit.py", "count"),
        (DONE,),
    )


if __name__ == "__main__":
    {"fit": fit, "count": calibrate}[sys.argv[1]]()
