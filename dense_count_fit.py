"""Use the selected causal contrast to self-distill an order correction."""

import math
from pathlib import Path

import dense_count as c
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

a, f = c.a, c.f
base = f.base
DONE = c.ROOT / "fit.json"
SEED = 372061
GAIN, INVERSE, RANDOM = ARMS = ("swap", "inverse", "permute")
BONUS = "bonus"
BASE = f.OUTCOME


def path(k):
    if k in (BASE, BONUS):
        return f.path(BASE)
    if k not in ARMS:
        raise ValueError(k)
    return c.ROOT / (k + ".gguf")


def config():
    return {
        "version": 1,
        "seed": SEED,
        "source": checksum(Path(__file__)),
        "guard": read(base.f.marker(a.d.PACKED))["sha256"],
        "model": a.config()["model"],
        "adapter": f.records()["files"][BASE]["sha256"],
        "swaps": read(c.marker(c.TRAIN))["digest"],
    }


def bonus(rows):
    """Use the midpoint of the bias interval that solves the calibration patterns."""
    if len(rows) != len(c.BITS):
        raise ValueError("Incomplete panel")
    bounds = [max(s[2:4] + s[5:7]) - s[4] for _, _, s in rows]
    low = max(bounds[i] for i in c.TWOS)
    high = min(x for i, x in enumerate(bounds) if i not in c.TWOS)
    if not math.isfinite(low + high) or low >= high:
        raise ValueError("No separating offset")
    return (low + high) / 2


def protected(h, guards, wrong):
    import numpy as np

    if (
        h.ndim != 2
        or len(h) != 16
        or h.shape[1] != guards.shape[1]
        or len(wrong) != 3
        or not set(wrong) < set(c.TWOS)
    ):
        raise ValueError("Invalid contrast")
    q = np.linalg.qr(guards.T.astype("d"), mode="reduced")[0]
    z = h - (h @ q) @ q.T
    target = np.isin(np.arange(16), wrong).astype("d")
    vector = z.T @ np.linalg.solve(z @ z.T, target)
    correct = sorted(set(c.TWOS) - set(wrong))
    direction = h[correct].mean(axis=0) - h[wrong].mean(axis=0)
    if (
        np.max(np.abs(guards @ vector)) > 1.0e-7
        or not np.allclose(h @ vector, target, atol=1e-7)
        or not np.linalg.norm(direction) > 0
    ):
        raise ValueError("Failed projection")
    return vector, direction


def load(gg, file):
    obj = gg.GGUFReader(str(file))
    if obj.fields[gg.Keys.Adapter.LORA_ALPHA].contents() != 8:
        raise ValueError("Unexpected scaling")
    return {t.name: t.data.copy() for t in obj.tensors}


def merged(prior, layer, v, b):
    """Append columns, preserving the original product including alpha / rank."""
    import numpy as np

    root = f"blk.{layer}.ffn_down.weight.lora_"
    left, right = root + "a", root + "b"
    x = v.astype("<f2").reshape(1, -1)
    y = (b / 8.0).astype("<f2").reshape(-1, 1)
    if left in prior:
        if prior[left].shape != x.shape or prior[right].shape != y.shape:
            raise ValueError("Expected rank one")
        x = np.vstack([prior[left], x])
        y = np.hstack([prior[right], y]) * 2
    if not all(np.isfinite(m).all() and m.any() for m in (x, y)):
        raise ValueError("Invalid factors")
    return {**prior, left: x, right: y}


def make(gg, raw, model):
    import numpy as np

    import rule_vote_rank as save

    tables = {v.name: v for v in gg.GGUFReader(str(model)).tensors}
    layer = raw["leader"]
    _, wrong = c.original()
    h = np.memmap(c.trace(c.TRAIN), dtype="<f4", mode="r", shape=(16, 26, 8448))[
        :, layer
    ].astype("d")
    history = np.memmap(
        base.f.binary(a.d.PACKED),
        dtype="<f4",
        mode="r",
        shape=(768, base.f.native.STRIDE // 4),
    )
    p = layer * 6144
    guards = base.hidden(gg, tables, layer, history[:512, p : p + 3072]).astype("d")
    vector, direction = protected(h, guards, wrong)
    name = f"blk.{layer}.ffn_down.weight"
    prior = load(gg, path(BASE))
    b = a.d.bits.c.w.p.project(gg, tables[name], direction[None, :].astype("f"))[
        0
    ].astype("d")
    if name + ".lora_a" in prior:
        b += 8.0 * (
            prior[name + ".lora_b"].astype("d")
            @ (prior[name + ".lora_a"].astype("d") @ direction)
        )
    files = {}
    for k, u in (
        (GAIN, b),
        (INVERSE, -b),
        (RANDOM, np.random.default_rng(SEED).permutation(b)),
    ):
        mats = merged(prior, layer, vector, u)
        save.save_adapter(gg, path(k), mats, len(mats))
        files[k] = {
            "params": sum(m.size for m in mats.values()),
            "bytes": path(k).stat().st_size,
            "sha256": checksum(path(k)),
        }
    v = vector.astype("<f2").astype("d")
    return {
        "files": files,
        "layer": layer,
        "bonus": bonus(raw["rows"][:16]),
        "gain": float(np.linalg.norm(v) * np.linalg.norm(b)),
        "guard_max": float(np.max(np.abs(guards @ v))),
        "fit_error": float(np.max(np.abs(h @ v - np.isin(np.arange(16), wrong)))),
    }


def records(file=DONE):
    doc = read(file)
    data = doc["data"]
    files = data["files"]
    if (
        doc["config"] != config()
        or digest(data) != doc["digest"]
        or set(files) != set(ARMS)
        or len({v["sha256"] for v in files.values()}) != 3
        or any(
            v["params"] != 23040
            or v["bytes"] != path(k).stat().st_size
            or checksum(path(k)) != v["sha256"]
            for k, v in files.items()
        )
    ):
        raise ValueError("Changed count adapters")
    return data


def fit():
    if DONE.exists():
        records()
        return
    import bit_tensors

    cfg = config()
    base.f.checked(a.d.PACKED)
    model = a.t.model(a.t.BASE)
    if checksum(model) != cfg["model"]:
        raise ValueError("Changed recipient")
    result = make(bit_tensors.library(), c.checked(c.TRAIN), model)
    if cfg != config() or checksum(model) != cfg["model"]:
        raise ValueError("Changed inputs")
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": result, "digest": digest(result)})
    records(tmp)
    tmp.replace(DONE)
    print(
        "Verified order correction",
        result["layer"],
        result["bonus"],
        result["guard_max"],
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "count-fit",
        DONE,
        ("./torch-run", "dense_count_fit.py"),
        (c.marker(c.TRAIN), base.f.marker(a.d.PACKED)),
    )


if __name__ == "__main__":
    fit()
