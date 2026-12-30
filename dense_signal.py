"""Evaluate held activations on decoded files independently of the optimizer."""

import math

import dense_codes as e
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

d = e.d
DONE = d.ROOT / "held.json"
FILES = (d.ORIGINAL, d.PACKED, *d.ARMS[:4])
NAMES = ("Prompt", "Midpoint", "End of work", "Tool decision")


def powers(x):
    import numpy as np

    return np.array([np.sum(v * v, dtype="d") for v in e.views(x)])


def evaluate(gg, readers):
    import numpy as np

    import rule_vote_wait as w

    project = d.bits.c.w.p.project
    stride = w.tr.STRIDE // 4
    states = np.memmap(d.TRACE, mode="r", dtype="<f4", shape=(768, stride))[512:]
    layers = (d.PACKED, *d.ARMS[:2])
    errors = {k: np.zeros(8) for k in layers}
    for i in range(26):
        gate, up = d.bits.inputs(i)
        scale = readers[d.ORIGINAL][f"blk.{i}.ffn_norm.weight"].data.ravel()
        x = (w.f.normalize(states[:, 6144 * i : 6144 * i + 3072]) * scale).astype("f")

        def forward(r, gate=gate, up=up, x=x, i=i):
            g = project(gg, r[gate], x)
            z = g / (1 + np.exp(-np.clip(g, -80, 80))) * project(gg, r[up], x)
            return project(gg, r[f"blk.{i}.ffn_down.weight"], z)

        baseline = forward(readers[d.ORIGINAL])
        denominator = powers(baseline)
        for k in layers:
            errors[k] += powers(forward(readers[k]) - baseline) / denominator / 26
        print("Measured layer", i, flush=True)
    x = states[:, -3076:-4].copy()

    def scores(k):
        return project(gg, readers[k][e.TABLE], x)

    reference = scores(d.ORIGINAL)
    denom = powers(reference)
    ranking = reference.argmax(axis=1)
    output = {}
    for k in (d.PACKED, *d.ARMS[2:4]):
        y = scores(k)
        output[k] = {
            "error": (powers(y - reference) / denom).tolist(),
            "agree": [int(h.sum()) for h in np.split(y.argmax(axis=1) == ranking, 4)],
        }
    return {"layers": {k: v.tolist() for k, v in errors.items()}, "table": output}


def config():
    return {
        "version": 1,
        "fit": read(e.DONE)["digest"],
        "capture": read(d.TRACED)["sha256"],
        "start": 512,
        "n": 256,
    }


def checked(file=DONE):
    doc = read(file)
    data = doc["data"]
    if (
        config() != doc["config"]
        or digest(data) != doc["digest"]
        or set(data["layers"]) != {d.PACKED, *d.ARMS[:2]}
        or set(data["table"]) != {d.PACKED, *d.ARMS[2:4]}
    ):
        raise ValueError("Changed calibration check")
    for values in [
        *data["layers"].values(),
        *(z["error"] for z in data["table"].values()),
    ]:
        if len(values) != 8 or not all(0 <= v and math.isfinite(v) for v in values):
            raise ValueError("Invalid distortion")
    for z in data["table"].values():
        if len(z["agree"]) != 4 or not all(
            type(v) is int and 0 <= v <= 64 for v in z["agree"]
        ):
            raise ValueError("Invalid agreement")
    return data


def run():
    import bit_tensors

    if DONE.exists():
        checked()
        return
    gg = bit_tensors.library()
    cfg = config()

    def verify():
        info = {**e.records()["files"], d.ORIGINAL: d.source(), d.PACKED: d.packed()}
        d.traced()
        if config() != cfg or any(
            checksum(d.model(k)) != info[k]["model"] for k in FILES
        ):
            raise ValueError("Deployment changed")

    verify()
    readers = {
        k: {t.name: t for t in gg.GGUFReader(str(d.model(k))).tensors} for k in FILES
    }
    data = evaluate(gg, readers)
    verify()
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    for k, row in data["layers"].items():
        print(k, sum(row) / 8)
    for k, row in data["table"].items():
        print(k, sum(row["error"]) / 8, sum(row["agree"]))


if __name__ == "__main__":
    run()
