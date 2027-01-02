"""Allocate a fixed down-projection byte budget using measured quantization error."""

import json
import math
from functools import cache
from pathlib import Path

import dense_reasoning_precision as z
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
b, r, codec = z.b, z.r, z.codec
ROOT = r.ROOT / "noise"
DONE = ROOT / "fit.json"
ORDER = ROOT / "order.i16"
LOSS = "weighted"
KINDS = (z.UNIFORM, *r.ORDER, LOSS)


@cache
def config():
    r.checked()
    return {
        "source": b.SOURCES[b.SMALL],
        "ranks": read(r.DONE)["digest"],
        "code": [checksum(k) for k in (SCRIPT, Path(codec.__file__), r.SCRIPT)],
        "shape": [r.DEPTH, r.WIDTH],
        "width": codec.WIDTH,
        "bits": [3, 4, 5],
    }


def errors(w):
    import torch

    parts = []
    for bits in (3, 4, 5):
        scale, idx = codec.codes(w, bits)
        approx = (
            ((idx.float() - ((1 << (bits - 1)) - 1)) * scale.float())
            .view_as(w)
            .to(w.dtype)
        )
        parts.append((approx.float() - w.float()).square().sum(1, dtype=torch.float64))
    return torch.stack(parts)


def choose(loss):
    # Each allocation spends five bits on exactly half the columns.  The
    # rest take three.  Rank the savings, including any negative savings.
    return (loss[0] - loss[2]).argsort(descending=True, stable=True)


def score(loss, order=None):
    if order is None:
        return loss[1].sum().item()
    a, c = order.chunk(2)
    return (loss[2, a].sum() + loss[0, c].sum()).item()


def checked(file=None):
    import array

    data = b.ref.STORE.load(file or DONE, config())
    if (
        set(data) != {"order", "layers"}
        or len(data["layers"]) != r.DEPTH
        or checksum(ORDER) != data["order"]
        or ORDER.stat().st_size != r.WIDTH * r.DEPTH * 2
    ):
        raise ValueError("Invalid channel file")
    order = array.array("h", ORDER.read_bytes())
    for i, layer in enumerate(data["layers"]):
        ids = order[i * r.WIDTH : (i + 1) * r.WIDTH]
        if sorted(ids) != list(range(r.WIDTH)) or set(layer) != set(KINDS):
            raise ValueError("Invalid layer")
        for v in layer.values():
            if len(v) != 3 or not all(math.isfinite(x) and x > 0 for x in v):
                raise ValueError("Invalid loss")
        if any(layer[LOSS][0] > layer[k][0] * (1 + 1e-10) for k in r.ORDER):
            raise ValueError("Nonoptimal split")
    return data


def run():
    import numpy as np
    import torch
    from safetensors import safe_open

    from rule_cross import signature

    if DONE.is_file():
        return checked()
    torch.set_num_threads(4)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    if signature(b.SMALL) != cfg["source"]:
        raise ValueError("Unexpected source")
    path = b.infer.path_for(b.SMALL)
    mapping = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    signal = torch.from_numpy(
        np.fromfile(r.SCORES, dtype="<f4").reshape(2, r.DEPTH, r.WIDTH)
    )
    orders = r.ranks(signal)
    layers, perms = [], []
    for i in range(r.DEPTH):
        name = f"language_model.model.layers.{i}.mlp.down_proj.weight"
        with safe_open(path / mapping[name], framework="pt", device="cpu") as model:
            weight = model.get_tensor(name)
            if weight.shape != (3072, r.WIDTH) or weight.dtype != torch.bfloat16:
                raise ValueError("Unexpected down projection")
            sq = weight.float().square().sum(0, dtype=torch.float64)
            err = torch.cat(
                [errors(part.T.contiguous()) for part in weight.split(512, dim=1)],
                dim=1,
            )
            del weight
        live = err * signal[1, i].double()
        relative = err * signal[0, i].double() / sq
        ids = choose(live)
        perms.append(ids)
        per = {k: order[i] for k, order in orders.items()}
        per.update({LOSS: ids, z.UNIFORM: None})
        layers.append(
            {k: [score(a, v) for a in (live, relative, err)] for k, v in per.items()}
        )
        print(
            "Verified projection",
            i,
            "weighted vs uniform",
            round(layers[-1][LOSS][0] / layers[-1][z.UNIFORM][0], 3),
            flush=True,
        )
    torch.stack(perms).numpy().astype("<i2").tofile(ORDER)
    doc = {"layers": layers, "order": checksum(ORDER)}
    b.ref.STORE.save(DONE, cfg, doc, checked)
    return doc


def job():
    from campaign import Work

    return Work("reasoning-noise-fit", DONE, ("bash", "run-reasoning-noise"), (r.DONE,))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        data = run()
        print("Verified allocation", len(data["layers"]))
