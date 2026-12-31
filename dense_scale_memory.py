"""Rank entire feed-forward group interventions by the next attention memory."""

import math
import sys
from pathlib import Path

import dense_scale_location_fit as pos
from binding_portable import checksum
from width_study import read

d, f, c, j, z = pos.d, pos.f, pos.c, pos.j, pos.z
SCRIPT = Path(__file__)
ROOT = f.ROOT / "attention-memory"
READY = ROOT / "ranks.json"
TEST = ROOT / "held.json"
SEED = 7620913
RANKS = ("memory", "residual", "scrambled")
CUTS = (7, 14)
LAYOUT = {f"{m}{n}": (m, n) for n in CUTS for m in RANKS}
ARMS = tuple(LAYOUT)


def marker(k, held):
    if k not in f.LAYERS:
        raise ValueError("Unknown layer")
    return ROOT / ("check" if held else "rank") / f"{k}.json"


def config(held=False):
    cfg = {
        "script": checksum(SCRIPT),
        "response": checksum(f.SCRIPT),
        "reader": checksum(pos.SCRIPT),
        "traces": checksum(z.SCRIPT),
        "source": d.original("padded")[1],
        "training": read(z.marker(z.FIT))["digest"],
    }
    if held:
        cfg.update(frozen=read(READY)["digest"], test=read(z.marker(z.HELD))["digest"])
    return cfg


def selected(scores):
    if set(scores) != set(RANKS) or any(
        len(v) != f.GROUPS or any(not math.isfinite(x) or x < 0 for x in v)
        for v in scores.values()
    ):
        raise ValueError("Invalid deletion effects")
    order = {
        m: sorted(range(f.GROUPS), key=lambda i: (values[i], i))
        for m, values in scores.items()
    }
    return {key: sorted(order[m][n:]) for key, (m, n) in LAYOUT.items()}


def layer(k, held, cfg, file=None):
    v = j.c.load(file or marker(k, held), {**cfg, "layer": k})
    if held:
        if set(v) != set(ARMS) or any(
            len(errors) != 3 or any(not math.isfinite(x) or x < 0 for x in errors)
            for errors in v.values()
        ):
            raise ValueError("Invalid memory score")
    elif selected(v["scores"]) != v["keep"] or not 0 <= v["restore"] <= 2e-6:
        raise ValueError("Unknown mask or unstable rollback")
    return v


def checked(file=READY):
    cfg = config()
    doc = j.c.load(file, cfg)
    if doc != [layer(k, False, cfg) for k in f.LAYERS]:
        raise ValueError("Frozen mask changed")
    return doc


def tested(file=TEST):
    cfg = config(True)
    doc = j.c.load(file, cfg)
    if doc != [layer(k, True, cfg) for k in f.LAYERS]:
        raise ValueError("Held scores changed")
    return doc


def normalize(x, weight, eps):
    import numpy as np

    return x * (weight / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))


def score(reference, changed):
    """Relative movement per intervention. Within each task average six levels and four differences separately."""
    import numpy as np

    if (
        changed.ndim != 3
        or reference.shape != changed.shape[1:]
        or len(reference) != z.N * z.STEPS
    ):
        raise ValueError("Invalid intervention batch")
    delta = changed - reference

    def energy(x):
        return np.einsum("...ij,...ij->...", x, x, dtype=np.float64)

    out = np.zeros(len(changed))
    for name in pos.TASKS:
        for views in pos.conditions(name):
            for a, b in views:
                y = reference[a] if b is None else reference[a] - reference[b]
                u = delta[:, a] if b is None else delta[:, a] - delta[:, b]
                denom = energy(y)
                if not denom > 0:
                    raise ValueError("Missing reference energy")
                out += energy(u) / (denom * len(views) * 4)
    return out


def effects(parent, branches, gain, weights, eps, perm=None):
    import numpy as np

    original = normalize(parent, gain, eps)
    deleted = parent - branches
    rollback = normalize(deleted + branches, gain, eps)
    error = float(
        np.max(np.linalg.norm(rollback - original, axis=2))
        / np.max(np.linalg.norm(original, axis=1))
    )
    x = normalize(deleted, gain, eps)
    out = {"residual": score(original, x)}
    flat = np.concatenate((original[None], x), axis=0).reshape(-1, len(gain))
    del x, deleted, rollback

    def projection(w):
        y = (flat @ w.T).reshape(len(branches) + 1, len(original), -1)
        return score(y[0], y[1:])

    for key, w in zip(("key", "value"), weights, strict=True):
        out[key] = projection(w)
        if perm is not None:
            out["other-" + key] = projection(w[:, perm].copy())
    return out, error


def evaluate(k, split, gg, tab, ab, eps, frozen):
    import numpy as np

    x = pos.inputs(k, split)
    total, raw = f.contributions(gg, tab, ab, k, x, eps)
    del raw
    parent = x + total.sum(axis=0)
    prefix = f"blk.{k + 1}.attn_"
    gain = tab[prefix + "norm.weight"].data.ravel()
    if gain.shape != (f.W,) or any(name.startswith(prefix) for name in ab):
        raise ValueError("Unexpected memory adapter or gain")
    w = []
    for suffix in ("k", "v"):
        tensor = tab[prefix + suffix + ".weight"]
        w.append(gg.dequantize(tensor.data.reshape(1024, -1), tensor.tensor_type))
        if w[-1].shape != (1024, f.W):
            raise ValueError("Wrong memory projection")
    if frozen is None:
        permutation = np.random.default_rng(SEED + k).permutation(f.W)
        data, err = effects(parent, total, gain, w, eps, permutation)
        values = {
            "memory": ((data["key"] + data["value"]) / 2).tolist(),
            "residual": data["residual"].tolist(),
            "scrambled": ((data["other-key"] + data["other-value"]) / 2).tolist(),
        }
        return {"scores": values, "keep": selected(values), "restore": err}
    dropped = [sorted(set(range(f.GROUPS)) - set(frozen["keep"][m])) for m in ARMS]
    deleted = np.stack([total[list(idx)].sum(axis=0) for idx in dropped])
    result, restore = effects(parent, deleted, gain, w, eps)
    if restore > 2e-6:
        raise ValueError("Unstable held replay")
    return {
        m: [float(result[key][i]) for key in ("residual", "key", "value")]
        for i, m in enumerate(ARMS)
    }


def run(held):
    import bit_tensors

    dest = TEST if held else READY
    verify = tested if held else checked
    if dest.exists():
        return verify()
    split = z.HELD if held else z.FIT
    cfg = config(held)
    z.checked(split, verify=True)
    gg = bit_tensors.library()
    _, ref, files = d.original("padded")
    f.r.t.a.verify(ref, files)
    parent = gg.GGUFReader(str(files[0]))
    adapter = gg.GGUFReader(str(files[1]))
    if adapter.fields["adapter.lora.alpha"].contents() != 2:
        raise ValueError("Unknown adapter")
    eps = float(parent.fields["mistral3.attention.layer_norm_rms_epsilon"].contents())
    tab = {v.name: v for v in parent.tensors}
    ab = {v.name: v.data for v in adapter.tensors}
    frozen = checked() if held else [None] * len(f.LAYERS)
    rows = []
    for k in f.LAYERS:
        path = marker(k, held)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            record = evaluate(k, split, gg, tab, ab, eps, frozen[k])

            def validate(tmp, k=k):
                return layer(k, held, cfg, tmp)

            j.c.save(path, {**cfg, "layer": k}, record, validate)
        record = layer(k, held, cfg)
        rows.append(record)
        print(
            "Verified memory effects",
            k,
            split,
            [round(v[1], 5) for v in record.values()]
            if held
            else [
                len(set(record["keep"]["memory7"]) - set(record["keep"][m]))
                for m in ARMS[1:3]
            ],
            flush=True,
        )
    f.r.t.a.verify(ref, files)
    j.c.save(dest, cfg, rows, verify)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] not in (["fit"], ["held"]):
            raise ValueError("Expected fit or held")
        run(sys.argv[1] == "held")
