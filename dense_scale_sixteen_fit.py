"""Fit smaller channel groups on training activations and evaluate on disjoint pairs."""

import math
import sys
from pathlib import Path

import dense_scale_sixteen as u
from binding_portable import checksum
from width_study import read

d, f = u.parent, u.f
a, j, c = f.a, f.j, f.c
ROOT = f.ROOT / "sixteen"
SCRIPT = Path(__file__)
READY = ROOT / "selected.json"
HELD = ROOT / "held.json"


def config():
    return {
        "fit": checksum(SCRIPT),
        "layout": checksum(u.SCRIPT),
        "basis": checksum(f.SCRIPT),
        "data": f.config(),
        "source": d.original("padded")[1],
        "prior": read(f.READY)["digest"],
        "groups": u.KEEP,
        "projection": u.RANK,
        "seed": u.SEED,
    }


def marker(k):
    if k not in f.LAYERS:
        raise ValueError("Unknown layer")
    return ROOT / f"layer-{k}.json"


def block(m, k):
    if m not in u.ARMS:
        raise ValueError("Unknown packing")
    return marker(k).with_suffix("." + m + ".bin")


def validate(stats):
    if len(stats) != 4 or any(not math.isfinite(v) or v < 0 for v in stats):
        raise ValueError("Invalid reconstruction error")


def layer(k, cfg, file=None, verify=False):
    row = j.c.load(file or marker(k), {**cfg, "layer": k})
    masks = row["arms"]
    if (
        set(masks) != set(u.ARMS)
        or not 0 <= row["swaps"] <= 1000
        or not math.isfinite(row["sketch_loss"])
        or row["sketch_loss"] < 0
    ):
        raise ValueError("Missing selection")
    joint = masks[u.SOURCE]["keep"]
    if joint != sorted(joint):
        raise ValueError("Wrong native order")
    for m, info in masks.items():
        ids = info["keep"]
        if (
            len(ids) != u.KEEP
            or len(set(ids)) != u.KEEP
            or not all(type(i) == int and 0 <= i < u.TOTAL for i in ids)
            or (m != u.DIAGONAL and sorted(ids) != joint)
            or block(m, k).stat().st_size != f.W * f.KEEP * f.SIZE
            or (verify and checksum(block(m, k)) != info["sha"])
        ):
            raise ValueError("Different subblock selection or payload")
        validate(info["before"])
        validate(info["after"])
    return row


def checked(file=READY, verify=False):
    cfg = config()
    doc = j.c.load(file, cfg)
    if doc != [layer(k, cfg, verify=verify) for k in f.LAYERS]:
        raise ValueError("Changed layer selections")
    return doc


def test_config():
    return {
        **config(),
        "frozen": read(READY)["digest"],
        "coarse": read(f.TEST)["digest"],
    }


def tested(file=HELD):
    doc = j.c.load(file, test_config())
    if len(doc) != len(f.LAYERS):
        raise ValueError("Missing held layer")
    for group in doc:
        if set(group) != set(u.ARMS):
            raise ValueError("Missing held arm")
        for scores in group.values():
            validate(scores)
    return doc


def inputs(gg, tab, adapter, k, states, eps):
    import numpy as np

    prefix = f"blk.{k}.ffn_"

    def matrix(name, n):
        q = tab[prefix + name + ".weight"]
        if q.tensor_type.name != "Q3_K":
            raise ValueError("Expected three-bit weight")
        return gg.dequantize(q.data.reshape(n, -1), q.tensor_type).astype(
            "f", copy=False
        )

    norm = tab[prefix + "norm.weight"].data.ravel()
    z = states * (norm / np.sqrt(np.mean(states * states, axis=1, keepdims=True) + eps))
    g = z @ matrix("gate", d.HIDDEN).T
    hidden = g / (1 + np.exp(-np.clip(g, -80, 80))) * (z @ matrix("up", d.HIDDEN).T)
    name = prefix + "down.weight"
    down = matrix("down", f.W)
    left, right = None, None
    if name + a.A in adapter:
        left, right = adapter[name + a.A].astype("f"), adapter[name + a.B].astype("f")
        if left.shape != (4, d.HIDDEN) or right.shape != (f.W, 4):
            raise ValueError("Wrong rank")
    return hidden, down, left, right, tab[name]


def correction(hidden, left, right, cols=None):
    if left is None:
        return 0.0
    return ((hidden @ (left if cols is None else left[:, cols]).T) @ right.T) * 0.5


def design(hidden, down, left, right, k, views):
    import numpy as np

    signs = (
        np.random.default_rng(u.SEED + k).choice([-1.0, 1.0], (f.W, u.RANK)).astype("f")
    )
    projection = down.T @ signs
    if left is not None:
        projection += left.T @ (right.T @ signs) * 0.5
    z = hidden.reshape(len(hidden), u.TOTAL, u.UNIT).transpose(1, 0, 2).copy()
    values = z @ projection.reshape(u.TOTAL, u.UNIT, u.RANK)
    return f.gram(values, views)


def scores(want, output, views):
    err = (want - output)[None]
    return [
        float(f.energy(f.transform(err, p)) / f.energy(f.transform(want[None], p)))
        for p in views
    ]


def verify_codes(gg, raw, parts, kind):
    import numpy as np

    code, s, common = parts
    if not np.array_equal(u.encode(*parts), raw):
        raise ValueError("Packing round trip changed bytes")
    levels = s * common.astype("f").repeat(16, axis=1)
    estimate = (code.astype("f") - 4) * levels[:, :, None]
    actual = gg.dequantize(raw.reshape(f.W, -1), kind)
    if not np.array_equal(estimate.reshape(f.W, -1), actual):
        raise ValueError("GGUF disagrees with down coefficients")
    return actual


def fit_one(gg, k, m, pick, parts, kind, h, left, right, target, views):
    import numpy as np

    cols = u.columns(pick)
    features = h[:, cols]
    adapter = correction(features, left, right, cols)
    q, s, before = u.reblock(parts, pick)
    packed = u.encode(q, s, before)
    reduced = verify_codes(gg, packed, (q, s, before), kind)
    bygroup = features.reshape(len(h), f.KEEP, f.BLOCK).transpose(1, 0, 2).copy()
    output = bygroup @ reduced.reshape(f.W, f.KEEP, f.BLOCK).transpose(1, 2, 0).copy()
    pred = output.sum(axis=0) + adapter
    delta = f.solve(output, target - pred, views, target)
    after = f.corrected(before, delta)
    payload = u.encode(q, s, after)
    result = verify_codes(gg, payload, u.decode(payload), kind)
    y = features @ result.T + adapter
    expected = pred + np.einsum(
        "gtw,wg->tw", output, f.effective(before, after).astype("f"), optimize=True
    )
    if np.linalg.norm(y - expected) > 1e-4 * np.linalg.norm(y):
        raise ValueError("Unexpected output scale")
    path = block(m, k)
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(payload.tobytes())
    tmp.replace(path)
    return {
        "keep": pick,
        "sha": checksum(path),
        "before": scores(target, pred, views),
        "after": scores(target, y, views),
    }


def fit_layer(gg, k, values, views):
    import numpy as np

    h, w, left, right, source = values
    target = h @ w.T + correction(h, left, right)
    gram = design(h, w, left, right, k, views)
    masks, swaps = u.masks(gram, k)
    rest = sorted(set(range(u.TOTAL)) - set(masks[u.SOURCE]))
    loss = float(gram[np.ix_(rest, rest)].sum())
    raw = source.data.reshape(f.W, f.GROUPS, f.SIZE)
    parts = u.decode(raw)
    if not np.array_equal(w, verify_codes(gg, raw, parts, source.tensor_type)):
        raise ValueError("Source changed")
    arms = {
        m: fit_one(
            gg, k, m, ids, parts, source.tensor_type, h, left, right, target, views
        )
        for m, ids in masks.items()
    }
    return {"swaps": swaps, "sketch_loss": loss, "arms": arms}


def evaluate(gg, k, values, views, frozen):
    import numpy as np

    h, w, left, right, source = values
    target = h @ w.T + correction(h, left, right)
    result = {}
    for m in u.ARMS:
        cols = u.columns(frozen["arms"][m]["keep"])
        buf = np.fromfile(block(m, k), dtype="u1").reshape(f.W, f.KEEP, f.SIZE)
        reduced = verify_codes(gg, buf, u.decode(buf), source.tensor_type)
        y = h[:, cols] @ reduced.T + correction(h[:, cols], left, right, cols)
        result[m] = scores(target, y, views)
    return result


def run(held):
    import bit_tensors

    dest = HELD if held else READY
    if dest.exists():
        return tested() if held else checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = test_config() if held else config()
    frozen = checked(verify=True) if held else None
    views = f.partitions(f.s.study()[f.s.TEST if held else f.s.TRAIN])
    _, ref, paths = d.original("padded")
    f.r.t.a.verify(ref, paths)
    f.r.checked(c.BASE, verify=True)
    f.steps.capture().checked(c.BASE, verify=True)
    gg = bit_tensors.library()
    base = gg.GGUFReader(str(paths[0]))
    adapter = gg.GGUFReader(str(paths[1]))
    if adapter.fields["adapter.lora.alpha"].contents() != 2:
        raise ValueError("Unexpected scale")
    tab = {z.name: z for z in base.tensors}
    ab = {z.name: z.data for z in adapter.tensors}
    eps = float(base.fields["mistral3.attention.layer_norm_rms_epsilon"].contents())
    rows = []
    for k in f.LAYERS:
        if not held and marker(k).is_file():
            rows.append(layer(k, cfg, verify=True))
            continue
        values = inputs(gg, tab, ab, k, f.samples(k, held), eps)
        if held:
            data = evaluate(gg, k, values, views, frozen[k])
        else:
            data = fit_layer(gg, k, values, views)

            def check(p, k=k):
                return layer(k, cfg, p, True)

            j.c.save(marker(k), {**cfg, "layer": k}, data, check)
        print(
            "Verified subblocks",
            held,
            k,
            [
                round(sum(data[m] if held else data["arms"][m]["after"]) / 4, 5)
                for m in u.ARMS
            ],
            flush=True,
        )
        rows.append(data)
        del values
    f.r.t.a.verify(ref, paths)
    j.c.save(dest, cfg, rows, tested if held else checked)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1] == "held")
