"""Cut whole transformer blocks after the student's premise calculation.

Score removed updates jointly on matched training prompts. Compare against
the worst predicted group of layers with identical deployment cost.
"""

import itertools
import struct
from collections import defaultdict
from pathlib import Path

import dense_three_coverage as c
import rule_depth_fit as packing
from binding_portable import checksum
from width_study import read

b, j, tr = c.b, c.j, c.tr
SCRIPT = Path(__file__)
ROOT = c.ROOT / "depth"
READY = ROOT / "export.json"
LAYERS = tuple(range(14, 25))
COUNTS = (4, 7)
WIDTH = "mistral3.feed_forward_length"
GROUPS = ("common", "premise", "rule", "interaction", "tool")
ARMS = {prefix + str(n): n for n in COUNTS for prefix in ("keep", "cost")}


def config():
    return {
        "driver": checksum(SCRIPT),
        "writer": checksum(Path(packing.__file__)),
        "coverage": read(c.READY)["digest"],
        "model": c.deployment(c.BOTH)[1],
        "capture": read(tr.stage().marker(c.m.MODEL))["digest"],
        "study": checksum(Path(c.m.capture.__file__)),
    }


def index():
    import numpy as np

    offset = 0
    parts = []
    for split in tr.PANEL:
        qs = tr.questions(split)
        parts.append(c.m.capture.indices(qs) + offset)
        offset += len(qs)
    rows = np.vstack(parts)
    if sorted(rows.ravel()) != list(range(1056)):
        raise ValueError("Incorrect training rows")
    return rows


def gram(states, ordered, layers=LAYERS):
    """Energy of summed residual changes under each interaction contrast."""
    import numpy as np

    n = ordered.size
    if (
        ordered.ndim != 2
        or ordered.shape[1] != 4
        or sorted(ordered.ravel()) != list(range(n))
        or n >= len(states)
        or max(layers) * 2 + 1 >= states.shape[1]
        or min(layers) < 1
    ):
        raise ValueError("Invalid activation panel")
    paths = [[] for _ in GROUPS]
    for layer in layers:
        diff = states[:, layer * 2 + 1].astype(float) - states[:, layer * 2 - 1]
        contrast = c.m.capture.components(diff[ordered])
        for k in range(4):
            paths[k].append(contrast[:, k].ravel())
        paths[-1].append(diff[n:].ravel())
    grams = []
    for group in paths:
        z = np.stack(group)
        matrix = z @ z.T
        if not np.isfinite(matrix).all() or not matrix.sum() > 0:
            raise ValueError("Invalid residual changes")
        grams.append(matrix / matrix.sum())
    return np.stack(grams)


def choose(matrices, costs, count, layers=LAYERS):
    """Minimax over five training contrasts, matching parameters and bytes."""
    import numpy as np

    if (
        matrices.shape != (len(GROUPS), len(layers), len(layers))
        or not np.isfinite(matrices).all()
        or not 1 <= count < len(layers)
        or set(costs) != set(layers)
    ):
        raise ValueError("Invalid depth screen")
    pools = defaultdict(list)
    for ids in itertools.combinations(range(len(layers)), count):
        drop = tuple(layers[i] for i in ids)
        cost = tuple(sum(x) for x in zip(*(costs[k] for k in drop), strict=True))
        values = matrices[:, ids, :][:, :, ids].sum(axis=(1, 2))
        if min(values) < -1e-9:
            raise ValueError("Negative removal energy")
        pools[cost].append((float(max(values)), drop, values.tolist()))
    options = [(min(group), max(group)) for group in pools.values() if len(group) > 1]
    if not options:
        raise ValueError("No equal-cost control")
    best, worst = min(options)
    if not best[0] < worst[0]:
        raise ValueError("No contrast between candidates")
    return [{"drop": list(row[1]), "ratios": row[2]} for row in (best, worst)]


def uniform(model, adapter):
    """Supply empty rank-four down slots where no repair was needed."""
    import numpy as np

    mats = {t.name: t.data.copy() for t in adapter.tensors}
    widths = model.fields[WIDTH].contents()
    for k in LAYERS:
        stem = f"blk.{k}.ffn_down.weight"
        a, d = stem + c.w.A, stem + c.w.B
        if a not in mats and d not in mats:
            mats[a] = np.zeros((4, widths[k]), dtype="<f2")
            mats[d] = np.zeros((c.w.W, 4), dtype="<f2")
        if mats[a].shape != (4, widths[k]) or mats[d].shape != (c.w.W, 4):
            raise ValueError("Unexpected adapter shape")
    return mats


def expenses(model, adapter):
    def totals(rd, k):
        ts = [t for t in rd.tensors if t.name.startswith(f"blk.{k}.")]
        return (
            sum(int(t.n_elements) for t in ts),
            sum(int(t.n_bytes) for t in ts),
            len(ts),
        )

    def cost(k):
        ts = [x for name, x in adapter.items() if name.startswith(f"blk.{k}.")]
        return sum(x.size for x in ts), sum(x.nbytes for x in ts), len(ts)

    return {k: (*totals(model, k), *cost(k)) for k in LAYERS}


def plan(model, removed):
    """Rewrite both the layer count and the nonuniform per-layer FFN widths."""
    if tuple(sorted(set(removed))) != tuple(removed) or not set(removed) <= set(LAYERS):
        raise ValueError("Bad depth layout")

    def rename(name):
        return packing.renumber(name, removed)

    params = sum(int(t.n_elements) for t in model.tensors if rename(t.name))
    header, kept, _ = packing.directory_plan(model, rename, len(removed), params)
    f = model.fields[WIDTH]
    widths = list(map(int, f.contents()))
    if len(widths) != 26:
        raise ValueError("Changed hidden widths")
    selected = [v for k, v in enumerate(widths) if k not in removed]
    old = struct.pack("<IIQ26I", 9, 4, 26, *widths)
    pos = f.offset + sum(x.nbytes for x in f.parts[:2])
    if header[pos : pos + len(old)] != old:
        raise ValueError("Bad width metadata")
    end = model.tensors[0].field.offset
    for name, t in kept.items():
        end += (
            sum(x.nbytes for x in t.field.parts)
            + len(name.encode())
            - len(t.name.encode())
        )
    if not 0 <= len(header) - end < model.alignment or any(header[end:]):
        raise ValueError("Invalid directory padding")
    del header[end:]
    header[pos : pos + len(old)] = struct.pack(
        f"<IIQ{len(selected)}I", 9, 4, len(selected), *selected
    )
    header.extend(bytes(-len(header) % model.alignment))
    size = len(header) + sum(t.n_bytes for t in kept.values())
    return (header, kept, size), selected, params


def paths(key):
    if key not in ARMS:
        raise ValueError("Invalid cut")
    return ROOT / (key + ".gguf"), ROOT / (key + ".lora.gguf")


def export(gg, model, adapter, key, removed):
    dest, side = paths(key)
    layout, widths, params = plan(model, removed)
    written = packing.write_model(gg, model, layout, {}, dest, drop=len(removed))
    reread = gg.GGUFReader(str(dest))
    if list(reread.fields[WIDTH].contents()) != widths:
        raise ValueError("Mismatched surviving widths")
    new = {
        name: value
        for old, value in adapter.items()
        if (name := packing.renumber(old, removed))
    }
    c.w.pair.write(gg, side, new)
    return {
        "model": written["sha256"],
        "adapter": checksum(side),
        "parameters": params + sum(t.size for t in new.values()),
        "bytes": written["bytes"] + side.stat().st_size,
    }


def checked(file=READY, verify=False):
    import math

    doc = j.c.load(file, config())
    if set(doc) != set(ARMS):
        raise ValueError("Missing arm")
    parent = c.deployment(c.BOTH)[1]
    for key, record in doc.items():
        drop = record["drop"]
        if not (
            len(drop) == ARMS[key]
            and drop == sorted(set(drop))
            and set(drop) <= set(LAYERS)
            and len(record["ratios"]) == len(GROUPS)
            and all(math.isfinite(v) and v >= 0 for v in record["ratios"])
        ):
            raise ValueError("Changed selection")
        ref = record["ref"]
        if not (
            0 < ref["parameters"] < parent["parameters"]
            and sum(p.stat().st_size for p in paths(key))
            == ref["bytes"]
            < parent["bytes"]
        ):
            raise ValueError("No physical depth reduction")
        if verify:
            tr.r.t.a.verify(ref, paths(key))
    for n in COUNTS:
        a, d = (doc[k + str(n)] for k in ("keep", "cost"))
        if not max(a["ratios"]) < max(d["ratios"]) or any(
            a["ref"][k] != d["ref"][k] for k in ("parameters", "bytes")
        ):
            raise ValueError("Control mismatched")
    return doc


def fit():
    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    spec = config()
    _, ref, src = c.deployment(c.BOTH)
    tr.r.t.a.verify(ref, src)
    matrices = gram(c.m.capture.states(c.m.MODEL)[0], index())
    gg = bit_tensors.library()
    model, adapter = (gg.GGUFReader(str(v)) for v in src)
    if adapter.fields["adapter.lora.alpha"].contents() != 2:
        raise ValueError("Unknown adapter scale")
    adapter = uniform(model, adapter)
    costs = expenses(model, adapter)
    doc = {}
    for count in COUNTS:
        decisions = choose(matrices, costs, count)
        for prefix, result in zip(("keep", "cost"), decisions, strict=True):
            key = prefix + str(count)
            print("Selected", key, result, flush=True)
            result["ref"] = export(gg, model, adapter, key, result["drop"])
            doc[key] = result
    tr.r.t.a.verify(ref, src)
    j.c.save(READY, spec, doc, lambda p: checked(p, verify=True))
    print("Verified physically smaller files and equal-cost controls", flush=True)


def job():
    from campaign import Work

    return Work(
        "three-depth-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-depth"),
        (c.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit()
