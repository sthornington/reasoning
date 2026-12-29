"""Allocate a fixed physical width budget using reciprocal premise interventions."""

import math
from contextlib import ExitStack

import layer_runtime as runtime
import restore_web as w
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

x, t = w.x, w.t
f = t.b.f
ROOT = t.ROOT / "capacity"
DONE = ROOT / "allocation.json"
WIDE = w.d.key(24, "impact")
NARROW = w.d.key(14, "impact")
FILES = {
    "capacity-selected": "Selected",
    "capacity-opposite": "Opposite",
    "capacity-local": "Local change",
}
BEST, OPPOSITE, LOCAL = FILES
RAW = {
    "capacity-raw-all": "No refit",
    "capacity-raw-wide": "Wide unfitted",
    "capacity-raw-narrow": "Narrow unfitted",
}
UNIFORM = {
    "uniform-energy": "Uniform individual",
    "uniform-joint": "Uniform joint",
    "uniform-sign": "Uniform scrambled",
}
LESSON = {
    "lesson-sequence": "Sequential replies",
    "lesson-independent": "Independent replies",
    "lesson-first": "Independent first token",
}
LEVELS = {
    "level-chosen": "Three-bit chosen",
    "level-quiet": "Three-bit quiet",
    "level-reverse": "Three-bit opposite",
}
PREFIX = {
    "prefix-chosen": "Prefix chosen",
    "prefix-all": "All tokens chosen",
    "prefix-quiet": "Prefix quiet",
}
MATCH = {
    "match-interaction": "Record contrast",
    "match-plain": "Record replies",
    "match-quiet": "Record quiet",
}
GAIN = {
    "gain-conditional": "Conditional gain",
    "gain-common": "Common gain",
    "gain-shuffled": "Shuffled gain",
}
WIDE_JOINT = {
    "wide-joint": "Joint 2.69B",
    "wide-sign": "Scrambled 2.69B",
}
SOURCE_INPUTS = {
    "source-fixed": "Intact decisions 2.39B",
    "source-stream": "Propagated positions 2.39B",
}
COVERAGE = {
    "coverage-fixed": "Distributed 200 intact",
    "coverage-stream": "Distributed 200 propagated",
}
DECISION = {
    "decision-paired": "Paired margins 2.39B",
    "decision-scramble": "Scrambled margins 2.39B",
}
AMPLITUDE = {
    "amplitude-plain": "Ordinary channel gains",
    "amplitude-paired": "Paired channel gains",
    "amplitude-rotate": "Rotated channel gains",
}
TRANSFER = {
    f"remap-{layout}-{method}": f"{title}, {label}"
    for layout, title in (("joint", "Joint"), ("fixed", "Intact decisions"))
    for method, label in (
        ("aligned", "physical signs"),
        ("codes", "code signs"),
        ("shuffle", "random signs"),
        ("norm", "norm only"),
    )
}
PHASE = {
    f"phase-{layout}-{method}": f"{title}, {label}"
    for layout, title in (("joint", "Joint"), ("fixed", "Intact decisions"))
    for method, label in (
        ("paired", "selective undo"),
        ("reverse", "reversed targets"),
        ("random", "random undo"),
    )
}
VERBS = {
    f"verb-{n}-{method}": f"{label} {size}"
    for n, size in ((24, "2.69B"), (19, "2.39B"))
    for method, label in (
        ("matched", "Matched verb"),
        ("pooled", "Pooled verb"),
        ("reversed", "Reversed verb"),
    )
}
VOTE = {
    f"vote-{n}-{method}": f"{label} {size}"
    for n, size in ((24, "2.69B"), (19, "2.39B"))
    for method, label in (
        ("high", "Higher derivative"),
        ("low", "Lower derivative"),
        ("random", "Random derivative control"),
    )
}
CONSENSUS = {
    f"consensus-{n}-{method}": f"{label} {size}"
    for n, size in ((24, "2.69B"), (19, "2.39B"))
    for method, label in (
        ("agree", "Agreed scales"),
        ("mean", "Norm-matched mean"),
        ("roll", "Rotated scales"),
    )
}
SLOTS = {
    f"slot-{n}-{method}": f"{label} {size}"
    for n, size in ((24, "2.69B"), (19, "2.39B"))
    for method, label in (
        ("anchor", "Preserve scales"),
        ("fresh", "Same order recoded"),
        ("random", "Random blocks"),
    )
}
FEEDBACK = {
    "feedback-match": "Matched residual 2.39B",
    "feedback-local": "Local residual 2.39B",
    "feedback-rotate": "Rotated residual 2.39B",
}
CONTRAST = {
    f"contrast-{n}-{arm}": f"{arm.title()} {size}"
    for n, size in ((19, "2.39B"), (24, "2.69B"))
    for arm in ("paired", "rotated")
}
TIMING = {
    f"timing-{n}-{arm}": f"{arm.title()} {size}"
    for n, size in ((19, "2.39B"), (24, "2.69B"))
    for arm in ("decision", "earlier")
}
ROUTES = {
    "route-specific": "Card conditional",
    "route-common": "Card common",
    "route-shuffled": "Card shuffled",
}
RECORD = {
    "record-transfer": "14B interaction",
    "record-offset": "14B mean",
    "record-reverse": "14B reversed",
}
RETURN = {
    "record-stop": "After lookup",
    "record-flat": "Mean after lookup",
    "record-stay": "Preserve after lookup",
}
ALL = {
    **RETURN,
    **RECORD,
    **FEEDBACK,
    **SOURCE_INPUTS,
    **COVERAGE,
    **DECISION,
    **AMPLITUDE,
    **TRANSFER,
    **PHASE,
    **SLOTS,
    **CONSENSUS,
    **VOTE,
    **VERBS,
    **ROUTES,
    **FILES,
    **RAW,
    **UNIFORM,
    **LESSON,
    **LEVELS,
    **PREFIX,
    **MATCH,
    **GAIN,
    **WIDE_JOINT,
    **CONTRAST,
    **TIMING,
}
COUNT = 26


def path(k):
    if k not in ALL:
        raise ValueError("Unknown allocation")
    return ROOT / (k + ".gguf")


def config():
    wide, narrow = (w.d.checked(k) for k in (WIDE, NARROW))
    if (
        wide["width"] != 6144
        or narrow["width"] != 3584
        or f.N != COUNT
        or wide["source"] != narrow["source"]
    ):
        raise ValueError("Mixed source family")
    return {
        "version": 1,
        "endpoints": {
            k: info["sha256"] for k, info in [(WIDE, wide), (NARROW, narrow)]
        },
        "parameters": (wide["parameters"] + narrow["parameters"]) // 2,
        "bytes": (wide["bytes"] + narrow["bytes"]) // 2,
        "prompts": [v[2] for v in x.PANELS.values()],
    }


def sources(cfg):
    for k, sha in cfg["endpoints"].items():
        if checksum(t.path(k)) != sha:
            raise ValueError("Changed source GGUF")


def design(panel):
    if len(panel["local"]) != COUNT or set(panel["layers"]) != set(
        map(str, range(COUNT))
    ):
        raise ValueError("Missing intervention")
    scores = [x.score(panel, i) for i in range(COUNT)]

    def choose(values):
        return [i + int(values[i + 1] > values[i]) for i in range(0, COUNT, 2)]

    selected = choose(scores)
    return {
        BEST: selected,
        OPPOSITE: [i ^ 1 for i in selected],
        LOCAL: choose(panel["local"]),
    }


def widths(selected):
    if len(selected) != 13 or [i // 2 for i in selected] != list(range(13)):
        raise ValueError("One wide layer per pair required")
    return [6144 if i in selected else 3584 for i in range(COUNT)]


def export(gg, k, selected, cfg, books):
    """Copy both quantized endpoints unchanged, with one width per layer."""
    import numpy as np

    wide, narrow = books
    sizes = widths(selected)
    header, offsets = f.resized_directory(wide, 6144, sizes, ("Q3_K",), cfg["bytes"])
    file = path(k)
    tmp = file.with_suffix(".partial")
    layers = {name: i for i in range(COUNT) for name in f.o.names(i)}
    expected = []
    with tmp.open("wb") as out:
        out.write(header)
        for a, d in zip(wide.tensors, narrow.tensors, strict=True):
            if a.name != d.name or a.tensor_type != d.tensor_type:
                raise ValueError("Incompatible source tensors")
            if a.name not in layers and not np.array_equal(a.data, d.data):
                raise ValueError("Non-FFN change")
            ref = d if a.name in layers and layers[a.name] not in selected else a
            f.write_at(out, offsets, a.name, ref.data)
            expected.append(ref)
    book = gg.GGUFReader(str(tmp))
    if (
        list(book.fields["mistral3.feed_forward_length"].contents()) != sizes
        or bytes(book.data[: book.data_offset]) != header
        or tmp.stat().st_size != cfg["bytes"] + len(header) - wide.data_offset
        or sum(int(a.n_elements) for a in book.tensors) != cfg["parameters"]
    ):
        raise ValueError("Unexpected width budget")
    for a, ref in zip(book.tensors, expected, strict=True):
        if (
            a.name != ref.name
            or a.tensor_type != ref.tensor_type
            or not np.array_equal(a.shape, ref.shape)
            or not np.array_equal(a.data, ref.data)
        ):
            raise ValueError("Bad packed tensor")
    sha = checksum(tmp)
    if file.exists() and checksum(file) != sha:
        raise ValueError("Refusing to replace a different existing allocation")
    tmp.replace(file)
    return {
        "sha256": sha,
        "bytes": file.stat().st_size,
        "widths": sizes,
        "parameters": cfg["parameters"],
    }


def scan(body, payload, wide, narrow, reference):
    import torch

    cache_outputs = {}

    def save(i):
        def hook(module, args, out):
            cache_outputs[i] = out.detach()

        return hook

    with ExitStack() as hooks:
        for i, layer in enumerate(body.layers):
            hooks.callback(layer.mlp.register_forward_hook(save(i)).remove)
        cache, cut = x.trace(body, payload)
    pos = payload[1]
    if list(cache_outputs) != list(range(COUNT)) or not torch.equal(
        x.suffix(body, cache, pos, 0), cut
    ):
        raise ValueError("Invalid cached baseline")
    data = {
        "energy": reference.square().sum(1).tolist(),
        "cut": x.losses(cut, reference),
        "layers": {},
        "local": [],
    }
    for i, layer in enumerate(body.layers):
        before = cache_outputs.pop(i)
        values = []
        try:
            t.core.assign(layer, wide[i])
            for swapped in (False, True):

                def replace(
                    module, args, out, swapped=swapped, before=before, values=values
                ):
                    if swapped:
                        return x.exchange(before, out)
                    values.append(
                        float(
                            (out[pos].float() - before[pos].float())
                            .square()
                            .sum(1)
                            .mean()
                        )
                    )
                    return out

                handle = layer.mlp.register_forward_hook(replace)
                try:
                    actual = x.suffix(body, cache, pos, i)
                    if i == COUNT // 2 and not torch.equal(
                        actual, x.forward(body, payload)
                    ):
                        raise ValueError("Cached replay changed")
                    data["layers"].setdefault(str(i), []).append(
                        x.losses(actual, reference)
                    )
                finally:
                    handle.remove()
        finally:
            t.core.assign(layer, narrow[i])
        if not values or any(v != values[0] for v in values):
            raise ValueError("Changed local intervention")
        data["local"].append(values[0])
        print("Intervention", i, flush=True)
    if not torch.equal(cut, x.forward(body, payload)):
        raise ValueError("Failed narrow rollback")
    return data


def decode(gg, k):
    import bit_tensors

    reader = gg.GGUFReader(str(path(k)))
    tensors = {v.name: v for v in reader.tensors}
    return [
        [bit_tensors.decode(tensors[name], "cuda") for name in f.o.names(i)]
        for i in range(COUNT)
    ]


def experiment(engine, gg, cfg):
    import torch

    panels = x.panels(engine.tok, "cuda")
    body = t.core.backbone_of(engine)
    wide, narrow = [w.matrices(gg, k) for k in (WIDE, NARROW)]
    before = x.forward(body, panels["discover"])
    with t.rollback(engine):
        t.core.restore(engine, wide)
        ref = x.differences(x.forward(body, panels["discover"]))
        t.core.restore(engine, narrow)
        discovery = scan(body, panels["discover"], wide, narrow, ref)
        plans = design(discovery)
        books = [gg.GGUFReader(str(t.path(k))) for k in (WIDE, NARROW)]
        files = {}
        for k, chosen in plans.items():
            same = next((a for a in files if plans[a] == chosen), None)
            if same is None:
                files[k] = export(gg, k, chosen, cfg, books)
            else:
                if not path(k).exists():
                    path(k).hardlink_to(path(same))
                files[k] = files[same]
            print("Frozen", k, chosen, flush=True)
        repeat = panels["repeat"]
        t.core.restore(engine, wide)
        ref = x.differences(x.forward(body, repeat))
        t.core.restore(engine, narrow)
        cut = x.forward(body, repeat)
        second = {
            "energy": ref.square().sum(1).tolist(),
            "cut": x.losses(cut, ref),
            "models": {},
        }
        for k, chosen in plans.items():
            t.core.restore(
                engine, [wide[i] if i in chosen else narrow[i] for i in range(COUNT)]
            )
            expected = x.forward(body, repeat)
            t.core.restore(engine, decode(gg, k))
            actual = x.forward(body, repeat)
            if not torch.equal(expected, actual):
                raise ValueError("Packed model failed replay")
            second["models"][k] = x.losses(actual, ref)
            t.core.restore(engine, narrow)
            if not torch.equal(x.forward(body, repeat), cut):
                raise ValueError("Narrow rollback failed")
    if not torch.equal(before, x.forward(body, panels["discover"])):
        raise ValueError("Outer rollback failed")
    return {"discovery": discovery, "plans": plans, "files": files, "repeat": second}


def validate(cfg, data):
    discovery, rep = data["discovery"], data["repeat"]
    for panel, n in ((discovery, 16), (rep, 32)):
        if len(panel["energy"]) != n or not all(
            math.isfinite(v) and v > 0 for v in panel["energy"]
        ):
            raise ValueError("Invalid reference energy")
        x.error(panel, panel["cut"])
    if not all(math.isfinite(v) and v >= 0 for v in discovery["local"]):
        raise ValueError("Invalid local estimate")
    plans = design(discovery)
    if (
        plans != data["plans"]
        or set(rep["models"]) != set(FILES)
        or set(data["files"]) != set(FILES)
    ):
        raise ValueError("Missing layout")
    sizes = set()
    for k, selected in plans.items():
        x.error(rep, rep["models"][k])
        meta = data["files"][k]
        if (
            meta["widths"] != widths(selected)
            or meta["parameters"] != cfg["parameters"]
            or not 0 < meta["bytes"] - cfg["bytes"] <= 160
            or path(k).stat().st_size != meta["bytes"]
            or len(meta["sha256"]) != 64
        ):
            raise ValueError("Invalid physical cost")
        sizes.add(meta["bytes"])
    if len(sizes) != 1 or len({tuple(v) for v in plans.values()}) != len(
        {v["sha256"] for v in data["files"].values()}
    ):
        raise ValueError("Unmatched or duplicated allocation")


def checked():
    cfg = config()
    doc = read(DONE)
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed width study")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "capacity-allocate",
        DONE,
        ("./torch-run", "capacity_mix.py"),
        (t.receipt(WIDE), t.receipt(NARROW), runtime.DONE),
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    sources(cfg)
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        result = experiment(engine, gg, cfg)
    sources(cfg)
    if cfg != config() or any(
        checksum(path(k)) != info["sha256"] for k, info in result["files"].items()
    ):
        raise ValueError("Changed weights")
    validate(cfg, result)
    write(DONE, {"config": cfg, "digest": digest(result), "data": result})
    checked()


if __name__ == "__main__":
    run()
