"""Choose which layers to sort by their causal responses at the reduced width."""

import math
import random
from contextlib import contextmanager

import block_response as base
import held_rules as rules
from binding_portable import checksum
from host_snapshot import fingerprint, host_snapshot
from inquiry import write
from skills_probe import digest
from width_study import read

b = base.b
h = b.h
SEED = 410612
N = b.f.N
COUNT = 19
DONE = b.BASE / "placement.json"
SOURCE = "cut-joint"
PLAIN, SORTED = "cut-before", "cut-after"
FIELDS = ("web", "rule")
FILES = {
    "place-fit": "Joint, selected again",
    "place-low": "Joint, lowest scores",
    "place-random": "Joint, random",
}


def path(k):
    if k not in FILES:
        raise ValueError("Unregistered reduced layout")
    return b.o.t.FOLDER / (k + ".gguf")


def settings():
    inputs = {k: b.checked(k) for k in (PLAIN, SORTED, SOURCE)}
    return {
        "version": 1,
        "seed": SEED,
        "count": COUNT,
        "bytes": inputs[SOURCE]["bytes"],
        "parameters": inputs[SOURCE]["parameters"],
        "inputs": {k: info["sha256"] for k, info in inputs.items()},
        "previous": b.o.checked(b.SOURCE)["sorted_layers"],
        "panels": digest([base.questions(), [base.s.paired(k) for k in base.s.SPLITS]]),
    }


def plans(previous, reference, single):
    if len(set(previous)) != COUNT or set(previous) - set(range(N)) or len(single) != N:
        raise ValueError("Unexpected choices")
    scores = [
        (1 if i not in previous else -1)
        * sum(swap["select"][k] - reference["select"][k] for k in FIELDS)
        for i, swap in enumerate(single)
    ]
    if not all(math.isfinite(x) for x in scores):
        raise ValueError("Invalid effect")
    order = sorted(range(N), key=lambda i: -scores[i])
    return {
        "place-fit": sorted(order[:COUNT]),
        "place-low": sorted(order[-COUNT:]),
        "place-random": sorted(random.Random(SEED).sample(range(N), COUNT)),
    }


def predicted(previous, selection, reference, single):
    changes = set(previous) ^ set(selection)
    return {
        split: {
            k: sum(single[i][split][k] - ref[k] for i in sorted(changes))
            for k in FIELDS
        }
        for split, ref in reference.items()
    }


@contextmanager
def substitute(engine, alternatives, sites):
    from torch.nn import functional as F

    def override(gate, up, down):
        def hook(module, args, output):
            x = args[0]
            return F.linear(module.act_fn(F.linear(x, gate)) * F.linear(x, up), down)

        return hook

    handles = []
    try:
        layers = base.core.layers_of(engine)
        for i in sorted(sites):
            handles.append(
                layers[i].mlp.register_forward_hook(override(*alternatives[i]))
            )
        yield
    finally:
        for handle in handles:
            handle.remove()


def inspect_inputs(books, previous):
    import numpy as np

    order = {key: i for i in range(N) for key in b.f.o.names(i)}
    if any(set(book) != set(books[SOURCE]) for book in books.values()):
        raise ValueError("Different tensor lists")
    for key, tensor in books[SOURCE].items():
        for name in (PLAIN, SORTED):
            other = books[name][key]
            if tensor.tensor_type != other.tensor_type or tuple(tensor.shape) != tuple(
                other.shape
            ):
                raise ValueError("Changed tensor format")
            match = key not in order or (order[key] in previous) == (name == SORTED)
            if match and not np.array_equal(tensor.data, other.data):
                raise ValueError("Mixed file does not match constituent tensors")


def weights(book, i):
    return tuple(base.tensors.decode(book[name], "cuda") for name in b.f.o.names(i))


def build(engine, g, cfg):
    import torch

    previous = cfg["previous"]
    books = {k: base.decode(g, b.path(k), sha) for k, sha in cfg["inputs"].items()}
    inspect_inputs(books, previous)
    base.parent(engine, base.decode(g, b.o.path(b.SOURCE), b.spec()["parent"]))
    indices = base.coordinates(read(b.DONE)["records"], SOURCE, "cuda")
    orig = base.condensed(engine, books[SOURCE], indices)
    base.core.restore(engine, orig)
    before = fingerprint(engine.model)
    other = [weights(books[PLAIN if i in previous else SORTED], i) for i in range(N)]
    panels = base.batches(engine.tok)
    raw = base.logits(engine, panels)
    ref = base.measurements(raw, panels)
    if ref != base.checked()["scores"][SOURCE]["physical"]:
        raise ValueError("Independent reconstruction differs")
    single = []
    for i in range(N):
        with substitute(engine, other, [i]):
            single.append(base.measurements(base.logits(engine, panels), panels))
        if (i + 1) % 5 == 0:
            print("Tested alternative orders", i + 1, flush=True)
    base.check_equal(base.logits(engine, panels), raw)
    result = {"reference": ref, "single": single, "files": {}}
    standard = g.GGUFReader(str(b.path(SORTED)))
    original = {key: t.data for key, t in books[PLAIN].items()}
    for k, selection in plans(previous, ref, single).items():
        changes = set(previous) ^ set(selection)
        with substitute(engine, other, changes):
            active = base.logits(engine, panels)
        base.check_equal(base.logits(engine, panels), raw)
        sha = b.o.export(g, standard, original, cfg, k, selection, destination=path(k))
        book = base.decode(g, path(k), sha)
        edited = [weights(book, i) for i in range(N)]
        for i, layer in enumerate(edited):
            expected = other[i] if i in changes else orig[i]
            if not all(torch.equal(x, y) for x, y in zip(layer, expected, strict=True)):
                raise ValueError("Wrong layer in reduced output")
        try:
            base.core.restore(engine, edited)
            physical = base.logits(engine, panels)
        finally:
            base.core.restore(engine, orig)
        base.check_equal(base.logits(engine, panels), raw)
        result["files"][k] = {
            "selection": selection,
            "sha256": sha,
            "match": base.compare(active, physical),
            "predicted": predicted(previous, selection, ref, single),
            "active": base.measurements(active, panels),
            "physical": base.measurements(physical, panels),
        }
        print("Checked", k, result["files"][k]["match"], flush=True)
        del edited
    if fingerprint(engine.model) != before:
        raise ValueError("Did not recover reduced model")
    return result


def checked(k):
    return verify(k, read(DONE), settings())


def verify(k, record, cfg):
    data = record["data"]
    files = data["files"]
    info = read(path(k).with_suffix(".json"))
    selection = plans(cfg["previous"], data["reference"], data["single"])
    if (
        record["spec"] != cfg
        or record["digest"] != digest(data)
        or files.keys() != FILES.keys()
        or files[k]["selection"] != selection[k]
        or info
        != {
            **cfg,
            "sha256": files[k]["sha256"],
            "format": k,
            "sorted_layers": selection[k],
        }
        or path(k).stat().st_size != cfg["bytes"]
    ):
        raise ValueError("Invalid placement study")
    return info


def run():
    import torch

    cfg = settings()
    engine, fp = base.load_checked(b.o.t.SOURCE)
    if fp != b.spec()["source"]:
        raise ValueError("Unexpected checkpoint")
    native = host_snapshot(engine.model)
    initial = base.core.remember(engine)
    g = base.tensors.library()
    with torch.inference_mode():
        try:
            data = build(engine, g, cfg)
        finally:
            base.core.restore(engine, initial)
            for name, w in engine.model.named_parameters():
                w.copy_(native[name])
        if fingerprint(engine.model) != fp:
            raise ValueError("Native parameters changed")
    if any(checksum(b.path(k)) != sha for k, sha in cfg["inputs"].items()):
        raise ValueError("Changed input")
    write(DONE, {"spec": cfg, "data": data, "digest": digest(data)})


def jobs():
    from campaign import Work

    yield Work(
        "place-build",
        DONE,
        ("./torch-run", "order_effect.py"),
        (base.DONE, b.EXTRA_DONE),
    )
    for k in FILES:
        for study, panel in (("records", h), ("rules", rules)):
            yield Work(
                k + "-" + study + "-direct",
                panel.marker(k, "direct"),
                (
                    "flock",
                    ".local/gpu.lock",
                    ".local/research-tools/bin/python",
                    "-u",
                    "memory_watch.py",
                    "block_trial.py",
                    k,
                    study,
                    "direct",
                ),
                (DONE, panel.marker(SOURCE, "direct")),
            )


if __name__ == "__main__":
    if not DONE.exists():
        run()
    for k in FILES:
        checked(k)
