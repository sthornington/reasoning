"""Locate a common verdict preference with single-layer activation swaps."""

import math
from pathlib import Path

import dense_reversal_scale as d
from binding_portable import checksum
from dense_cue_map import NO, YES
from skills_probe import digest
from width_study import read

e, f, q, c, r, p = d.e, d.f, d.q, d.c, d.r, d.p
ROOT = f.ROOT / "offset"
DONE = ROOT / "selection.json"
C, L = f.CUTS
DISCOVERY = 8
# Retain the NO, YES ordering used by the earlier verdict study for exact replay.
TOKENS = (NO, YES)


def config():
    return {
        "program": checksum(Path(__file__)),
        "collector": checksum(Path(d.__file__)),
        "encoder": checksum(Path(e.__file__)),
        "layouts": {k: read(e.marker(k))["digest"] for k in f.CUTS},
        "lessons": f.config(C)["pairs"],
        "tokens": list(TOKENS),
        "batches": DISCOVERY,
    }


def metrics(probes):
    """Preference is signed YES minus NO, discrimination favors the correct token."""
    n, ordered, both, calls, _, contrast = d.stats(probes)
    preference = -math.fsum(x for z, _, _ in probes for x in z[:6]) / (2 * n)
    return n, ordered, both, calls, preference, contrast


def validate(probes, count):
    if len(probes) != count:
        raise ValueError("Unexpected batch count")
    for margins, hits, top in probes:
        if (
            not len(margins) == len(hits) == len(top) == 12
            or not all(map(math.isfinite, margins))
            or any(type(x) is not bool for x in hits)
            or any(type(x) is not int or not 0 <= x < 131072 for x in top)
            or any(hits[i] != (top[i] == TOKENS[i % 2]) for i in range(6))
            or any(
                (y == NO and z < 0) or (y == YES and z > 0)
                for y, z in zip(top, margins, strict=True)
            )
        ):
            raise ValueError("Invalid paired verdict measurement")


def select(changes):
    if len(changes) < 2 or not all(map(math.isfinite, changes)):
        raise ValueError("Missing layer effects")
    strongest = max(range(len(changes)), key=changes.__getitem__)
    weak = min(
        (i for i in range(len(changes)) if i != strongest),
        key=lambda i: abs(changes[i]),
    )
    return [strongest, weak]


def prepare(engine, learn, expected):
    steps = f.lessons(True)
    if digest(steps) != expected:
        raise ValueError("Changed prompts or labels")
    subset = steps[0][:DISCOVERY] if learn else steps[1]
    return d.batches(engine, subset, TOKENS)


def book(gg, layout, source):
    if layout not in f.CUTS or source not in f.CUTS:
        raise ValueError("Unknown layout or source")
    arm = e.OWN if layout == source else e.MOVED
    file = e.path(layout, arm)
    return q.m.base.decode(gg, file, e.records(layout)["files"][arm]["sha256"])


def substitute(module, weight, measure):
    """Recompute only the chosen projection with the live inputs at every position."""
    import torch.nn.functional as F

    if (
        module.bias is not None
        or module.weight.shape != weight.shape
        or module.weight.dtype != weight.dtype
    ):
        raise ValueError("Incompatible down projection")
    calls = 0

    def hook(_module, args, _old):
        nonlocal calls
        calls += 1
        return F.linear(args[0], weight)

    with module.register_forward_hook(hook):
        result = measure()
    if calls != len(result):
        raise ValueError("Expected one intervention per batch")
    return result


def changes(data):
    start = metrics(data["start"])[4]
    return [metrics(rows)[4] - start for rows in data["layers"]]


def records(file=DONE):
    data = c.load(file, config())
    if len(data["layers"]) != f.N:
        raise ValueError("Incomplete layer sweep")
    for arm in [data["start"], data["end"], *data["layers"]]:
        validate(arm, DISCOVERY)
    if data["sites"] != select(changes(data)):
        raise ValueError("Layer choices changed")
    return data


def main():
    import torch

    if DONE.exists():
        return records()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    gg, engine = f.d.load_parent()
    fp = q.m.base.fingerprint(engine.model)
    batches = prepare(engine, True, cfg["lessons"])
    start, end = (book(gg, C, source) for source in f.CUTS)

    def measure():
        return d.collect(engine, batches, TOKENS)

    with torch.no_grad(), r.trade.b.f.apply(engine, start, [], sites=[]):
        data = {"start": measure(), "layers": []}
        for j, layer in enumerate(q.core.layers_of(engine)):
            proposed = q.m.base.tensors.decode(end[f.layer_name(j)], "cuda")
            result = substitute(layer.mlp.down_proj, proposed, measure)
            data["layers"].append(result)
            if d.collect(engine, batches[:1], TOKENS) != data["start"][:1]:
                raise ValueError("Hook removal changed verdicts")
            print("Layer", j, metrics(result), flush=True)
        if measure() != data["start"]:
            raise ValueError("Original outputs changed after sweep")
        data["sites"] = select(changes(data))
    with torch.no_grad(), r.trade.b.f.apply(engine, end, [], sites=[]):
        data["end"] = measure()
    if fp != q.m.base.fingerprint(engine.model) or cfg != config():
        raise ValueError("Parent or lesson inputs changed")
    c.save(DONE, cfg, data, records)
    print("Verified preference discovery", data["sites"], flush=True)


def job():
    from campaign import Work

    return Work(
        "offset-discovery",
        DONE,
        ("./torch-run", "dense_offset_map.py"),
        tuple(e.marker(k) for k in f.CUTS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        main()
