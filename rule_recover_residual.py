"""Which missing interface affects numeric predictions on native arithmetic work?"""

import math
from contextlib import ExitStack, contextmanager
from itertools import pairwise
from statistics import mean

import rule_recover_native as native
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

m, fit, steps = native.m, native.fit, native.steps
BASE = steps.BASE
DONE = steps.ROOT / "residual.json"
SITES = (8, 19, 25)
PHASES = ("input", "work")
NEGATIVE = 6
MAX_GROUPS = 8


def job():
    from campaign import Work

    return Work(
        "rule-recover-residual",
        DONE,
        ("./torch-run", "rule_recover_residual.py"),
        (native.DONE, m.marker(BASE)),
    )


def config():
    cfg = m.config(BASE)
    keep = cfg["keep"]
    if [b for a, b in pairwise(keep) if b != a + 1] != list(SITES):
        raise ValueError("Unexpected block gap")
    groups = min(MAX_GROUPS, len(native.checked()["arithmetic"]) // 4 * 2)
    if groups < 2:
        raise ValueError("Need four complete arithmetic pairs")
    return {
        "version": 1,
        "file": cfg,
        "capture": digest(read(native.DONE)),
        "sites": list(SITES),
        "phases": list(PHASES),
        "groups": groups,
    }


def positions(group, phase):
    """Separate prompt processing from the positions that predict the response."""
    if phase not in PHASES:
        raise ValueError("Unknown segment")
    spans = []
    for p, t in group:
        if len(p) < 2 or len(t) < 2:
            raise ValueError("Missing prefix")
        first = len(p) - 1
        spans.append((0, first) if phase == "input" else (first, len(t)))
    return spans


def indices(group, phase, device):
    import torch

    spans = positions(group, phase)
    lengths = [size for _, size in spans]
    rows = torch.tensor(
        [i for i, n in enumerate(lengths) for _ in range(n)], device=device
    )
    loc = torch.tensor(
        [v for start, n in spans for v in range(start, start + n)], device=device
    )
    return (rows, loc), lengths


@contextmanager
def capture(layers, sites, out):
    def at(site):
        def hook(module, args):
            if site in out:
                raise ValueError("Duplicate residual")
            out[site] = args[0]

        return hook

    with ExitStack() as stack:
        for site in sites:
            stack.enter_context(layers[site].register_forward_pre_hook(at(site)))
        yield
    if set(out) != set(sites):
        raise ValueError("Missing residual")


def patch(layer, ix, values):
    def hook(module, args):
        new = args[0].clone()
        new[ix] = values
        return (new, *args[1:])

    return layer.register_forward_pre_hook(hook)


def screen(engine, keep, group):
    import torch
    import torch.nn.functional as F

    batch = m.nt.transfer.batch(group, engine.tok.pad_token_id, "cuda")
    ids, pos, y = batch[1]
    numeric = (y >= 1048) & (y <= 1057)
    if len(group) != 4 or any((ids[numeric] == i).sum().item() < 2 for i in range(4)):
        raise ValueError("Need paired digit decisions")
    digits = torch.stack((ids[numeric], pos[numeric], y[numeric]))
    lengths = [int((digits[0] == i).sum()) for i in range(4)]

    def run():
        logits, labels = m.nt.forward(engine, (batch[0], digits))
        scores = F.cross_entropy(logits, labels, reduction="none")
        return torch.stack([part.mean() for part in scores.split(lengths)])

    layers = list(m.base.core.layers_of(engine))
    points = (NEGATIVE, *SITES)
    intact, current = {}, {}
    with capture(layers, points, intact):
        parent = run()
    rows = []
    with m.reduced(engine, keep):
        with capture(layers, points, current):
            before = run()
        if not torch.equal(intact[NEGATIVE], current[NEGATIVE]):
            raise ValueError("Pre-gap states differ")
        for phase in PHASES:
            ix, num = indices(group, phase, y.device)
            alt = torch.tensor(m.offsets(num), device=y.device)
            for site in SITES:
                same = intact[site][ix]
                other = m.replacement(current[site][ix], same, same[alt])
                costs = []
                for buf in (same, other):
                    with patch(layers[site], ix, buf):
                        costs.append(run().tolist())
                rows.append([phase, site, *costs])
        if not torch.equal(before, run()):
            raise ValueError("Activation rollback failed")
    if not torch.equal(parent, run()):
        raise ValueError("Layout rollback failed")
    return {
        "digits": sum(lengths),
        "parent": parent.tolist(),
        "base": before.tolist(),
        "trials": rows,
    }


def summarize(groups):
    if len(groups) < 2 or len(groups) % 2:
        raise ValueError("Unbalanced split")
    keys = [(phase, site) for phase in PHASES for site in SITES]
    for g in groups:
        if g["digits"] < 8 or [tuple(r[:2]) for r in g["trials"]] != keys:
            raise ValueError("Incomplete interventions")
        for row in [g["parent"], g["base"], *(v for r in g["trials"] for v in r[2:])]:
            if len(row) != 4 or any(not 0 <= x < math.inf for x in row):
                raise ValueError("Invalid loss")

    def split(part):
        base = mean(x for g in part for x in g["base"])
        out = {}
        for j, key in enumerate(keys):
            same, alt = (
                mean(x for g in part for x in g["trials"][j][z]) for z in (2, 3)
            )
            out[key] = (min(base, alt) - same, base, same, alt)
        return out

    return split(groups[::2]), split(groups[1::2])


def selection(groups):
    train, _ = summarize(groups)
    return list(max(train, key=lambda key: train[key][0]))


def checked():
    doc = read(DONE)
    data = doc["data"]
    if (
        doc["config"] != config()
        or digest(data) != doc["digest"]
        or len(data) != doc["config"]["groups"]
        or doc["pick"] != selection(data)
    ):
        raise ValueError("Changed residual study")
    return doc["pick"], summarize(data)


def run():
    import torch

    torch.set_num_threads(3)
    cfg = config()
    kept = native.checked()
    schedule = native.replace(fit.lessons.checked(True), kept, ("arithmetic",))
    examples = [
        r
        for j in list(kept["arithmetic"])[: 2 * cfg["groups"]]
        for r in schedule[j][1][4:6]
    ]
    engine, _ = m.rebuild(BASE, cfg["file"])
    fp = m.base.fingerprint(engine.model)
    data = []
    with torch.no_grad():
        for i in range(0, len(examples), 4):
            data.append(screen(engine, cfg["file"]["keep"], examples[i : i + 4]))
            print("Batch", len(data), data[-1]["digits"], flush=True)
    if (
        fp != m.base.fingerprint(engine.model)
        or config() != cfg
        or checksum(m.large.path(BASE)) != cfg["file"]["model"]
    ):
        raise ValueError("Changed source")
    write(
        DONE,
        {"config": cfg, "data": data, "digest": digest(data), "pick": selection(data)},
    )
    pick, splits = checked()
    print("Selected", pick, [round(vals[tuple(pick)][0], 5) for vals in splits])


if __name__ == "__main__":
    run()
