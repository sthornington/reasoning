"""Does undoing one learned pair of projections rescue stopping on new routes?"""

import math
from random import Random
from statistics import mean

from depth_fit import label, marker, verify
from host_snapshot import fingerprint
from inquiry import write
from relay_depth import STUDY
from relay_edit import logits
from relay_study import DIRECT, ROOT, collect, panel, protocol
from route_transfer import load_checked, projections, replace_outputs, transplant
from skills_probe import digest
from transfer import encode
from width_study import SEEDS, read

SEED = SEEDS[0]
MAP, REP, TEST = ("depth_rollback_" + name for name in ("map", "rep", "test"))
STAGES = (2, 4, 5, 6)
CONTROL = 7390664
OUT = ROOT / label(SEED, "mapped") / "rollback"
DONE = OUT / "complete.json"
LOCK = OUT / "selection.json"


def meta():
    refs = {}
    for arm in ("base", "mapped"):
        info = verify(SEED, arm)
        if read(marker(SEED, arm)) != info:
            raise ValueError("Missing source replay")
        refs[arm] = info
    start = refs["mapped"]["spec"]["start"]
    if (
        refs["mapped"]["spec"]["source"] != refs["base"]["model"]
        or refs["mapped"]["spec"]["span"] != 6
    ):
        raise ValueError("Unmatched source")
    return {
        "sources": {k: v["model"] for k, v in refs.items()},
        "studies": digest(refs),
        "layers": list(range(start, start + 6)),
        "control": CONTROL,
        "panels": {s: protocol(s) for s in (MAP, REP, TEST)},
        "revision": 1,
    }


def select(layers, discovery):
    if set(discovery) != set(map(str, layers)) or len(layers) != 6:
        raise ValueError("Missing projection")
    scores = {}
    for i in layers:
        rows = discovery[str(i)]
        if len(rows) != STUDY[MAP][1] or any(
            len(row) != 4 or not all(map(math.isfinite, row)) for row in rows
        ):
            raise ValueError("Invalid discovery data")
        a, b, c, d = map(mean, zip(*rows, strict=True))
        scores[i] = c + sum(min(0, z) for z in (a, b, d))
    chosen = max(layers, key=scores.get)
    weak = min((i for i in layers if i != chosen), key=lambda i: abs(scores[i]))
    random = Random(CONTROL).choice([i for i in layers if i not in (weak, chosen)])
    return {"selected": chosen, "weak": weak, "random": random}


def margin(z, y):
    import torch

    if y.ndim != 1 or len(z) != len(y) or len(z) % 12:
        raise ValueError("Incomplete matched set")
    values, indices = z.topk(2, dim=-1)
    competitor = torch.where(indices[:, 0] == y, values[:, 1], values[:, 0])
    gold = z.gather(1, y[:, None]).squeeze(1)
    return (gold - competitor).reshape(-1, 4, 3).mean(-1)


def batches(tok, split, device):
    import torch

    if split not in (MAP, REP) or STUDY[split][2] != STAGES:
        raise ValueError("Only the two activation panels may be used here")
    items = panel(split)
    for j in range(0, len(items), 24):
        examples = [
            encode(tok, {"system": DIRECT, "user": q.prompt, "gold": q.gold})
            for q in items[j : j + 24]
        ]
        if len(examples) != 24 or any(len(y) != 2 for x, y in examples):
            raise ValueError("Expected two complete sets")
        x = torch.tensor([a for a, b in examples], device=device)
        y = torch.tensor([b[0] for a, b in examples], device=device)
        grid = x.view(2, 4, 3, -1)
        if (
            not ((grid[:, 1:] != grid[:, :1]).sum(-1) == 1).all()
            or not ((grid[:, :, 1:] != grid[:, :, :1]).sum(-1) == 1).all()
            or any(len(set(group)) != 12 for group in y.view(2, -1).tolist())
        ):
            raise ValueError("Unmatched prompt or label")
        yield x, y


def scan(engine, target, source, layers, split):
    import torch

    results = {str(i): [] for i in layers}
    with torch.inference_mode():
        for x, y in batches(engine.tok, split, "cuda"):
            z = logits(engine, x)
            before = margin(z, y)
            for i in layers:
                with replace_outputs(target[i], source[i]):
                    after = logits(engine, x)
                if split == REP:
                    with transplant(target, source, [i]):
                        if not torch.equal(logits(engine, x), after):
                            raise RuntimeError("Activation and weight effects differ")
                results[str(i)].extend((margin(after, y) - before).tolist())
            if not torch.equal(logits(engine, x), z):
                raise RuntimeError("Trailing hook or failed projection rollback")
    return results


def name(arm):
    return label(SEED, "mapped") + "-rollback-" + arm


def run():
    settings = meta()
    original, base_id = load_checked(label(SEED, "base"))
    engine, mapped_id = load_checked(label(SEED, "mapped"))
    if settings["sources"] != {"base": base_id, "mapped": mapped_id}:
        raise ValueError("Unexpected weights")
    source, target = projections(original), projections(engine)
    discovery = scan(engine, target, source, settings["layers"], MAP)
    arms = select(settings["layers"], discovery)
    frozen = {"spec": settings, "map": discovery, "arms": arms}
    if LOCK.exists() and read(LOCK) != frozen:
        raise ValueError("Changed frozen selection")
    write(LOCK, frozen)
    print("Frozen rollback layers", arms, flush=True)
    replication = scan(engine, target, source, arms.values(), REP)
    ids = {"base": base_id, "mapped": mapped_id}
    collect(original, name("base"), base_id, TEST, "direct")
    collect(engine, name("mapped"), mapped_id, TEST, "direct")
    for arm, i in arms.items():
        with transplant(target, source, [i]):
            fp = fingerprint(engine.model)
            if fp in ids.values():
                raise RuntimeError("Non-distinct edit")
            ids[arm] = fp
            collect(engine, name(arm), fp, TEST, "direct")
            if fingerprint(engine.model) != fp:
                raise RuntimeError("Edit changed during evaluation")
        if fingerprint(engine.model) != mapped_id:
            raise RuntimeError("Failed weight rollback")
    if fingerprint(original.model) != base_id:
        raise RuntimeError("Modified reference")
    write(DONE, {"selection": digest(frozen), "rep": replication, "models": ids})


def job():
    from campaign import Work

    return Work(
        "route-rollback-" + str(SEED),
        DONE,
        ("./torch-run", "route_rollback.py"),
        (marker(SEED, "base"), marker(SEED, "mapped")),
    )


if __name__ == "__main__":
    run()
