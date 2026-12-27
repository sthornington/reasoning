"""Match the interaction between requested lamp and test outcome, preserving a known lamp."""

import argparse

from argument_edit import scale_weight
from argument_map import DAMPING, PROTECT, RADIUS, gains, matched_solution
from binding_margin import jacobian, values
from binding_probe import DEPTH, HEADS, gated
from core_fit import layers_of
from dispatch_probe import by_layer, select
from distill_answers import store
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from skills_probe import LAB, digest
from switch_study import (
    ARMS,
    GAME,
    MODES,
    ROOT,
    check,
    edited,
    panel,
    path,
    protocol,
    source,
)
from transfer import batch, encode
from width_study import SEEDS, read

TARGET = 2.0


def batches(tok, split, device="cuda"):
    import torch

    qs = panel(split)
    for start in range(0, len(qs), 12):
        examples = []
        pairs = []
        for i, q in enumerate(qs[start : start + 12]):
            x, y = encode(tok, {"system": GAME, "user": q.prompt, "gold": q.gold})
            ids = {}
            for letter in (q.a, q.b, q.anchor):
                item = tok.encode(" " + letter, add_special_tokens=False)
                if len(item) != 1:
                    raise ValueError("Button must be one token")
                ids[letter] = item[0]
            if y != [ids[q.gold], tok.eos_token_id] or len(set(ids.values())) != 3:
                raise ValueError("Unexpected button encoding")
            j = i % 6
            if j:
                original = examples[i - j][0]
                n = sum(u != v for u, v in zip(x, original, strict=True))
                if n != (0, 1, 1, 2, 1, 2)[j]:
                    raise ValueError("Unmatched prompts")
            examples.append((x, y[:1]))
            pair = (q.a, q.b) if j < 4 else (q.anchor, q.observed)
            pairs.append([ids[v] for v in pair])
        tokens, (idx, loc, _) = batch(examples, tok.pad_token_id, device)
        a, b = torch.tensor(pairs, device=device).T
        yield tokens, idx, loc, a, b


def components(z):
    if len(z) % 6:
        raise ValueError("Incomplete grid of observations")
    a, b, c, d, e, f = z.reshape(-1, 6, *z.shape[1:]).unbind(1)
    return (a - b - c + d) / 4, (e + f) / 2


def desired(rows):
    import torch

    qs = panel("fit")
    signs = []
    for q, r in zip(qs, rows, strict=True):
        if q.uid != r["uid"]:
            raise ValueError("Teacher order mismatch")
        answer = r["answer"] if r["done"] else ""
        signs.append((answer == q.a) - (answer == q.b))
    return components(torch.tensor(signs, dtype=torch.float64))[0] * TARGET


def labels():
    rows = {
        mode: check(
            read(path("teacher", "fit", mode)), path_for("teacher").name, "fit", mode
        )
        for mode in MODES
    }
    keys = [{"uid": q.uid, "answer": q.gold, "done": True} for q in panel("fit")]
    return {
        "long": desired(rows["deliberating"]),
        "direct": desired(rows["direct"]),
        "key": desired(keys),
    }


def solve(z, dz, targets, sites=None):
    margin, _ = components(z)
    dx, guard = components(dz)
    if sites is None:
        # Same target-independent locations for both teacher modes and keys.
        sites = select(dx.abs().reshape(-1, DEPTH, HEADS))
    edits = {}
    for arm in ARMS:
        group = sites[arm if arm in ("weak", "random") else "selected"]
        by_layer(group)
        idx = [i * HEADS + h for i, h, _ in group]
        goal = targets[arm if arm in targets else "long"]
        delta = matched_solution(dx[:, idx], goal - margin, guard[:, idx])
        edits[arm] = [
            [i, h, float(v)] for (i, h, _), v in zip(group, delta, strict=True)
        ]
    return sites, edits


def meta(seed):
    return {
        "seed": seed,
        "source": read(LAB / source(seed) / "export.json")["digest"],
        "teacher": path_for("teacher").name,
        "fit": {m: digest(read(path("teacher", "fit", m))) for m in MODES},
        "replicate": protocol("replicate"),
        "target": TARGET,
        "radius": RADIUS,
        "damping": DAMPING,
        "protect": PROTECT,
    }


def measurements(engine, chunks):
    import torch

    with torch.no_grad():
        out = torch.cat([values(engine, b) for b in chunks]).double().cpu()
    q = panel("replicate")
    sign = torch.tensor([1 if t.gold == t.a else -1 for t in q[::6]])
    interaction, anchor = components(out)
    return torch.stack([sign * interaction, anchor], dim=1)


def scan(engine, seed, fp, chunks):
    import torch

    info = meta(seed)
    if info["source"] != fp:
        raise RuntimeError("Changed button student")
    goals = labels()
    z, dz = jacobian(engine, batches(engine.tok, "fit"))
    prior = None
    if seed != SEEDS[0]:
        first = read(ROOT / str(SEEDS[0]) / "scan.json")
        if first["meta"] != meta(SEEDS[0]):
            raise ValueError("Stale locations")
        prior = first["sites"]
    sites, edits = solve(z, dz, goals, prior)
    base = measurements(engine, chunks)
    tests = {}
    for arm, edit in edits.items():
        factors = gains(edit, "cuda")
        with gated(layers_of(engine), factors):
            shift = measurements(engine, chunks) - base
        if (
            not torch.equal(measurements(engine, chunks), base)
            or not torch.isfinite(shift).all()
        ):
            raise RuntimeError("Unstable button intervention")
        tests[arm] = {"edit": edit, "shift": shift.tolist()}
        print(arm, shift.mean(0).tolist(), flush=True)
    if fingerprint(engine.model) != fp:
        raise RuntimeError("Activation scan changed the student")
    write(
        ROOT / str(seed) / "scan.json",
        {"meta": info, "sites": sites, "base": base.tolist(), "tests": tests},
    )


def spec(seed, arm):
    record = read(ROOT / str(seed) / "scan.json")
    if record["meta"] != meta(seed):
        raise RuntimeError("Changed activation study")
    return {
        "source": record["meta"]["source"],
        "scan": digest(record),
        "arm": arm,
        "edit": record["tests"][arm]["edit"],
    }


def change(engine, seed, arm, fp, chunks):
    import torch

    plan = spec(seed, arm)
    if plan["source"] != fp:
        raise ValueError("Source drift")
    name = edited(seed, arm)
    tmp = LAB / (name + ".partial")
    tmp.mkdir(exist_ok=True)
    layers = layers_of(engine)
    scale = gains(plan["edit"], "cuda")
    original = {i: layers[i].self_attn.o_proj.weight for i, _, _ in plan["edit"]}
    baseline = measurements(engine, chunks)
    if baseline.tolist() != read(ROOT / str(seed) / "scan.json")["base"]:
        raise RuntimeError("Inconsistent replicated baseline")
    with torch.no_grad():
        try:
            for i, w in original.items():
                layers[i].self_attn.o_proj.weight = scale_weight(w, scale[i, 0])
            measured = measurements(engine, chunks)
            store(engine, tmp)
            export = read(tmp / "export.json")
            before = read(LAB / source(seed) / "export.json")
            if (
                export["digest"] in (None, fp)
                or export["digest"] != fingerprint(engine.model)
                or any(export[k] != before[k] for k in ("parameters", "bytes"))
                or not torch.isfinite(measured).all()
            ):
                raise RuntimeError("Missing edit or changed size")
            write(
                tmp / "validation.json",
                {"model": export["digest"], "observed": measured.tolist()},
            )
            write(tmp / "width.json", read(LAB / source(seed) / "width.json"))
        finally:
            for i, w in original.items():
                layers[i].self_attn.o_proj.weight = w
            if fingerprint(engine.model) != fp or not torch.equal(
                baseline, measurements(engine, chunks)
            ):
                raise RuntimeError("Weight rollback failed")
    write(tmp / "buttons.json", plan)
    tmp.rename(LAB / name)


def replay(engine, name, fp):
    _, seed, arm = name.split("_")
    if read(LAB / name / "buttons.json") != spec(int(seed), arm):
        raise RuntimeError("Wrong edit")
    score = measurements(engine, batches(engine.tok, "replicate"))
    if read(LAB / name / "validation.json") != {
        "model": fp,
        "observed": score.tolist(),
    }:
        raise RuntimeError("Button reload mismatch")


if __name__ == "__main__":
    from route_transfer import load_checked

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("arm", choices=["map", *ARMS])
    a = p.parse_args()
    model, identity = load_checked(source(a.seed))
    model.model.requires_grad_(False)
    parts = list(batches(model.tok, "replicate"))
    if a.arm == "map":
        scan(model, a.seed, identity, parts)
    else:
        change(model, a.seed, a.arm, identity, parts)
