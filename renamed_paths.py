"""Replay verified teacher actions under consistent changes of catalog names."""

import math
import random
from types import SimpleNamespace

import projection_fold as p
from inquiry import write
from skills_probe import digest
from width_study import read

x, e, n, base = p.x, p.x.e, p.x.n, p.base
SOURCE = "fold-protect"
SEED = 683721
STEPS = 44
RATE = 0.021
PASSES = 4
ROOT = p.ROOT / "names"
DONE = ROOT / "training.json"
FITS = {
    "name-fixed": "Original names",
    "name-mixed": "Reassigned names",
    "name-fresh": "New names",
}
CHOSEN = {"name-chosen": "Selected twelve", "name-draw": "Random twelve"}
FILES = {**FITS, **CHOSEN}
WORDS = [
    "Anchor",
    "Barrel",
    "Basket",
    "Beach",
    "Beam",
    "Bell",
    "Blade",
    "Bolt",
    "Boots",
    "Bottle",
    "Cable",
    "Candle",
    "Canvas",
    "Carpet",
    "Castle",
    "Chain",
    "Chalk",
    "Circle",
    "Cliff",
    "Cloud",
    "Comet",
    "Copper",
    "Corner",
    "Crane",
    "Crown",
    "Desert",
    "Drum",
    "Eagle",
    "Earth",
    "Engine",
    "Field",
    "Flame",
    "Flint",
    "Flower",
    "Forge",
    "Garden",
    "Gate",
    "Glacier",
    "Glove",
    "Hammer",
    "Harbor",
    "Hawk",
    "Helmet",
    "Hill",
    "Honey",
    "Iron",
    "Jadeite",
    "Kite",
    "Lantern",
    "Leaf",
    "Light",
    "Lion",
    "Marble",
    "Mirror",
    "Mist",
    "Mountain",
    "Needle",
    "Ocean",
    "Olive",
    "Paper",
    "Pebble",
    "Pencil",
    "Pepper",
    "Plane",
    "Plate",
    "Plum",
    "Pond",
    "Quarry",
    "Rabbit",
    "Rain",
    "Raven",
    "Reef",
    "River",
    "Rocket",
    "Roof",
    "Rope",
    "Saddle",
    "Sail",
    "Salt",
    "Sand",
    "Shield",
    "Ship",
    "Shore",
    "Slate",
    "Smoke",
    "Snow",
    "Solar",
    "Spoon",
    "Spring",
    "Star",
    "Stone",
    "Storm",
    "Stream",
    "Sun",
    "Tower",
    "Trail",
    "Train",
    "Vine",
    "Wave",
    "Wheel",
    "Wind",
    "Wing",
    "Wood",
    "Wren",
    "Zinc",
]
TRAIN = WORDS[:48]
PANELS = (WORDS[48:60], WORDS[60:72])


def path(key):
    if key not in FILES:
        raise ValueError("Unknown edit")
    return x.b.o.t.FOLDER / (key + ".gguf")


def book(names):
    if len(names) != 12 or len(set(names)) != 12 or any(not a.isalpha() for a in names):
        raise ValueError("Overlapping names")
    topics = e.task.TOPICS
    numbers = [str(809 + 7 * i) for i in range(12)]
    return SimpleNamespace(
        TOPICS=names,
        MONTHS={a: e.task.MONTHS[b] for a, b in zip(names, topics, strict=True)},
        NUMBERS=dict(zip(names, numbers, strict=True)),
        CARDS=[
            card.replace(old + " exhibit.", new + " exhibit.")
            for old, new, card in zip(topics, names, e.task.CARDS, strict=True)
        ],
    )


def verified():
    scores = e.verify("teacher", "deliberating")
    reference = read(e.marker("teacher", "deliberating"))["rows"]
    paths = {
        (q["name"], q["above"], q["need"]): (q, r["actions"])
        for q, r, s in zip(e.questions(), reference, scores, strict=True)
        if s["minimal"]
    }
    legal = [
        i
        for i, name in enumerate(e.task.TOPICS)
        if all(
            (name, side, kind) in paths
            for kind in ("both", "catalog", "read")
            for side in (True, False)
        )
    ]
    if len(legal) != 11:
        raise ValueError("Different teacher paths")
    return paths, legal


def dictionary(key, epoch, legal):
    names = list(e.task.TOPICS)
    if key == "name-mixed":
        for i, j in enumerate(legal):
            names[j] = e.task.TOPICS[legal[(i + epoch + 1) % len(legal)]]
    elif key == "name-fresh":
        names = TRAIN[epoch * 12 : epoch * 12 + 12]
    elif key != "name-fixed":
        raise ValueError("Unrecognized names")
    return book(names)


def practice(paths, archive, i, others, other_month, cat):
    old, name = e.task.TOPICS[i], archive.TOPICS[i]
    distract = [archive.CARDS[j] for j in others]
    if len(distract) != 2 or i in others or len(set(others)) != 2:
        raise ValueError("Unmatched distractions")
    answers = []
    for above in (True, False):
        for need in ("both", "catalog", "read"):
            orig, actions = paths[old, above, need]
            q = {
                **orig,
                "name": name,
                "q": orig["q"].replace("Exhibit " + old + ".", "Exhibit " + name + "."),
            }
            context = [q["q"], *distract]
            if other_month and need == "both":
                context.append(
                    e.source_text(
                        cat, "web", archive.MONTHS[archive.TOPICS[others[0]]], archive
                    )
                )
            q["q"] = "\n".join(context)
            trail = []
            for kind, value, length in actions:
                system, user = e.prompt(q, [v[:2] for v in trail], cat, archive)
                if kind == "facts":
                    if value != old:
                        raise ValueError("Incorrect original subject")
                    value = name
                gold = {"web": "WEB ", "facts": "FACT ", "answer": ""}[kind] + value
                if e.parse(gold, True, archive) != [kind, value]:
                    raise ValueError("Unparseable action")
                answers.append({"user": user, "system": system, "gold": gold})
                trail.append([kind, value, length])
            if not e.score(q, trail, cat, 768, archive)["minimal"]:
                raise ValueError("Invalid transformed history")
    if len(answers) != 12:
        raise ValueError("Incomplete comparison")
    return answers


def curriculum(key):
    if (
        len(WORDS) != len(set(WORDS))
        or len(PANELS[1]) != 12
        or set(WORDS)
        & (set(e.task.TOPICS) | set(x.h.cards.TOPICS) | set(p.lookup.book.TOPICS))
    ):
        raise ValueError("Overlapping names")
    cat = read(e.SNAPSHOT)
    paths, legal = verified()
    rules, _ = n.lessons()
    rng = random.Random(SEED)
    ids = rng.sample(range(len(rules)), STEPS * 4)
    batches = []
    for epoch in range(PASSES):
        archive = dictionary(key, epoch, legal)
        for i in rng.sample(legal, len(legal)):
            others = rng.sample([j for j in legal if j != i], 2)
            actions = practice(paths, archive, i, others, epoch % 2, cat)
            offset = len(batches) * 4
            batches.append(actions + [rules[j] for j in ids[offset : offset + 4]])
    return batches


def optimize(engine, params, items, rate, *, decision=None):
    """Match batches, target groups and clipping across gains and LoRA."""
    import torch
    from torch.nn import functional as F

    if len(items) != STEPS or any(len(b) != 16 for b in items):
        raise ValueError("Incomplete curriculum")
    losses = []
    opt = torch.optim.AdamW(
        params, lr=rate, betas=(0.9, 0.98), weight_decay=0, fused=True
    )
    for j, rows in enumerate(items, 1):
        opt.param_groups[0]["lr"] = (
            rate * min(j / 4, 1) * (0.55 + 0.45 * math.cos(math.pi * j / STEPS))
        )
        batch = n.transfer.batch(
            [n.transfer.encode(engine.tok, r) for r in rows],
            engine.tok.pad_token_id,
            "cuda",
        )
        opt.zero_grad(set_to_none=True)
        logits, gold = n.forward(engine, batch)
        loss = F.cross_entropy(logits, gold, reduction="none")
        idx = batch[1][0]
        per = torch.zeros(len(rows), device=idx.device).scatter_add_(
            0, idx, loss
        ) / torch.bincount(idx, minlength=len(rows))
        split = per[:12].view(2, 6)
        final_loss = split[:, [2, 4, 5]].mean()
        if decision is not None:
            final_loss = (final_loss + decision(logits, gold, idx)) / 2
        terms = torch.stack(
            [
                split[:, [0, 3]].mean(),
                split[:, 1].mean(),
                final_loss,
                per[12:].mean(),
            ]
        )
        objective = terms.mean()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(terms.detach().tolist())
        if j % 11 == 0:
            print("Updates", j, losses[-1], flush=True)
    return losses


def fit(engine, modules, items):
    import torch

    torch.manual_seed(SEED)
    with torch.enable_grad(), n.trainable(modules) as params:
        losses = optimize(engine, params, items, RATE)
        return {k: m.weight.detach().clone() for k, m in modules.items()}, losses


def probes(labels):
    archive = book(labels)
    cases = []
    for i in range(0, len(labels), 2):
        extra = [archive.CARDS[(i + 2 + j) % len(labels)] for j in range(2)]
        for j in (i, i + 1):
            question = f"Check the exhibit {labels[j]}. Was the greatest earthquake magnitude recorded globally during its month below 6.8?"
            q = {
                "q": "\n".join([question, *extra]),
                "name": labels[j],
                "month": archive.MONTHS[labels[j]],
                "need": "both",
            }
            system, user = e.prompt(q, [], {}, archive)
            for idx in (j, j ^ 1):
                cases.append(
                    {"system": system, "user": user, "gold": "FACT " + labels[idx]}
                )
    return cases


def encode(engine, labels):
    return n.transfer.batch(
        [n.transfer.encode(engine.tok, r) for r in probes(labels)],
        engine.tok.pad_token_id,
        "cuda",
    )


def measure(engine, batch):
    import torch

    logits, labels = n.forward(engine, batch)
    idx = batch[1][0]
    losses = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    per = torch.zeros(24, device=idx.device).scatter_add_(
        0, idx, losses
    ) / torch.bincount(idx, minlength=24)
    shifts = (per[1::2] - per[::2]).view(6, 2)
    wrong = torch.bincount(idx[logits.argmax(1) != labels], minlength=24)[::2]
    return {
        "margin": float(shifts.mean()),
        "pairs": shifts.mean(1).tolist(),
        "exact": int((wrong == 0).sum()),
        "preferred": int((shifts > 0).all(1).sum()),
    }


def choose(delta, count=6):
    rng = random.Random(SEED)
    best = []
    draw = []
    for site in ("attn", "ffn"):
        keys = sorted(k for k in delta if f".{site}_norm." in k)
        if len(keys) != p.f.N or any(not math.isfinite(delta[k]) for k in keys):
            raise ValueError("Incomplete intervention map")
        best += sorted(keys, key=delta.__getitem__, reverse=True)[:count]
        draw += rng.sample(keys, count)
    return {"name-chosen": sorted(best), "name-draw": sorted(draw)}


def spec():
    cfg = p.checked(SOURCE)
    return {
        "version": 1,
        "parent": cfg["sha256"],
        "seed": SEED,
        "steps": STEPS,
        "rate": RATE,
        "bound": n.SETTINGS["bound"],
        "lessons": {k: digest(curriculum(k)) for k in FITS},
        "probes": digest([probes(v) for v in PANELS]),
        **p.budget(x.checked(p.SOURCE)),
    }


def run():
    from host_snapshot import fingerprint

    cfg = spec()
    records = {}
    with p.f.deployed() as (engine, g, panels, raw):
        source = base.decode(g, p.path(SOURCE), cfg["parent"])
        original = base.core.remember(engine)
        modules = n.sites(engine)
        compact = [
            tuple(base.tensors.decode(source[k], "cuda") for k in x.b.f.o.names(i))
            for i in range(p.f.N)
        ]
        try:
            base.core.restore(engine, compact)
            before = base.logits(engine, panels)
            fp = fingerprint(engine.model)
            if base.measurements(before, panels) != p.checked(SOURCE)["encoded"]:
                raise ValueError("Wrong protected file")
            batches = [encode(engine, v) for v in PANELS]

            def probe():
                return [measure(engine, batch) for batch in batches]

            reference = probe()

            def verify():
                if fingerprint(engine.model) != fp:
                    raise ValueError("Changed weights")
                base.check_equal(before, base.logits(engine, panels))

            def record(key, weights, losses):
                with n.apply(modules, weights, activations=True):
                    active = base.logits(engine, panels)
                    metrics = probe()
                base.check_equal(before, base.logits(engine, panels))
                decoded, meta = n.export(
                    g,
                    cfg,
                    key,
                    modules,
                    weights,
                    source=p.path(SOURCE),
                    destination=path(key),
                )
                with n.apply(modules, decoded):
                    base.check_equal(active, base.logits(engine, panels))
                    if metrics != probe():
                        raise ValueError("Different response")
                verify()
                records[key] = {
                    "meta": meta,
                    "losses": losses,
                    "scores": metrics,
                    "guards": base.measurements(active, panels),
                }
                print(key, [(s["exact"], s["preferred"]) for s in metrics], flush=True)

            for key in FITS:
                weights, losses = fit(engine, modules, curriculum(key))
                base.check_equal(before, base.logits(engine, panels))
                record(key, weights, losses)
                if key == "name-fresh":
                    learned = weights
            delta = {}
            for key, w in learned.items():
                with n.apply(modules, {key: w}, activations=True):
                    delta[key] = (
                        measure(engine, batches[0])["margin"] - reference[0]["margin"]
                    )
            verify()
            plans = choose(delta)
            for key, names in plans.items():
                record(key, {k: learned[k] for k in names}, [])
        finally:
            base.core.restore(engine, original)
        base.check_equal(raw, base.logits(engine, panels))
    data = {
        "reference": reference,
        "delta": delta,
        "selected": plans,
        "results": records,
    }
    write(DONE, {"spec": cfg, "data": data, "digest": digest(data)})
    checked()


def checked(key=None):
    rec = read(DONE)
    data = rec["data"]
    cfg = spec()
    if (
        rec["spec"] != cfg
        or digest(data) != rec["digest"]
        or set(data["results"]) != set(FILES)
        or choose(data["delta"]) != data["selected"]
    ):
        raise ValueError("Changed teaching study")
    for k, v in data["results"].items():
        m = v["meta"]
        if (
            m != read(path(k).with_suffix(".json"))
            or m["format"] != k
            or any(m[t] != a for t, a in cfg.items())
            or path(k).stat().st_size != cfg["bytes"]
            or m["vectors"] != (52 if k in FITS else 12)
            or not 0 < m["changed"] <= m["vectors"] * p.d.b.f.HIDDEN
            or len(v["losses"]) != (STEPS if k in FITS else 0)
            or any(
                len(a) != 4 or not all(0 <= n < math.inf for n in a)
                for a in v["losses"]
            )
            or len(v["scores"]) != 2
            or any(
                not 0 <= s["exact"] <= 12
                or not 0 <= s["preferred"] <= 6
                or len(s["pairs"]) != 6
                or not math.isfinite(s["margin"])
                for s in v["scores"]
            )
        ):
            raise ValueError("Invalid transformed fit")
    return data if key is None else data["results"][key]["meta"]


def jobs():
    import action_replay
    from campaign import Work

    yield Work(
        "rename-curriculum",
        DONE,
        ("./torch-run", "renamed_paths.py"),
        (p.DONE, action_replay.marker(SOURCE)),
    )
    yield from p.trials(FILES, DONE)


if __name__ == "__main__":
    if not DONE.exists():
        run()
    checked()
