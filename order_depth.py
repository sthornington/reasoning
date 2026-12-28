"""Transfer a frozen relative-depth rule and compare to equally late groups."""

import argparse
import itertools
import math
import random
from statistics import mean
from types import SimpleNamespace

import order_checkpoint as c
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

o, gate = c.o, c.o.gate
SEED = 624189
NAMES = (
    "Anise",
    "Basil",
    "Caraway",
    "Dill",
    "Fennel",
    "Ginger",
    "Oregano",
    "Mint",
    "Nutmeg",
    "Pepper",
    "Saffron",
    "Thyme",
)
TESTS = ("above", "below", "missing")
DRAWS = tuple("other" + str(i) for i in range(9))
CODES = "37368fa6757b7f28333e3ab663e666eb071c2fef16403ae4e652f502460c1256"


def groups(depth):
    sites = [round(i * (depth - 1) / (c.DEPTH["student"] - 1)) for i in c.SOURCE]
    possible = [
        list(t)
        for t in itertools.combinations(range(round(0.6 * (depth - 1)), depth), 4)
        if sum(t) == sum(sites) and list(t) != sites
    ]
    controls = random.Random(SEED).sample(possible, len(DRAWS))
    return {"mapped": sites, **dict(zip(DRAWS, controls, strict=True))}


def panels():
    catalog = read(gate.h.x.h.SNAPSHOT)
    gate.h.x.h.validate(catalog)
    rng = random.Random(SEED)
    if set(NAMES) & (
        set(gate.book.TOPICS)
        | set(o.NAMES)
        | set(c.f.e.task.TOPICS)
        | set(c.f.t.book.TOPICS)
    ):
        raise ValueError("Repeated exhibit")
    months = rng.sample(sorted(catalog), 12)
    cards = [
        f"{name} exhibit. Sample month {month}. Catalog card {number}."
        for name, month, number in zip(
            NAMES, months, rng.sample(range(640, 850), 12), strict=True
        )
    ]
    book = SimpleNamespace(TOPICS=NAMES, CARDS=cards)
    result = {"training": (c.f.panel("training"), [])}
    for panel in TESTS:
        items, targets = [], []
        for i, (name, month) in enumerate(zip(NAMES, months, strict=True)):
            other = NAMES[(i + 5) % 12]
            above = panel != "below"
            op = "at least" if above else "less than"
            q = {
                "name": name,
                "month": month,
                "threshold": 7.2,
                "above": above,
                "observation": None if panel == "missing" else month,
                "q": f"For the {name} exhibit, use the month on its card. Was the worldwide maximum earthquake magnitude {op} 7.2 that month?",
            }
            for order in ([name, other], [other, name]):
                items.append(gate.h.x.render({**q, "others": order}, [], catalog, book))
            targets.append("WEB" if panel == "missing" else gate.e.target(q, catalog))
        result[panel] = (items, targets)
    if len({x for rows, _ in result.values() for x in rows}) != 96:
        raise ValueError("Repeated comparison")
    return result


def marker(role):
    return c.marker(role).with_name("depth-" + role + ".json")


def config(role):
    return {
        "version": 1,
        "depth": c.DEPTH[role],
        "model": list(c.MODELS[role]),
        "source": c.SOURCE,
        "groups": groups(c.DEPTH[role]),
        "panels": digest(panels()),
        "seed": SEED,
        "codes": CODES,
        "rank": o.EXTRA,
    }


def arms():
    return [
        "original",
        *("one" + str(j) for j in range(4)),
        *(action + k for k in ("mapped", *DRAWS) for action in ("swap-", "fit-")),
        "reverse",
    ]


def score(outputs, prompts, tokens):
    verdict = sorted(tokens["YES"] | tokens["NO"])
    out = {}
    for k, logits in outputs.items():
        labels = prompts[k][1]
        top = logits.argmax(1).tolist()
        out[k] = {
            "gaps": c.f.gaps(logits, verdict),
            "correct": [
                top[i * 2] in tokens[y] and top[i * 2 + 1] in tokens[y]
                for i, y in enumerate(labels)
            ],
        }
    return out


def experiment(engine, cfg):
    import torch

    prompts = panels()
    batches = {k: c.h.c.batch(engine.tok, rows) for k, (rows, _) in prompts.items()}
    ids = {
        k: [seq[: i + 1] for seq, i in zip(x.tolist(), ends.tolist(), strict=True)]
        for k, (x, ends) in batches.items()
    }
    tokens = {
        k: {engine.tok.encode(p + k, add_special_tokens=False)[0] for p in ("", " ")}
        for k in ("YES", "NO", "WEB")
    }
    layers = o.s.n.base.core.layers_of(engine)
    if (
        digest(ids) != CODES
        or tokens["WEB"] != set(c.h.WEB)
        or tokens["YES"] & tokens["NO"]
        or len(layers) != cfg["depth"]
    ):
        raise ValueError("Unmatched checkpoint or tokens")
    train = batches.pop("training")

    def last(batch, sites=()):
        with c.h.exchange(engine, sites, batch[1]):
            return o.s.n.base.s.last(engine, batch)

    def measure(sites=()):
        return {k: last(x, sites) for k, x in batches.items()}

    initial = last(train)
    baseline = measure()

    def summarize(outputs):
        return score(outputs, prompts, tokens)

    out = {"original": summarize(baseline)}
    for i, layer in enumerate(cfg["groups"]["mapped"]):
        out["one" + str(i)] = summarize(measure([layer]))
    for name, sites in cfg["groups"].items():
        out["swap-" + name] = summarize(measure(sites))
        captured = {}
        with o.positions(layers, train[1], sites, capture=captured):
            last(train, sites)
        factors = c.fit(layers, captured)
        for direction in [1, -1] if name == "mapped" else [1]:

            def edit(factors=factors, direction=direction):
                return o.d.install(engine, c.parameters(layers, factors, direction))

            with edit():
                changed = measure()
            out["fit-" + name if direction == 1 else "reverse"] = summarize(changed)
            if not torch.equal(initial, last(train)):
                raise ValueError("Weight rollback failed")
            with edit():
                if not torch.equal(changed["above"], last(batches["above"])):
                    raise ValueError("Edited logits did not replay")
        print(name, "verified", flush=True)
    if any(not torch.equal(baseline[k], last(b)) for k, b in batches.items()):
        raise ValueError("Holdout changed after interventions")
    return out


def validate(data):
    if set(data) != set(arms()):
        raise ValueError("Missing depth intervention")
    for scores in data.values():
        if set(scores) != set(TESTS):
            raise ValueError("Unpaired scores")
        for v in scores.values():
            if (
                len(v["gaps"]) != 12
                or not all(map(math.isfinite, v["gaps"]))
                or len(v["correct"]) != 12
                or not all(type(x) is bool for x in v["correct"])
            ):
                raise ValueError("Invalid outcomes")


def checked(role):
    doc = read(marker(role))
    if doc["config"] != config(role) or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Mismatched depth replication")
    validate(doc["data"])
    return doc["data"]


def run(role):
    import torch

    cfg = config(role)
    if c.checked(role)["sites"]["mapped"] != cfg["groups"]["mapped"]:
        raise ValueError("Source selection changed")
    engine = c.Student(role=role, direct=True)
    with torch.no_grad():
        data = experiment(engine, cfg)
    validate(data)
    if config(role) != cfg:
        raise ValueError("Conditions changed")
    write(marker(role), {"config": cfg, "data": data, "digest": digest(data)})


def jobs():
    from campaign import Work

    for role in c.DEPTH:
        yield Work(
            "order-depth-" + role,
            marker(role),
            ("./torch-run", "order_depth.py", role),
            (c.marker(role),),
        )


def values(scores, metric):
    return [
        mean(metric(x) for x in pair)
        for pair in zip(*(scores[k]["gaps"] for k in TESTS[:2]), strict=True)
    ]


def joint(scores):
    return [sum(scores[k]["correct"]) for k in TESTS] + [
        sum(
            all(triple)
            for triple in zip(*(scores[k]["correct"] for k in TESTS), strict=True)
        )
    ]


def interaction(data):
    def signed(k):
        return mean(values(data[k], float))

    base = signed("original")
    single = sum(base - signed("one" + str(i)) for i in range(4))
    combined = base - signed("swap-mapped")
    return [single, combined, combined - single]


def report():
    from card_order_report import contrast

    records = {role: checked(role) for role in c.DEPTH if marker(role).is_file()}
    if not records:
        return []
    lines = [
        "### Does relative depth beat equally late layers?",
        "",
        "We [froze four relative positions](ACTIVATIONS.md#does-relative-depth-beat-other-late-layers) and tested a third catalog with new names, wording and record assignments. Gap measures how far card order shifts the preference for answering over searching, averaged over both inequalities. Smaller is better. Reduction compares with the original on the same twelve exhibits. The 95% interval resamples whole exhibits. Each control uses four other layers with the same average depth. Sets can overlap. Ties do not count as wins.",
        "",
        "| Checkpoint | Intervention | Gap | Reduction | 95% interval | Controls beaten /9 | At least /12 | Less than /12 | Missing /12 | All /12 |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    interactions = []
    for role, data in records.items():
        label = c.MODELS[role][0].split("-")[-3]
        reference = values(data["original"], abs)
        for arm, title in (
            ("original", "Original"),
            ("swap-mapped", "Exchange"),
            ("fit-mapped", "Weight fit"),
            ("reverse", "Reversed fit"),
        ):
            v = values(data[arm], abs)
            reduction, _, interval = contrast(reference, v)
            wins = "–"
            if arm.endswith("-mapped"):
                wins = sum(
                    mean(v) < mean(values(data[arm.replace("mapped", control)], abs))
                    for control in DRAWS
                )
            lines.append(
                row(
                    label,
                    title,
                    f"{mean(v):.3f}",
                    reduction if arm != "original" else "–",
                    interval if arm != "original" else "–",
                    wins,
                    *joint(data[arm]),
                )
            )
        interactions.append(row(label, *(f"{v:+.3f}" for v in interaction(data))))
    return [
        *lines,
        "",
        "Each correct first token must survive both card orders. All requires both opposite verdicts and a request for the missing measurement. The exchange sees both prompts. Weight fits use one prompt at a time, including the nine control fits. These probes do not measure completed searches or saved bytes.",
        "",
        "To check whether the four interventions add up, measure the signed gap with the relevant card last minus first. Positive reductions move that signed gap downward. The remainder subtracts the sum of individual reductions from the joint reduction.",
        "",
        "| Checkpoint | Sum of four | Together | Remainder |",
        "|---|---:|---:|---:|",
        *interactions,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=c.DEPTH)
    run(parser.parse_args().role)
