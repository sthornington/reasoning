"""Test the relative contribution of layers 19 and 23 with and without a joint swap."""

import argparse
import math
import random
from contextlib import nullcontext
from itertools import product
from statistics import mean
from types import SimpleNamespace

import gate_trial as trial
import gate_width as w
from inquiry import write
from skills_probe import digest
from width_study import read

h = w.h
ROOT = w.ROOT / "factorial"
NAMES = [
    "Acorn",
    "Albatross",
    "Aspen",
    "Bamboo",
    "Basil",
    "Bramble",
    "Bronze",
    "Cactus",
    "Canary",
    "Cascade",
    "Chisel",
    "Citrus",
    "Clover",
    "Dawn",
    "Delta",
    "Diamond",
    "Domino",
    "Dune",
    "Fern",
    "Finch",
    "Fog",
    "Frost",
    "Glass",
    "Icicle",
    "Ivory",
    "Lark",
    "Laurel",
    "Lilac",
    "Linden",
    "Lotus",
    "Meadow",
    "Meteor",
    "Mosaic",
    "Opal",
    "Orchid",
    "Ribbon",
]
SEED = 810457
PANELS = ("A first", "A last", "B first", "B last")
SWAPS = {
    f"{c}{a}{b}": ([17, 20, 24] if c else [])
    + ([19] if a else [])
    + ([23] if b else [])
    for c, a, b in product(range(2), repeat=3)
}


def prompts(name):
    index = PANELS.index(name)
    seen = set(h.FRESH) | set(h.e.task.TOPICS) | set(h.x.h.cards.TOPICS)
    seen |= set(h.c.trial.book.TOPICS) | set(h.c.trial.r.WORDS) | set(trial.book.TOPICS)
    if len(set(NAMES)) != 36 or seen.intersection(NAMES):
        raise ValueError("Alias collision")
    rng = random.Random(SEED)
    names = NAMES.copy()
    rng.shuffle(names)
    names = names[:18] if index < 2 else names[18:]
    months = list(h.x.h.cards.MONTHS.values())
    rng.shuffle(months)
    # Give each triple distinct months. Aliases and catalog IDs never recur
    # across triples. Reverse only the order of cards on the second pass.
    book = SimpleNamespace(
        TOPICS=names, MONTHS={n: months[i % 12] for i, n in enumerate(names)}
    )
    book.CARDS = [
        f"{n} exhibit. Sample month {book.MONTHS[n]}. Catalog card {101 + 20 * (index // 2) + i}."
        for i, n in enumerate(names)
    ]
    result = []
    for j in range(0, 18, 3):
        two = names[j : j + 2]
        op = "less than" if j % 2 else "at least"
        for subject in two:
            q = (
                f"Check exhibit {subject}. Did the global maximum earthquake magnitude for its assigned month reach a value {op} 7.4?"
                if index < 2
                else f"Was the strongest earthquake worldwide {op} magnitude 7.4 in the month assigned to the {subject} exhibit?"
            )
            for card in two:
                cards = [card, names[j + 2]]
                result.append(
                    h.render(book, subject, q, cards[::-1] if index % 2 else cards)
                )
    return result


def marker(arm):
    w.marker(arm)
    return ROOT / (arm + ".json")


def config(arm):
    return {
        "version": 1,
        "source": digest(w.checked(arm)),
        "swaps": SWAPS,
        "prompts": digest([prompts(name) for name in PANELS]),
    }


def probe(engine, params):
    import torch

    data = {}
    first = h.c.batch(engine.tok, prompts(PANELS[0]))

    def logits(batch):
        return h.x.base.s.last(engine, batch)

    raw = logits(first)
    with h.s.d.install(engine, params) if params is not None else nullcontext():
        for name in PANELS:
            batch = h.c.batch(engine.tok, prompts(name))
            before = logits(batch)
            values = {}
            for code, indices in SWAPS.items():
                with h.exchange(engine, indices, batch[1]):
                    values[code] = h.measure(logits(batch))["margins"]
            if (
                not torch.equal(before, logits(batch))
                or values["000"] != h.measure(before)["margins"]
            ):
                raise ValueError("Swap rollback")
            data[name] = values
    if not torch.equal(raw, logits(first)):
        raise ValueError("Adapter rollback")
    return data


def validate(arm, data):
    if set(data) != set(w.ARMS[arm]):
        raise ValueError("Missing deployment")
    for panels in data.values():
        if set(panels) != set(PANELS):
            raise ValueError("Missing panel")
        for panel in panels.values():
            if set(panel) != set(SWAPS) or any(
                len(v) != 6 or not all(map(math.isfinite, v)) for v in panel.values()
            ):
                raise ValueError("Incomplete factorial")


def checked(arm):
    record = read(marker(arm))
    if record["config"] != config(arm) or record["digest"] != digest(record["data"]):
        raise ValueError("Changed factorial")
    validate(arm, record["data"])
    return record["data"]


def run(arm):
    cfg = config(arm)
    data = w.evaluate(arm, w.config(arm), probe)
    validate(arm, data)
    if cfg != config(arm):
        raise ValueError("Inputs changed")
    write(marker(arm), {"config": cfg, "data": data, "digest": digest(data)})


def jobs():
    from campaign import Work

    for arm in w.ARMS:
        yield Work(
            "gate-factorial-" + arm,
            marker(arm),
            ("./torch-run", "gate_factorial.py", arm),
            (w.marker(arm),),
        )


def measures(panels, context):
    # One vote per triple after averaging its two card orders.
    def pooled(suffix):
        k = str(context) + suffix
        return [
            mean(pair)
            for name in ("A", "B")
            for pair in zip(
                panels[name + " first"][k], panels[name + " last"][k], strict=True
            )
        ]

    return [
        (base - a, base - b, b - a, a + b - base - both)
        for base, a, b, both in zip(
            *(pooled(c) for c in ("00", "10", "01", "11")), strict=True
        )
    ]


def report():
    from followups import row

    lines = []
    for arm in w.ARMS:
        if not marker(arm).exists():
            continue
        for k, panels in checked(arm).items():
            for flag in (0, 1):
                vals = measures(panels, flag)
                a, b, gap, extra = map(mean, zip(*vals, strict=True))
                lines.append(
                    row(
                        w.ARMS[arm][k],
                        "17, 20, 24" if flag else "None",
                        f"{a:+.3f}",
                        f"{b:+.3f}",
                        f"{gap:+.3f}",
                        sum(r[2] > 0 for r in vals),
                        f"{extra:+.3f}",
                    )
                )
    if not lines:
        return []
    return [
        "### Does the effect of layer 19 depend on swapping three other layers?",
        "",
        "On [new exhibits](ACTIVATIONS.md#does-the-layer-19-effect-require-the-other-three-layers), average each pair over both card orders before counting it. Entries are drops in the signed margin relative to the same background. A positive gap means the layer 19 swap weakened the distinction more than the layer 23 swap. Extra measures how much more the joint swap reduced the margin than the sum of those two drops. Each model reuses the same twelve pairs.",
        "",
        "| File | Background swap | Drop 19 | Drop 23 | Gap | Positive /12 | Extra |",
        "|---|---|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=w.ARMS)
    run(p.parse_args().arm)
