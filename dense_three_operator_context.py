"""Paired inequalities, with and without an intervening unit, on new histories."""

import random
from functools import cache
from itertools import product
from pathlib import Path

import dense_three_contrast_teacher as reference
import dense_three_receipt_trial as prior
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = prior.fit.ROOT / "unit"
SOFT, REF = ROOT / "intent.json", ROOT / "direct.json"
SEED = 706311
TRAIN, TEST = 384, 192
FAMILIAR = ("at least", "less than")
OTHERS = (("above", "below"), ("over", "below"), ("greater than", "under"))
NOVEL = ("no smaller than", "smaller than")
data = prior.fit.cap.data
STORE = prior.fit.cap.STORE


def examples(names, held):
    if len(names) != 36 or len({name for group in names for name in group}) != 108:
        raise ValueError("Expected separate subject families")
    pool = names[24:] if held else names[:24]
    system = data.d.c.s.base.source.e.SYSTEM
    rng = random.Random(SEED + held)
    rows = []
    for i, group in enumerate(pool):
        # Every subject appears in all four threshold/wording combinations.
        name = group[1]
        other = pool[(i + 5) % len(pool)][1]
        month = f"{1995 + i:04d}-{1 + i % 12:02d}"
        foil = f"{1983 + i % 10:04d}-{1 + (i + 3) % 12:02d}"
        card = 300 + i * 7 + int(held)
        # The old development panels use 7.2.
        cutoff = rng.choice([x for x in range(53, 86) if x != 72])
        diff = rng.choice((2, 3, 4))
        for alternative, unit, side, above in product(range(2), repeat=4):
            phrasing = (NOVEL if held else OTHERS[i % 3]) if alternative else FAMILIAR
            operator = phrasing[side]
            threshold = ("magnitude " if unit else "") + f"{cutoff / 10:.1f}"
            if held:
                ask = f"Using the {name} exhibit's assigned month, was the strongest earthquake worldwide {operator} {threshold}?"
            elif i % 2:
                ask = f"For the {name} exhibit, did the largest earthquake in the sample month measure {operator} {threshold}?"
            else:
                ask = f"Check the {name} exhibit. Was the peak earthquake strength during its sample month {operator} {threshold}?"
            measured = cutoff + (diff if above else -diff)
            value = f"{measured / 10:.1f}"
            lines = [
                ask,
                f"{other} exhibit. Sample month {foil}. Catalog card {710 + i}.",
            ]
            if (i // 2) % 2:
                lines.append(f"USGS {foil}. Maximum magnitude 6.1. Event us{900 + i}.")
            lines.extend(
                [
                    f"Action FACT {name}",
                    f"{name} exhibit. Sample month {month}. Catalog card {card}.",
                    f"Action WEB {month}",
                    f"USGS {month}. Maximum magnitude {value}. Event us{120 + i}.",
                    "Lookups remaining: 0. Next action?",
                ]
            )
            sign = "YES" if above != side else "NO"
            rows.append(
                {
                    "system": system,
                    "user": "\n".join(lines),
                    "gold": f"{sign} {card} {value}",
                    "unit": unit,
                    "alternative": alternative,
                    "side": side,
                    "above": above,
                    "subject": i,
                    "cutoff": cutoff,
                }
            )
    return rows


def validate(qs, held):
    if len(qs) != (TEST if held else TRAIN) or len({q["user"] for q in qs}) != len(qs):
        raise ValueError("Missing or repeated factorial conditions")
    for i, q in enumerate(qs):
        ask, *rest = q["user"].splitlines()
        if (
            q["subject"] != i // 16
            or q["alternative"] != i // 8 % 2
            or q["unit"] != i // 4 % 2
            or q["side"] != i // 2 % 2
            or q["above"] != i % 2
            or q["cutoff"] == 72
            or ask != qs[i ^ 1]["user"].splitlines()[0]
            or any(rest != qs[i ^ j]["user"].splitlines()[1:] for j in (2, 4, 8))
            or qs[i ^ 2]["gold"].split()[1:] != q["gold"].split()[1:]
            or not all(qs[i ^ j]["gold"] == q["gold"] for j in (4, 8))
            or q["gold"].split()[0] != ("YES" if q["side"] != q["above"] else "NO")
        ):
            raise ValueError("Unbalanced comparison")
        if (
            q["unit"]
            and ask.removesuffix(f"magnitude {q['cutoff'] / 10:.1f}?")
            + f"{q['cutoff'] / 10:.1f}?"
            != qs[i ^ 4]["user"].splitlines()[0]
        ):
            raise ValueError("Additional change outside unit")
    return qs


@cache
def panel(held):
    return validate(examples(data.checked()["names"], held), held)


@cache
def queries(training):
    if not training:
        return panel(True)
    qs = panel(False)
    return qs + [
        reference.intent(q, change)
        for q in qs[::2]
        for change in ("decreasing", "increasing")
    ]


def config(training):
    return {
        "script": checksum(SCRIPT),
        "driver": checksum(reference.SCRIPT),
        "engine": checksum(reference.old.SCRIPT),
        "names": read(data.READY)["digest"],
        "protocol": reference.old.data.source.reference.config(),
        "batch": reference.BATCH,
        "training": training,
        "prompts": digest(queries(training)),
    }


teacher = isolated(reference)
teacher.SOFT, teacher.REF = SOFT, REF
teacher.queries, teacher.config = queries, config
checked = teacher.checked


def job():
    from campaign import Work

    return Work(
        "comparison-unit-teacher",
        REF,
        ("./vllm-run", "memory_watch.py", SCRIPT.name),
        (data.READY, prior.fit.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        ROOT.mkdir(parents=True, exist_ok=True)
        teacher.run()
