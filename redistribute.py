"""Spend the same dense parameter budget while protecting six whole feed-forward blocks."""

import argparse
from random import Random

from skills_probe import LAB
from subtraction import ROOT, SELECTION, narrow
from width_study import SEEDS, SOURCE_WIDTH, read, stats_path
from width_study import narrow as compress

GROUPS = ("top", "late", "random", "weak")
LARGER = ("retained", "uniform", "terminal", "chance")
BUDGET = 5120
EXTRA = SELECTION * (SOURCE_WIDTH - BUDGET)


def profiles(selection):
    choices = {**selection, "late": list(range(26 - SELECTION, 26))}
    pool = set(range(26))
    if set(choices) != set(GROUPS) or any(
        len(set(v)) != SELECTION or len(v) != SELECTION or not set(v) <= pool
        for v in choices.values()
    ):
        raise ValueError("Invalid protection sets")
    # Distribute the rounding correction over the same blocks in every arm.
    common = pool.difference(*choices.values())
    shorter = Random(381341).sample(sorted(common), 3)
    layouts = {}
    for key, protected in choices.items():
        sizes = [
            SOURCE_WIDTH if i in protected else 4096 if i in shorter else 4160
            for i in range(26)
        ]
        if sum(sizes) != 26 * BUDGET:
            raise ValueError("Wrong budget")
        layouts[key] = sizes
    return layouts


def name(seed, arm):
    return f"protect_{seed}_{arm}"


def larger_profiles(selection):
    """Test the restored modules against three controls at identical storage."""
    choices = profiles(selection)
    arrangements = {}
    for arm, source in [
        ("retained", "top"),
        ("terminal", "late"),
        ("chance", "random"),
    ]:
        arrangements[arm] = [
            SOURCE_WIDTH if size == SOURCE_WIDTH else BUDGET for size in choices[source]
        ]
    # Match the parameter total exactly, with dimensions aligned to 32 channels.
    larger = Random(46937).sample(range(26), 8)
    arrangements["uniform"] = [5888 if i in larger else 5856 for i in range(26)]
    if any(sum(sizes) != 26 * BUDGET + EXTRA for sizes in arrangements.values()):
        raise ValueError("Different restoration budgets")
    return arrangements


def layout(seed, arm):
    selection = read(ROOT / "selection.json")["groups"]
    scan = read(ROOT / str(seed) / "scan.json")
    if (
        selection != scan["selection"]
        or scan["narrow"] != read(LAB / narrow(seed) / "export.json")["digest"]
    ):
        raise ValueError("Selection changed")
    return (larger_profiles if arm in LARGER else profiles)(selection)[arm]


def jobs(seed, arms=GROUPS):
    from campaign import Work

    for arm in arms:
        model = name(seed, arm)
        checkpoint = LAB / model / "width.json"
        required = (ROOT / str(seed) / "scan.json", stats_path(seed))
        if arm in LARGER:
            required += (ROOT / str(seed) / "swap/complete.json",)
        yield Work(
            f"build-{model}",
            checkpoint,
            ("./torch-run", "redistribute.py", str(seed), arm),
            required,
        )
        yield Work(
            f"sub-free-{model}",
            ROOT / model / "complete.json",
            ("./torch-run", "subtraction_eval.py", model),
            (checkpoint,),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", choices=SEEDS, type=int)
    parser.add_argument("arm", choices=GROUPS + LARGER)
    args = parser.parse_args()
    sizes = layout(args.seed, args.arm)
    compress(
        args.seed,
        round(sum(sizes) / len(sizes)),
        "context",
        profile=sizes,
        name=name(args.seed, args.arm),
    )
