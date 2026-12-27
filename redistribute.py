"""Spend the same dense parameter budget while protecting six whole feed-forward blocks."""

import argparse
from random import Random

from skills_probe import LAB
from subtraction import ROOT, SELECTION, narrow
from width_study import SEEDS, SOURCE_WIDTH, read, stats_path
from width_study import narrow as compress

GROUPS = ("top", "late", "random", "weak")
BUDGET = 5120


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


def layout(seed, arm):
    selection = read(ROOT / "selection.json")["groups"]
    scan = read(ROOT / str(seed) / "scan.json")
    if (
        selection != scan["selection"]
        or scan["narrow"] != read(LAB / narrow(seed) / "export.json")["digest"]
    ):
        raise ValueError("Selection changed")
    return profiles(selection)[arm]


def jobs(seed):
    from campaign import Work

    for arm in GROUPS:
        model = name(seed, arm)
        checkpoint = LAB / model / "width.json"
        yield Work(
            f"build-{model}",
            checkpoint,
            ("./torch-run", "redistribute.py", str(seed), arm),
            (ROOT / str(seed) / "scan.json", stats_path(seed)),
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
    parser.add_argument("arm", choices=GROUPS)
    args = parser.parse_args()
    compress(
        args.seed,
        BUDGET,
        "context",
        profile=layout(args.seed, args.arm),
        name=name(args.seed, args.arm),
    )
