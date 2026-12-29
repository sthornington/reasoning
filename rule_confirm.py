"""Sealed name combinations for the signed instruction intervention."""

import argparse
import sys
from functools import lru_cache

import rule_rewrite as w
import rule_signed as edit
from followups import row
from inquiry import write
from skills_probe import digest

s, r = w.s, w.r
FILES = (r.BASE, s.f.BOTH, *r.SIGNED, *r.STRENGTH, r.INTACT, "teacher")
ROOT = r.ROOT / "confirm"
INPUTS = ROOT / "inputs.json"
SEED = 827321
FORMS = w.FORMS
CASES = "9dcf4132a4d3feadc272081a1d5f06d3f58b315d3d54f6a1741eeb61470da0b4"
TOKENS = "82fdcc20d11ff0b1b0baa22fb201f39ffcd9d5dc2be3933d2492d81218522690"


@lru_cache(maxsize=1)
def questions():
    qs = w.build(seed=SEED, exclude=w.questions(), prefix="confirm")
    if digest(qs) != CASES:
        raise ValueError("Changed confirmation panel")
    return qs


def requests():
    return r.live.pr.prompts(questions(), [])


def verified(ids):
    prompts = requests()
    if digest((prompts, ids)) != TOKENS:
        raise ValueError("Changed confirmation inputs")
    return {
        b: dict(zip(prompts, ids[tag], strict=True))
        for b, tag in ((s.SHORT, "direct"), (s.LONG, "deliberating"))
    }


def marker(k, budget):
    if k not in FILES or budget not in (s.SHORT, s.LONG):
        raise ValueError("Unknown confirmation job")
    return ROOT / str(budget) / (k + ".json")


def checked(k, budget):
    return s.checked(k, budget, sys.modules[__name__])


def prepare():
    from campaign import Work

    return Work(
        "rule-confirm-inputs",
        INPUTS,
        ("./torch-run", "rule_confirm.py", "inputs"),
        (edit.DONE,),
    )


def job(k, budget):
    from campaign import Work

    parent = w.job(k, budget)
    if parent.command[-3:] != ("rule_rewrite.py", k, str(budget)):
        raise ValueError("Unexpected inference command")
    import rule_strength

    deps = [INPUTS, rule_strength.DONE]
    if k != "teacher":
        deps.append(s.direct.marker(k))
        if budget == s.LONG:
            deps.extend([marker(k, s.SHORT), marker("teacher", s.LONG)])
    cmd = (*parent.command[:-3], "rule_confirm.py", k, str(budget))
    return Work(f"rule-confirm-{budget}-{k}", marker(k, budget), cmd, tuple(deps))


def report():
    import rule_structure_report as scores

    totals, comparisons, resources = [], [], []
    if not INPUTS.exists():
        return []
    for b in (s.SHORT, s.LONG):
        panels = {}
        for k in FILES:
            if marker(k, b).exists():
                data, _ = checked(k, b)
                panels[k] = scores.analyze(data["rows"], sys.modules[__name__])
                time = (
                    data["seconds"]
                    if b == s.SHORT
                    else sum(x[0] for x in data["calls"])
                )
                resources.append(
                    row(
                        b,
                        r.MODELS[k],
                        sum(x["length"] for x in data["rows"]),
                        sum(not x["done"] for x in data["rows"]),
                        f"{time:.1f}",
                        f"{sum(data['buffers'].values()):,.1f}"
                        if k != "teacher"
                        else "–",
                    )
                )
        base = panels.get(s.f.BOTH)
        for k, panel in panels.items():
            totals.append(row(b, r.MODELS[k], *scores.totals(panel, base)))
            if k != "teacher" and base and "teacher" in panels:
                for form in FORMS:
                    teacher = panels["teacher"][form]
                    comparisons.append(
                        row(
                            b,
                            r.MODELS[k],
                            form,
                            *scores.teacher(teacher, panel[form], base[form]),
                            len(
                                teacher["pairs"]
                                & (panel[form]["pairs"] - base[form]["pairs"])
                            ),
                            len(
                                teacher["pairs"]
                                & (base[form]["pairs"] - panel[form]["pairs"])
                            ),
                        )
                    )
    if not totals:
        return []
    return [
        "### Does the signed gate help on previously unseen name groups?",
        "",
        "The [confirmation panel](ACTIVATIONS.md#can-a-signed-gate-remove-the-interference-under-three-true-statements) uses twelve new groups of four names. Each has two instructions and two clue polarities under three forms. Gains and losses compare each file with the previous combined refit at the same budget. A pair needs both instructions and a set needs all four answers in a form. Shared requires success under all three forms.",
        "",
        "| Tokens | Model | Right /144 | Gain | Loss | Pairs /72 | Gain | Loss | Sets /36 | Gain | Loss | Shared pairs /24 | Shared sets /12 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "Compare students against the teacher on the same successful questions and pairs at the same token limit. Extra answers are student successes outside the teacher’s correct answers. Gains and losses count only teacher successes.",
        "",
        "| Tokens | Model | Form | Teacher answers | Kept | Lost | Extra | Teacher pairs | Kept | Teacher sets | Kept | Answer gain | Answer loss | Pair gain | Pair loss |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *comparisons,
        "",
        "Batched inference excludes loading. Memory covers student server buffers.",
        "",
        "| Tokens | Model | Generated tokens | Incomplete | Seconds | MiB |",
        "|---:|---|---:|---:|---:|---:|",
        *resources,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("role", choices=("inputs", *FILES))
    cli.add_argument("budget", nargs="?", type=int, choices=(s.SHORT, s.LONG))
    args = cli.parse_args()
    if args.role == "inputs":
        tokens = s.tokenize(requests())
        verified(tokens)
        write(INPUTS, tokens)
    else:
        s.run(args.role, args.budget, sys.modules[__name__])
