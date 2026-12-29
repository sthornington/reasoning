"""A new independent test of one-pass responses after the four-prompt analysis."""

import argparse
import sys
from functools import lru_cache

import rule_center as c
import rule_confirm as previous
from followups import row
from inquiry import write
from skills_probe import digest

s, r, w = previous.s, previous.r, previous.w
FILES = (c.PARENT, c.m.DOUBLE, *c.FILES, r.BASE, r.INTACT, "teacher")
ROOT = r.ROOT / "quartet"
INPUTS = ROOT / "inputs.json"
SEED = 839323
FORMS = w.FORMS
CASES = "a55632ee3e2de066c96542ab0f1c0219ae1e0908e3bcfc1d5812b60726c3a517"
TOKENS = "c04160b59c4958cccf5945ba80199e9ffe179d8081968e4bce5163271be7a5fc"


@lru_cache(maxsize=1)
def questions():
    qs = w.build(
        seed=SEED, exclude=(*w.questions(), *previous.questions()), prefix="quartet"
    )
    if digest(qs) != CASES:
        raise ValueError("Changed fourth test")
    return qs


def requests():
    return r.live.pr.prompts(questions(), [])


def verified(ids):
    prompts = requests()
    if digest((prompts, ids)) != TOKENS:
        raise ValueError("Changed fourth test inputs")
    return {
        b: dict(zip(prompts, ids[tag], strict=True))
        for b, tag in ((s.SHORT, "direct"), (s.LONG, "deliberating"))
    }


def marker(k, budget):
    if k not in FILES or budget not in (s.SHORT, s.LONG):
        raise ValueError("Unknown fourth test")
    return ROOT / str(budget) / (k + ".json")


def checked(k, budget):
    return s.checked(k, budget, sys.modules[__name__])


def prepare():
    from campaign import Work

    return Work(
        "rule-quartet-inputs",
        INPUTS,
        ("./torch-run", "rule_quartet.py", "inputs"),
        (c.DONE,),
    )


def job(k, budget):
    from campaign import Work

    parent = s.job(k if k == "teacher" else r.BASE, budget)
    deps = [INPUTS, c.DONE]
    if k != "teacher":
        deps.append(s.direct.marker(k))
        if budget == s.LONG:
            deps.extend([marker(k, s.SHORT), marker("teacher", s.LONG)])
    cmd = (*parent.command[:-3], "rule_quartet.py", k, str(budget))
    return Work(f"rule-quartet-{budget}-{k}", marker(k, budget), cmd, tuple(deps))


def report():
    if not c.DONE.exists():
        return []
    from rule_structure_report import interval
    from signed_transfer import answers

    cfg, files = c.verified()
    lines = [
        "### Can a single up projection recover the clue contrast?",
        "",
        f"The [single-prompt edit](ACTIVATIONS.md#can-one-pass-recover-the-signal-shared-by-opposite-changes) changes only 24 rows of the signed file. Each deployment has {cfg['parameters']:,} parameters and {cfg['bytes']:,} bytes. Changes and errors are root mean squares on training inputs. Each file has its own target. After first measures the change at the first correct name token. Anchors measures the change on the 216 protected positions.",
        "",
        "| File | Weight change | Before | Fitted | Packed | After first | Anchors |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[
            row(r.MODELS[k], *(f"{v:.5g}" for v in files[k]["metrics"]))
            for k in c.FILES
        ],
        "",
    ]
    results, comparisons = [], []
    for budget in (s.SHORT, s.LONG):
        if not marker(c.PARENT, budget).exists():
            continue
        teacher = None
        if marker("teacher", budget).exists():
            teacher = answers(questions(), checked("teacher", budget)[0]["rows"])
        ref = answers(questions(), checked(c.PARENT, budget)[0]["rows"])
        outcomes = {}
        for k in FILES:
            if not marker(k, budget).exists():
                continue
            doc = checked(k, budget)[0]
            rows = doc["rows"]
            current = answers(questions(), rows)
            outcomes[k] = current
            delta = [
                sum((i in current) - (i in ref) for i in range(j, j + 6))
                for j in range(0, 72, 6)
            ]

            def invalid(x, q):
                return not x["done"] or x["pred"].strip().casefold() not in {
                    n.casefold() for n in s.f.names.roles(q.prompt)
                }

            invalids = sum(
                invalid(x, q) for x, q in zip(rows, questions(), strict=True)
            )
            retained = (
                ["–"] * 4
                if teacher is None
                else [
                    len(current & teacher),
                    len(teacher - current),
                    len((current - ref) & teacher),
                    len((ref - current) & teacher),
                ]
            )
            elapsed = (
                doc["seconds"] if budget == s.SHORT else sum(t[0] for t in doc["calls"])
            )
            results.append(
                row(
                    budget,
                    r.MODELS[k],
                    sum(x["correct"] for x in rows),
                    invalids,
                    len(current),
                    len(current - ref),
                    len(ref - current),
                    interval(delta),
                    *retained,
                    f"{elapsed:.1f}",
                    f"{sum(doc['buffers'].values()):,.1f}" if k != "teacher" else "–",
                )
            )
        if c.CENTER in outcomes:
            target = outcomes[c.CENTER]
            for k in (c.m.DOUBLE, c.COMMON, c.SELF, c.OPEN):
                if k in outcomes:
                    original = outcomes[k]
                    diff = [
                        sum((i in target) - (i in original) for i in range(j, j + 6))
                        for j in range(0, 72, 6)
                    ]
                    comparisons.append(
                        row(
                            budget,
                            r.MODELS[k],
                            len(target & original),
                            len(target - original),
                            len(original - target),
                            interval(diff),
                        )
                    )
    if results:
        lines.extend(
            [
                "The new 144 questions use twelve groups of names. Invalid includes timeouts and replies outside the four names. The first gains and losses compare with the signed file on all 72 pairs. Intervals resample the twelve families. Teacher comparisons use exactly the same token budget and the last two changes use only pairs solved by the teacher. Time excludes loading. Memory covers server buffers.",
                "",
                "| Tokens | File | Right | Invalid | Pairs | Gain | Loss | 95% interval | Teacher kept | Teacher missed | Teacher gain | Teacher loss | Seconds | MiB |",
                "|---:|---|" + "---:|" * 12,
                *results,
                "",
            ]
        )
    if comparisons:
        lines.extend(
            [
                "The paired contrast competes with each matched control on the same 72 pairs. The intervals describe the net gain over each file.",
                "",
                "| Budget | Reference | Shared | Gained | Lost | Net 95% interval |",
                "|---:|---|---:|---:|---:|---:|",
                *comparisons,
                "",
            ]
        )
    return lines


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
