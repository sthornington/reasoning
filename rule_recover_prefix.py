"""Measure how many withdrawals the exported adapter can combine before a digit fails."""

import sys
from collections import Counter

import rule_recover_steps as steps
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

ARMS = ("spread", "random", "open-spread")
MODES = ("list", "single", "chain")
LIMIT = 8


def marker(name):
    if name not in ARMS:
        raise ValueError("Unknown probe")
    return steps.ROOT / ("prefix-" + name + ".json")


def jobs():
    from campaign import Work

    for name in ARMS:
        yield Work(
            "rule-recover-prefix-" + name,
            marker(name),
            (
                *steps.trial.t.job(steps.BASE, "fresh").command[:-3],
                "rule_recover_prefix.py",
                name,
            ),
            (steps.marker(name),),
        )


def variants(expressions, product, prior):
    start, body = expressions["withdraw"][:-1].split(". ")
    n, *costs = map(int, body.split("-"))
    if len(costs) != 4 or n != product or n - sum(costs) != prior:
        raise ValueError("Unexpected arithmetic depth")
    chain = start + ". "
    original = str(n)
    for value in costs:
        original += "-" + str(value)
        latest = f"{n}-{value}="
        n -= value
        yield (
            (start + ". " + original + "=", start + ". " + latest, chain + latest),
            str(n),
        )
        chain += latest + str(n) + ". "


def panel():
    return [
        (uid, i, mode, prompt + steps.tokens(work), target)
        for uid, prompt, expr, _, _, product, prior in steps.panel()
        for i, (probes, target) in enumerate(variants(expr, product, prior), 1)
        for mode, work in zip(MODES, probes, strict=True)
    ]


def label(tokens, target):
    digits = []
    for token in tokens:
        if not 1048 <= token < 1058:
            break
        digits.append(token)
    if not digits or len(digits) == len(tokens):
        return "invalid"
    return "correct" if digits == steps.tokens(target) else "wrong"


def config(name):
    return {
        "original": steps.config(name),
        "version": 1,
        "limit": LIMIT,
        "panel": digest(panel()),
    }


def score(rows, cases):
    out = Counter()
    for (uid, i, mode, value), case in zip(rows, cases, strict=True):
        if (uid, i, mode) != case[:3] or value not in ("invalid", "correct", "wrong"):
            raise ValueError("Unmatched probe")
        out[mode, i, value] += 1
    return out


def checked(name):
    doc = read(marker(name))
    if doc["config"] != config(name) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Prefix inputs changed")
    return score(doc["data"], panel())


def run(name):
    cfg = config(name)
    cases = panel()
    rows = []
    with steps.server(
        steps.m.large.path(steps.BASE),
        steps.fit.path(steps.BASE, name),
        marker(name).with_suffix(".log"),
        cfg["original"],
    ) as engine:
        n = steps.live.BATCH
        for i in range(0, len(cases), n):
            group = cases[i : i + n]
            for case, r in zip(
                group,
                engine.complete([a[3] for a in group], LIMIT, cache_prompt=False),
                strict=True,
            ):
                engine.decode(r, LIMIT)
                rows.append([*case[:3], label(r["tokens"], case[4])])
    expected = score(rows, cases)
    if cfg != config(name):
        raise ValueError("Changed probes")
    write(marker(name), {"config": cfg, "data": rows, "digest": digest(rows)})
    if checked(name) != expected:
        raise ValueError("Replay mismatch")
    for mode in MODES:
        print(
            mode,
            [
                (expected[mode, i, "correct"], expected[mode, i, "invalid"])
                for i in range(1, 5)
            ],
        )


def report():
    rows = []
    for name in ARMS:
        if not marker(name).exists():
            continue
        result = checked(name)
        for mode in MODES:
            rows.append(
                row(
                    name,
                    mode,
                    *(
                        result[mode, i, k]
                        for k in ("correct", "invalid")
                        for i in range(1, 5)
                    ),
                )
            )
    if not rows:
        return []
    return [
        "### How far can the repair carry the running balance?",
        "",
        "Each column checks the next number after one of four withdrawals. List presents all withdrawals up to that point. Single gives the true previous balance and one subtraction. Chain adds the earlier worked calculations. [The probes](ACTIVATIONS.md#how-many-withdrawals-can-the-model-combine) share the same opening calculation. Invalid means no leading integer terminated within eight tokens. Each column counts sixteen questions covering eight different histories. The two questions in a pair differ only in a later withdrawal.",
        "",
        "| File | Format | Step 1 | Step 2 | Step 3 | Step 4 | Invalid 1 | Invalid 2 | Invalid 3 | Invalid 4 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    run(sys.argv[1])
