"""Compare instruction and clue refits by family, assignment and instruction."""

import rule_factor as f
from followups import row
from rule_product_report import statistics


def answers(qs, rows):
    values = []
    for q, v in zip(qs, rows, strict=True):
        if q.uid != v["uid"] or type(v["correct"]) is not bool:
            raise ValueError("Unpaired answers")
        if q.domain == "logic":
            values.append(v["correct"])
    if len(values) != 1152:
        raise ValueError("Incomplete assignments")
    return values


def changes(base, trial):
    def sides(first, second):
        n = 0
        for a, b in zip(first, second, strict=True):
            n += int(a and not b)
        return n

    def complete(v):
        return [
            sum(all(v[j : j + 4]) for j in range(i, len(v), 48))
            for i in range(0, 48, 4)
        ]

    if len(base) != 1152 or len(trial) != len(base):
        raise ValueError("Missing families")
    a, b = complete(base), complete(trial)
    values = []
    for side in range(2):
        u, v = base[side::2], trial[side::2]
        values.extend([sum(v), sides(v, u), sides(u, v)])
    return [
        *values,
        sum(x and y for x, y in zip(trial[::2], trial[1::2], strict=True)),
        sum(b),
        sum(y > x for x, y in zip(a, b, strict=True)),
        sum(y < x for x, y in zip(a, b, strict=True)),
    ]


def components(old, instruction, clues, combined, size):
    """Partition changes reproducible by either, one or neither single refit."""
    if size not in (1, 2, 4) or not old or len(old) % 4:
        raise ValueError("Incomplete groups")
    counts = [[0] * 4 for _ in range(2)]
    trials = (old, instruction, clues, combined)
    if any(len(v) != len(old) or any(type(a) != bool for a in v) for v in trials):
        raise ValueError("Misaligned outcomes")
    for i in range(0, len(old), size):
        before, gate, names, after = (all(v[i : i + size]) for v in trials)
        if before != after:
            index = (gate == after) + 2 * (names == after)
            counts[int(not after)][index] += 1
    return counts


def component_table(answers):
    keys = (f.g.ONE, f.GATE, f.CLUE, f.BOTH)
    if not all(k in answers for k in keys):
        return []
    rows = []
    for size, kind in ((1, "Answers"), (2, "Pairs"), (4, "Sets")):
        groups = components(*(answers[k] for k in keys), size)
        for label, counts in zip(("Gained", "Lost"), groups, strict=True):
            rows.append(row(kind, label, sum(counts), *counts))
    return [
        "For each change in correctness between Gate for one and the combined refit, check whether either single refit produces the same change on that item. Combination only means neither single refit does. Either means both single refits do independently. These counts describe the four tested files and include losses.",
        "",
        "| Unit | Change | Total | Combination only | Instruction alone | Clues alone | Either |",
        "|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    if not f.DONE.exists():
        return []
    cfg, data, prior = f.verified()
    panels = []
    for split in f.s.SPLITS:
        values = {
            f.g.ONE: prior["measurements"][split][f.g.ONE],
            **{k: data["measurements"][k][split] for k in f.FILES},
        }
        for k, v in values.items():
            stats = statistics(v)
            panels.append(
                row(
                    split.capitalize(),
                    f.r.PHYSICAL[k],
                    sum(x > 0 for x in v[::2]),
                    sum(x > 0 for x in v[1::2]),
                    stats["complete"],
                    stats["shortcut"],
                )
            )
    lines = [
        "### Can balanced names separate the instruction from the clues?",
        "",
        f"The [four refits](ACTIVATIONS.md#can-teaching-every-name-assignment-repair-the-programmed-logic-gate) use 24 assignments on each of 36 previously verified instruction pairs. Each export has {cfg['parameters']:,} parameters and {cfg['bytes']:,} bytes. We checked that the reloaded files share the intended gate rows, clue rows and output columns. The diagnostics measure preference between two candidates at the first distinguishing token. Whole requires all four preferences. Shortcut means preferring the three-statement winner on every variant.",
        "",
        "| Panel | File | One /24 | Three /24 | Whole /12 | Shortcut /12 |",
        "|---|---|---:|---:|---:|---:|",
        *panels,
        "",
    ]
    if not f.names.marker(f.g.ONE).exists():
        return lines
    qs = f.names.questions()
    base = answers(qs, f.names.checked(f.g.ONE)["rows"])
    scores = []
    outcomes = {}
    for k in (f.r.BASE, f.g.ONE, *f.FILES):
        if f.names.marker(k).exists():
            trial = answers(qs, f.names.checked(k)["rows"])
            outcomes[k] = trial
            scores.append(row(f.r.MODELS[k], *changes(base, trial)))
    lines += [
        "Free generation uses 24 tokens and no candidate restriction. Gains and losses compare the same questions with Gate for one. Pairs require both instructions. Sets also require both clue polarities. Up and Down count the twelve underlying families with more or fewer complete sets across the 24 assignments. The assignments reuse each problem and the earlier results motivated this test.",
        "",
        "| File | One /576 | Gain | Loss | Three /576 | Gain | Loss | Pairs /576 | Sets /288 | Up | Down |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *scores,
        "",
        *component_table(outcomes),
    ]
    return lines
