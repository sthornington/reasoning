"""Summarize matched post-work causal swaps and verify the native reference."""

import math
from array import array
from statistics import mean

import rule_boundary as r
from followups import row
from width_study import read

PAIRS = r.test.t.e.pairs


def activations(panel):
    features = {arm: ([], [], []) for arm in ("empty", "after")}
    with r.states(panel).open("rb") as stream:
        for _ in range(144 // r.BATCH):
            for fields in features.values():
                for values, width in zip(fields, (3072, 24, 24), strict=True):
                    block = array("f")
                    block.fromfile(stream, width * r.BATCH)
                    if not all(map(math.isfinite, block)):
                        raise ValueError("Nonfinite layer input")
                    values.extend(
                        block[i : i + width] for i in range(0, len(block), width)
                    )
        if stream.read(1):
            raise ValueError("Unexpected feature data")
    return features


def signed(gate):
    if len(gate) != 24:
        raise ValueError("Unknown signed channels")
    return (sum(gate[:12]) - sum(gate[12:])) / 24


def signals(rows, ids):
    _, gates, clues = rows
    if len(gates) != len(ids) or len(clues) != len(ids) or not ids or len(ids) % 2:
        raise ValueError("Incomplete reversal")
    z = [signed(g) for g in gates]
    one, three = z[::2], z[1::2]
    gap = [a - b for a, b in zip(one, three, strict=True)]
    offset = [(a + b) * 0.5 for a, b in zip(one, three, strict=True)]
    correct = []
    for j, (v, choices) in enumerate(zip(clues, ids, strict=True)):
        if (
            len(v) != 24
            or choices[:2] != ids[j ^ 1][:2][::-1]
            or len(set(choices)) != 4
        ):
            raise ValueError("Inconsistent clue labels")
        a, b = choices[:2]
        correct.append((v[a] + v[a + 12] - v[b] - v[b + 12]) * (-1 if j % 2 else 1) > 0)
    return [
        mean(one),
        mean(three),
        mean(gap),
        mean(abs(v) for v in offset),
        sum(x > 0 for x in gap),
        sum(a > 0 > b for a, b in zip(one, three, strict=True)),
        sum(a and b for a, b in zip(correct[::2], correct[1::2], strict=True)),
    ]


def comparison(group, teacher, base):
    solved = PAIRS(group["scores"])
    first = {
        i // 2
        for i in range(0, len(group["starts"]), 2)
        if all(group["starts"][i : i + 2])
    }
    return [
        sum(group["starts"]),
        group["scores"].count("correct"),
        len(first),
        len(solved),
        len(first - solved),
        len(solved - first),
        len(solved - base),
        len(base - solved),
        len(teacher),
        len(solved & teacher),
        len(teacher - solved),
        len((solved - base) & teacher),
        len((base - solved) & teacher),
    ]


def replay(panel, data):
    file = r.trial.marker("project", panel) if panel == "Fifth" else None
    if file is None or not file.exists():
        return None
    other = r.trial.checked("project", panel)
    previous = other["modes"]["00"]
    current = data["results"]["after"]

    def differences(a, b):
        return sum(x != y for x, y in zip(a, b, strict=True))

    return [
        differences(data["work"], other["work"]),
        *(differences(current[k], previous[k]) for k in ("scores", "lengths")),
    ]


@r.trial.mix.source_snapshot()
def report():
    rows, stats, times = [], [], []
    check = None
    for panel, bench in r.PANELS.items():
        if not r.marker(panel).exists():
            continue
        data = r.checked(panel)
        teacher = set(read(r.marker(panel))["config"]["teacher"])
        groups = data["results"]
        base = PAIRS(groups["after"]["scores"])
        ids = r.b.m.identities(bench.questions())
        for label, v in activations(panel).items():
            a = signals(v, ids)
            stats.append(row(panel, label, *(f"{x:.3f}" for x in a[:4]), *a[4:]))
        for kind in r.ARMS:
            rows.append(row(panel, kind, *comparison(groups[kind], teacher, base)))
        times.append(
            row(
                panel,
                sum(x[0] == "limit" for x in data["work"]),
                f"{data['seconds']:.2f}",
                f"{sum(data['buffers'].values()):,.2f}",
            )
        )
        if panel == "Fifth":
            check = replay(panel, data)
    if not rows:
        return []
    return [
        "### Can an earlier activation restore the decision after calculation?",
        "",
        "The [boundary test](ACTIVATIONS.md#what-changes-between-reading-the-question-and-giving-the-answer) uses the projected 2.39B file. Empty skips the work while keeping the long instruction. After lets the model use its work allowance. Gate, up and both replace the corresponding 24 responses for the first answer token using the empty condition on the same question. Flip uses the opposite rule with identical clues. Nearby substitutes both projections on 24 neighboring channels. Self replacement and rollback recovered the original answer tokens exactly in every reported batch. Swaps require a second input and earn no deployment credit.",
        "",
        "The first two columns of measurements average the signed gate response under each rule. Gap is the first minus the second. Offset is the mean absolute midpoint. Ordered counts pairs where the first gate exceeds the second. Signs requires positive and negative values respectively. Clues checks that the up projection prefers the one-true name over the three-true name on both questions. Each panel contains 72 pairs.",
        "",
        "| Panel | Stage | One | Three | Gap | Offset | Ordered | Signs | Clues |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *stats,
        "",
        "First counts full-vocabulary decisions that select the initial token of the correct name. Exact requires the complete reply. First only and Exact only count pairs meeting just one criterion. Gains and losses compare with After on the same problems. The final two columns restrict changes to the 120B teacher’s successes at 768 tokens.",
        "",
        "| Panel | Source | First /144 | Exact /144 | First pairs | Exact pairs | First only | Exact only | Gained | Lost | Teacher | Kept | Missed | Teacher gains | Teacher losses |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Time includes loading and all diagnostic passes. The work cap is 741 tokens with room reserved for the reply.",
        "",
        "| Panel | At cap /144 | Seconds | GPU buffers MiB |",
        "|---|---:|---:|---:|",
        *times,
        "",
        *(
            []
            if check is None
            else [
                f"Compared with the uninstrumented fifth-panel run, {check[0]} work records differed, {check[1]} answer classifications differed and {check[2]} answer lengths differed out of 144.",
                "",
            ]
        ),
    ]
