"""Aggregate response projections, prompt sensitivity and teacher overlap."""

import random
from statistics import mean

import choice_response as x
import rule_report as rr
from followups import row

c, b = x.c, x.b
DISPLAY = ("Separate", "Common", "Record first", "Puzzle first", "Both orders")


def contrasts(scores):
    if len(scores) != 384:
        raise ValueError("Incomplete panel")
    blocks = [scores[j : j + 96] for j in range(0, 384, 96)]
    both = [
        [(u + v) / 2 for u, v in zip(left, right, strict=True)]
        for left, right in zip(*blocks[2:], strict=True)
    ]
    for items in [*blocks, both]:
        tools, puzzles = items[::2], items[1::2]
        difference = [a[0] - d[0] for a, d in zip(tools, puzzles, strict=True)]
        yield (
            [mean(v[i] for v in group) for i in range(2) for group in (tools, puzzles)],
            [mean(difference[i : i + 4]) for i in range(0, 48, 4)],
        )


def interval(values):
    if len(values) != 12:
        raise ValueError("Expected twelve groups")
    rng = random.Random(831971)
    trials = sorted(sum(rng.choices(values, k=12)) / 12 for _ in range(10000))
    return f"{trials[249]:+.3f} to {trials[9749]:+.3f}"


def response_rows(data):
    control = list(contrasts(data[b.AVG]))
    for k, name in b.r.BLEND.items():
        for fmt, (scores, diff), (_, base) in zip(
            DISPLAY, contrasts(data[k]), control, strict=True
        ):
            gap = [a - z for a, z in zip(diff, base, strict=True)]
            yield row(
                name,
                fmt,
                *(f"{v:.4f}" for v in scores),
                f"{mean(diff):+.4f}",
                f"{mean(gap):+.4f}",
                interval(gap),
            )


def outcomes(hits):
    cases = c.panel()[0]
    if not hits <= {q.uid for q in cases}:
        raise ValueError("Unrecognized item")
    conditions = []
    for fmt in c.FORMATS:
        domains = []
        for domain in ("card", "reading", "logic", "riddle"):
            domains.append(
                {
                    int(q.uid.split("-")[1])
                    for q in cases
                    if q.uid.startswith(fmt + "-")
                    and q.domain == domain
                    and q.uid in hits
                }
            )
        conditions.append(domains)
    conditions.append([a & d for a, d in zip(*conditions[2:], strict=True)])
    return [
        (groups, (groups[0] | groups[1]) & (groups[2] | groups[3]))
        for groups in conditions
    ]


def results():
    if not c.marker("teacher").exists():
        return []
    data = {}
    costs = []
    for k in c.FILES:
        if not c.marker(k).exists():
            continue
        doc, hits = c.checked(k)
        data[k] = outcomes(hits)
        costs.append(
            row(
                b.r.MODELS[k],
                f"{doc['seconds']:.1f}",
                sum(v["length"] for v in doc["rows"]),
                f"{sum(doc['buffers'].values()):,.1f}" if doc["buffers"] else "–",
            )
        )
    rows = []
    for k, items in data.items():
        for fmt, (domains, pairs), (_, teacher) in zip(
            DISPLAY, items, data["teacher"], strict=True
        ):
            rows.append(
                row(
                    b.r.MODELS[k],
                    fmt,
                    *map(len, domains),
                    len(pairs),
                    len(teacher),
                    len(teacher & pairs),
                    len(teacher - pairs),
                )
            )
    lines = [
        "### Can the deployed file answer either request in the same context?",
        "",
        "Each reply gets 24 tokens. Lookup requires a complete first command with the correct month. Read requires a complete answer with the card and measurement when supplied. Logic and Letters require the exact puzzle answer. These scores use strict spelling and case. No lookup counts as a completed research task here.",
        "",
        "A pair requires both the record response and puzzle answer. Both orders requires the same success with each item shown first. Teacher, Kept and Lost count paired decisions. Only the puzzle families are new. The catalog appeared in previous experiments.",
        "",
        "| File | Display | Lookup /24 | Read /24 | Logic /24 | Letters /24 | Pairs /48 | Teacher | Kept | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if {b.FIT, b.AVG} <= data.keys():
        a, z = (data[k][-1][1] for k in (b.FIT, b.AVG))
        d = [int(i in a) - int(i in z) for i in range(48)]
        net, up, down, lo, hi = rr.family_changes(
            [[sum(d[i : i + 4]) for i in range(0, 48, 4)]]
        )
        lines.extend(
            [
                f"Across both orders the rank-seven fit gained {len(a - z)} complete pairs and lost {len(z - a)} relative to the rank-seven mean. The net change was {net:+d} with a 95% interval of {lo:+d} to {hi:+d} resampling the twelve families. {up} families improved and {down} declined.",
                "",
            ]
        )
    return [
        *lines,
        "Seconds cover batched generation excluding model loading. Buffers are the server allocation on the GB10. The teacher uses a different runtime and tokenizer.",
        "",
        "| File | Seconds | Output tokens | Buffers MiB |",
        "|---|---:|---:|---:|",
        *costs,
        "",
    ]


def report():
    lines = []
    if x.DONE.exists():
        lines.extend(
            [
                "### Does one changed token switch the response of the adapter?",
                "",
                "The [controlled request test](ACTIVATIONS.md#does-the-fitted-adapter-follow-a-task-switch-under-identical-instructions) pairs 48 exhibit questions with 48 new puzzles. Separate uses the original instructions. Common uses one system message for both tasks, still presented alone. We then show both tasks, changing only one token to select which to answer. Both orders averages the two display orders.",
                "",
                "We measure all four layers on the same unedited inputs at the last prompt token. Zero on the projection scale represents the puzzle donor and one represents the command donor. A projection can fall outside this range. Errors are squared distances to the requested update divided by squared donor distance, averaged by example. Gap subtracts Puzzle from Tool. The last two columns compare each gap with the rank-seven mean, resampling all requests for an exhibit and puzzle family together in 10,000 draws. The twelve families limit precision.",
                "",
                "| File | Display | Tool | Puzzle | Tool error | Puzzle error | Gap | Gap vs mean | 95% interval |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *response_rows(x.checked()),
                "",
            ]
        )
    return lines + results()
