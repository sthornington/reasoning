"""Account for extra work and complete families when a single token changes."""

from collections import defaultdict

import dense_opening_trial as trial
import dense_partial_report as r
from followups import row

m, t = trial.m, trial.t
TITLE = "### Can Self start the same way without a second model?"


def tally(cases, teacher, replies, base):
    if any(len(v) != 128 for v in (cases, teacher, replies, base)):
        raise ValueError("Expected held deductions")
    correct = set()
    complete = defaultdict(list)
    solved = set()
    totals = []
    for j, (q, reply, ok, original) in enumerate(
        zip(cases, replies, teacher, base, strict=True)
    ):
        text, _, done, _ = reply
        hit = done and text.casefold() == q.answer.casefold()
        if hit:
            correct.add(j)
        if ok and original[2] and original[0].casefold() == q.answer.casefold():
            solved.add(j)
        complete[q.split, q.group].append(hit)
    six = pairs = 0
    for (split, _), flags in complete.items():
        if len(flags) != (2 if split == "negation" else 6):
            raise ValueError("Incomplete group")
        if all(flags):
            if split == "negation":
                pairs += 1
            else:
                six += 1
    for split in ["all", *(x for x in t.gen.SPLITS if x != "fit")]:
        subset = {i for i, q in enumerate(cases) if split == "all" or q.split == split}
        good = {i for i in subset if teacher[i]}
        totals.append(
            (
                split,
                [len(correct & subset), len(good), *r.changes(good, solved, correct)],
            )
        )
    return totals, [
        six,
        pairs,
        sum(z[3] == "limit" for z in replies),
        sum(z[1] for z in replies),
    ]


def intersection(cases, teacher, left, right):
    both = first = second = neither = 0
    for q, ok, x, y in zip(cases, teacher, left, right, strict=True):
        if not ok:
            continue
        a, b = (r[2] and r[0].casefold() == q.answer.casefold() for r in (x, y))
        both += int(a and b)
        first += int(a and not b)
        second += int(b and not a)
        neither += int(not a and not b)
    return [both, first, second, neither]


def report():
    if not m.fork.DONE.exists():
        return []
    panel = t.study()
    cases = panel[0][t.N :]
    teacher = t.teacher(panel)[t.N :]
    data = m.fork.checked()
    if any(record[:2] != [0, 1] for record in data):
        raise ValueError("First position condition changed")
    decisions = {}
    for j, name in enumerate(m.fork.ARMS):
        for k, condition in enumerate(m.fork.ACTIONS):
            decisions[name + " " + condition] = [item[3][j][k] for item in data]
    reference = decisions["self original"]
    exchange = decisions["self exchange"]
    cost = []
    lines = [
        TITLE,
        "",
        "All 128 held questions diverged at the first work token. The exchange used Dual to choose that token for Self or vice versa. The third-token intervention used a similarly likely alternative under the receiving model. Both require two files. The [constant opening test](ACTIVATIONS.md#can-one-fixed-opening-recover-the-benefit-of-the-exchange) only loads Self during evaluation.",
        "",
    ]
    if m.DONE.exists():
        d = m.checked()
        lines.extend(
            [
                f"Dual produced {d['unique'][0]} distinct openings on 96 fitting prompts. The most common received {d['votes'][0]} votes. Excluding it, the control received {d['votes'][1]} votes. Among 128 other prompts, Dual produced {d['unique'][1]} distinct openings. The fixed choices matched {d['held'][0]} and {d['held'][1]} respectively. Choices cost one of the 768 tokens.",
                "",
            ]
        )
    for arm in (m.RESET, m.FULL, m.OTHER):
        if not trial.marker(arm).exists():
            continue
        cfg, hits, orders = trial.checked(arm, panel)
        first, second = trial.p.ORDERS
        diff = sum(map(bool, orders[second]["divergence"]))
        replies = trial.sequence(orders[first])[t.N :]
        if any(
            h != (record[2] and record[0].casefold() == q.answer.casefold())
            for h, record, q in zip(hits[t.N :], replies, cases, strict=True)
        ):
            raise ValueError("Inconsistent orders")
        decisions[arm] = replies
        for order in (first, second):
            cost.append(
                row(
                    arm,
                    order,
                    diff,
                    f"{cfg['bytes']:,}",
                    *r.parallel.cost(orders[order]),
                )
            )
    scores = []
    usage = []
    for name, replies in decisions.items():
        original = decisions["dual original"] if name.startswith("dual ") else reference
        values, extra = tally(cases, teacher, replies, original)
        scores.extend(row(name, split, *values) for split, values in values)
        identical = sum(a == b for a, b in zip(replies, exchange, strict=True))
        usage.append(row(name, *extra[:3], f"{extra[3]:,}", identical))
    lines.extend(
        [
            "Below, six means complete six-question groups and pairs means complete negation pairs. Limit counts work fields closed by the controller at its cap. Matches require identical final text, length, completion and stopping state to Self with the exchanged token. They do not establish equality of intermediate work.",
            "",
            "| Run | Six /16 | Pairs /16 | Limit /128 | Tokens | Matches /128 |",
            "|---|---:|---:|---:|---:|---:|",
            *usage,
            "",
            "Gains and losses count teacher successes compared with the receiving student's original answers. Reset, common and alternate use Self as their reference. These questions have already been studied.",
            "",
            "| Run | Split | Correct | Teacher | Kept | Missing | Gained | Lost |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *scores,
            "",
        ]
    )
    if m.FULL in decisions and m.OTHER in decisions:
        comparison = []
        for split in ["all", *(k for k in t.gen.SPLITS if k != "fit")]:
            target = [
                ok and (split == "all" or q.split == split)
                for q, ok in zip(cases, teacher, strict=True)
            ]
            comparison.append(
                row(
                    split,
                    *intersection(cases, target, decisions[m.FULL], decisions[m.OTHER]),
                )
            )
        lines.extend(
            [
                "The two fixed choices divide the teacher successes as follows. Choosing the correct response after looking at the answer key cannot be counted as a student success.",
                "",
                "| Split | Both | Common only | Alternate only | Neither |",
                "|---|---:|---:|---:|---:|",
                *comparison,
                "",
            ]
        )
    if cost:
        lines.extend(
            [
                "Both orders include the 96 fitting prompts in resource measurements and path checks. The 3,245,718,528 parameters include Self's adapter. The controller also requires one token index. Reset uses no override.",
                "",
                "| Run | Order | Changed paths | Bytes | Buffers MiB | Seconds | Tokens |",
                "|---|---|---:|---:|---:|---:|---:|",
                *cost,
                "",
            ]
        )
    return lines
