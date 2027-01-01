"""Attribute changes to the four disjoint position ranges at block 22."""

from collections import defaultdict
from math import comb, isclose
from statistics import fmean

import dense_scale_shelter_report as previous
import dense_scale_source_trial as s
from dense_channel_report import table
from followups import row

TITLE = "**Where does the edit change the source choice?**"
f = s.f
MASKS = {
    0: "original",
    1: "system",
    2: "question",
    4: "closing",
    7: "earlier",
    8: "last",
    15: "all",
}
SOURCE = dict(zip(("facts", "web"), s.SOURCES, strict=True))


def milestones():
    for mode in s.MODES:
        for m in s.PAIRS:
            yield s.marker(mode, m)


def contributions(margins):
    if len(margins) != 16:
        raise ValueError("Expected a complete factorial exchange")
    values = []
    for bit in (1, 2, 4, 8):
        value = sum(
            (margins[mask | bit] - margins[mask]) / (4 * comb(3, mask.bit_count()))
            for mask in range(16)
            if not mask & bit
        )
        values.append(value)
    if not isclose(sum(values), margins[15] - margins[0], abs_tol=1e-8):
        raise ValueError("Incomplete attribution")
    return values


def classify(row, arithmetic):
    return [
        ((1 if margin > 0 else -1) if margin else None)
        if arithmetic
        else (winner if winner in s.SOURCES else None)
        for margin, winner in row
    ]


def flips(rows, arithmetic=False):
    n = earlier = last = 0
    for scores in rows:
        labels = classify(scores, arithmetic)
        if None in (labels[0], labels[15]) or labels[0] == labels[15]:
            continue
        n += 1
        earlier += labels[7] == labels[15]
        last += labels[8] == labels[15]
    if earlier == last:
        status = "inconclusive"
    else:
        status = "supports" if (last > earlier) == arithmetic else "opposes"
    return n, earlier, last, status


def overview(panel, m, rows, arithmetic=False):
    impact = [contributions([x[0] for x in a]) for a in rows]
    means = [f"{fmean(map(abs, x)):.5f}" for x in zip(*impact, strict=True)]
    return row(panel, s.PAIRS[m], m, len(rows), *means, *flips(rows, arithmetic))


def opening(m, rows):
    yes, no = [s.states.WORDS[k][0] for k in (s.states.YES, s.states.NO)]
    for k, name in MASKS.items():
        winners = [q[k][1] for q in rows]
        counts = [winners.count(symbol) for symbol in (*s.SOURCES, yes, no)]
        yield row(s.PAIRS[m], m, name, *counts, len(rows) - sum(counts))


def matched(m, rows):
    if len(rows) != 72:
        raise ValueError("Expected 24 matched triplets")
    for k, name in MASKS.items():
        wins = []
        a = []
        b = []
        for i in range(0, 72, 3):
            (base, r), (month, t), (card, u) = [q[k] for q in rows[i : i + 3]]
            a.append(base - card)
            b.append(base - month)
            wins.append((r, t, u) == (s.SOURCES[0], s.SOURCES[0], s.SOURCES[1]))
        both = sum(x and y for x, y in zip(wins[::2], wins[1::2], strict=True))
        yield row(
            s.PAIRS[m],
            m,
            name,
            f"{fmean(a):.4f}",
            f"{fmean(b):.4f}",
            f"{fmean(a) - fmean(b):.4f}",
            sum(wins),
            both,
        )


def served(exp, m):
    panel = exp.experiment().panel(exp.TOOLS)
    stage = panel.stage().t
    hits, doc = stage.tool_checked(m)
    reasons = previous.mm.entry.tools.route.stages(panel.marker(m, exp.TOOLS), hits)
    first = {}
    for name, label, bench in (
        ("Search A", "first", s.g.t.task),
        ("Search B", "second", s.g),
    ):
        for q, rec in zip(bench.panel(), doc["data"][label]["rows"], strict=True):
            if q["uid"] != rec["uid"]:
                raise ValueError("Different question order")
            if q["need"] == "read":
                continue
            key = name, (q["name"], q["condition"], q["above"])
            first[key] = SOURCE.get(rec["actions"][0][0])
    if first.keys() != reasons.keys() or first.keys() != {x[0] for x in s.searches()}:
        raise ValueError("Different search cases")
    return first, reasons


def audit(m, rows):
    exp = previous.tools.t if m == f.GUIDE else previous.t
    if not exp.experiment().panel(exp.TOOLS).marker(exp.c.RESET, exp.TOOLS).is_file():
        return []
    (a, ra), (b, rb) = [served(exp, k) for k in (s.PAIRS[m], m)]
    goal = previous.mm.entry.dense_report.teacher()[1]["search"]
    changes = defaultdict(list)
    checks = []
    for (key, _, _), record in zip(s.searches(), rows, strict=True):
        x, y = a[key], b[key]
        if None in (x, y):
            continue
        left, right = record[0][1] == x, record[-1][1] == y
        checks.append((left, right))
        if x == y:
            continue
        change = "other"
        if key in goal and ra[key] == "success" and rb[key] == "source":
            change = "lost"
        elif key in goal and rb[key] == "success" and ra[key] == "source":
            change = "gained"
        changes["all"].append((left and right, record))
        changes[change].append((left and right, record))
    result = []
    for label in ("all", "lost", "gained", "other"):
        data = changes[label]
        kept = [record for agree, record in data if agree]
        counts = flips(kept)
        if counts[0] != len(kept):
            raise ValueError("Different unrestricted winners")
        result.append(row(s.PAIRS[m], m, label, len(data), *counts[:3]))
    return [
        f"Among {len(checks)} requests where both serving runs called a source first, the single-prompt replay disagreed with {s.PAIRS[m]} on {sum(not a for a, _ in checks)} and with {m} on {sum(not b for _, b in checks)}. The table restricts attribution to first calls that switched between sources and agreed at both endpoints. Lost and Gained require a teacher success and a source error for the failing file.",
        "",
        *table("From/To/Outcome/Served switches/Reproduced/Earlier/Last", result, 3),
    ]


def report():
    effects, triplets, comparisons, performance = [], [], [], []
    starts = []
    for mode in s.MODES:
        last = None
        for m in s.PAIRS:
            if not s.marker(mode, m).is_file():
                continue
            data = s.checked(mode, m)
            if last is not None and last != [x[0] for x in data]:
                raise ValueError("Guide endpoints changed between independent swaps")
            last = [x[15] for x in data]
            if mode == s.MATCHED:
                triplets.extend(matched(m, data))
                starts.extend(opening(m, data))
                effects.append(overview("Held", m, data))
                continue
            panels = defaultdict(list)
            if mode == s.SEARCH:
                labels = [(key[0], SOURCE[truth]) for key, truth, _ in s.searches()]
                comparisons.extend(audit(m, data))
            else:
                labels = [
                    (name, 1 if positive else -1)
                    for name, _, positive, _ in s.arithmetic()
                ]
            for (name, gold), scores in zip(labels, data, strict=True):
                panels[name].append((gold, scores))
            for name, items in panels.items():
                arithmetic = mode == s.ARITH
                effects.append(
                    overview(name, m, [scores for _, scores in items], arithmetic)
                )
                right = [
                    sum(
                        classify(scores, arithmetic)[k] == gold
                        for gold, scores in items
                    )
                    for k in MASKS
                ]
                performance.append(row(name, s.PAIRS[m], m, len(items), *right))
    if not effects:
        return []
    lines = [
        TITLE
        + " [Protocol](ACTIVATIONS.md#which-positions-change-the-first-choice-of-source). Swap disjoint ranges after layer 22 on the same prompt. System ends at the opening user delimiter. Question covers the user text. Closing includes work when present and stops before the last token. Earlier combines these three. A self swap, both full exchanges and restoration reproduced the entire vector of logits exactly. Sampled duplicates also repeated.",
        "",
        "The four middle columns are mean absolute contributions to the change in logit difference, averaging incremental changes over every replacement order for each prompt. Changes counts switches between the two source tokens as unrestricted winners, or between the two arithmetic symbols by preference. Earlier and Last count switches reproduced by each intervention alone. They may overlap. The prediction favors Earlier for search and Last for arithmetic. Held is an additional diagnostic.",
        "",
        *table(
            "Panel/From/To/Count/System/Question/Closing/Final/Changes/Earlier/Last/Prediction",
            effects,
            3,
        ),
    ]
    if triplets:
        lines.extend(
            [
                "On held evidence histories, Name measures the increase in WEB over FACT preference when the catalog card becomes relevant. Month measures the same increase for an observation that leaves the card missing. Contrast subtracts Month from Name. Triplets counts all three opening tokens correct out of 24. Subjects requires success on both questions for each of 12 subjects.",
                "",
                *table(
                    "From/To/Swap/Name/Month/Contrast/Triplets/Subjects", triplets, 3
                ),
            ]
        )
        lines.extend(
            [
                "Unrestricted first-token counts for these 72 prompts. All require a lookup. YES and NO indicate a premature decision. FACT and WEB here denote only the first token of each command.",
                "",
                *table("From/To/Swap/FACT/WEB/YES/NO/Other", starts, 3),
            ]
        )
    if performance:
        lines.extend(
            [
                "Correct first token on search prompts or correct arithmetic preference on fixed work. A correct opening token does not establish a completed search or an independent answer.",
                "",
                *table(
                    "Panel/From/To/Count/Original/System/Question/Closing/Earlier/Last/All",
                    performance,
                    3,
                ),
            ]
        )
    return lines + comparisons
