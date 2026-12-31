"""Aggregate unseen structural transfers, silent controls and matched reading checks."""

import dense_count_cross_report as previous
import dense_count_selectivity as t
from followups import row
from rule_vote_head import buffers

panel, x, p = t.panel, t.panel.x, t.p
START = "**Can the count edit transfer to unseen clue structures without changing other decisions?**"


def paired(pred, gold, bit):
    if len(pred) != len(gold) or len(pred) != 384 or bit not in (1, 2, 4):
        raise ValueError("Incomplete paired panel")
    indices = [j for j in range(384) if not j & bit]
    if any((gold[j] == gold[j ^ bit]) != (bit != 1) for j in indices):
        raise ValueError("Incorrect partner")
    right = sum(pred[j] == gold[j] and pred[j ^ bit] == gold[j ^ bit] for j in indices)
    changed = sum(pred[j] != pred[j ^ bit] for j in indices)
    return right, changed


def logic(rows, cases):
    choice = list(map(p.winner, rows))
    key = [x.CODES[x.LETTERS.index(q["gold"])] for q, _ in cases]
    if len(rows) != p.N or len(key) != 960:
        raise ValueError("Invalid cohort")
    y = choice[384:768]
    z = key[384:768]
    right = [j == k for j, k in zip(choice[:960], key, strict=True)]
    pair = paired(y, z, 1)[0]
    d, dchange = paired(y, z, 2)
    s, schange = paired(y, z, 4)
    groups = sum(all(right[j : j + 8]) for j in range(384, 768, 8))
    return [
        sum(right[:384]),
        sum(v in x.CODES for v in y),
        sum(right[384:768]),
        pair,
        groups,
        d,
        dchange,
        s,
        schange,
    ], right[768:]


def preferences(rows, cases):
    counts = [0] * 5
    highest = invalid = expected = 0
    for r, (_, truth) in zip(rows[384:768], cases[384:768], strict=True):
        pred = p.winner(r)
        expected += truth.count(max(truth))
        if pred not in x.CODES:
            invalid += 1
            continue
        value = truth[x.CODES.index(pred)]
        counts[value] += 1
        highest += int(value == max(truth))
    if sum(counts) + invalid != 384:
        raise ValueError("Incomplete choices")
    return [*counts, invalid, highest, expected / 4]


def copies(reference, current):
    changes = list(zip(reference, current, strict=True))
    return [
        sum(current),
        sum(a and not b for a, b in changes),
        sum(b and not a for a, b in changes),
    ]


def passed(scores, checks):
    if set(scores) != set(t.ORDER) or set(checks) != set(t.ORDER):
        raise ValueError("Unfinished")
    rich = scores[t.RICH]
    old = scores[t.f.COUNT]
    return (
        all(
            rich[k] > max(s[k] for m, s in scores.items() if m != t.RICH)
            for k in (3, 4)
        )
        and all(rich[k] < old[k] for k in (6, 8))
        and all(checks[t.RICH][k] == 0 for k in (1, 3, 6))
    )


def report():
    if not panel.READY.exists():
        return []
    inputs = panel.checked()
    lines = [
        START
        + " [Fixed interventions and reading checks](ACTIVATIONS.md#can-we-protect-other-tasks-and-generalize-to-unseen-logical-structures). Six held-out structures have no overlap with the eight new fitting structures or the three used in the earlier study, even after reordering the clues or renaming the candidates. The first 384 prompts are fitting examples only for Diverse and Direct. A group of eight crosses a polarity change, an irrelevant candidate and two ways to express the same three early statements.",
        "",
    ]
    scores_table = []
    selected = []
    costs = []
    verdict = []
    gold = x.gain.tab.labels()[1]
    for a in panel.h.PARENTS:
        scores = {}
        checks = {}
        for m in t.ORDER:
            if not t.marker(a, m).is_file():
                continue
            data = t.checked(a, m)
            rows = data["rows"]
            values, copy = logic(rows, panel.cases())
            selected.append(row(a, m, *preferences(rows, panel.cases())))
            if m == t.BASE:
                ref = rows
                old = copy
            changes = copies(old, copy) + previous.guards(ref, rows, gold)
            scores[m] = values
            checks[m] = changes
            scores_table.append(row(a, m, *values))
            cfg = t.config(a, m)
            usage = sum(
                buffers(
                    t.marker(a, m).with_suffix(".log").read_text(errors="replace")
                ).values()
            )
            costs.append(
                row(
                    a,
                    m,
                    *changes,
                    cfg["parameters"],
                    cfg["bytes"],
                    f"{usage:,.2f}",
                    f"{data['seconds']:.2f}",
                )
            )
        if len(scores) == len(t.ORDER):
            verdict.append(a + (" passed." if passed(scores, checks) else " failed."))
    if not scores_table:
        return [
            *lines,
            f"Verified {len(inputs)} inputs before adding the 256 reused histories. Native comparisons pending.",
            "",
        ]
    return [
        *lines,
        "Base and Restore load the original. Count and Cut reuse the first count and silence edits. Damped reduces the count term in the gates fourfold and multiplies its paired input by four. Peak selects channels by worst contribution instead of mean. Peak-cut silences them. Both combines Peak and Damped. Diverse refits Both using the new structures. Direct predicts answers from the same examples and uses the same channels.",
        "",
        "Letters counts unrestricted choices of A through D. Pairs require both sides of a polarity change. Distractor and Description count two correct answers when each irrelevant factor changes. Switches count all prediction differences under the corresponding change, including wrong answers.",
        "",
        "| File | Edit | Calibration /384 | Letters | Right /384 | Pairs /192 | Groups /48 | Distractor /192 | Switches /192 | Description /192 | Switches /192 |",
        "|---|---|" + "---:|" * 9,
        *scores_table,
        "",
        "Exploratory check after observing low baseline accuracy. How many statements does the chosen letter make true? Exactly one is correct. Highest includes ties for the largest count. Uniform is the expected number of such choices under a uniform draw over letters.",
        "",
        "| File | Edit | Zero | One | Two | Three | Four | Other token | Highest | Uniform |",
        "|---|---|" + "---:|" * 8,
        *selected,
        "",
        "Copy asks for the first letter of the last list in place of the puzzle solution. Original reasoning and tool prefixes are reused development checks. Other costs follow the preceding count table and include full tracing. Lost and Gained use the corresponding original file.",
        "",
        "| File | Edit | Copy /192 | Lost | Gained | Reasoning changes /192 | Tool changes /64 | Tool right | Lost | Gained | Parameters | Bytes | MiB | Seconds |",
        "|---|---|" + "---:|" * 12,
        *costs,
        "",
        "Diverse must beat all other variants on pairs and groups, reduce both irrelevant switch counts against Count, keep all correct copies and tool starts, preserve unrelated reasoning choices and pass rollback. "
        + (" ".join(verdict) if verdict else "Pending complete comparison."),
        "",
    ]
