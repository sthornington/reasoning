"""Where the final verdict failed after the student's two successful calls."""

from collections import Counter, defaultdict

import dense_three_receipt_decision as d
from dense_channel_report import table
from followups import row
from width_study import read

TITLE = "**Why did opposite questions receive the same decision?**"
ANCHOR = "why-did-opposite-questions-receive-the-same-decision"


def milestones():
    yield d.READY


def pairs(examples):
    by = defaultdict(list)
    for i, (tag, q, _, _) in enumerate(examples):
        by[tag, q["name"], q["condition"]].append(i)
    result = []
    for members in by.values():
        if len(members) == 1:
            continue
        if len(members) != 2:
            raise ValueError("Unexpected extra decision")
        i, j = members
        _, a, x, _ = examples[i]
        _, b, y, _ = examples[j]
        if (
            a["above"] == b["above"]
            or x == y
            or any(a[k] != b[k] for k in ("threshold", "card", "month"))
        ):
            raise ValueError("Not an opposite comparison")
        result.append((i, j))
    return result


def matched(values, indices):
    return sum(bool(values[i] and values[j]) for i, j in indices)


def sign_counts(events, indices):
    total = Counter()
    for r in events:
        a, b, left, right = r[:4]
        slot = r[7]
        gate, differences = r[13], r[16:]
        if gate < d.h.s.GATE or slot != 2:
            total["off"] += 1
        total["a"] += a == left
        total["b"] += b == right
        total["equal"] += differences[0] == 0
    for i, j in indices:
        for k in range(14, 20):
            total[k] += (events[i][k] > 0) != (events[j][k] > 0)
    return [total[k] for k in ("a", "b", "off", "equal", 14, 15, 16, 17, 18, 19)]


def summary(records, examples, indices):
    signs = []
    fields = []
    complete = []
    for (ids, txt), (_, q, target, bench) in zip(records, examples, strict=True):
        kind, msg = bench.e.parse(txt, ids[-1] == 2, bench.book)
        right = {d.YES: "YES", d.NO: "NO"}.get(ids[0]) == target
        signs.append(right)
        correct = False
        if kind == "answer":
            op, card, val = msg.split()
            if (op == target) != right:
                raise ValueError("First token disagrees with verdict")
            correct = card == q["card"] and float(val) == q["observed"]
        fields.append(correct)
        complete.append(correct and right)
    return [
        sum(signs),
        sum(fields),
        sum(complete),
        sum(records[i][0][0] == records[j][0][0] for i, j in indices),
        sum(records[i][0] == records[j][0] for i, j in indices),
        matched(signs, indices),
        matched(fields, indices),
        matched(complete, indices),
    ]


def report():
    if not d.READY.exists():
        return []
    stage = d.z.stage.stage(d.z.TOOLS)
    panels = dict(stage.s.PANELS)
    cat = read(stage.s.g.h.x.h.SNAPSHOT)
    data = d.checked()
    examples = []
    for _, _, _, tag, i in d.cases():
        bench = panels[tag]
        q = bench.panel()[i]
        examples.append(
            (
                tag,
                {**q, "observed": cat[q["month"]]["magnitude"]},
                bench.e.target(q, cat),
                bench,
            )
        )
    indices = pairs(examples)
    if len(indices) != 38:
        raise ValueError("Unexpected matched pairs")
    rows = [row(a, *summary(data[a][0], examples, indices)) for a in d.ORDER[:-1]]
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Final replies after both correct requests from Receipt. Of 80 successful retrievals, 76 form 38 pairs with opposite criteria and unchanged observations. Question and Observation count agreement of the original positions with the first and last decimal candidates across 80 histories. When only one decimal appears, Observation keeps the original position. Off counts inactive comparisons and Tie counts exact zeros of the original internal difference.",
        "",
        "The last six columns count sign changes between the two sides of each pair. Direction is the learned interpretation of the question. Relocated recomputes it around the first decimal. The four difference columns compare the original number positions, first decimal substitution, last decimal substitution and both.",
        "",
        *table(
            "Source/Question/Observation/Off/Tie/Direction/Relocated/Difference/First/Last/Both",
            [row("Receipt", *sign_counts(data[d.BASE][1], indices))],
            1,
        ),
        "Positive and Negative set one direction for the entire panel. Question substitutes the first decimal and recomputes direction. Observation substitutes the last available decimal for the measurement. Numbers combines the two substitutions. High and Low fix direction after both substitutions. Only the decision token sees the intervention. No arm receives correct decisions. Original replies and comparison signals reproduced on rollback.",
        "",
        "Right counts correct first tokens out of 80. Fields counts parseable replies with both the correct card and measurement. Complete requires all three. Same sign and Same reply compare first tokens and whole replies across the 38 pairs. Paired columns require both members to be correct.",
        "",
        *table(
            "Arm/Right/Fields/Complete/Same sign/Same reply/Paired signs/Paired fields/Paired complete",
            rows,
            1,
        ),
    ]
