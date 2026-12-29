"""Where does the smaller file fail, given the exact questions and interactive play?"""

import re
from collections import Counter

import rule_anchor_trial as t
from followups import row
from rule_sequence_games import partition
from width_study import read


def change(a, b):
    if not a["done"] or not b["done"]:
        return "unfinished"
    values = [r["pred"].strip() for r in (a, b)]
    if not all(re.fullmatch(r"-?[0-9]+", s) for s in values):
        return "invalid"
    diff = int(values[0]) - int(values[1])
    if a["correct"] and b["correct"]:
        if diff != 1:
            raise ValueError("Wrong arithmetic contrast")
        return "both"
    if diff == 1:
        return "offset"
    return "same" if not diff else "reverse" if diff < 0 else "larger"


def count(doc, cases, layouts):
    if doc["checksum"] != t.digest({k: v for k, v in doc.items() if k != "checksum"}):
        raise ValueError("Unverified result")
    t.c.live.check_panel(doc, doc["plan"], cases, layouts)
    data = [
        (q, r) for q, r in zip(cases, doc["rows"], strict=True) if q.domain == "balance"
    ]
    if len(data) != 16:
        raise ValueError("Wrong arithmetic sample")
    counts = Counter()
    for (q, a), (z, b) in zip(data[::2], data[1::2], strict=True):
        if q.uid[:-1] != z.uid[:-1] or int(q.answer) - int(z.answer) != 1:
            raise ValueError("Expected a one-unit withdrawal")
        counts[change(a, b)] += 1
    math = [
        sum(r["correct"] for _, r in data),
        *(
            counts[k]
            for k in (
                "both",
                "offset",
                "same",
                "reverse",
                "larger",
                "unfinished",
                "invalid",
            )
        ),
    ]
    games = doc["games"]
    p = partition(games, layouts)
    passed = sum(len(g["moves"]) == 2 for g in games)
    if passed != p[0] + p[1] + p[2] + p[7] + p[8]:
        raise ValueError("Unaccounted game")
    return math, [
        passed,
        p[0],
        p[1],
        p[0] + p[1],
        p[2],
        p[7] + p[8],
        len(layouts) - passed,
    ]


def report():
    arithmetic, play = [], []
    for label, suite in (("fresh", t.c.fresh), ("locked", t.holdout)):
        if not t.marker("bare", label).exists():
            continue
        cases, games = suite.panel()
        names = (
            "teacher",
            "intact",
            "during",
            *t.narrow.ARMS,
            *t.card.ARMS,
            *t.keep.ARMS,
            *t.prefix.ARMS,
            *t.product.ARMS,
            *t.trade.ARMS,
            *t.choice.ARMS,
            *t.budget.ARMS,
            *t.local.ARMS,
            *t.handoff.ARMS,
            *t.mix.ARMS,
            *t.center.ARMS,
            *t.contrast.ARMS,
            *t.port.ARMS,
            *t.groups.ARMS,
            *t.stride.ARMS,
        )
        for k in names:
            if k == "teacher":
                path = suite.marker("teacher")
            elif k == "intact":
                path = (
                    t.reference("locked")
                    if label == "locked"
                    else t.marker(t.RESET, label)
                )
            else:
                path = t.marker(k, label)
            if not path.exists():
                continue
            # Each deployment has already passed its own config checks in the
            # accompanying behavior tables. Recheck the records against the tasks.
            a, p = count(read(path), cases, games)
            arithmetic.append(row(label, k, *a))
            play.append(row(label, k, *p))
    if not arithmetic:
        return []
    return [
        "### Which parts of the calculation and game survived?",
        "",
        "Every arithmetic pair increases the final withdrawal by one. The correct answer must decrease by one. Offset counts pairs with this exact change but two wrong totals. Same, Reverse and Larger refer to no change, a change in the wrong direction and a decrease greater than one. Unfinished takes precedence over a malformed integer. The last seven columns partition the eight pairs. This comparison cannot locate an error in the earlier calculation on its own.",
        "",
        "| Panel | File | Correct /16 | Both | Offset | Same | Reverse | Larger | Unfinished | Invalid |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *arithmetic,
        "",
        "In each of twelve games the model must test two different buttons and submit the correct order. Strict is the official score. Separated counts additional correct orders using only the three required uppercase letters and spaces or commas between them. Order includes both. Wrong is a valid permutation with a different order. Invalid includes unfinished final answers. Earlier means the model failed to complete two legal tests.",
        "",
        "| Panel | File | Two tests | Strict | Separated | Order | Wrong | Invalid | Earlier |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *play,
        "",
    ]
