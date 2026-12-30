"""Separate verdict changes from missing evidence using complete model decisions."""

from collections import Counter

import rule_transfer_pairs as pairs
import rule_transfer_work as work
from followups import row
from rule_joint_report import categories
from width_study import read

t, e = work.trial, pairs.e
TYPES = ("right", "yes", "no", "reversed")
DIRECT, LONG = "direct", work.work.MODE


def supported(q, actions, cat):
    """Require the minimal calls and both correct citations, ignoring only polarity."""
    calls = [(kind, key) for kind, key, _ in actions[:-1]]
    expected = [(kind, e.keys(q)[kind]) for kind in e.NEEDS[q["need"]]]
    if calls != expected or actions[-1][0] != "answer":
        return None
    verdict, card, value = actions[-1][1].split()
    if verdict not in ("YES", "NO"):
        raise ValueError("Unexpected verdict")
    if q["card"] != card or float(value) != cat[q["month"]]["magnitude"]:
        return None
    return verdict


def classify(answers):
    if set(answers) != {"YES", "NO"}:
        raise ValueError("Not an opposite pair")
    yes, no = answers["YES"], answers["NO"]
    if None in (yes, no):
        return None
    if yes not in ("YES", "NO") or no not in ("YES", "NO"):
        raise ValueError("Malformed decision")
    if yes == no:
        return yes.lower()
    return "right" if yes == "YES" else "reversed"


def decisions(doc, panels, limit, expected):
    totals, complete = pairs.audit(doc, panels, limit, expected)
    decisions = {field: {} for field in pairs.FIELDS}
    for source, suffix, (qs, _, cat) in zip(
        ("first", "second"), ("A", "B"), panels, strict=True
    ):
        for q, rec in zip(qs, doc[source]["rows"], strict=True):
            field = pairs.FIELDS[int(q["need"] == "read")]
            label = ("Read " if q["need"] == "read" else "Search ") + suffix
            key = label, q["name"], q["condition"]
            gold = e.target(q, cat)
            decision = supported(q, rec["actions"], cat)
            wins = expected[field][1]
            if (gold == decision) != (
                (label, (q["name"], q["condition"], q["above"])) in wins
            ):
                raise ValueError("Disagreement on strict action")
            records = decisions[field].setdefault(key, {})
            if gold in records:
                raise ValueError("Duplicate comparison")
            records[gold] = decision
    result = {}
    for field, records in decisions.items():
        signed = Counter(
            (gold, answer)
            for pair in records.values()
            for gold, answer in pair.items()
            if answer
        )
        labels = {k: classify(v) for k, v in records.items()}
        counts = totals[field]
        if (
            {k for k, v in labels.items() if v == "right"} != complete[field]
            or 2 * len(labels) != expected[field][0]
            or signed.total() < counts["minimal"]
            or signed.total() > counts["minimal"] + counts["judgment"]
        ):
            raise ValueError("Pair counts disagree")
        result[field] = (
            [
                counts["minimal"],
                counts["judgment"],
                signed["NO", "YES"],
                signed["YES", "NO"],
            ],
            labels,
        )
    return result


def measure(name, panels):
    if name in (LONG, DIRECT):
        scores = work.work.target(name)
        doc = pairs.teacher(name)
    else:
        scores = t.checked(name, DIRECT)[0]
        doc = read(t.marker(name, DIRECT))["data"]
    return decisions(
        doc, panels, 768 if name == LONG else 24, categories(DIRECT, scores)
    )


def summarize(values, keys):
    counts = Counter(values[k] for k in keys)
    if set(counts) - set(TYPES) - {None}:
        raise ValueError("Unknown outcome")
    return [len(keys) - counts[None], *(counts[v] for v in TYPES)]


def report():
    fixed = ("during", "half-high", t.paired.PARENT, *t.paired.ARMS)
    if not all(t.marker(k, DIRECT).is_file() for k in fixed):
        return []
    panels = pairs.errors.panels(DIRECT)
    names = (
        LONG,
        DIRECT,
        *fixed,
        *(
            k
            for k in (
                *t.spaces.ARMS,
                *t.math_guard.ARMS,
                *t.compact.ARMS,
                *t.compact_math.ARMS,
                *t.vote.ARMS,
            )
            if t.marker(k, DIRECT).is_file()
        ),
    )
    data = {k: measure(k, panels) for k in names}
    results, shared = [], []
    cohort = (LONG, "during", t.paired.ARMS[0], t.paired.ARMS[1], t.paired.ARMS[-1])
    for field in pairs.FIELDS:
        sets = {k: data[k][field][1] for k in names}
        common = set.intersection(
            *({i for i, v in sets[k].items() if v} for k in cohort)
        )
        for name in names:
            label = {LONG: "120B long", DIRECT: "120B short"}.get(name, name)
            signs, scores = data[name][field]
            if scores.keys() != sets[LONG].keys():
                raise ValueError("Unmatched evidence")
            results.append(row(label, field, *signs, *summarize(scores, scores.keys())))
            if name in cohort:
                shared.append(row(label, field, *summarize(scores, common)))
    return [
        "### When the evidence is right, does the verdict change?",
        "",
        "These are independent decisions on the same two catalogs. Long allows 768 tokens per reply. Short and all students have 24. Solved counts individual successes. Wrong counts incorrect verdicts with the required evidence available, including those with citation or route mistakes. False YES and False NO require correct citations and exactly the required calls. The [activation study](ACTIVATIONS.md#does-the-model-distinguish-opposite-questions-behind-a-repeated-verdict) follows this retrospective analysis.",
        "",
        "Supported requires that both sides of an opposite-question pair have the exact required calls and correct cited values. Right means two correct decisions. YES and NO mean a repeated verdict. Reversed means two wrong decisions. There are 96 search pairs and 24 reading pairs, with multiple conditions per topic.",
        "",
        "| File | Test | Solved | Wrong | False YES | False NO | Supported | Right | YES | NO | Reversed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
        "The first table compares different subsets. Below, keep exactly the pairs supported by all five files in the table. This isolates verdicts on overlapping successes in routing and citation. It does not estimate performance on all questions.",
        "",
        "| File | Test | Supported | Right | YES | NO | Reversed |",
        "|---|---|---:|---:|---:|---:|---:|",
        *shared,
        "",
    ]
