"""Retrospective paired transfer using a deterministic wording change alone."""

import re

import dense_rule_deadline_report as prior
from followups import row

m, d, g = prior.m, prior.d, prior.g
TITLE = "### Can reversing all four clues rescue an exact count?"
RULE = re.compile(r"Exactly (one|three) of these four statements must be true\.")
CLAUSE = re.compile(r" The holder is (not )?one of \[")


def rewrite(prompt):
    def condition(match):
        return (
            "Exactly "
            + ("three" if match[1] == "one" else "one")
            + " of these four statements must be true."
        )

    def clause(match):
        return " The holder is " + ("" if match[1] else "not ") + "one of ["

    text, n = RULE.subn(condition, prompt)
    text, k = CLAUSE.subn(clause, text)
    if n != 1 or k != 4:
        raise ValueError("Unsupported grammar")
    return text


def partners(questions):
    mapping = {q.prompt: i for i, q in enumerate(questions)}
    if len(mapping) != len(questions) or len(questions) % 4:
        raise ValueError("Unmatched prompts")
    ids = [mapping.get(rewrite(q.prompt)) for q in questions]
    if any(
        j != (i ^ 3) or ids[j] != i or questions[i].answer != questions[j].answer
        for i, j in enumerate(ids)
    ):
        raise ValueError("Not an equivalent wording")
    return ids


def successes(questions, answers):
    return {
        i
        for i, (q, value) in enumerate(zip(questions, answers, strict=True))
        if q.answer.casefold() == value
    }


def summarize(questions, answers, ids, teacher):
    direct = successes(questions, answers)
    flipped = successes(questions, [answers[i] for i in ids])
    rows = []
    for count in (1, 3):
        cases = {i for i, q in enumerate(questions) if q.required == count}
        old, new, gold = (subset & cases for subset in (direct, flipped, teacher))
        rows.append(
            [
                count,
                len(old),
                len(new),
                len(new - old),
                len(old - new),
                len(gold),
                len(gold & old),
                len(gold & new),
                len((new - old) & gold),
                len((old - new) & gold),
            ]
        )
    pairs = []
    for offset in (0, 1):
        solved = {
            j
            for j in range(0, len(questions), 4)
            if {j + offset, j + offset + 2} <= direct
        }
        pairs.append(solved)
    a, b = pairs
    return rows, [len(a), len(b), len(b - a), len(a - b), len(a & b)]


def report():
    if not d.ref.marker(d.z.START).exists():
        return []
    panel = g.study()
    qs = panel[0]
    ids = partners(qs)
    initial = g.teacher(panel)
    teacher = successes(qs, initial)
    files = [("120B", initial)]
    if m.DONE.exists():
        files.append(("120B reserved", m.checked(panel)[0]))
    files.extend(prior.children(panel))
    results, pairs = [], []
    for name, answers in files:
        totals, group = summarize(qs, answers, ids, teacher)
        results.extend(row(name, *v) for v in totals)
        pairs.append(row(name, *group))
    return [
        TITLE,
        "",
        "The [wording test](ACTIVATIONS.md#is-the-same-deduction-easier-after-reversing-the-wording) reuses independently generated answers. Negate each of four clues and change the requested number from one to three or three to one. The correct name stays the same. Every transformed question matched its recorded partner. The same rule applies to all questions in each row without seeing any names chosen by a model.",
        "",
        "Each row starts from 112 original questions asking for the indicated number. Before and after count correct decisions. Teacher counts successes of the ordinary teacher on the original wording. Both kept columns and the last two columns restrict the comparison to those teacher successes. Opposite rows reuse the same decisions in reverse.",
        "",
        "| File | Asked | Before | After | Gained | Lost | Teacher | Kept before | Kept after | Gained | Lost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
        "Each of 56 groups contains two decisions asking for one and two asking for three. The two decisions at a given count have opposite clues and different correct names. Both must be correct for that count to pass. Only the last column requires all four original responses to be correct.",
        "",
        "| File | Pass one | Pass three | Three only | One only | All four |",
        "|---|---:|---:|---:|---:|---:|",
        *pairs,
        "",
    ]
