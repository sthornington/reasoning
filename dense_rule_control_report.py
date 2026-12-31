"""Count common rescues, lost decisions, and the gain beyond an opening override."""

from collections import Counter, defaultdict

import dense_rule_control as m
import dense_width_slot_report as w
from followups import row

p, t = w.pairs, m.t
TITLE = "### Do the same weights rescue the same decisions in two students?"


def concordance(gold, a, b, edited_a, edited_b):
    missing = gold - a - b
    fixed_a, fixed_b = missing & edited_a, missing & edited_b
    return [
        len(gold),
        len(gold & edited_a & edited_b),
        len(missing),
        len(fixed_a - fixed_b),
        len(fixed_b - fixed_a),
        len(fixed_a & fixed_b),
        len(missing - fixed_a - fixed_b),
    ]


def comparison(before, after, gold, draws):
    for k in p.KEYS:
        yield [
            k,
            len(before[k]),
            len(after[k]),
            *p.difference(before[k], after[k], gold[k], draws),
        ]


def common_rate(qs, task, missed, left, right, draws):
    """Descriptive independence reference with the observed mix of questions."""
    if task not in ("answers", "count"):
        raise ValueError("Expected answers or count pairs")
    if not missed:
        return []
    rows = [
        (
            j // 4,
            (qs[j].domain, qs[j].required if task == "answers" else 0),
            j in left,
            j in right,
        )
        for j in sorted(missed)
    ]

    def estimate(weights):
        strata = defaultdict(lambda: [0, 0, 0])
        both = 0
        for group, stratum, a, b in rows:
            n = weights[group]
            if n:
                counts = strata[stratum]
                counts[0] += n
                counts[1] += n * a
                counts[2] += n * b
                both += n * a * b
        size = sum(n for n, _, _ in strata.values())
        expected = sum(a * b / n for n, a, b in strata.values())
        return both, expected, 100 * (both - expected) / size if size else None

    observed, expected, delta = estimate(dict.fromkeys({j // 4 for j in missed}, 1))
    values = sorted(
        x for draw in draws if (x := estimate(Counter(draw))[2]) is not None
    )
    ci = "–"
    if values:
        ci = f"{values[int(0.025 * (len(values) - 1))]:+.1f} to {values[int(0.975 * (len(values) - 1))]:+.1f}"
    return [
        task,
        len(missed),
        len(missed & left),
        len(missed & right),
        observed,
        f"{expected:.2f}",
        f"{delta:+.1f}",
        ci,
    ]


def report():
    if not m.counterpart(m.DUAL).exists() or not w.deadline.m.DONE.exists():
        return []
    panel = m.g.study()
    draws = p.samples(tuple(q.domain for q in panel[0][::4]))
    gold = p.cases(panel, w.deadline.m.checked(panel)[0])
    before, after, results, costs, controls = {}, {}, [], [], []
    for student in (p.d.z.SELF, *m.STUDENTS):
        if student == m.LOCAL and not m.counterpart(student).exists():
            continue
        raw = m.ref.checked(student, panel)
        if student == p.d.z.SELF:
            edited = p.d.checked(p.d.RULES, p.m.NEW, panel, p.m)
            label = "rotated"
        elif student == m.DUAL:
            edited = t.checked(t.s.WIDE, p.m.NEW, t.RULES, panel)
            label = "rotated"
        else:
            edited = t.checked(t.s.LOCAL, t.e.FIT, t.RULES, panel)
            label = "paired"
        before[student], after[student] = [p.cases(panel, x[1]) for x in (raw, edited)]
        results.extend(
            row(student, "original", label, *values)
            for values in comparison(before[student], after[student], gold, draws)
        )
        results.append(
            row(
                student,
                "original",
                label,
                "all answers",
                len(before[student]["answers"]),
                len(after[student]["answers"]),
                *p.difference(
                    before[student]["answers"],
                    after[student]["answers"],
                    set(range(224)),
                    draws,
                ),
            )
        )
        if student == p.d.z.SELF or not m.marker(student, m.TARGET).exists():
            continue
        openings = (
            t.u.inspected()["rules"][p.m.NEW]
            if student == m.DUAL
            else t.inspected(t.s.LOCAL)["rules"][t.e.FIT]
        )
        if openings[1] != 224 or m.n.choice(m.TARGET) != m.m.checked()["tokens"][1]:
            raise ValueError("Opening mismatch")
        for method in m.METHODS:
            if not m.marker(student, method).exists():
                continue
            cfg, scores, records = m.checked(student, method, panel)
            if cfg["bytes"] != edited[0]["bytes"]:
                raise ValueError("Unequal deployments")
            costs.extend(
                w.timing(
                    t.s.WIDE if student == m.DUAL else t.s.LOCAL, method, cfg, records
                )
            )
            if method == m.RESET:
                continue
            pred = p.cases(panel, scores)
            controls.append(
                row(
                    student,
                    openings[0],
                    openings[1],
                    sum(x != y for x, y in zip(scores, edited[1], strict=True)),
                )
            )
            for first, second, x, y in (
                ("original", method, before[student], pred),
                (method, label, pred, after[student]),
            ):
                results.extend(
                    row(student, first, second, *values)
                    for values in comparison(x, y, gold, draws)
                )
    a, b = p.d.z.SELF, m.DUAL
    shared = [
        row(
            k,
            *concordance(gold[k], before[a][k], before[b][k], after[a][k], after[b][k]),
        )
        for k in p.KEYS
    ]
    lines = [
        TITLE,
        "",
        "These are four-clue development results. The same rank-one term was applied to Self and Dual. The narrower Local file has a separate fit. Solved includes all successes on each task. Kept counts the overlap with the 120B teacher under the matched answer deadline. For rows labeled all answers, the comparison includes all 224 questions regardless of teacher outcome. Gains, losses and percentage-point differences use the indicated eligible set. The intervals resample 56 groups within structural class 2,000 times. They describe variation across problems for these fixed runs.",
        "",
        "| File | From | To | Task | Solved before | Solved after | Eligible | Kept before | Kept after | Gained | Lost | Difference | 95% interval |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
        "Kept by both counts all teacher successes solved by both edited students. For the subset that both originals missed, the final four columns show how the edits divided the recoveries. The outcomes reflect two adapters on one base model, with the same questions throughout.",
        "",
        "| Task | Teacher | Kept by both | Both originals missed | Recovered by Self alone | By Dual alone | By both | By neither |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *shared,
        "",
        "As a retrospective reference, multiply the two observed recovery rates within each structural class and sum the expected counts across classes. For individual questions also separate the required counts of one and three. Excess is the observed joint recovery rate minus that independence reference in percentage points. Each group resample recomputes both rates. Difficulty can still vary within a class. This comparison cannot identify a shared mechanism.",
        "",
        "| Task | Both missed | Self recovered | Dual recovered | Both recovered | Expected | Excess | 95% interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *(
            row(
                *common_rate(
                    panel[0],
                    k,
                    gold[k] - before[a][k] - before[b][k],
                    after[a][k],
                    after[b][k],
                    draws,
                )
            )
            for k in ("answers", "count")
            if gold[k] - before[a][k] - before[b][k]
        ),
        "",
        "The [one-token control](ACTIVATIONS.md#can-one-token-explain-the-transfer-to-dual) forces the targeted opening in the original file. Reset disables the override and requires the original replies, lengths and stopping states in both orders.",
        "",
    ]
    if not controls:
        return lines + ["The one-token comparisons for Dual and Local are pending.", ""]
    return lines + [
        "| Student | Target before /224 | Target after edit /224 | Edited vs forced answers differing /224 |",
        "|---|---:|---:|---:|",
        *controls,
        "",
        *w.costs(costs),
    ]
