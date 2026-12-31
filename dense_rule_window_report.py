"""Measure short interventions conditional on equal forced intervals and budgets."""

from statistics import fmean, median

import dense_rule_deadline as deadline
import dense_rule_fork_report as fork
import dense_rule_window as m
from followups import row

TITLE = "### Does moving the same short edit change the final decision?"


def subsets(qs, data, teacher):
    if len(qs) != len(teacher):
        raise ValueError("Unmatched teacher")
    ids = {j for j, *_ in data}
    if any(j ^ 1 not in ids for j in ids):
        raise ValueError("Unpaired directions")
    return {
        j for j in ids if all(qs[i].answer.casefold() == teacher[i] for i in (j, j ^ 1))
    }


def measure(qs, data, ids):
    if not ids:
        return [], []
    if any(j ^ 1 not in ids for j in ids):
        raise ValueError("Unpaired comparison")
    values = {j: (pos, release, obs) for j, pos, _, release, obs in data if j in ids}
    if values.keys() != ids:
        raise ValueError("Missing direction")

    def both(items):
        return sum(j % 2 == 0 and j ^ 1 in items for j in items)

    own, other, rows = {}, {}, []
    for k, mode in enumerate(m.MODES):
        own[mode], other[mode] = set(), set()
        changes, penalties, remaining, used = [], [], [], []
        for j, (_, release, obs) in values.items():
            changed, deficit, (text, length, done, _) = obs[k]
            pred = text.strip().casefold() if done else ""
            if pred == qs[j].answer.casefold():
                own[mode].add(j)
            elif pred == qs[j ^ 1].answer.casefold():
                other[mode].add(j)
            changes.append(changed)
            penalties.append(deficit)
            remaining.append(768 - release)
            used.append(length - release)
        rows.append(
            [
                mode,
                len(ids),
                len(own[mode]),
                len(other[mode]),
                len(ids - own[mode] - other[mode]),
                both(own[mode]),
                both(other[mode]),
                median(changes),
                f"{fmean(penalties):.2f}",
                median(remaining),
                median(used),
            ]
        )
    contrasts = []
    for label, a, b, base in (
        ("opposite", other["last"], other["first"], ids),
        ("restore original", own["restore last"], own["restore first"], other["half"]),
    ):
        if base:
            contrasts.append([label, *fork.paired_change(a & base, b & base, base)])
    return rows, contrasts


def report():
    if not m.READY.exists():
        return []
    lines = [
        TITLE,
        "",
        "The [fixed release experiment](ACTIVATIONS.md#which-short-intervals-can-change-a-complete-answer) holds the question and remaining allowance fixed. The model resumes independent decoding after half the length shared by the two calculations from their first difference. Own and half replay the original or opposite work up to that point. First, middle and last replace just 16 tokens of the original work. Restore puts those 16 original tokens back into the opposite work. Both original student answers must be correct. At least 48 positions must fit in the interval. This is a diagnostic on development data.",
        "",
    ]
    files = [k for k in fork.ARMS if m.marker(k).exists()]
    if not files:
        return lines + ["The fixed release comparisons are pending.", ""]
    panel = m.f.g.study()
    qs = panel[0]
    references = [
        ("matched", deadline.checked(panel)[0]),
        ("earlier", m.f.g.teacher(panel)),
        ("student", [q.answer.casefold() for q in qs]),
    ]
    outcomes, comparisons, coverage = [], [], []
    for arm in files:
        data = m.checked(arm, panel)
        for category, teacher in references:
            ids = subsets(qs, data, teacher)
            rows, stats = measure(qs, data, ids)
            coverage.append(row(arm, category, len(ids) // 2))
            outcomes.extend(row(arm, category, *x) for x in rows)
            comparisons.extend(row(arm, category, *x) for x in stats)
    lines.extend(
        [
            "Matched requires the teacher with the same answer deadline to have solved both versions. Earlier uses the previous teacher run. Student includes every eligible student pair. The subsets overlap.",
            "",
            "| File | Subset | Eligible pairs |",
            "|---|---|---:|",
            *coverage,
            "",
        ]
    )
    if not outcomes:
        return lines
    return lines + [
        "The first comparison counts switches to the opposite name after inserting the last or first section. The second counts returns to the correct answer after restoring the last or first section, restricted to directions that originally switched under the full half exchange. Differences in percentage points use 2,000 resamples of whole groups. Empty comparisons are omitted.",
        "",
        "| File | Subset | Event | Groups | Directions | Last | First | Last only | First only | Difference | 95% interval |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *comparisons,
        "",
        "Intact and reversed count pairs that kept or swapped both names. Changed counts the median number of tokens that differed from the original in the forced interval. Deficit is the mean sum of logit gaps to the preferred tokens under each forced history. Left and used give the median available and consumed token counts after release. A splice can introduce a contradiction or supply a conclusion.",
        "",
        "| File | Subset | Intervention | Directions | Correct | Opposite | Other | Intact | Reversed | Changed | Deficit | Left | Used |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *outcomes,
        "",
    ]
