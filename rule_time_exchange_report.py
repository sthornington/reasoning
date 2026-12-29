"""Check which activation gains survive and localize changes in static work."""

import rule_family_stats as families
import rule_time_exchange as e
from followups import row

r = e.r
pairs = e.fit.report.PAIRS


def overlap(base, gate, current, teacher):
    predicted = gate - base
    gains = current - base
    losses = base - current
    return [
        len(current),
        len(gains),
        len(losses),
        len(predicted),
        len(gains & predicted),
        len(gains - predicted),
        len(current & teacher),
        len(teacher - current),
        len(gains & teacher),
        len(losses & teacher),
    ]


def order(k, mode):
    if k not in e.FILES or mode not in ("00", "11", "10", "01"):
        raise ValueError("Unknown gate schedule")
    alt = "matched" if k == "project" else "project"
    return k, *(alt if m == "1" else k for m in mode)


def attribution(base, edited, hits):
    return [
        len((edited - base) & hits),
        len((edited - base) - hits),
        len((base - edited) & hits),
        len((base - edited) - hits),
    ]


def report(study, static):
    if "project" not in static or not r.marker("Fifth").exists():
        return []
    baseline = r.checked("Fifth")
    teacher = set(r.read(r.marker("Fifth"))["config"]["teacher"])
    base = pairs(baseline["results"]["after"]["scores"])
    gate = pairs(baseline["results"]["gate"]["scores"])
    if static["project"] != base:
        raise ValueError("Native Project outcomes changed")
    rows = [row(k, *overlap(base, gate, hits, teacher)) for k, hits in static.items()]
    header = "| Pairs | Gained | Lost | Predicted | Shared gains | Other gains | Teacher kept | Missed | Teacher gains | Teacher losses |"
    align = "---:|" * 10
    lines = [
        "### Which gains did the earlier gate predict?",
        "",
        "Predicted counts pairs restored by substituting the earlier gate on the fifth panel. Shared gains counts those same pairs newly solved by the saved file. The activation experiment used this panel, so this overlap is a diagnostic comparison. All changes use Project as the reference.",
        "",
        "| File " + header,
        "|---|" + align,
        *rows,
        "",
        *families.table(r.b.fifth, teacher, static),
    ]
    swaps, details = [], []
    old = baseline["results"]["after"]["scores"]
    for k in e.FILES:
        if not e.marker(k).exists():
            continue
        doc = e.checked(k, study)
        for mode in ("00", "11", "10", "01"):
            scores = doc["modes"][mode]["scores"]
            now = pairs(scores)
            same_first = doc["modes"][mode[0] + "0"]["scores"]
            details.append(
                row(
                    *order(k, mode),
                    scores.count("correct"),
                    sum(
                        i != "correct" and j == "correct"
                        for i, j in zip(old, scores, strict=True)
                    ),
                    sum(
                        i == "correct" and j != "correct"
                        for i, j in zip(old, scores, strict=True)
                    ),
                    sum(i != j for i, j in zip(same_first, scores, strict=True)),
                    *attribution(base, static["matched"], now),
                )
            )
            if mode == "00" and now != static[k]:
                raise ValueError("Different work baseline")
            swaps.append(row(*order(k, mode), *overlap(base, gate, now, teacher)))
    if swaps:
        lines += [
            "### Did the edit change the work or the reply?",
            "",
            "The [weight exchange](ACTIVATIONS.md#does-the-static-edit-change-the-work-or-the-answer) uses the two files’ actual gate rows. Each block of four conditions shares one work cache. First and Rest select the weights for the initial answer token and subsequent tokens. Unchanged runs match the static work records, classifications and answer lengths. Reverting the rows restored the original answer tokens exactly. Hybrid schedules are diagnostics.",
            "",
            "| Work | First | Rest " + header,
            "|---|---|---|" + align,
            *swaps,
            "",
            "Answer gains and losses compare individual questions with Project. Later changes counts classifications that changed compared with leaving the work weights active after the first answer token. The last four columns follow exactly the five pairs gained and three lost under the full static edit. A schedule may also affect other pairs.",
            "",
            "| Work | First | Rest | Answers /144 | Gained | Lost | Later changes | Five gains kept | Gains missing | Three losses recovered | Still lost |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *details,
            "",
        ]
    return lines
