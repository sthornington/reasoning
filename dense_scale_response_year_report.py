"""Compare matched verdict changes against the alternative-year 120B reference."""

import dense_scale_response_year as y
from dense_channel_report import table
from dense_joint_report import retained
from followups import row

TITLE = "**Does the protected edit retain searches when the evidence year and threshold change?**"
d = y.d
e = d.ctx
TEACHER = "120B"
CONTRASTS = (
    (d.ZERO, d.REF),
    (d.COPY, d.REF),
    (e.SCALE, d.REF),
    (d.REF, d.solve.AIM),
    (d.solve.LOCAL, d.solve.AIM),
    (d.solve.MIX, d.solve.AIM),
)


def outcomes(scores):
    result = {}
    for key, task in (("minimal", "search"), ("reading", "reading")):
        both = []
        for label, wording in y.s.LABELS.items():
            x, z = (set(scores[test][label][key]) for test in y.TESTS)
            for limit, hit in ((y.OLD, x), (y.NEW, z), ("both", x & z)):
                result[task, wording, limit] = hit
            both.append(x & z)
        result[task, "both", "both"] = set.intersection(*both)
        result[task, "pooled", "both"] = {
            (label, k)
            for label, values in zip(y.s.LABELS, both, strict=True)
            for k in values
        }
    return result


def passed(kept):
    def matched(m, task):
        return kept[m][task, "pooled", "both"]

    def individual(m, label):
        return sum(kept[m]["search", label, v] for v in y.TESTS)

    x = matched(d.REF, "search")
    return (
        x > max(matched(m, "search") for m in (d.COPY, e.SCALE))
        and x >= matched(d.ZERO, "search")
        and matched(d.REF, "reading") >= matched(d.ZERO, "reading")
        and all(
            individual(d.REF, w) > individual(d.COPY, w) for w in y.s.LABELS.values()
        )
    )


def report():
    if not y.marker(y.c.RESET).is_file():
        return []
    y.prepare()
    y.checked(y.c.RESET)
    gold = outcomes(y.reference())
    costs, rows, moves = [], [], []
    score = {}
    kept = {}
    for m in y.ORDER[:-1]:
        raw, data = y.checked(m)
        score[m] = outcomes(raw)
        kept[m] = {k: len(score[m][k] & target) for k, target in gold.items()}
        _, ref, _ = y.deployment(m)
        for threshold, doc in data.items():
            costs.append(
                row(
                    m,
                    threshold,
                    ref["parameters"],
                    ref["bytes"],
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{sum(doc[l]['seconds'] for l in y.s.LABELS):.2f}",
                )
            )
        for k, target in gold.items():
            rows.append(
                row(
                    m,
                    *k,
                    len(target),
                    kept[m][k],
                    len(target - score[m][k]),
                    len(score[m][k] - target),
                )
            )
    for a, b in CONTRASTS:
        for k, target in gold.items():
            moves.append(
                row(a, b, *k, len(target), *retained(score[a][k], score[b][k], target))
            )
    verdict = "passed" if passed(kept) else "failed"
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-the-search-recovery-survive-different-records-and-a-reversed-threshold). Both models have 24 tokens per call. We checked the facts and web observations against the archived sources. The second run of Zero reproduced all actions exactly.",
        "",
        f"Evidence {verdict} the prespecified transfer comparison. Twelve subjects contribute multiple conditions. Both thresholds requires opposite correct verdicts with the same required lookups. Both wordings requires that reversal in both phrasings. Pooled counts the phrasings separately. Lost and Extra use each row’s teacher set.",
        "",
        *table("File/Task/Wording/Threshold/Teacher/Kept/Lost/Extra", rows, 4),
        "Changes on the same teacher cases.",
        "",
        *table(
            "From/To/Task/Wording/Threshold/Teacher/Before/After/Shared/Gained/Lost/Neither",
            moves,
            5,
        ),
        "Costs for each threshold with two wordings, including reported model and runtime buffers and time spent generating.",
        "",
        *table("File/Threshold/Parameters/Bytes/MiB/Seconds", costs, 2),
    ]
