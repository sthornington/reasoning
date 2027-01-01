"""Report frozen single-prompt responses with the fresh local teacher as available."""

import dense_scale_entry_groups as grouped
import dense_scale_factor_fresh as f
import dense_scale_transfer_report as r
from dense_channel_report import table
from followups import row

TITLE = "**Does the signed correction generalize to 384 new questions?**"
LABEL = {f.c.BASE: f.d.ZERO}


def passes(scores):
    a, b, c = (scores[k] for k in (f.c.BASE, f.d.SOURCE, "negcopy"))
    x = scores["copy"]
    return x[0] >= max(a[0], b[0]) and all(x[i] > max(a[i], b[i], c[i]) for i in (1, 2))


def report():
    z = f.study()
    student = z.student()
    if not student.marker(f.c.RESET, f.t.DIRECT).is_file():
        return []
    qs = f.distinct()

    def score(rows):
        return r.score(qs, rows, f.t.KINDS)

    results, changes, tests, measurements, groups = [], [], [], [], []
    bands, by_family = [], []
    families = [sorted({q.group for q in qs if q.kind == k}) for k in f.t.KINDS]
    if list(map(len, families)) != [8] * 4:
        raise ValueError("Expected eight independent problems in each family")
    teacher = z.teacher()
    gold = None
    if teacher.marker(f.t.s.TEST).is_file():
        doc = teacher.checked(f.t.s.TEST)
        gold = score(doc["rows"])
        results.append(row("768", f.t.TEACHER, *gold[0], "–", "–"))
        measurements.append(
            row(
                "768",
                f.t.TEACHER,
                sum(v[2] for v in doc["rows"]),
                "–",
                f"{sum(doc['seconds']):.2f}",
            )
        )
    for mode, limit in ((f.t.DIRECT, 24), (f.t.LONG, 768)):
        if not student.marker(f.c.RESET, mode).is_file():
            continue
        student.checked(f.c.RESET, mode)
        records = {}
        comparison = {}
        for m in f.ARMS[:-1]:
            label = LABEL.get(m, m)
            doc = student.checked(m, mode)
            stats, correct = records[m] = score(doc["rows"])
            kept = (
                [len(correct[u] & gold[1][u]) for u in ("answer", "reversal")]
                if gold
                else ["–", "–"]
            )
            results.append(row(limit, label, *stats, *kept))
            measurements.append(
                row(
                    limit,
                    label,
                    sum(v[2] for v in doc["rows"]),
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
            comparison[m] = [*kept, stats[5]]
            for kind in f.t.KINDS:
                kind_stats, _ = r.score(qs, doc["rows"], [kind])
                groups.append(
                    row(limit, label, kind, kind_stats[2], kind_stats[3], kind_stats[5])
                )
        if not gold:
            continue
        for task in f.d.s.TASKS:
            for other in (f.c.BASE, f.d.SOURCE, "neg" + task):
                for unit, delta in r.movements(records, other, task, gold):
                    changes.append(
                        row(limit, LABEL.get(other, other), task, unit, *delta)
                    )
                    if unit in ("answer", "reversal", "both"):
                        group_delta = grouped.change(
                            families,
                            records[other][1][unit],
                            records[task][1][unit],
                            gold[1][unit],
                        )
                        stats = grouped.describe(group_delta)
                        if stats[4] != delta[2] - delta[1]:
                            raise ValueError("Grouping changed retained successes")
                        bands.append(
                            row(limit, LABEL.get(other, other), task, unit, *stats)
                        )
        for kind, keys in zip(f.t.KINDS, families, strict=True):
            for unit in ("answer", "reversal", "both"):
                goal = {i for i in gold[1][unit] if i[0] in keys}
                for other in (f.c.BASE, f.d.SOURCE, "negcopy"):
                    by_family.append(
                        row(
                            limit,
                            kind,
                            LABEL.get(other, other),
                            unit,
                            len(goal),
                            *r.retained(
                                records[other][1][unit], records["copy"][1][unit], goal
                            ),
                        )
                    )
        tests.append(row(limit, "pass" if passes(comparison) else "fail"))
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-the-rank-twelve-correction-transfer-to-new-cases-without-a-paired-prompt). The same four families with a new draw of names and values. The student works independently. Its final reload must match the rank sixteen zero control exactly. Each prompt belongs to one of 32 groups of twelve. Right and Wrong require both sides of a premise change. Both requires both instructions at one answer code. Complete requires all twelve. Kept and Pairs count teacher successes retained."
        + ("" if gold else " They remain blank pending the local 120B run."),
        "",
        *table(
            "Tokens/File/Asked/Valid/Correct/Right/Wrong/Both/Complete/Kept/Pairs",
            results,
            2,
        ),
        "Independent answers broken down by task.",
        "",
        *table("Tokens/File/Task/Correct/Reversals/Both", groups, 3),
        "Changes among teacher successes and the prespecified comparison for Copy when available.",
        "",
        *table(
            "Tokens/From/To/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither",
            changes,
            4,
        ),
        *table("Tokens/Result", tests, 2),
        "Changes to Copy by task among the local teacher’s successes.",
        "",
        *table(
            "Limit/Family/From/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither",
            by_family,
            4,
        ),
        "Sensitivity to the choice of problems. Resample eight whole problems per family with replacement, keeping each set of twelve responses together. Low and High delimit the central 95% of net changes in teacher successes under this resampling.",
        "",
        *table("Limit/From/To/Unit/Groups/Up/Tie/Down/Net/Low/High", bands, 4),
        "Generation costs and reported buffers.",
        "",
        *table("Limit/File/Tokens/MiB/Seconds", measurements, 2),
    ]
