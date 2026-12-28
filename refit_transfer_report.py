"""Aggregate cross-checkpoint response errors, complete paired answers and losses."""

import math

import refit_transfer as t
from followups import row


def summarize(arm, cases, test):
    scores = t.outcome(arm["answers"][test], cases)
    return (
        scores[0],
        scores[1],
        {
            k: {p for p in scores[1] if cases[p * 2].domain == k}
            for k in t.tr.bal.s.lessons.KINDS
        },
    )


def transfers(ref, prior, current):
    if ref is None:
        return ["–"] * 4
    return [
        len(current & ref),
        len(ref - current),
        len((current - prior) & ref),
        len((prior - current) & ref),
    ]


def matched_errors(a, b, first, second):
    """Count an improvement only on the same pair as the behavioral change."""
    better = {i for i, (u, v) in enumerate(zip(a, b, strict=True)) if v < u}
    return [
        len(better),
        len(better & (second - first)),
        len(better & (first - second)),
        len(second - first),
        len(first - second),
    ]


def by_pair(data):
    rows = []
    for role, entries in data.items():
        if role == "teacher":
            continue
        for i, cases in enumerate(t.panels()):
            outcomes = {k: summarize(rec, cases, i)[1] for k, rec in entries.items()}
            for prior, arm in (
                ("cut", "refrozen"),
                ("cut", "reflow"),
                ("refrozen", "reflow"),
            ):
                before, after = (entries[k]["errors"][i][0] for k in (prior, arm))
                rows.append(
                    row(
                        t.LABELS[role],
                        i + 1,
                        t.ARMS[prior],
                        t.ARMS[arm],
                        *matched_errors(before, after, outcomes[prior], outcomes[arm]),
                    )
                )
    return rows


def partition(record, cases):
    hits, pairs = t.outcome(record, cases)
    rows = record["rows"]
    same = changed = repeated = 0
    for i in range(0, len(rows), 2):
        first, second = rows[i : i + 2]
        if cases[i].answer.casefold() == cases[i + 1].answer.casefold():
            raise ValueError("Pair does not require a different answer")
        if not (first[3] and second[3]):
            continue
        if first[1].casefold() == second[1].casefold():
            same += 1
            repeated += int(i in hits or i + 1 in hits)
        else:
            changed += 1
    return [
        len(cases) // 2 - same - changed,
        same,
        changed,
        len(pairs),
        len(hits),
        repeated,
    ]


def repeated_rows(data):
    for role, entries in data.items():
        for k, arm in entries.items():
            sets = [
                partition(v, cases)
                for v, cases in zip(arm["answers"], t.panels(), strict=True)
            ]
            yield row(
                t.LABELS[role],
                t.ARMS.get(k, "Reference"),
                *(sum(col) for col in zip(*sets, strict=True)),
            )


def history(parent, base, edited):
    return [
        len(parent),
        len(parent & base),
        len(parent & base & edited),
        len((parent - base) & edited),
        len(parent & (base - edited)),
        len(edited - parent - base),
        len(base - edited),
    ]


def recovery_rows(data):
    for role, entries in data.items():
        if role == "teacher":
            continue
        for i, cases in enumerate(t.panels()):
            wins = {k: summarize(arm, cases, i) for k, arm in entries.items()}
            for k in t.FIT:
                for group in ("all", *t.tr.bal.s.lessons.KINDS):
                    correct = [
                        wins[name][1] if group == "all" else wins[name][2][group]
                        for name in ("intact", "cut", k)
                    ]
                    if group != "all" and not any(correct):
                        continue
                    yield row(
                        t.LABELS[role], i + 1, t.ARMS[k], group, *history(*correct)
                    )


def teacher_rows(data):
    if "teacher" not in data:
        return []

    def pooled(arm):
        return {
            (i, j)
            for i, (sample, cases) in enumerate(
                zip(arm["answers"], t.panels(), strict=True)
            )
            for j in t.outcome(sample, cases)[1]
        }

    def breakdown(pairs):
        return [
            sum(t.panels()[i][2 * j].domain == name for i, j in pairs)
            for name in t.tr.bal.s.lessons.KINDS
        ]

    ref = pooled(data["teacher"]["teacher"])
    rows = []
    for role, entries in data.items():
        if role == "teacher":
            continue
        base = pooled(entries["cut"])
        for k, arm in entries.items():
            success = pooled(arm)
            keep, miss, gain, loss = transfers(ref, base, success)
            rows.append(
                row(
                    t.LABELS[role],
                    t.ARMS[k],
                    len(success),
                    keep,
                    miss,
                    len(success - ref),
                    *([gain, loss] if k in t.FIT else ["–", "–"]),
                    *(
                        f"{n}/{total}" if total else "–"
                        for n, total in zip(
                            breakdown(ref & success), breakdown(ref), strict=True
                        )
                    ),
                )
            )
    return [
        "Which 120B successes survive? The two panels are pooled by case identity. Extra counts pairs solved only by the student relative to this reference. Gained and lost compare the same teacher successes with the unmodified cut. The last four columns give the overlap divided by the teacher’s successes in each skill. A dash means the comparison does not apply or the teacher solved no pairs in that skill. The 120B model supplied training demonstrations for calibration. Each intact student supplied its own activation targets.",
        "",
        "| Model | Fit | Solved /128 | Teacher kept | Missed | Extra | Gained | Lost | Balance | Order | Grid | Evidence |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    data = {r: t.checked(r) for r in t.LABELS if t.marker(r).exists()}
    if not data:
        return []
    rows, errors, costs, gains = [], [], [], []
    for i, cases in enumerate(t.panels()):
        panel = i + 1
        ref = (
            summarize(data["teacher"]["teacher"], cases, i)[1]
            if "teacher" in data
            else None
        )
        for role, entries in data.items():
            model = t.LABELS[role]
            teacher = role == "teacher"
            outcomes = {k: summarize(v, cases, i) for k, v in entries.items()}
            if not teacher:
                n, effect, low, high = t.r.t.contrast(
                    *(entries[arm]["errors"][i] for arm in t.FIT)
                )
                errors.append(
                    row(model, panel, n, f"{effect:+.4f}", f"{low:+.4f} to {high:+.4f}")
                )
            for key, record in entries.items():
                name = "Reference" if teacher else t.ARMS[key]
                hits, pairs, tasks = outcomes[key]
                ratio = "–"
                if not teacher:
                    diff, den = record["errors"][i]
                    ratio = f"{math.sqrt(sum(diff) / sum(den)):.4f}"
                    for prior in (
                        ("intact",)
                        if key == "cut"
                        else ("intact", "cut")
                        if key in t.FIT
                        else ()
                    ):
                        old = outcomes[prior][1]
                        gains.append(
                            row(
                                model,
                                panel,
                                name,
                                t.ARMS[prior],
                                len(pairs - old),
                                len(old - pairs),
                                *transfers(ref, old, pairs),
                            )
                        )
                    if i == 0:
                        costs.append(
                            row(
                                model,
                                name,
                                f"{record['parameters']:,}",
                                f"{record['peak'] / 2**20:,.1f}",
                                *(f"{s['seconds']:.1f}" for s in record["answers"]),
                            )
                        )
                rows.append(
                    row(
                        model,
                        panel,
                        name,
                        ratio,
                        len(hits),
                        len(pairs),
                        *(
                            len(tasks[d])
                            for d in ("balance", "order", "grid", "evidence")
                        ),
                    )
                )
    return [
        "### Does the projection repair transfer to separate students?",
        "",
        "The [transfer protocol](ACTIVATIONS.md#does-the-projection-repair-transfer-to-separate-students) removes one quarter of each feed-forward layer using the checkpoint’s own activation ranking. The full output projection is then refitted from either intact or progressively repaired inputs. Only the originals supply target activations. The 120B model is a behavioral reference. The checkpoints share one family. These are in-memory BF16 trials.",
        "",
        "Each new panel has 64 pairs. Both generated answers must be correct within 24 tokens each. Each skill has 16 pairs. Evidence is supplied. Error is the norm of the discrepancy in the final hidden-state change divided by the norm of the intact change, measured before any answer tokens.",
        "",
        "| Model | Set | Fit | Error | Singles /128 | Pairs /64 | Balance | Order | Grid | Evidence |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "How much of the single-answer score comes from repeating an answer? Every pair requires different answers. Across both sets, the first three counts partition the 128 pairs. Unfinished means at least one response timed out. Same and different require two completed responses. The final column counts correct individual answers from pairs where both responses were the same, after trimming and folding case. These answers cannot establish that the model responded correctly to the premise change.",
        "",
        "| Model | Fit | Unfinished | Same | Different | Pairs correct | Singles correct | Correct from same reply |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *repeated_rows(data),
        "",
        *teacher_rows(data),
        "How many original successes came back? Original refers to the uncompressed student. Survived counts original successes that remained after the cut. Kept and broken split those survivors after the refit. Recovered counts the original successes lost to the cut and restored by the refit. New counts pairs missed by both prior models. All lost counts every regression from the cut. Skill rows with no successes at any stage are omitted.",
        "",
        "| Model | Set | Fit | Skill | Original | Survived | Kept | Recovered | Broken | New | All lost |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *recovery_rows(data),
        "",
        "Positive reductions favor fitting on repaired inputs over fitting on intact inputs. Intervals resample complete pairs 2,000 times within skill and difficulty. They describe problem variation within a checkpoint.",
        "",
        "| Model | Set | Lower error /64 | Reduction | Descriptive 95% interval |",
        "|---|---:|---:|---:|---|",
        *errors,
        "",
        "The first two counts compare all pairs against the named baseline. The final four track the same successes as the 120B teacher. A dash indicates a pending reference.",
        "",
        "| Model | Set | Fit | Compared with | Gained | Lost | Teacher kept | Missed | Gained | Lost |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
        *gains,
        "",
        "Does lower activation error predict better decisions on the same questions? This exploratory comparison counts pairs with strictly smaller squared error. The next two columns restrict gains and losses to those pairs. The final two include all 64 pairs. Small numbers of successful pairs limit what we can infer.",
        "",
        "| Model | Set | From | To | Lower error /64 | Gained there | Lost there | All gained | All lost |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
        *by_pair(data),
        "",
        "Counts cover the text model. Peak allocated GPU memory includes experimental controls held in the same process. Batch times cover generation on all 128 prompts per set. These measurements cannot establish standalone file size or deployment memory.",
        "",
        "| Model | Fit | Parameters | Experiment peak MiB | Set 1 seconds | Set 2 seconds |",
        "|---|---|---:|---:|---:|---:|",
        *costs,
        "",
    ]
