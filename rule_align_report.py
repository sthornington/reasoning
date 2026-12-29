"""Score exact answers independently of the fitted rank-one gate response."""

import rule_align_trial as trial
from followups import row
from signed_transfer import answers
from timed_report import change

a, t = trial.a, trial.t


def decisions(panel, case, k, base, new, target):
    original = t.e.pairs(base)
    current = t.e.pairs(new)
    before = target & original
    after = target & current
    return row(
        panel,
        case,
        k,
        len(original),
        len(current),
        *change(original, current),
        len(target),
        len(after),
        len(target - current),
        len(after - before),
        len(before - after),
    )


def guards(k, before, after):
    result = []
    for key in trial.GUARDS:
        base = {i for i, s in enumerate(before[key]) if s == "correct"}
        now = {i for i, s in enumerate(after[key]) if s == "correct"}
        result.append(
            row(
                k,
                key,
                len(before[key]),
                len(base),
                len(now),
                len(now - base),
                len(base - now),
            )
        )
    return result


def matched(panel, label, k, target, baseline, aligned):
    a, b = t.e.pairs(baseline), t.e.pairs(aligned)
    return row(
        panel, label, k, len(a), len(b), *change(a, b), *change(a & target, b & target)
    )


def report():
    if not a.DONE.exists():
        return []
    data = a.checked()
    cfg = a.read(a.DONE)["config"]
    lines = []
    for panel in ("fit", *a.TEST):
        for k in ("original", *a.METHODS):
            vals = data["errors"][panel][k]
            lines.append(row(panel, k, *(f"{v:.4f}" for v in vals)))
    result = [
        "### Can we store the gate correction in the smaller model?",
        "",
        "The [gate fit](ACTIVATIONS.md#can-a-single-gate-direction-recover-the-short-instruction-response) changes 24 rows of the final gate in the signed 2.69B file. Each half of those rows gets one common update with opposite signs before four-bit packing. Same targets the brief gate response under the requested rule, pooled takes the average under both rules and opposite exchanges them. Training uses 128 pairs solved by the 120B teacher in the first two panels. The gate targets come from the student. Both later panels are checks on the fit, though earlier experiments used the same puzzles.",
        "",
        f"Each file contains {cfg['parameters']:,} parameters in {cfg['bytes']:,} bytes. We verify all bytes outside the selected rows. Errors measure the root mean square of the change in the signed gate response. Extended compares the packed gate under the longer instruction with the original gate under the short instruction. Brief and Protected measure unintended changes under the short instruction and at 216 other positions.",
        "",
        "| Panel | Edit | Extended | Brief | Protected |",
        "|---|---|---:|---:|---:|",
        *lines,
        "",
    ]
    if not trial.marker("original").exists():
        return result

    teachers = {
        label: answers(
            t.PANELS[label].questions(),
            t.PANELS[label].checked("teacher", 768)[0]["rows"],
        )
        for label in a.TEST
    }
    values = []
    control = []
    comparisons = []
    same = {}
    runtime = []
    doc = trial.checked("original")
    baseline = doc["modes"]["10"]["scores"]
    restored = False
    for k in trial.FILES:
        if not trial.marker(k).exists():
            continue
        run = doc if k == "original" else trial.checked(k)
        out = run["modes"]["10"]
        runtime.append(
            row(
                k,
                "Short replies",
                out["tokens"],
                f"{out['seconds']:.2f}",
                f"{sum(run['buffers'].values()):,.2f}",
                out["state"],
            )
        )
        if k == "restore":
            restored = True
            continue
        new = out["scores"]
        if k != "original":
            control.extend(guards(k, baseline, new))
        for panel, teacher in teachers.items():
            for suffix, label in (("", "Brief"), (" extended", "Extended")):
                tag = panel + suffix
                if k == "same":
                    same[tag] = new[tag]
                elif k in ("opposite", "pooled"):
                    comparisons.append(
                        matched(panel, label, k, teacher, new[tag], same[tag])
                    )
                values.append(
                    decisions(panel, label, k, baseline[tag], new[tag], teacher)
                )
            if k == "original" or not trial.marker(k, panel).exists():
                continue
            long = trial.checked(k, panel)
            old = trial.d.checked(panel)
            answer = long["modes"]["10"]
            values.append(
                decisions(
                    panel,
                    "768 tokens",
                    k,
                    old["modes"]["10"]["scores"],
                    answer["scores"],
                    teacher,
                )
            )
            runtime.append(
                row(
                    k,
                    panel + " 768",
                    sum(answer["lengths"]) + sum(item[2] for item in long["work"]),
                    f"{long['seconds'] + answer['seconds']:.2f}",
                    f"{sum(long['buffers'].values()):,.2f}",
                    long["state"],
                )
            )
    result.extend(
        [
            "Complete pairs out of 72, requiring both replies to match in full. The student doubles the same 24 up responses at the first answer token in every comparison. Brief and Extended both use 24 tokens without a calculation. The separate 768-token trials include independent calculations. Original is the signed student with the same schedule. Intervals resample twelve groups of names. The last five columns compare with the teacher at 768 tokens. The two short conditions measure overlap at unequal budgets.",
            "",
            "| Panel | Prompt | Gate | Original | Edited | Gained | Lost | Net 95% interval | Teacher | Kept | Missed | Gained | Lost |",
            "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
            *values,
            "",
        ]
    )
    if comparisons:
        result.extend(
            [
                "The following comparisons take the control fit as the reference and the aligned gate as the candidate. The last three columns restrict changes to pairs the teacher solved at 768 tokens.",
                "",
                "| Panel | Prompt | Control | Control pairs | Aligned pairs | Gained | Lost | Net 95% interval | Teacher gains | Teacher losses | Net 95% interval |",
                "|---|---|---|---:|---:|---:|---:|---|---:|---:|---|",
                *comparisons,
                "",
            ]
        )
    if control:
        result.extend(
            [
                "The short controls count independent replies, including one-turn requests. They cannot establish complete search performance.",
                "",
                "| Gate | Task | Cases | Original | Edited | Gained | Lost |",
                "|---|---|---:|---:|---:|---:|---:|",
                *control,
                "",
            ]
        )
    import rule_forecast_report

    restore = (
        "A new load of the signed file reproduced all response records after testing the three edits."
        if restored
        else "The final independent reload of the signed file is pending."
    )
    return (
        result
        + [
            "Each short run uses all 732 prompts. Long runs use 144 prompts each. Timings exclude loading and include only the first-token schedule and any calculation. State counts the host bytes for switching up rows. Each process verifies restored rows and repeats its initial tokens. "
            + restore,
            "",
            "| File | Run | Tokens | Seconds | GPU buffers MiB | State bytes |",
            "|---|---|---:|---:|---:|---:|",
            *runtime,
            "",
        ]
        + (rule_forecast_report.report(baseline, same) if same else [])
    )
