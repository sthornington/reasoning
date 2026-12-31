"""Results from real product-channel adapters, including zero and muted controls."""

import dense_switch_pair_trial as trial
import dense_switch_report as w
from dense_channel_report import table
from followups import row

a, v = trial.a, trial.v
s, c = a.s, a.c
START = "**Did the signed channels work during generation?**"


def report():
    if not a.READY.exists():
        return []
    b = trial.replay()
    doc = a.checked(verify=True)
    d = doc["diagnostics"]
    rows = [
        START
        + " [Two-channel deployment](ACTIVATIONS.md#can-the-two-signs-become-a-real-weight-edit). The pair uses the input to layer 23 in the 2.98B student. The nominal target applies to both answer margins. Padded adds zero updates. Muted suppresses the selected outputs. Positive and Negative write opposite versions of the same signal.",
        "",
        "Training estimates use frozen input states. Risk is the pair’s fraction of summed activation energy weighted by squared output column norm. Magnitude is the median absolute product. Error is the norm of the discrepancy after FP16 replacement divided by the positive target norm. This calculation omits later computation.",
        "",
        *table(
            "First/Second/Risk/Final RMS/Magnitude/Write norm/Muted error/Positive error/Negative error",
            [row(*doc["pair"], *(f"{z:.6g}" for z in d))],
            0,
        ),
    ]
    qs = s.study()[s.TEST]
    teacher = None
    if w.f.teacher.marker(s.TEST).exists():
        teacher = w.metrics(qs, w.f.teacher.checked(s.TEST)["rows"])
    totals, changes, costs, retained = [], [], [], []
    for mode in (v.SHORT, v.LONG):
        if not b.marker(c.RESET, mode).is_file():
            continue
        b.stage().checked(c.RESET, mode)
        base = v.old.checked(c.BASE, mode)
        original = w.metrics(qs, base["rows"])
        for m in (c.BASE, *a.MODES):
            data = b.stage().checked(m, mode)
            ref = a.deployment(m)[1]
            costs.append(
                row(
                    m,
                    mode,
                    ref["parameters"],
                    ref["bytes"],
                    sum(z[2] for z in data["rows"]),
                    f"{sum(data['buffers'].values()):.2f}",
                    f"{data['seconds']:.3f}",
                    sum(
                        v[1] != u[1]
                        for v, u in zip(base["rows"], data["rows"], strict=True)
                    ),
                )
            )
            for family, (stats, pairs) in w.metrics(qs, data["rows"]).items():
                totals.append(row(m, mode, family, stats[0], stats[1], *stats[3:]))
                if m == c.BASE:
                    continue
                for code in ("word", "letters", "both"):
                    before, after = original[family][1][code], pairs[code]
                    changes.append(
                        row(
                            m,
                            mode,
                            family,
                            code,
                            len(before),
                            len(after),
                            len(before & after),
                            len(after - before),
                            len(before - after),
                        )
                    )
                    if teacher:
                        gold = teacher[family][1][code]
                        retained.append(
                            row(
                                m,
                                mode,
                                family,
                                code,
                                len(gold),
                                *w.earlier.retained(before, after, gold),
                            )
                        )
    if totals:
        rows += [
            "Full generation, after exact rollback. Pooled excludes switches. Letters requires both opposite questions under both assignments, Both also requires the word answers, and Complete requires both versions of the premise in all codes.",
            "",
            *table(
                "File/Mode/Family/Asked/Valid/Right/Word/AB/BA/Letters/Both/Complete",
                totals,
                3,
            ),
            "Costs include both files, reported buffers and generation time without startup. Changed counts final replies that differ from the original.",
            "",
            *table("File/Mode/Parameters/Bytes/Tokens/MiB/Seconds/Changed", costs, 2),
            "Change on the same pairs compared with Eight.",
            "",
            *table("File/Mode/Family/Code/Before/After/Both/Gained/Lost", changes, 4),
        ]
    if retained:
        rows += [
            "Retention among 120B successes. Direct allows the student 24 tokens. Reserve matches the teacher’s 768-token allowance.",
            "",
            *table(
                "File/Mode/Family/Code/Teacher/Before/After/Both/Gained/Lost/Neither",
                retained,
                4,
            ),
        ]
    if b.marker(c.RESET, v.TOOLS).is_file():
        import dense_report

        tool = b.stage().t
        tool.tool_checked(c.RESET)
        gold = dense_report.teacher()[1]
        base = tool.tool_checked(c.BASE)[0]
        tests = []
        for m in a.MODES:
            scores, record = tool.tool_checked(m)
            data = record["data"]
            for k in ("search", "reading"):
                tests.append(
                    row(
                        m,
                        k,
                        len(gold[k]),
                        len(scores[k]),
                        *w.earlier.retained(base[k], scores[k], gold[k]),
                        f"{sum(data['buffers'].values()):.2f}",
                        f"{sum(data[l]['seconds'] for l in ('first', 'second')):.2f}",
                    )
                )
        rows += [
            "Independent tool and supplied-reading tests after exact trajectory rollback. Reported buffers and time include both tests.",
            "",
            *table(
                "File/Task/Teacher/Solved/Before/After/Both/Gained/Lost/Neither/MiB/Seconds",
                tests,
                2,
            ),
        ]
    return rows
