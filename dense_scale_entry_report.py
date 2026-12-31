"""Report interventions, compiled weights and independent generation separately."""

from statistics import mean

import dense_report
import dense_scale_entry_audit as audit
import dense_scale_entry_trial as trial
import dense_scale_offset_report as tools
import dense_scale_teacher_retention as ledger
from dense_channel_report import table
from dense_joint_report import retained
from followups import row

d, t, c, q, r = trial.d, trial.t, trial.c, ledger.q, ledger.scoring
e = d.e
START = "**Where can a common residual shift restore work starts?**"


def rates(records):
    end = sum(k == 2 for k, _ in records)
    close = sum(k == 35 for k, _ in records)
    return [
        len(records),
        end,
        close,
        len(records) - end - close,
        mean(v for _, v in records),
    ]


def measures():
    e.checked(e.BACK, verify=True)
    src = e.checked(e.SCAN, verify=True)
    selected = src["chosen"]
    scan = src["rows"]
    rows = []
    baseline = mean(v[0][1] for v in scan)
    for i, site in enumerate(("base", "self", *e.SITES, "restore")):
        *freq, margin = rates([v[i] for v in scan])
        rows.append(row(site, *freq, f"{margin:.4f}", f"{baseline - margin:.4f}"))
    held = e.checked(e.HELD, verify=True)["rows"]
    groups = {
        "uncut": [v[0] for v in e.checked(e.PARENT, verify=True)["rows"][-3 * e.TEST :]]
    }
    groups.update({label: [r[i] for r in held] for i, label in enumerate(e.LABELS)})
    answers = e.inputs()[1]

    def sets(values):
        work, direct, end = (
            values[j : j + e.TEST] for j in range(0, len(values), e.TEST)
        )
        return (
            {k for k, (z, _) in enumerate(work) if z == 0},
            {k for k, (z, _) in enumerate(direct) if z == answers[k]},
            {k for k, (z, _) in enumerate(end) if z == 2},
        )

    summary, counts = [], []
    old = sets(groups["base"])
    for label, values in groups.items():
        *freq, margin = rates(values[: e.TEST])
        records = sets(values)
        summary.append(
            row(label, *freq, f"{margin:.4f}", len(records[1]), len(records[2]))
        )
        for name, x, z in zip(e.FIELDS, old, records, strict=True):
            counts.append(
                row(label, name, len(x), len(z), len(x & z), len(z - x), len(x - z))
            )
    return [
        START
        + " [Protocol](ACTIVATIONS.md#can-we-restore-the-signal-to-begin-work-inside-the-compressed-model). At each boundary we added the average work-opening residual difference from 144 training comparisons. The first test uses twelve other training groups with two premises per group. Gap is the logit of the end token minus the strongest competing token other than the work-field closer. A positive drop favors starting. The Start count excludes both closing and ending.",
        "",
        *table("Layer/Asked/End/Close/Start/Gap/Drop", rows, 1),
        f"Layer {e.SITES[selected]} gave the largest drop. Test it on 32 groups from the separate comparison tasks. Mean uses the training shift. Reverse negates it. Direct uses the average difference at a direct-answer prompt. Self writes back the input unchanged. Base and Restore are the unmodified compact model. The final two columns test separate inputs. Correct requires the exact first answer token and Stop requires ending after a supplied correct answer.",
        "",
        *table("Source/Asked/End/Close/Start/Gap/Correct/Stop", summary, 1),
        "Changes against the compact reference at each of the three positions. A start measures only the first token and receives no credit for problem solving.",
        "",
        *table("Source/Position/Before/After/Shared/Gained/Lost", counts, 2),
    ]


def comparisons():
    costs, scores, delta = [], [], []
    for name, mode in (
        (ledger.TAG, t.DIRECT),
        (ledger.TAG, t.LONG),
        (q.FIRST, t.DIRECT),
        (q.SECOND, t.DIRECT),
    ):
        z = (
            trial.sealed()
            if name == ledger.TAG
            else trial.experiment().panel(name).stage()
        )
        if not z.marker(c.RESET, mode).is_file():
            continue
        z.checked(c.RESET, mode)
        qs, base = ledger.early.load_panel(name)
        teacher = ledger.teacher(name)
        gold = teacher.checked(t.s.TEST)["rows"]
        if any(
            (p.uid, p.prompt, p.answer) != (v.uid, v.prompt, v.answer)
            for p, v in zip(qs, teacher.s.study()[t.s.TEST], strict=True)
        ):
            raise ValueError("Different teacher questions")
        ref = base["fit"] if mode == t.DIRECT else t.student().checked(c.BASE, t.LONG)
        docs = {"fit": ref, **{m: z.checked(m, mode) for m in d.ARMS}}
        if len({doc["tokens"] for doc in docs.values()}) != 1:
            raise ValueError("Prompt tokens changed")
        for m, doc in docs.items():
            actions = doc["rows"]
            costs.append(
                row(
                    name,
                    mode,
                    m,
                    sum(v[2] for v in actions),
                    sum(not v[3] for v in actions),
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
        families = {"all": {p.kind for p in qs}}
        if name == ledger.TAG:
            families.update({k: [k] for k in t.KINDS})
        for label, kinds in families.items():
            teacher_score = r.score(qs, gold, kinds)
            rec = {m: r.score(qs, v["rows"], kinds) for m, v in docs.items()}
            for m, (stats, _) in rec.items():
                scores.append(row(name, mode, label, m, *stats))
                if m == d.MEAN:
                    continue
                for unit, counts in r.movements(rec, m, d.MEAN, teacher_score):
                    delta.append(row(name, mode, label, m, unit, *counts))
    if not scores:
        return []
    return [
        "Generation after reloading the compiled files. Right and Wrong count premise reversals. Both requires both instructions at a fixed code. Complete requires all twelve replies. Direct allows 24 tokens. Reserve allows 768.",
        "",
        *table(
            "Panel/Mode/Family/File/Asked/Valid/Correct/Right/Wrong/Both/Complete",
            scores,
            4,
        ),
        "Change from each named file to Work on teacher successes. Shared counts the same successes.",
        "",
        *table(
            "Panel/Mode/Family/From/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither",
            delta,
            5,
        ),
        "Decoding costs exclude loading. MiB counts reported buffers.",
        "",
        *table("Panel/Mode/File/Tokens/Unfinished/MiB/Seconds", costs, 3),
    ]


def autonomous():
    b = trial.experiment().panel(q.TOOLS)
    if not tools.available(b):
        return []
    prior = tools.refs()
    docs = {m: prior[m] for m in ("padded", "fit")}
    docs.update(tools.tools_for(b, d.ARMS))
    goal = dense_report.teacher()[1]
    rows = []
    for m in d.ARMS:
        _, (scores, doc) = docs[m]
        raw = doc["data"]
        for original in ["fit"] if m != d.MEAN else sorted(set(docs) - {m}):
            for name in ("search", "reading"):
                rows.append(
                    row(
                        original,
                        m,
                        name,
                        len(goal[name]),
                        *retained(docs[original][1][0][name], scores[name], goal[name]),
                        f"{sum(raw['buffers'].values()):.2f}",
                        f"{sum(raw[k]['seconds'] for k in ('first', 'second')):.2f}",
                    )
                )
    return [
        "Autonomous searches without supplied commands, followed by the reading control. Right request requires the correct source and key.",
        "",
        *tools.action_rows(docs),
        "Changes on the teacher’s successes. Times include both tasks.",
        "",
        *table(
            "From/File/Task/Teacher/Before/After/Shared/Gained/Lost/Neither/MiB/Seconds",
            rows,
            3,
        ),
    ]


def report():
    if not e.marker(e.BACK).is_file():
        return []
    lines = measures()
    if not d.READY.is_file():
        return lines
    info = d.checked(verify=True)
    costs = [
        row(m, ref["parameters"], ref["bytes"], f"{info['rounding'][m]:.7f}")
        for m, ref in sorted(info["refs"].items())
    ]
    return [
        *lines,
        "All four exports use the same detector and rank. Work writes the selected mean at a strength determined by the detector. Reverse negates it. Answer uses the direct-state mean. Zero adds no signal. Error is output-vector rounding relative to the norm of the work mean.",
        "",
        *table("File/Parameters/Bytes/Error", costs, 1),
        "Root mean square error of the reloaded scalar detector on training inputs. The target is one for a work opening and zero elsewhere.",
        "",
        *table(
            "First/Middle/Previous/Work/Direct/End",
            [row(*[f"{v:.6f}" for v in info["rms"]])],
            0,
        ),
        *comparisons(),
        *audit.report(),
        *autonomous(),
    ]
