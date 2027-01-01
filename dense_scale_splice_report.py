"""Distinguish first-layer effects, interactions, token probes and free decisions."""

import dense_scale_minimax_report as mm
import dense_scale_splice_trial as trial
from dense_channel_report import table
from followups import row

evaluation, d, c, source = trial.evaluation, trial.d, trial.c, trial.source
TITLE = "**How much of the later error comes from the first cut?**"


def contrasts():
    for n in d.s.CUTS:
        for before, after in (
            ("carry", "restore"),
            ("joint", "inject"),
            ("joint", "restore"),
            ("carry", "inject"),
        ):
            yield before + str(n), after + str(n)


def effects(values, n):
    repair, harm, interaction = evaluation.contrast(values, n)
    excess = values["carry" + str(n)] - values["joint" + str(n)]
    return repair, harm, interaction, repair / excess if excess > 0 else None


def passes(panels):
    if len(panels) != 2:
        raise ValueError("Both panels required")
    return (
        all(a > 0 and b > 0 for a, b, _, _ in panels),
        all(x is not None and x >= 0.5 for _, _, _, x in panels),
    )


def local():
    results = evaluation.checked()
    info = d.checked(verify=True)["refs"]
    measured = []
    deltas = []
    diagnostic = []
    counts = []
    summary = []
    for n in d.s.CUTS:
        panels = []
        for tag, data in results.items():
            vals = {}
            for key in ("joint", "carry", "restore", "inject"):
                m = key + str(n)
                cells = data["errors"][m]
                vals[m] = evaluation.score(cells)
                metrics = [data["early"][m], vals[m], *d.s.linear.profile(cells)]
                measured.append(row(m, tag, *(f"{x:.6f}" for x in metrics)))
            contrasts0 = effects(vals, n)
            panels.append(contrasts0)
            fraction = contrasts0[3]
            for label, change, (lo, hi) in zip(
                ("repair", "harm", "interaction"),
                contrasts0[:3],
                data["ranges"][str(n)],
                strict=True,
            ):
                pct = (
                    f"{100 * fraction:.1f}%"
                    if label == "repair" and fraction is not None
                    else "–"
                )
                deltas.append(
                    row(
                        n, tag, label, f"{change:+.6f}", f"{lo:+.6f}", f"{hi:+.6f}", pct
                    )
                )
        signs, half = passes(panels)
        status = "passed" if signs else "failed"
        extent = "passed" if half else "failed"
        summary.extend(
            [
                f"Width {n} {status} the reciprocal direction test and {extent} the half-recovery check across both panels.",
                "",
            ]
        )
    for m in d.ARMS:
        donor, body = d.SOURCES[m]
        counts.append(row(m, donor, body, info[m]["parameters"], info[m]["bytes"]))
    for m, x in results["replication"]["tokens"].items():
        diagnostic.append(row(m, *x))
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-the-first-physical-cut-cause-the-later-loss). Each file takes its first feed-forward weights and adapter from the donor. All remaining bytes match the body. Reversing the exchange recovered the original file fingerprints.",
        "",
        *table("File/Donor/Body/Parameters/Bytes", counts, 3),
        "The first feed-forward input matched the parent and the second matched the donor for every hybrid. The original prompt recordings matched the previous study for every shared file. Repeated prompts and reloading the uncut parent matched exactly. Each panel contains 24 question pairs and 24 evidence pairs. The replication draws questions from the signed edit comparison and uses new synthetic evidence subjects.",
        "",
        "Early measures relative squared error at the second feed-forward input, averaged over six positions. Mean covers four views of the normalized layer 23 input. Lower is better.",
        "",
        *table(
            "File/Panel/Early/Mean/Question/Premise change/Evidence/Evidence change",
            measured,
            2,
        ),
        "Repair is Carry minus Restore. Harm is Inject minus Joint. Positive means the first Carry cut increased error in that comparison. Interaction is repair minus harm. Fraction divides repair by the excess of Carry over Joint when positive. Width is the mean number of removed groups per edited layer. The exploratory central 95% ranges resample 24 problems and 12 original or 24 replication evidence subjects as whole units 4,000 times.",
        "",
        *table("Width/Panel/Effect/Mean/Low/High/Fraction", deltas, 3),
        *summary,
        "First-token diagnostic on the replication. A pair requires both first choices to be correct. Evidence measures the first token of the next action given the simulated history. No generation or tool-use credit is awarded here.",
        "",
        *table(
            "File/Answers of 48/Pairs of 24/Actions of 48/Pairs of 24", diagnostic, 1
        ),
    ]


def decisions(name):
    stage = trial.stage(name)
    if not stage.marker(c.RESET).is_file():
        return []
    qs, teacher, docs = mm.old.references(name)
    for model, files in (
        (source, d.s.REFS),
        (trial.prior, ("carry7", "carry14")),
        (trial, d.ARMS),
    ):
        panel = model.stage(name)
        panel.checked(c.RESET)
        docs.update({m: panel.checked(m) for m in files})
    z = d.j.d.previous.isolate(mm)
    z.comparisons = contrasts
    return z.scores(name, qs, teacher, docs)[0]


def tools():
    entry = mm.entry
    if not entry.tools.available(trial.experiment().panel(trial.TOOLS)):
        return []
    refs = entry.tools.refs()
    docs = {m: refs[m] for m in ("padded", "fit")}
    for model, files in (
        (source, d.s.REFS),
        (trial.prior, ("carry7", "carry14")),
        (trial, d.ARMS),
    ):
        panel = model.experiment().panel(trial.TOOLS)
        docs.update(entry.tools.tools_for(panel, files))
    goal = entry.dense_report.teacher()[1]
    moves, costs = [], []
    for m, (_, (_, doc)) in docs.items():
        data = doc["data"]
        seconds = sum(data[k]["seconds"] for k in ("first", "second"))
        costs.append(row(m, f"{sum(data['buffers'].values()):.2f}", f"{seconds:.2f}"))
    for a, b in contrasts():
        for task in ("search", "reading"):
            before, after = (docs[m][1][0][task] for m in (a, b))
            moves.append(
                row(
                    a,
                    b,
                    task,
                    len(goal[task]),
                    *entry.retained(before, after, goal[task]),
                )
            )
    return [
        "Independent simulated searches and readings after reloading. The student has the short action budget.",
        "",
        *entry.tools.action_rows(docs),
        *table(
            "From/To/Task/Teacher/Before/After/Shared/Gained/Lost/Neither", moves, 3
        ),
        "Reported buffers and generation time across both tasks.",
        "",
        *table("File/MiB/Seconds", costs, 1),
    ]


def report():
    if not evaluation.READY.is_file():
        return []
    lines = local()
    for name in trial.MODES[:-1]:
        lines.extend(decisions(name))
    rows = tools()
    return lines + (
        rows or ["The independent reasoning and tool comparison is incomplete.", ""]
    )
