"""Compare calibration error, hybrid interventions and independent model files."""

import dense_reasoning_components as c
import dense_reasoning_mixed as m
import dense_reasoning_overlap as overlap
import dense_reasoning_transfer as repeat
import dense_three_action_exit_report as prior
from dense_channel_report import table
from followups import row

t, b, r, z = m.t, m.b, m.r, m.z
n = t.n
ANCHOR = "can-we-move-bits-to-the-columns-that-need-them"
TOTAL = "Model/Forms/Calls/Tokens/Limit/Seconds/Right/Teacher right/Kept/Lost/Pairs/Teacher pairs/Kept/Lost"


def milestones():
    yield from overlap.milestones()
    yield n.DONE
    yield t.DONE
    yield c.DONE
    yield repeat.DONE
    for arm in t.ARMS:
        yield m.study().marker(arm, m.MODE)


def estimates():
    source = n.checked()["layers"]
    denom = [sum(layer[z.UNIFORM][j] for layer in source) for j in range(3)]
    trials = []
    for arm in n.KINDS:
        rel = [sum(layer[arm][j] for layer in source) / d for j, d in enumerate(denom)]
        trials.append(
            row(
                arm,
                *(f"{x:.4f}" for x in rel),
                *(
                    sum(layer[arm][j] < layer[z.UNIFORM][j] for layer in source)
                    for j in (0, 1)
                ),
            )
        )
    trades = []
    if t.DONE.exists():
        fit = t.checked()["layers"]
        for arm in t.ARMS:
            k = sum(layer[arm][0] for layer in fit)
            rel = [
                sum(
                    a[arm][j + 1] * o[z.UNIFORM][j]
                    for a, o in zip(fit, source, strict=True)
                )
                / denom[j]
                for j in (0, 1)
            ]
            trades.append(
                row(
                    arm,
                    k,
                    r.WIDTH * r.DEPTH - 2 * k,
                    k,
                    *(f"{x:.4f}" for x in rel),
                    *(sum(layer[arm][j] < 1 for layer in fit) for j in (1, 2)),
                )
            )
    return [
        f"**Can we move bits to the columns that need them?** [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "These are calibration estimates for the down projections only. Lower is better. Each error is a ratio of totals relative to four bits throughout. Live weights squared reconstruction error by activation energy. Signal weights relative squared error by sensitivity to changes in teacher decisions. Raw measures squared error alone. The last two columns count layers improving on uniform out of 26. Neither estimate measures reasoning.",
        "",
        "Fixed splits put half the columns at five bits and half at three. Weighted sorts by the estimated live error saved when a column goes from three bits to five.",
        "",
        *table("Fixed split/Live/Signal/Raw/Live wins/Signal wins", trials, 1),
        "Adaptive splits also allow four bits. Balanced gives the two normalized errors equal weight within each layer. Random uses its counts. Each three-bit column pays for one five-bit column in the same layer.",
        "",
        *table(
            "Adaptive split/Three bits/Four bits/Five bits/Live/Signal/Live wins/Signal wins",
            trades,
            1,
        ),
    ]


def components(assessment):
    if not c.DONE.exists():
        return []
    data = c.checked()
    cohort = b.test.cohort()
    teacher = {c.FORM: cohort.reference(c.FORM).checked(b.LONG)}
    totals, margins = [], []
    for s in c.SOURCES:
        name = c.label(s)
        vals = {c.FORM: c.paired(s)}
        totals.append(assessment(name, [c.FORM], cohort.panel, vals, teacher)[0])
        scores = [data[name][key] for key in (r.VERIFY, r.REPEAT)]
        margins.append(
            row(
                name,
                *(f"{sum(panel) / len(panel):.5f}" for panel in scores),
                *(sum(x > 0 for x in panel) for panel in scores),
            )
        )
    return [
        "Component interventions in the direct 3B model on one wording. E1 changes the tied token table to six bits. A1 changes attention to five. Original, uniform and sensitive identify the feed-forward layers. Original keeps BF16. Uniform uses four bits. Sensitive uses the original five and three split on all three projections. Every version runs in BF16. The three endpoints must reproduce independent generations and the original must recover after restoration.",
        "",
        *table(TOTAL, totals, 1),
        "Mean preference for changing teacher choices in logit units and pairs with positive preference out of 24 on each diagnostic set.",
        "",
        *table("Model/First/Second/First positive/Second positive", margins, 1),
    ]


def physical(assessment):
    unit = m.study()
    finished = [arm for arm in t.ARMS if unit.marker(arm, m.MODE).exists()]
    if not finished:
        return []
    forms = b.FORMS
    cohort = b.test.cohort()
    teacher = {s: cohort.reference(s).checked(b.LONG) for s in forms}
    goal = prior.outcomes(teacher, forms, b.q.N)[1]
    totals, skills, costs, moves = [], [], [], []
    pairs = {}

    def collect(label, values):
        total, detail, _ = assessment(label, forms, cohort.panel, values, teacher)
        totals.append(total)
        skills.extend(detail)
        pairs[label] = prior.outcomes(values, forms, b.q.N)[1] & goal

    collect("original", {s: b.checked(b.SMALL, s, m.MODE) for s in forms})
    for arm in (z.UNIFORM, *finished):
        study = z if arm == z.UNIFORM else unit
        info = study.validated(arm, m.MODE)
        costs.append(
            row(
                arm,
                info["parameters"],
                info["weights"],
                info["package"],
                info["peak"],
                f"{info['load']:.1f}",
            )
        )
        collect(arm, {s: study.stage(arm, s).checked(m.MODE) for s in forms})
    for arm in finished:
        for ref in ("original", z.UNIFORM, t.SHAM):
            if ref != arm and ref in pairs:
                moves.append(
                    row(arm, ref, *prior.difference(pairs[ref], pairs[arm], b.q.N))
                )
    return [
        "Independent files with four-bit gate and up projections and variable precision in the down projections. Every model answers directly under three wordings. Package includes the tokenizer. Peak counts CUDA allocations while reloading and using the BF16 text model. Load time is separate from generation time.",
        "",
        *table(
            "File/Parameters/Weight bytes/Package bytes/Peak CUDA bytes/Load seconds",
            costs,
            1,
        ),
        *table(TOTAL, totals, 1),
        *table(
            "File/Reference on teacher pairs/Both/Gained/Lost/Net/Low/High", moves, 2
        ),
        *table(
            "File/Forms/Skill/Teacher pairs/Kept/Wrong move/Wrong answer/Limit/Other format",
            skills,
            3,
        ),
    ]


def report():
    from dense_reasoning_report import assessment

    if not n.DONE.exists():
        return []
    return [
        *estimates(),
        *components(assessment),
        *physical(assessment),
        *transfer(assessment),
        *overlap.report(assessment),
    ]


def transfer(assessment):
    if not repeat.DONE.exists():
        return []
    repeat.checked()
    forms = b.FORMS
    cohort = repeat.cohort()
    teacher = {s: cohort.reference(s).checked(b.LONG) for s in forms}
    goal = prior.outcomes(teacher, forms, b.q.N)[1]
    totals, breaks, changes = [], [], []
    pairs = {}
    for arm in repeat.ARMS:
        values = {s: repeat.stage(arm, s).checked(repeat.MODE) for s in forms}
        total, detail, _ = assessment(arm, forms, cohort.panel, values, teacher)
        totals.append(total)
        breaks.extend(detail)
        pairs[arm] = prior.outcomes(values, forms, b.q.N)[1] & goal
    for arm in repeat.ARMS:
        if arm != repeat.e.MATCH:
            changes.append(
                row(arm, *prior.difference(pairs[arm], pairs[repeat.e.MATCH], b.q.N))
            )
    return [
        "**Does the frozen layer 18 edit transfer to separate problems?** [Protocol](ACTIVATIONS.md#can-the-layer-18-signal-guide-a-useful-weight-edit).",
        "",
        "Earlier teacher recordings on separate problems, with three wordings. The same original and four sets of stored columns were tested without refitting. No request overlaps training, margin checks or the initial generation comparison. The change table compares the aligned edit with each reference on teacher pairs only.",
        "",
        *table(TOTAL, totals, 1),
        *table("Reference/Both/Gained/Lost/Net/Low/High", changes, 1),
        *table(
            "File/Forms/Skill/Teacher pairs/Kept/Wrong move/Wrong answer/Limit/Other format",
            breaks,
            3,
        ),
    ]
