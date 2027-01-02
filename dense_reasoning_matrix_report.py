"""Aggregate isolated changes, joint replay and actual deployment separately."""

import dense_reasoning_matrix as m
import dense_three_action_exit_report as prior
from dense_channel_report import table
from followups import row

b, d = m.b, m.d
ANCHOR = "can-isolated-rounding-predict-which-matrices-need-precision"


def milestones():
    yield d.DONE
    for arm in d.ARMS:
        yield m.study().marker(arm, m.MODE)


def drift(data):
    plans, impacts = [], []
    for arm in d.ARMS:
        layout = data["layouts"][arm]
        for offset, name in enumerate(d.PROJ):
            bits = layout[offset::3]
            plans.append(row(arm, name, *(bits.count(k) for k in d.BITS)))
        for j, sample in enumerate(("fit", "check")):
            selected = [
                item[d.BITS.index(bit)][j]
                for item, bit in zip(data["rows"], layout, strict=True)
            ]
            joint = data["combined"][arm][j]
            impacts.append(
                row(
                    arm,
                    sample,
                    *(f"{sum(v[k] for v in selected):.5f}" for k in (0, 1)),
                    *(f"{v:.5f}" for v in joint[:2]),
                    joint[2],
                )
            )
    return [
        f"**Can isolated rounding predict which matrices need precision?** [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Allocate exactly five bits per coefficient on average. Self minimizes divergence from the original student's next-token probabilities. Teacher minimizes the increase in loss on complete teacher replies. Shuffled permutes the self allocation within each projection type. Uniform5 puts five bits everywhere in the feed-forward blocks.",
        "",
        *table("Allocation/Matrix/Four bits/Five bits/Six bits", plans, 2),
        "Each set includes 124 steps on 56 teacher responses. Predicted changes add the 78 separate measurements. Joint changes measure the actual simultaneous intervention with original attention and embeddings. KL measures divergence from the unmodified model. Loss measures change in negative log probability of the next teacher token. Both are nats per step. Flips count changes of the top token. Only the fit rows were used to select precision.",
        "",
        *table(
            "Allocation/Set/Predicted KL/Predicted loss/Joint KL/Joint loss/Flips",
            impacts,
            2,
        ),
    ]


def report(assessment):
    if not d.DONE.exists():
        return []
    summaries = drift(d.checked())
    unit = m.study()
    files = [k for k in d.ARMS if unit.marker(k, m.MODE).is_file()]
    if not files:
        return summaries
    cohort = b.test.cohort()
    teacher = {s: cohort.reference(s).checked(b.LONG) for s in b.FORMS}
    goal = prior.outcomes(teacher, b.FORMS, b.q.N)[1]
    groups = {}
    totals, detail, costs, deltas = [], [], [], []
    for arm in ("original", *files):
        if arm == "original":
            values = {s: b.checked(b.SMALL, s, m.MODE) for s in b.FORMS}
        else:
            info = unit.validated(arm, m.MODE)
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
            values = {s: unit.stage(arm, s).checked(m.MODE) for s in b.FORMS}
        groups[arm] = prior.outcomes(values, b.FORMS, b.q.N)[1] & goal
        total, skills, _ = assessment(arm, b.FORMS, cohort.panel, values, teacher)
        totals.append(total)
        detail.extend(skills)
    for arm in files:
        for ref in ("original", d.FLAT, d.SHUFFLE):
            if arm != ref and ref in groups:
                deltas.append(
                    row(arm, ref, *prior.difference(groups[ref], groups[arm], b.q.N))
                )
    return [
        *summaries,
        "Physical deployment with the same precision plan but five-bit attention and a six-bit token table. Reconstruct the independent text file, expand it to BF16 and generate under all three wordings. Compare only against teacher successes for the gain and loss table.",
        "",
        *table("File/Parameters/Bytes/Package/Peak CUDA bytes/Load seconds", costs, 1),
        *table(
            "File/Forms/Calls/Tokens/Limit/Seconds/Right/Teacher right/Kept/Lost/Pairs/Teacher pairs/Kept/Lost",
            totals,
            1,
        ),
        *table("File/Reference/Both/Gained/Lost/Net/Low/High", deltas, 2),
        *table(
            "File/Forms/Skill/Teacher pairs/Kept/Wrong move/Wrong answer/Limit/Other format",
            detail,
            3,
        ),
    ]
