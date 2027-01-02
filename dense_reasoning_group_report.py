"""Compare projection grouping on the original and repeat generation panels."""

import dense_reasoning_group as g
import dense_reasoning_repack as repeat
import dense_three_action_exit_report as prior
from dense_channel_report import table
from followups import row

ANCHOR = "can-sorting-the-down-projection-preserve-decisions-at-four-bits"
b, test, z = g.b, g.test, g.z


def milestones():
    for panel in test.PANELS:
        for key in g.ARMS:
            yield g.study(panel).marker(key, g.MODE)


def report(assessment):
    totals, costs, changes, details = [], [], [], []
    for panel in test.PANELS:
        study = g.study(panel)
        done = [k for k in g.ARMS if study.marker(k, g.MODE).exists()]
        if not done:
            continue
        cohort = test.cohort(panel)
        teacher = {s: cohort.reference(s).checked(b.LONG) for s in b.FORMS}
        goal = prior.outcomes(teacher, b.FORMS, b.q.N)[1]
        groups = {}
        baseline = z if panel == test.INITIAL else repeat.study(z.UNIFORM)
        for arm in ("original", z.UNIFORM, *done):
            if arm == "original":
                values = {s: test.original(panel, s) for s in b.FORMS}
            else:
                unit = baseline if arm == z.UNIFORM else study
                if not unit.marker(arm, g.MODE).exists():
                    continue
                info = unit.validated(arm, g.MODE)
                values = {s: unit.stage(arm, s).checked(g.MODE) for s in b.FORMS}
                costs.append(
                    row(
                        panel,
                        arm,
                        info["parameters"],
                        info["weights"],
                        info["package"],
                        info["peak"],
                        f"{info['load']:.1f}",
                        sum(len(v[2]) for v in values.values()),
                    )
                )
            groups[arm] = prior.outcomes(values, b.FORMS, b.q.N)[1] & goal
            total, skills, _ = assessment(
                f"{panel} {arm}", b.FORMS, cohort.panel, values, teacher
            )
            totals.append(total)
            details.extend(skills)
        for arm in done:
            for ref in ("original", z.UNIFORM, g.PLAIN, g.RANDOM):
                if arm != ref and ref in groups:
                    changes.append(
                        row(
                            panel,
                            arm,
                            ref,
                            *prior.difference(groups[ref], groups[arm], b.q.N),
                        )
                    )
    if not costs:
        return []
    return [
        f"**Can sorting the down projection preserve decisions at four bits?** [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Uniform shares a scale across 64 outputs of one input channel. The other files share it across 64 inputs of one output. Natural uses the original channel order. Magnitude sorts by column size, energy by activation strength and sensitive by training sensitivity. Random uses a fixed permutation. Every file restores original channel indices on load and expands to BF16. Count only pairs solved by both models under all three wordings.",
        "",
        *table(
            "Panel/File/Parameters/Weight bytes/Package bytes/Peak CUDA bytes/Load seconds/Follow-ups",
            costs,
            2,
        ),
        *table(
            "Panel and file/Forms/Calls/Tokens/Limit/Seconds/Right/Teacher right/Kept/Lost/Pairs/Teacher pairs/Kept/Lost",
            totals,
            1,
        ),
        *table("Panel/File/Reference/Both/Gained/Lost/Net/Low/High", changes, 3),
        *table(
            "Panel and file/Forms/Skill/Teacher pairs/Kept/Wrong move/Wrong answer/Limit/Other format",
            details,
            3,
        ),
    ]
