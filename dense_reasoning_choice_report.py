"""Separate learning a vocabulary from learning when the decision should change."""

import dense_reasoning_choice as m
import dense_reasoning_choice_checks as checks
import dense_reasoning_lattice_report as base
from dense_channel_report import table
from followups import row

ANCHOR = "can-the-student-learn-when-to-change-its-decision"
b, e, prior = m.b, m.e, base.prior


def milestones():
    yield m.c.DONE
    yield from checks.milestones()
    for task in m.jobs():
        yield task.marker


def paired():
    """Compare each decision treatment to its own format and direction controls."""
    result = []
    unit = m.runtime()
    for panel in e.test.PANELS:
        teacher = {
            s: e.test.cohort(panel).reference(s).checked(b.LONG) for s in b.FORMS
        }
        goal = prior.outcomes(teacher, b.FORMS, b.q.N)[1]
        current = {}
        for rank in m.RANKS:
            for kind in m.TREATMENTS:
                key = rank + "-" + kind
                if not unit.marker(key, panel).exists():
                    continue
                unit.checked(key, panel)
                records = {
                    s: unit.trial(key, panel, s).checked(e.MODE) for s in b.FORMS
                }
                current[key] = prior.outcomes(records, b.FORMS, b.q.N)[1] & goal
            for control in ("response", "scrambled"):
                edit, ref = rank + "-decision", rank + "-" + control
                if edit in current and ref in current:
                    a, v = current[ref], current[edit]
                    result.append(
                        row(
                            panel,
                            rank,
                            control,
                            *prior.difference(a, v, b.q.N),
                            *(
                                sum(k == skill for k, _ in v)
                                - sum(k == skill for k, _ in a)
                                for skill in b.q.SKILLS
                            ),
                        )
                    )
    return result


def report(assessment):
    if not m.DONE.exists():
        return []
    doc = m.checked()
    summary = []
    for key in m.ARMS:
        item = doc["edits"][key]
        summary.append(
            row(
                key,
                item["moved"],
                f"{item['norm']:.5f}",
                *item["before"],
                *item["after"],
            )
        )
    legal, correct, pairs, restricted = doc["original"]
    overlap = len(set(doc["ids"]["consistent"]) & set(doc["ids"]["sensitive"]))
    controls = paired()
    return [
        f"**Can the student learn when to change its decision?** [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        f"The unedited GGUF chose a valid token on {legal} of 744 training steps and the teacher token on {correct}. Its first token agreed with both final decisions on {pairs} of 144 pairs. Restricting that choice to valid answers gave {restricted}. Commands and final answers here use the teacher's history. The 120B teacher supplied responses without a correctness filter.",
        "",
        f"Consistent ranks channels by agreement across distinct pairs in the same skill. It shares {overlap} of 576 columns with the earlier sensitivity ranking. Response targets the legal vocabulary. Decision adds the change between teacher replies. Scrambled reverses half those targets per skill at matched update norm before rounding. All three use the same columns within each ranking.",
        "",
        f"Training estimates compare the teacher token to legal alternatives at 288 final decisions, before and after rounding the weight edit. A pair needs both decisions. These estimates use the prior normalization scale and a decoded token matrix. The relative error reproducing the starting logits was {doc['error']:.3%}. Only the separate generation tests below measure standalone behavior.",
        "",
        *table(
            "Fit/Changed coefficients/Decoded norm/Decisions before/Pairs before/Decisions after/Pairs after",
            summary,
            1,
        ),
        *(
            [
                "The next table compares each decision edit to its own controls on the strict standalone test. Positive means more complete teacher pairs retained. The last seven columns separate net changes by skill. The intervals resample paired families.",
                "",
                *table(
                    "Panel/Selection/Control/Both/Gained/Lost/Net/Low/High/"
                    + "/".join(b.q.SKILLS),
                    controls,
                    3,
                ),
            ]
            if controls
            else []
        ),
        *base.comparisons(assessment, True, decisions=m),
        *checks.swaps(),
        *checks.games(),
        *checks.games(fresh=True),
    ]
