"""Audit whether two models solve the same families, including direction of an order query."""

import dense_reasoning_projections as p
import dense_reasoning_repack as files
import dense_three_action_exit_report as prior
from dense_channel_report import table
from followups import row

m, repeat, z, b = files.m, files.repeat, files.z, files.b
q = b.q
ANCHOR = "which-decisions-survive-compression"


def milestones():
    yield p.DONE
    for arm in files.ARMS:
        yield files.study(arm).marker(arm, files.MODE)


def direction(case):
    """Match the question's endpoints to grammatical subject and object, without labels."""
    if case.skill != q.ORDER:
        raise ValueError("Only applies to ordering")
    facts, query = case.user.split(" Does ")
    links = [fact.split() for fact in facts.removesuffix(".").split(". ")]
    if (
        len(links) != 3
        or any(
            len(k) != 4 or k[1] != "finishes" or k[2] not in ("before", "after")
            for k in links
        )
        or len({k[2] for k in links}) != 1
    ):
        raise ValueError("Unknown statement format")
    edges = {k[0]: k[3] for k in links}
    source = set(edges) - set(edges.values())
    target = set(edges.values()) - set(edges)
    if len(source) != 1 or len(target) != 1 or len(edges) != 3:
        raise ValueError("Broken chain")
    a, c = source.pop(), target.pop()
    if edges.get(edges.get(edges[a])) != c:
        raise ValueError("Invalid order")
    if query == f"{a} finish before {c}?":
        return "forward"
    if query == f"{c} finish before {a}?":
        return "reverse"
    raise ValueError("Unmatched order question")


def partition(panel):
    rows = [r for r in panel if r.skill == q.ORDER]
    result = {name: set() for name in ("forward", "reverse")}
    for case in rows:
        result[direction(case)].add((case.skill, case.pair))
    u, v = result.values()
    if u & v or len(rows) != q.N * 2 or len(u | v) != q.N:
        raise ValueError("Pair direction changed")
    return result


def data(other):
    study = repeat if other else repeat.e
    yield (
        "original",
        {
            s: (
                repeat.stage(repeat.BASE, s).checked(b.DIRECT)
                if other
                else b.checked(b.SMALL, s, b.DIRECT)
            )
            for s in b.FORMS
        },
    )
    if study.DONE.exists():
        study.checked()
        yield (
            "layer 18",
            {s: study.stage(repeat.e.MATCH, s).checked(b.DIRECT) for s in b.FORMS},
        )
    for name in files.ARMS:
        run = files.study(name) if other else files.source(name)
        if run.marker(name, b.DIRECT).exists():
            run.validated(name, b.DIRECT)
            yield name, {s: run.stage(name, s).checked(b.DIRECT) for s in b.FORMS}


def summaries(assessment, other):
    if other and not repeat.DONE.exists():
        return []
    cohort = repeat.cohort() if other else b.test.cohort()
    sample = "Repeat" if other else "Initial"
    teacher = {s: cohort.reference(s).checked(b.LONG) for s in b.FORMS}
    groups = partition(cohort.panel(b.FORMS[0]))

    def solved(values):
        return prior.outcomes(values, b.FORMS, q.N)[1]

    target = solved(teacher)
    sets = {}
    counts, totals, skills, costs, effects = [], [], [], [], []
    for arm, values in data(other):
        pairs = solved(values) & target
        sets[arm] = pairs
        before = sets["original"]
        counts.append(
            row(
                sample,
                arm,
                len(pairs),
                len(pairs & before),
                len(pairs - before),
                len(before - pairs),
                *(
                    v
                    for group in groups.values()
                    for v in (len(group & target), len(group & pairs))
                ),
                sum(len(y[2]) for y in values.values()),
            )
        )
        if other and arm != "layer 18":
            total, detail, _ = assessment(arm, b.FORMS, cohort.panel, values, teacher)
            totals.append(total)
            skills.extend(detail)
            if arm in files.ARMS:
                info = files.study(arm).validated(arm, b.DIRECT)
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
    if other:
        for arm in files.ARMS:
            if arm in sets:
                for ref in ("original", z.UNIFORM, files.t.SHAM):
                    if ref in sets and ref != arm:
                        effects.append(
                            row(arm, ref, *prior.difference(sets[ref], sets[arm], q.N))
                        )
    result = table(
        "Panel/Model/Teacher pairs kept/Both/Gained/Lost/Teacher forward/Kept/Teacher reverse/Kept/Earned calls",
        counts,
        2,
    )
    if not costs:
        return result
    return [
        *result,
        "Same physical files on the separate problems. Check the text weight digest and package size against the first run. Recompute each follow-up after the model earns it. Peak counts CUDA allocations during reload and use. Times measure seconds.",
        "",
        *table("Model/Parameters/Bytes/Package/Peak/Load", costs, 1),
        *table(
            "Model/Forms/Calls/Tokens/Limit/Seconds/Right/Teacher right/Kept/Lost/Pairs/Teacher pairs/Kept/Lost",
            totals,
            1,
        ),
        *table("Model/Compared with/Both/Gained/Lost/Net/Low/High", effects, 2),
        *table(
            "Model/Forms/Skill/Teacher pairs/Kept/Wrong move/Wrong answer/Limit/Other format",
            skills,
            3,
        ),
    ]


def projection_report(assessment):
    if not p.DONE.exists():
        return []
    unit = p.study()
    result = unit.checked()
    cohort = b.test.cohort()
    forms = [unit.FORM]
    teacher = {unit.FORM: cohort.reference(unit.FORM).checked(b.LONG)}
    goal = prior.outcomes(teacher, forms, q.N)[1]
    totals, changes = [], []
    for s in p.SOURCES:
        name = p.label(s)
        value = unit.paired(s)
        values = {unit.FORM: value}
        totals.append(assessment(name, forms, cohort.panel, values, teacher)[0])
        pairs = prior.outcomes(values, forms, q.N)[1] & goal
        if s == p.SOURCES[0]:
            original = pairs
        panels = [result[name][k] for k in (unit.r.VERIFY, unit.r.REPEAT)]
        changes.append(
            row(
                name,
                len(pairs & original),
                len(pairs - original),
                len(original - pairs),
                len(value[2]),
                *(f"{sum(x) / len(x):.4f}" for x in panels),
            )
        )
    return [
        "Single-wording follow-up with the original embeddings and attention. One means four bits in that projection across every feed-forward block. Zero preserves BF16. Both endpoints reproduced the earlier generation and margin results. The originals had to return after all interventions. Margins average 24 pairs per diagnostic set.",
        "",
        *table(
            "Model/Forms/Calls/Tokens/Limit/Seconds/Right/Teacher right/Kept/Lost/Pairs/Teacher pairs/Kept/Lost",
            totals,
            1,
        ),
        *table(
            "Model/Both/Gained/Lost/Earned calls/First margin/Second margin", changes, 1
        ),
    ]


def report(assessment):
    if not m.study().marker(files.t.BOTH, files.MODE).exists():
        return []
    return [
        f"**Which decisions survive compression?** [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Both, gained and lost compare the same teacher successes with the original 3B under three wordings. Forward asks from the first subject to the last object in the chain of stated relations, even when the relation is after. Reverse asks the opposite way. The split was suggested by the initial data. Earned calls count all follow-ups across the three wordings. A successful opening does not guarantee a correct final decision.",
        "",
        *summaries(assessment, False),
        *summaries(assessment, True),
        *projection_report(assessment),
    ]
