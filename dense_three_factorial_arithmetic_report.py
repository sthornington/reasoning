"""Report arithmetic contrasts with whole-family uncertainty, control tasks and deployed costs."""

from statistics import fmean

import dense_three_action_exit_report as prior
import dense_three_factorial_measures as m
import dense_three_factorial_serve as v
import dense_three_response_support_report as support
from dense_channel_report import table
from followups import row

r, f, c = m.r, m.f, m.c
TITLE = "**Does the arithmetic response follow all four quantities?**"
ANCHOR = "does-the-arithmetic-response-follow-all-four-quantities"


def milestones():
    yield f.DONE
    for s in c.TEST:
        yield r.marker(r.CUBES, s)
        yield c.teacher(s).marker(f.p.ref.LONG)
    for group in r.h.ALL:
        for s in f.a.TEST:
            yield r.marker(group, s)
            for mode in f.p.ref.MODES:
                yield support.reference(group, s).marker(mode)
    for device in v.CPU, v.GPU:
        yield v.marker(device, len(v.ORDER))


def comparison(pairs, sets, count):
    rows = []
    for arm, correct in pairs.items():
        refs = [f.BASE] if arm != f.BASE else []
        if arm == f.MAIN:
            refs.extend([k for k in (f.ONE, f.SHAM, f.EQUAL, f.BINARY) if k in pairs])
        for base in refs:
            for label in (m.OTHER, m.REMOVAL, m.STABLE):
                mask = sets[label]
                rows.append(
                    row(
                        arm,
                        base,
                        label,
                        *m.difference(pairs[base] & mask, correct & mask, count),
                    )
                )
    return table("Model/Reference/Change/Kept/Gained/Lost/Net/Low/High", rows, 3)


def arithmetic(inputs, forms, count):
    masks = m.edges(count)
    totals, roles = [], []
    results = {}
    for arm, series in inputs.items():
        right, pairs, complete = m.outcomes(series, forms, count)
        results[arm] = (right, pairs, complete)
        # The teacher covers all families even for the shorter CPU pilot.
        if any(len(series[s][1]) < 16 * count for s in forms):
            raise ValueError("Incomplete arithmetic replies")
        valid = sum(
            response[2] and response[0].strip() in ("YES", "NO")
            for s in forms
            for response in series[s][1][: 16 * count]
        )
        totals.append(
            row(
                arm,
                16 * count * len(forms) - valid,
                len(right),
                len(pairs),
                len(pairs & masks[m.OTHER]),
                len(pairs & masks[m.REMOVAL]),
                len(pairs & masks[m.STABLE]),
                len(complete),
            )
        )
        for i, role in enumerate(c.ROLES):
            won = {k for k in pairs if k[1] == i}
            roles.append(
                row(arm, role, len(won & masks[m.SWITCH]), len(won & masks[m.STABLE]))
            )
    lines = [
        f"Across {len(forms)} wordings, correct requires agreement on all forms of the same input. There are {16 * count} inputs, {32 * count} pairs and {count} families. Other counts the {9 * count} changes that require a switch when a starting quantity or the minimum changes. Removed counts the other {3 * count} switches. The remaining {20 * count} pairs need identical correct actions. Invalid counts all replies outside YES and NO including unfinished replies.",
        "",
        *table(
            "Model/Invalid/Correct/Pairs/Other/Removed/Stable/Whole families", totals, 1
        ),
        *table("Model/Quantity/Switches/Stable", roles, 2),
        *comparison({arm: result[1] for arm, result in results.items()}, masks, count),
    ]
    if "120B" in results:
        right, pairs, complete = results["120B"]
        kept, by_role = [], []
        for arm, (good, won, whole) in results.items():
            if arm == "120B":
                continue
            kept.append(
                row(
                    arm,
                    len(right),
                    len(right & good),
                    len(right - good),
                    len(pairs),
                    len(pairs & won),
                    len(pairs - won),
                    len(won - pairs),
                    len(complete & whole),
                    len(complete - whole),
                )
            )
            for i, role in enumerate(c.ROLES):
                for flag in (m.SWITCH, m.STABLE):
                    group = {v for v in pairs & masks[flag] if v[1] == i}
                    by_role.append(
                        row(
                            arm,
                            role,
                            flag,
                            len(group),
                            len(group & won),
                            len(group - won),
                        )
                    )
        lines.extend(
            [
                "Deliberating teacher on the same requests. Additional student pairs do not offset missed teacher successes.",
                "",
                *table(
                    "Model/Teacher right/Kept/Lost/Teacher pairs/Kept/Lost/Extra pairs/Families kept/Lost",
                    kept,
                    1,
                ),
                *table("Model/Quantity/Type/Teacher pairs/Kept/Lost", by_role, 3),
            ]
        )
    return lines


def with_teacher(data, forms, count):
    mode = f.p.ref.LONG
    if all(c.teacher(s).marker(mode).is_file() for s in forms):
        data = {**data, "120B": {s: c.teacher(s).checked(mode) for s in forms}}
    return arithmetic(data, forms, count)


def diagnostic():
    forms = [s for s in c.TEST if r.marker(r.CUBES, s).is_file()]
    if not forms:
        return []
    results = {s: r.checked(r.CUBES, s) for s in forms}
    data = {arm: {s: results[s][arm][0] for s in forms} for arm in f.ARMS}
    perturb, offsets = [], []
    for s, records in results.items():
        for arm, (_, values) in records.items():
            parts = [m.response(values[k : k + 16]) for k in range(0, len(values), 16)]
            offsets.append(
                row(s, arm, *(f"{fmean(z[i] for z, _ in parts):.4f}" for i in (0, 1)))
            )
            for j, role in enumerate(c.ROLES):
                means, positive, flips, reversed_ = zip(
                    *(item[1][j] for item in parts), strict=True
                )
                perturb.append(
                    row(
                        s,
                        arm,
                        role,
                        f"{fmean(means):.4f}",
                        sum(positive),
                        sum(flips),
                        sum(reversed_),
                    )
                )
    return [
        "Saved activations at nine blocks. The intervention shifts one quantity’s mean contribution within each family of sixteen. A positive half-effect favors the correct direction. Direction counts favorable shifts out of 128 comparisons per quantity and wording. Changed counts actual changes in selected actions. Reproduced counts changes for which the mean intervention alone reproduced the opposite action in both directions. The other table shows the average absolute family mean of YES minus NO and the mean root mean square residual after accounting for all four contributions. Exchanges earn no task credit.",
        "",
        *table(
            "Wording/Model/Quantity/Half-effect/Direction/Changed/Reproduced",
            perturb,
            3,
        ),
        *table("Wording/Model/Absolute offset/Residual", offsets, 2),
        *with_teacher(data, forms, c.N),
    ]


def guards():
    totals, transfers, teachers = [], [], []
    for group in r.h.ALL:
        forms = [s for s in f.a.TEST if r.marker(group, s).is_file()]
        if len(forms) != 3:
            continue
        records = {s: r.checked(group, s) for s in forms}
        sets = {}
        name = support.NAMES[group]
        for arm in f.ARMS:
            values = {s: records[s][arm][0] for s in forms}
            right, pairs = prior.outcomes(values, forms, f.q.N)
            sets[arm] = pairs
            totals.append(
                row(
                    name,
                    arm,
                    len(right),
                    len(pairs),
                    *(sum(k == skill for k, _ in pairs) for skill in f.q.SKILLS),
                )
            )
        for arm in f.EDITS:
            for skill in (*f.q.SKILLS, "all"):

                def subset(pairs, skill=skill):
                    return {v for v in pairs if skill == "all" or v[0] == skill}

                before, after = subset(sets[f.BASE]), subset(sets[arm])
                transfers.append(
                    row(
                        name,
                        arm,
                        skill,
                        len(before & after),
                        len(after - before),
                        len(before - after),
                    )
                )
        refs = {s: support.reference(group, s) for s in forms}
        for mode in f.p.ref.MODES:
            if not all(obj.marker(mode).is_file() for obj in refs.values()):
                continue
            _, solved = prior.outcomes(
                {s: obj.checked(mode) for s, obj in refs.items()}, forms, f.q.N
            )
            for arm, pairs in sets.items():
                for k in (*f.q.SKILLS, "all"):
                    group_pairs = {v for v in solved if k == "all" or v[0] == k}
                    teachers.append(
                        row(
                            name,
                            mode,
                            arm,
                            k,
                            len(group_pairs),
                            len(group_pairs & pairs),
                            len(group_pairs - pairs),
                        )
                    )
    return [
        "Seven-skill checks on the earlier panels. Each requires both versions and any needed opening actions under three wordings. Changes compare against the model called available. Training constraints applied only on earlier training requests. The reserved label refers to the split for the availability study.",
        "",
        *table(
            "Panel/Model/Right/Pairs/Arithmetic/Order/Riddle/Grid/Reading/Lookup/Game",
            totals,
            2,
        ),
        *table("Panel/Model/Skill/Kept/Gained/Lost", transfers, 3),
        *table("Panel/Teacher/Model/Skill/Teacher pairs/Kept/Lost", teachers, 4),
    ]


def physical(device):
    if not v.marker(device, len(v.ORDER)).is_file():
        return []
    count = v.stage().sample(device)
    records = v.validate(device)
    costs = []
    for arm, (info, _, sec, rss, matched, error) in records.items():
        size = info["bytes"] + v.n.HEAD
        params = info["parameters"] + v.n.K * (v.n.D + 1)
        inputs = len(v.stage().inputs(device))
        costs.append(
            row(
                arm,
                params,
                size,
                f"{sec:.3f}",
                f"{1000 * sec / inputs:.1f}",
                f"{rss:.1f}",
                inputs,
                matched,
                f"{error:.3g}",
            )
        )
    return [
        f"Physical {device.upper()} trial on {count} arithmetic families in each wording. Each run includes repeated requests. Peak RSS measures host memory. A reopened copy of the starting model reproduced each original score.",
        "",
        *table(
            "Model/Parameters/Bytes/Seconds/ms per request/RSS MiB/Inputs/Same action/Max error",
            costs,
            1,
        ),
        *with_teacher({arm: item[1] for arm, item in records.items()}, c.TEST, count),
    ]


def report():
    if not f.DONE.is_file():
        return []
    doc = f.checked()
    fits = [
        row(arm, doc[arm][1], f"{doc[arm][2]:.3g}", f"{doc[arm][3]:.2f}")
        for arm in f.EDITS
    ]
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Start from the amplified model with learned availability. Train only on synthetic arithmetic examples in two wordings. Weighted targets the signed surplus and places four times as much weight on main effects. Equal uses the same target with uniform weighting. Binary uses the correct sign. Removal depends only on the quantity taken away and the family mean. Reassigned shuffles quantity roles within training families. The three reference policies are pooled, amplified without availability and the previous three-direction repair with availability.",
        "",
        "The table gives the largest individual change in an action score on protected training requests and the length of the update to the YES minus NO weight vector. All interventions change just those two rows. Intervals resample sets of whole families 1,000 times and give the middle 95% of net changes. The 32 pairs per family overlap. The primary comparison uses the switches for the three quantities other than removal across all test phrasings.",
        "",
        *table("Model/Protected/Max score drift/Update length", fits, 1),
        *diagnostic(),
        *guards(),
        *physical(v.CPU),
        *physical(v.GPU),
    ]
