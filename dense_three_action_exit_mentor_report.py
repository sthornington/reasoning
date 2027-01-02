"""Aggregate held-out actions, edited weights, rollback and independent deployments."""

import dense_three_action_exit_report as prior
import dense_three_action_exit_serve as serve
from dense_channel_report import table
from followups import row

u, m, surgery, e = serve.u, serve.m, serve.surgery, serve.e
a, n, p, f, q = u.a, u.n, u.p, u.f, u.q
TITLE = "**Can the smaller student learn from the decisions of its deeper version?**"
ANCHOR = "can-the-smaller-student-learn-from-the-decisions-of-its-deeper-version"
EDIT = "do-the-three-response-directions-carry-the-decision-in-the-weights"


def milestones():
    yield m.DONE
    yield surgery.DONE
    for s in a.TEST:
        yield u.marker(s)
        for mode in p.ref.MODES:
            yield a.fresh().reference(s).marker(mode)
    for device in serve.CPU, serve.GPU:
        yield serve.marker(device, len(serve.ORDER))


def diagnose(key, forms, pairs):
    source = u if key in u.KEYS else e
    step = 384 * n.FLOATS.size
    start = source.KEYS.index(key) * step
    stages = []
    for s in forms:
        block = source.marker(s).with_suffix(".bin").read_bytes()[start : start + step]
        stages.append(prior.decompose(a.panel(s), n.FLOATS.iter_unpack(block)))
    levels = [set.intersection(*v) for v in zip(*stages, strict=True)]
    if levels[-1] != pairs:
        raise ValueError("Pair scoring disagrees with action replay")
    return tuple(map(len, levels))


def teacher_rows(device, results, count):
    refs = {s: a.fresh().reference(s) for s in a.TEST}
    totals, skills, comparisons = [], [], []
    for mode in p.ref.MODES:
        if not all(ref.marker(mode).is_file() for ref in refs.values()):
            continue
        right, pairs = prior.outcomes(
            {s: ref.checked(mode) for s, ref in refs.items()}, a.TEST, count
        )
        for (d, arm), (correct, solved) in results.items():
            kept = solved & pairs
            totals.append(
                row(
                    device,
                    d,
                    arm,
                    mode,
                    len(right),
                    len(correct & right),
                    len(right - correct),
                    len(pairs),
                    len(kept),
                    len(pairs - kept),
                    len(solved - pairs),
                )
            )
            for k in q.SKILLS:
                group = {v for v in pairs if v[0] == k}
                skills.append(
                    row(
                        device,
                        d,
                        arm,
                        mode,
                        k,
                        len(group),
                        len(group & kept),
                        len(group - kept),
                    )
                )
            if arm == m.DEEP:
                for ref in (m.BASE, m.SELF, m.SHAM):
                    comparisons.append(
                        row(
                            device,
                            d,
                            mode,
                            ref,
                            *prior.difference(results[d, ref][1] & pairs, kept, count),
                        )
                    )
    return [
        *table(
            "Run/Depth/Fit/Teacher/Right/Kept/Lost/Pairs/Kept/Lost/Extra pairs",
            totals,
            4,
        ),
        *table(
            "Run/Depth/Teacher/Deep compared with/Kept/Gained/Lost/Net/Low/High",
            comparisons,
            4,
        ),
        *table("Run/Depth/Fit/Teacher/Skill/Teacher pairs/Kept/Lost", skills, 5),
    ]


def scores(device, data, forms, count):
    results = {
        key: prior.outcomes(series, forms, count) for key, series in data.items()
    }
    summary, delta, diagnoses = [], [], []
    for key, series in data.items():
        d, arm = key
        right, both = results[key]
        singles = [len(prior.outcomes(series, [s], count)[1]) for s in forms]
        summary.append(
            row(
                device,
                d,
                arm,
                *singles,
                len(right),
                len(both),
                *(sum(k == skill for k, _ in both) for skill in q.SKILLS),
            )
        )
        if arm != m.BASE:
            delta.append(
                row(
                    device,
                    d,
                    arm,
                    *prior.difference(results[d, m.BASE][1], both, count),
                )
            )
        if device == "replay":
            diagnoses.append(row(d, arm, *diagnose(key, forms, both)))
    lines = [
        *table(
            "Run/Depth/Fit/"
            + "/".join(forms)
            + "/Right/Pairs/Arithmetic/Order/Riddle/Grid/Reading/Lookup/Game",
            summary,
            3,
        ),
        *table("Run/Depth/Fit/Kept from pooled/Gained/Lost/Net/Low/High", delta, 3),
        *table("Depth/Fit/Direction/Cross/Pick/Finish", diagnoses, 2),
    ]
    if tuple(forms) == tuple(a.TEST):
        lines += teacher_rows(device, results, count)
    return lines


def held(forms):
    if not forms:
        return []
    snapshots = {s: e.checked(s) for s in forms}
    values = {s: {**snapshots[s][0], **u.checked(s)} for s in forms}
    series = {key: {s: values[s][key] for s in forms} for key in values[forms[0]]}
    swaps = []
    for d in a.DEPTHS:
        for arm in e.CONDITIONS:
            rows = [
                v[3:]
                for _, effects in snapshots.values()
                for v in effects
                if tuple(v[:2]) == (d, arm)
            ]
            if len(rows) != len(forms) * len(q.SKILLS):
                raise ValueError("Missing intervention")
            swaps.append(row(d, arm, *(sum(v) for v in zip(*rows, strict=True))))
    return [
        f"Exchange the component of the pooled final state along each indicated subspace. Totals count {len(forms)} phrasings of the same 168 pairs, including final turns reached only with help. Flipped means both correct actions switched to their counterpart. Moved counts all pairs with both margins moving toward the alternate choice.",
        "",
        *table("Depth/Component/Both right/Flipped/Moved", swaps, 2),
        "Replay uses independent decisions from saved activations. Each phrasing column counts complete pairs for that wording. Right counts individual decisions and Pairs requires both decisions across every available phrasing, including first actions to earn observations. The seven skill columns split those pairs. Direction, Cross, Pick and Finish use the same diagnostic as the earlier panel. Only Finish measures complete success. Rollback reproduced the original scores exactly.",
        "",
        *scores("replay", series, forms, q.N),
    ]


def physical(device):
    if not serve.marker(device, len(serve.ORDER)).is_file():
        return []
    records = serve.validate(device)
    count = serve.stage().sample(device)
    costs = []
    for (d, arm), (
        info,
        series,
        seconds,
        rss,
        (requests, matched, error),
    ) in records.items():
        costs.append(
            row(
                device,
                d,
                arm,
                info["parameters"] + n.K * (n.D + 1),
                info["bytes"] + n.HEAD,
                f"{seconds:.3f}",
                f"{1000 * seconds / requests:.1f}",
                f"{rss:.1f}",
                requests,
                matched,
                f"{error:.3g}",
            )
        )
    return [
        f"Independent seven-block deployment on {count} families per skill across three phrasings. One action layer is included in each size. Peak RSS measures host memory. Timing includes repeat checks. Replay agreement counts all possible inputs, including unearned turns. The original file reproduced its scores when reopened.",
        "",
        *table(
            "Run/Depth/Fit/Parameters/Bytes/Seconds/ms per request/Peak RSS MiB/Requests/Same action/Max score error",
            costs,
            3,
        ),
        *scores(device, {key: v[1] for key, v in records.items()}, a.TEST, count),
    ]


def report():
    if not m.DONE.is_file():
        return []
    model = m.checked()
    training = []
    for d in a.DEPTHS:
        stats = model["stats"][str(d)]
        training.append(
            row(
                d,
                sum(x for x, y in stats),
                sum(y for x, y in stats),
                *(y for x, y in stats),
            )
        )
    lines = [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        f"Train on 993 earlier teacher actions. Predict each family with that family removed from training across all skills and phrasings, using six folds. The table measures agreement with the teacher on those omitted actions. Self and deep mix equal parts of the teacher target and the withheld predictions from the same depth or 11 blocks respectively. Shuffled reassigns deeper predictions within fold, skill, wording and turn type. {model['singletons']} of 993 stayed in place. Pooled uses only the original teacher targets.",
        "",
        *table(
            "Depth/Actions/Agreements/Arithmetic/Order/Riddle/Grid/Reading/Lookup/Game",
            training,
            1,
        ),
        "The primary test compares the seven-block deep fit with pooled and self on pairs the deliberating 120B teacher completes across all three new phrasings. Comparisons with the teacher appear once that budget finishes. Intervals resample 1,000 sets of family indices with all skills together and report the middle 95% of net changes. The CPU subset has just four indices.",
        "",
    ]
    if not surgery.DONE.is_file():
        return lines
    doc = surgery.checked()
    changes = []
    for d in a.DEPTHS:
        sizes = {arm: doc[surgery.head(d, arm).name][1] for arm in surgery.ARMS}
        changes.append(
            row(
                d,
                *(f"{sizes[v]:.4f}" for v in surgery.ARMS),
                f"{sizes[surgery.MATCH] / sizes[surgery.SHAM]:.3f}",
            )
        )
    forms = [s for s in a.TEST if u.marker(s).is_file()]
    return [
        *lines,
        f'<a id="{EDIT}"></a>',
        "",
        f"**Do the three response directions carry the decision in the weights?** [Protocol](ACTIVATIONS.md#{EDIT}).",
        "",
        "We chose this experiment after seeing the first phrasing. Drop removes three teacher-aligned directions from the pooled action weights. Reverse flips their sign. Only keeps just those components. Random removes three random-sign directions. Norm scales that control to the same size as drop, so it can overshoot removal. Repair fits a correction within the three directions. Random-repair fits the same correction within the control directions. All preserve the mean training scores and use the same number of bytes. The table measures the Frobenius norm of each weight change without the intercept. Scale is norm divided by random.",
        "",
        *table(
            "Depth/Drop/Random/Norm/Reverse/Only/Repair/Random-repair/Scale", changes, 1
        ),
        *held(forms),
        *physical(serve.CPU),
        *physical(serve.GPU),
    ]
