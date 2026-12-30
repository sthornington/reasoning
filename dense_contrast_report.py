"""Publish only aggregate swap checks, matched edits and independent task scores."""

from statistics import mean

import dense_contrast_trial as t
import dense_shared_audit as audit
from dense_route_audit import stages
from followups import row
from width_study import read

b, u, v, f, p = t.b, t.u, t.v, t.f, t.p
d = b.d
SETS = (
    ("source", (0, 1)),
    ("stop", (2, 3)),
    ("verdict", (4, 5)),
    ("logic", (6,)),
    ("riddle", (7,)),
    ("all", tuple(range(8))),
)


def summaries(rows):
    for group, ids in SETS:
        pairs = [step[i] for step in rows for i in ids]
        yield (
            group,
            len(pairs),
            sum(a > 0 for a, _, _, _ in pairs),
            sum(d.passes(a, s, c) for a, s, c, _ in pairs),
            mean(a - s for a, s, c, _ in pairs),
            mean(abs(a - c) for a, s, c, _ in pairs),
        )


def swaps(scores):
    lines = []
    for split, x in (("Fit", scores[: d.STEPS]), ("Check", scores[d.STEPS :])):
        for group, n, positive, passed, effect, noise in summaries(x):
            lines.append(
                row(split, group, n, positive, passed, f"{effect:.3f}", f"{noise:.3f}")
            )
    return [
        "### Can exchanging a single residual coordinate move the decision?",
        "",
        "At layer 20 in the decoded wider student, we [tested a different direction for each pair](ACTIVATIONS.md#which-residual-changes-actually-move-a-decision). We used the known alternatives to compute the direction from the gradient of the difference between their logit margins. Each prompt ends before the first differing token. Source contrasts database with web, Stop contrasts another call with giving a verdict, and Verdict compares opposite decisions. Logic and riddle compare the first difference in the worked responses.",
        "",
        "Positive means the original margin difference favored the expected ordering. Swap gives the average drop after exchanging the two scalar coordinates. Control is the mean absolute change after an orthogonal edit of equal length. A pair passes if the original difference is positive and the drop exceeds both 0.25 logits and the absolute control effect on that pair. The zero edit and the replay after removing the hooks reproduced all original contrasts.",
        "",
        "| Split | Task | Pairs | Positive | Passed | Swap | Control |",
        "|---|---|" + "---:|" * 5,
        *lines,
        "",
        "Only Fit contributes to training. Check repeats the procedure on separate prompts, using their labels to find new directions. Passing establishes sensitivity to a targeted edit. It cannot establish that an independently deployed student can recover that signal or solve the problem.",
        "",
    ]


def diagnostic(k, data):
    out = []
    for name, results in [
        (f.LIVE, data["prior"]),
        *((m, v["held"]) for m, v in data["files"].items()),
    ]:
        groups = []
        for _, ids in SETS:
            pairs = [step[i] for step in results for i in ids]
            groups.append(sum(a for a, _, _ in pairs))
        out.append(
            row(k, name, *groups, sum(both for step in results for _, both, _ in step))
        )
    return out


def available(mode, study=t.contrast):
    for k in f.LAYOUTS:
        for arm in study.ORDER:
            dest = study.marker(k, arm, mode)
            if dest.exists():
                yield k, arm, dest


def shared_wins(scores):
    s = t.shared
    return all(
        scores[k, s.SHARED] > max(scores[k, m] for m in (f.LIVE, s.DRIFT, s.NEGATIVE))
        for k in f.LAYOUTS
    )


def wins(scores):
    return all(
        scores[k, b.DIRECT] > max(scores[k, m] for m in (f.LIVE, b.ANSWERS, b.REVERSE))
        for k in f.LAYOUTS
    )


def deployment(mode, teachers, study=t.contrast):
    tools = mode == v.TOOLS
    h = v.h
    panel = None if tools else h.dataset()
    teacher = teachers()[1] if tools else h.checked(h.TEACHER, panel)
    parent = v.checked(p.BASE, mode, inputs=panel)
    outcomes = {}
    stats = []
    costs = []
    skills = (
        ("search", "reading") if tools else ("unaided", *h.UNAIDED, "evidence", "games")
    )
    starts = {}
    actions = {}
    for k, arm, dest in available(mode, study):
        if k not in starts:
            starts[k] = u.checked(u.key(k, f.LIVE), mode, inputs=panel)
        name = study.key(k, arm)
        out = study.checked(name, mode, inputs=panel)
        outcomes[k, arm] = len(out[skills[0]])
        if tools and study.shared:
            actions[k, arm] = stages(dest, out)
        for skill in skills:
            ids = out[skill]
            start = starts[k][skill]
            stats.append(
                row(
                    name,
                    skill,
                    len(ids),
                    len(start),
                    len(ids - start),
                    len(start - ids),
                    len(parent[skill]),
                    len(teacher[skill]),
                    len(teacher[skill] - ids),
                    len(ids - teacher[skill]),
                )
            )
        doc = read(dest)
        data = doc["data"] if tools else doc
        seconds = (
            sum(data[g]["seconds"] for g in ("first", "second"))
            if tools
            else sum(a for a, _ in data["calls"])
        )
        costs.append(
            row(name, f"{sum(data['buffers'].values()):,.2f}", f"{seconds:.2f}")
        )
    label = "shared subspace" if study.shared else "swap-guided edit"
    lines = [
        f"### Did the {label} recover complete searches?"
        if tools
        else f"### Did the {label} preserve reasoning and games?",
        "",
        "The students have 24 tokens per action and the teacher has 768. All use the same local catalogs for 192 searches and 48 reading controls."
        if tools
        else "All models have 768 tokens per turn. There are 96 unaided pairs, 16 evidence pairs and 24 games. A pair requires both answers.",
        "",
        "Start is the recalibrated compact file. Live reopens that file after the edits and must reproduce every original action. Gained and Lost compare with Start. Wider is the uncut student. Missed and Extra compare with the 120B teacher.",
        "",
        "| File | Skill | Solved | Start | Gained | Lost | Wider | Teacher | Missed | Extra |",
        "|---|---|" + "---:|" * 8,
        *stats,
        "",
        "Buffers are allocations. Seconds sum generation calls over one run.",
        "",
        "| File | Buffers MiB | Seconds |",
        "|---|---:|---:|",
        *costs,
        "",
    ]
    if tools and len(outcomes) == len(study.ORDER) * len(f.LAYOUTS):
        if study.shared:
            result = "passed" if shared_wins(outcomes) else "failed"
            lines.extend(
                [
                    f"The search comparison with drift, negative and the original in both layouts {result}. The output-token comparison is additional.",
                    "",
                ]
            )
            lines.extend(audit.report(actions, f.LAYOUTS, study.ORDER))
            return lines
        result = "passed" if wins(outcomes) else "failed"
        lines.extend(
            [
                f"The requirement to beat both controls and the starting adapter on searches in both layouts {result}.",
                "",
            ]
        )
    return lines


def report(teachers):
    if not d.DONE.exists():
        return []
    lines = swaps(d.records()["scores"])
    checks = []
    for k in f.LAYOUTS:
        if b.marker(k).exists():
            checks.extend(diagnostic(k, b.records(k)))
    if checks:
        lines.extend(
            [
                "### Did the compact weight edits recover the paired decisions?",
                "",
                f"Each file has {p.PARAMS + f.COUNT:,} parameters in {p.SIZE + f.records()['bytes']:,} bytes. Live is the recalibrated starting adapter. Answers uses only the supervised lessons. Matched adds a penalty for missing the projected difference on passing training pairs. Opposite reverses that target. The base is frozen. All three use 32 updates of the same rank-four factors. Every export was reloaded and the starting adapter restored.",
                "",
                "These checks supply correct earlier tokens. The five tasks count pairs with both first differences predicted correctly. Full requires every target token on both sides. These measurements use the decoded model.",
                "",
                "| Cut | Edit | Source /12 | Stop /12 | Verdict /12 | Logic /6 | Riddle /6 | All /48 | Full /48 |",
                "|---|---|" + "---:|" * 7,
                *checks,
                "",
            ]
        )
    for mode in u.MODES:
        if any(available(mode)):
            lines.extend(deployment(mode, teachers))
    return lines
