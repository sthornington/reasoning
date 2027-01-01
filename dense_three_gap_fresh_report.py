"""Retention against the dense parent and direct 120B after the repair was frozen."""

import dense_three_gap_fresh as run
from dense_action_parent import isolated
from dense_channel_report import table
from dense_three_tail_report import clustered
from followups import row

fit = run.fit
direct = run.prior.guard.direct
cost = run.repair.earlier.budget.costs
score = direct.score.bridge.scoring
TEACHER = "120B"
TITLE = "**Does the smaller repair work on new ordering and route problems?**"
ANCHOR = "does-the-smaller-repair-work-on-new-ordering-and-route-problems"


def milestones():
    yield run.marker(fit.RESET)
    yield run.DEST


def retention(qs, outputs, reference):
    """Distinguish agreeing with a correct answer from copying an error."""
    replies = {}
    hits = {}
    for arm, records in outputs.items():
        _, hits[arm] = score.score(qs, records, run.panel.FAMILIES)
        replies[arm] = {
            q.uid: score.response(q, value) if done else 0
            for q, (_, value, _, done, _) in zip(qs, records, strict=True)
        }
    base = replies[fit.BASE]
    errors = {q.uid for q in qs if base[q.uid] == -score.response(q, q.answer)}
    before = hits[fit.BASE]["answer"]
    rows, overlap = [], []
    for arm, values in replies.items():
        if arm == TEACHER:
            continue
        now = hits[arm]["answer"]
        same = {k for k in errors if base[k] == values[k]}
        rows.append(
            row(
                arm,
                len(now),
                len(before & now),
                len(before - now),
                len(now - before),
                len(errors),
                len(same),
                sum(values[k] == 0 for k in errors),
            )
        )
        if reference:
            for unit, target in hits[TEACHER].items():
                parent = hits[fit.BASE][unit] & target
                kept = hits[arm][unit] & target
                overlap.append(
                    row(
                        arm,
                        unit,
                        len(target),
                        len(parent),
                        len(kept),
                        len(target - kept),
                        len(parent - kept),
                        len(kept - parent),
                    )
                )
    lines = [
        "All 1,152 prompts. Kept, Lost and Gained compare correct answers with the parent. Of the parent’s valid wrong answers, Repeated means the same wrong choice and Invalid means the student returned no valid choice.",
        "",
        *table("File/Right/Kept/Lost/Gained/Parent wrong/Repeated/Invalid", rows, 1),
    ]
    if reference:
        lines += [
            "Across all four tasks, count only direct teacher successes. Lost and Gained compare each file with its parent.",
            "",
            *table("File/Unit/Teacher/Parent/Kept/Missed/Lost/Gained", overlap, 2),
        ]
    return lines


def paired(qs, outputs, reference):
    rows, changes, kept = [], [], []
    for kind in run.panel.FAMILIES:
        scores = {}
        for arm, records in outputs.items():
            counts, hits = score.score(qs, records, [kind])
            scores[arm] = hits
            rows.append(row(kind, arm, *counts[:4], *counts[5:]))
        for unit in score.UNITS:
            parent = scores[fit.BASE][unit]
            for arm, hits in scores.items():
                if arm in (fit.BASE, TEACHER):
                    continue
                now = hits[unit]
                deltas = [0] * 8
                for k in parent ^ now:
                    group = k if unit == "complete" else k[0]
                    deltas[int(group.split("-")[-1])] += 1 if k in now else -1
                changes.append(
                    row(
                        kind,
                        unit,
                        arm,
                        len(parent),
                        len(now & parent),
                        len(parent - now),
                        len(now - parent),
                        *clustered(deltas),
                    )
                )
                if reference:
                    target = scores[TEACHER][unit]
                    both = parent & target
                    kept.append(
                        row(
                            kind,
                            unit,
                            arm,
                            len(target),
                            len(both),
                            len(now & target),
                            len(target - now),
                            len(both - now),
                            len((now & target) - parent),
                        )
                    )
    return [
        "New draw of eight underlying problems per task. Each has three presentations with two evidence states, two instructions and three response codes. Reverse needs both states correct. Both requires reversals in both instructions. Complete requires all twelve answers for that presentation.",
        "",
        *table("Task/File/N/Valid/Right/Reverse/Both/Complete", rows, 2),
        "Changes from the 19-block parent Thought. Low and High are the middle 95% of net changes from resampling eight underlying problems per task. Gains do not cancel lost cases when assessing preservation.",
        "",
        *table("Task/Unit/File/Parent/Kept/Missed/Gained/Net/Low/High", changes, 3),
        *(
            [
                "Direct 120B successes at the same 24-token limit. Parent counts the cases also solved by Thought. Lost and Gained are relative to Thought within those teacher successes.",
                "",
                *table(
                    "Task/Unit/File/Teacher/Parent/Kept/Missed/Lost/Gained", kept, 3
                ),
            ]
            if kept
            else []
        ),
    ]


def report():
    if not run.marker(fit.RESET).exists():
        return []
    s = run.stage()
    s.checked(run.PANEL, fit.RESET)
    qs = run.questions()
    outputs = {}
    if run.DEST.exists():
        outputs[TEACHER] = [
            [q.uid, text.strip() if done else "", n, done, run.panel.t.DIRECT]
            for q, (_, text, n, done) in zip(
                qs, run.reference().checked()["rows"], strict=True
            )
        ]
    r = isolated(cost)
    r.trial, r.gain = s, s.gain
    runtime = []
    for arm in run.ORDER[:-1]:
        records, _, sec, rss = s.checked(run.PANEL, arm)
        outputs[arm] = direct.score.bridge.decode(qs, records)
        runtime.append(r.cost(run.PANEL, arm, sec, rss, len(records)))
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "All student files reproduced the earlier comparison signal on every prompt. Restoring the parent reproduced all 1,152 generated replies. The instances and order are fresh. Task templates are shared with an earlier test.",
        "",
        *retention(qs, outputs, TEACHER in outputs),
        *paired(qs, outputs, TEACHER in outputs),
        *r.cost_table(runtime),
    ]
