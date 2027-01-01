"""Evidence sensitivity, topic transfer and retention of independent teacher replies."""

from types import SimpleNamespace

import dense_three_topic_teacher as teacher
import dense_three_translate_report as previous
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Can the student ignore the topic and still respond to changed evidence?**"
trial = teacher.trial
fit = trial.fit
data = fit.data
ref = previous.previous.span.reference
success = previous.previous.span.success


def milestones():
    yield trial.old.marker(fit.parent.RESET)
    yield fit.READY
    yield trial.marker(fit.RESET, trial.WIND)
    yield teacher.DEST
    yield trial.marker(fit.RESET)
    yield trial.sessions().marker(fit.RESET)
    yield trial.marker(fit.RESET, trial.TRANSFER)
    yield previous.transfer.teacher().marker(previous.transfer.score.s.TEST)


def changes(hit, target, anchor, n):
    if n % 40 or any(not 0 <= i < n for i in hit | target | anchor):
        raise ValueError("Unexpected subject layout")
    kept = hit & target
    before = anchor & target
    delta = []
    for i in range(0, n, 40):
        block = set(range(i, i + 40))
        delta.append(len(kept & block) - len(before & block))
    return [
        len(kept),
        len(target - kept),
        len(kept - before),
        len(before - kept),
        sum(a > 0 for a in delta),
        sum(a < 0 for a in delta),
    ]


def scores(qs, items):
    if (
        len(qs) != data.HELD
        or len(items) != len(qs)
        or any(q["state"] != i % 10 for i, q in enumerate(qs))
    ):
        raise ValueError("Incomplete evidence sets")
    turns = success([(s, tok[-1] == 2) for tok, s in items], qs)
    verbs = {trial.t.c.s.WORDS[k][0]: k for k in trial.t.e.TAGS}
    choices = [verbs.get(tokens[0]) for tokens, _ in items]
    right = {
        i
        for i, (a, q) in enumerate(zip(choices, qs, strict=True))
        if a == q["gold"].split()[0]
    }
    groups = range(0, len(qs), 10)
    switched = sum({i, i + 3, i + 5} <= right for i in groups)
    sets = sum(set(range(i, i + 10)) <= turns for i in groups)
    return turns, [choices.count("WEB"), len(right), switched, len(turns), sets]


def histories(arms, engine, anchor, wind=False):
    rows, retained, costs = [], [], []
    if wind:
        groups = [("Wind", teacher.exam())]
        target = (
            teacher.reference().checked()["rows"] if teacher.DEST.exists() else None
        )
    else:
        qs = ref.exam()
        groups = [("Quakes", qs[: data.HELD]), ("Rain", qs[data.HELD :])]
        target = ref.checked()["rows"]
    for j, (domain, questions) in enumerate(groups):
        cut = slice(j * data.HELD, (j + 1) * data.HELD)
        goal = (
            success([(s, done) for _, s, _, done in target[cut]], questions)
            if target
            else None
        )
        outcomes = {}
        if goal is not None:
            rows.append(
                row(
                    "120B",
                    domain,
                    "—",
                    "—",
                    "—",
                    len(goal),
                    sum(set(range(i, i + 10)) <= goal for i in range(0, data.HELD, 10)),
                )
            )
        for arm in arms:
            panel = trial.WIND if wind else trial.DIRECT
            if arm == trial.JOINT and not wind:
                items, sec, rss = trial.prior.checked(arm)
            else:
                items, sec, rss = engine.checked(arm, panel=panel)
            turns, counts = scores(questions, items[cut])
            outcomes[arm] = turns
            rows.append(row(arm, domain, *counts))
            if wind:
                n = data.HELD + len(trial.t.b.d.source.repeats(data.HELD))
                costs.append(
                    row(
                        arm,
                        *(f"{v:.2f}" for v in trial.buffers(arm, panel)),
                        f"{rss:.1f}",
                        f"{sec * 1000 / n:.2f}",
                    )
                )
        if goal is not None:
            for arm, turns in outcomes.items():
                retained.append(
                    row(
                        arm,
                        domain,
                        *changes(turns, goal, outcomes[anchor], len(questions)),
                    )
                )
    lines = [*table("File/Domain/WEB/Opening/Three/Reply/Ten", rows, 2)]
    if retained:
        lines.extend(
            [
                f"Among teacher successes, gains and losses are relative to {anchor}. Better and Worse count subjects with a net gain or loss over 40 related prompts each.",
                "",
                *table("File/Domain/Kept/Missed/Gained/Lost/Better/Worse", retained, 2),
            ]
        )
    if costs:
        lines.extend(
            [
                "Wind deployment measurements in MiB and milliseconds per request, including repeat checks. Device includes the KV cache.",
                "",
                *table("File/KV/Device/All buffers/RSS/ms", costs, 1),
            ]
        )
    return lines


def followups():
    r = isolated(previous)
    r.trial, r.fit = trial, fit
    r.tools = SimpleNamespace(stage=trial.sessions, ORDER=trial.COMPARE)
    replies = r.replies()
    if replies:
        replies[0] = (
            "Restoring Matched reproduced all 1,344 replies. Joint is the 1.82B reference. Opening and Action count correct first tokens. Short and History require complete answers. Stopped counts terminations on both panels."
        )
    return [
        line.replace("Throughout", "Matched")
        for line in (*replies, *r.sessions(), *r.sealed())
    ]


def report():
    if not trial.old.marker(fit.parent.RESET).exists():
        return []
    trial.old.checked(fit.parent.RESET)
    lines = [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-the-student-ignore-the-topic-and-still-respond-to-changed-evidence). Each panel has 480 supplied histories about 12 subjects. Each file uses the same 24-token limit. WEB counts all literal WEB openings, including wrong ones. Opening counts correct initial action tokens. Three requires correct openings for the same request with no target record, a card, then a card and an observation. Ten requires all ten complete replies for that request. There are 48 groups per domain.",
        "",
        '<a id="can-the-student-ignore-the-topic-and-still-respond-to-changed-evidence"></a>',
        "",
        "Discovery on the original command edits. Compare both learned components with coordinates alone.",
        "",
        *histories((trial.JOINT, *fit.parent.ORDER[:-1]), trial.old, fit.parent.CHOICE),
    ]
    if fit.READY.exists():
        doc = fit.checked()
        rows = [
            row(arm, *(f"{v:.5f}" for v in doc["errors"][arm]))
            for arm in fit.ORDER[:-1]
        ]
        lines.extend(
            [
                "Development only. Drift measures changes on the original prefixes. The next two columns measure changes from recasting the same prefixes. The last three measure sensitivity of the three action scores to adding evidence in each domain. All figures are root mean squares.",
                "",
                *table(
                    "File/Drift/Tides/Power/Evidence quakes/Evidence tides/Evidence power",
                    rows,
                    1,
                ),
            ]
        )
    if trial.marker(fit.RESET, trial.WIND).exists():
        trial.checked(fit.RESET, panel=trial.WIND)
        lines.extend(
            [
                "Held-out wind-speed requests. Reinstalling Matched reproduced all 480 replies.",
                "",
                *histories(trial.ORDERS[trial.WIND][:-1], trial, fit.BASE, True),
            ]
        )
    if trial.marker(fit.RESET).exists():
        trial.checked(fit.RESET)
        lines.extend(
            [
                "Retest on the two discovery panels.",
                "",
                *histories((trial.JOINT, *fit.ORDER[:-1]), trial, fit.BASE),
                *followups(),
            ]
        )
    return lines
