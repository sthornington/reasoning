"""Evidence sensitivity, topic transfer and retention of independent teacher replies."""

from types import SimpleNamespace

import dense_three_topic_teacher as teacher
import dense_three_translate_report as previous
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row
from width_study import read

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


def answer_fields(tasks, turns, catalog, evidence):
    results = []
    for q, actions in zip(tasks, turns, strict=True):
        kind, text, _ = actions[-1]
        if kind != "answer":
            continue
        verdict, card, value = text.split()
        results.append(
            (
                verdict == evidence.target(q, catalog),
                card == q["card"],
                float(value) == catalog[q["month"]]["magnitude"],
            )
        )
    return [
        len(tasks),
        len(results),
        *(sum(v[j] for v in results) for j in range(3)),
        sum(b and c for _, b, c in results),
        sum(all(v) for v in results),
    ]


def terminal(doc, outcomes, service, goal):
    catalog = read(service.g.h.x.h.SNAPSHOT)
    tasks, turns = [], []
    for title, (label, bench) in zip(
        ("Search A", "Search B"), service.PANELS, strict=True
    ):
        for q, record in zip(bench.panel(), doc[label]["rows"], strict=True):
            key = title, (q["name"], q["condition"], q["above"])
            if outcomes.get(key) in ("extra", "invalid", "answer", "success"):
                # A redundant lookup is already a failure. Any answer after it
                # belongs to a later state with a different evidence budget.
                need = service.g.e.NEEDS[q["need"]]
                required = [(k, service.g.e.keys(q)[k]) for k in need]
                turns0 = record["actions"][: len(need) + 1]
                if [tuple(a[:2]) for a in turns0[:-1]] != required:
                    raise ValueError("Incorrect prefix before final decision")
                tasks.append(q)
                turns.append(turns0)
    stats = answer_fields(tasks, turns, catalog, service.g.e)
    if stats[-1] != len(goal) or stats[1] != sum(
        v in ("answer", "success") for v in outcomes.values()
    ):
        raise ValueError("Different terminal counts")
    return stats


def independent():
    sessions = previous.tools.stage()
    if not sessions.marker(fit.parent.RESET).exists():
        return []
    sessions.checked(fit.parent.RESET)
    larger = trial.x.sessions()
    larger.checked(trial.x.edit.RESET)
    comparisons = [
        (trial.JOINT, larger),
        (fit.parent.BASE, sessions),
        (fit.parent.BOTH, sessions),
    ]
    goal = previous.route.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[
        1
    ]
    steps = previous.route.br.steps
    outcomes = {}
    fields = []
    rows = []
    for arm, engine in comparisons:
        hits, seq, doc, _, _ = engine.checked(arm)
        common = [hits[k] & goal[k] for k in ("search", "reading")]
        if arm == trial.JOINT:
            baseline = common
        outcomes[arm] = steps.stages(seq, doc, goal["search"], common[0])
        fields.append(row(arm, *terminal(doc, outcomes[arm], steps.service, common[0])))
        rows.append(
            row(
                arm,
                *(
                    v
                    for a, b in zip(common, baseline, strict=True)
                    for v in (len(a), len(a & b), len(a - b), len(b - a))
                ),
            )
        )
    failures = [
        row(arm, *(list(outcomes[arm].values()).count(k) for k in steps.STAGES))
        for arm in outcomes
    ]
    return [
        "Independent searches on the same evidence snapshot. Shared, Gained and Lost compare each compact file to Joint within the teacher's successes. The openings use literal first tokens.",
        "",
        *table("File/Search/Shared/Gained/Lost/Reading/Shared/Gained/Lost", rows, 1),
        "First failure across all 188 teacher-solved searches. Each case contributes once. Extra, Invalid and Answer follow a complete request sequence.",
        "",
        *table("File/Source/Argument/Second/Extra/Invalid/Answer/Solved", failures, 1),
        "Once the required requests were complete, Parsed counts terminal answers in the expected format. The next three columns count correct fields among those answers. Details requires both supporting numbers. These subsets differ by file.",
        "",
        *table("File/Sequence/Parsed/Verdict/Card/Value/Details/All", fields, 1),
        *[
            s.replace("relative to Original", "relative to Joint")
            for s in steps.report(outcomes, trial.JOINT)
        ],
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
    lines.extend(independent())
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
