"""Separate development competition, autonomous outcomes and replicated traces."""

import dense_three_key_lock_report as diagnostic
import dense_three_key_report as earlier
import dense_three_prefix_lock as replay
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

trial, fit = replay.trial, replay.fit
TITLE = "**Can a weight edit keep generated tokens from displacing evidence?**"


def milestones():
    z = trial.stage()
    yield fit.READY
    yield z.sessions().marker(fit.RESET)
    yield z.marker(fit.RESET)
    for arm in fit.EDITS:
        yield replay.study().marker(arm)
    yield earlier.earlier.external.DEST


def independent(z):
    s = z.sessions()
    if not s.marker(fit.RESET).exists():
        return []
    s.checked(fit.RESET)
    old = trial.previous.sessions()
    old.checked(fit.RESET)
    comparison = earlier.study.previous.route
    teacher = comparison.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[
        1
    ]
    rows = []
    original = old.checked(fit.BASE)
    for arm in fit.ORDER[:-1]:
        hits, seq, _, sec, replies = s.checked(arm)
        if arm == fit.BASE and (hits, seq, replies) != (
            original[0],
            original[1],
            original[4],
        ):
            raise ValueError("Unstable starting model")
        before = fit.PARENTS.get(arm, fit.BASE)
        unprotected = old.checked(before)[0]
        for label in ("search", "reading"):
            goal = teacher[label]
            a = unprotected[label] & goal
            b = hits[label] & goal
            c = original[0][label] & goal
            rows.append(
                row(
                    arm,
                    label,
                    before,
                    len(goal),
                    len(a),
                    len(b),
                    len(goal - b),
                    len(b - a),
                    len(a - b),
                    len(b - c),
                    len(c - b),
                    f"{sec:.2f}",
                )
            )
    return [
        "Independent sessions on the previously studied evidence panels. Within teacher successes, compare each file to its source selector before the new constraint and to the original Matched model. Seconds cover both panels. The original selector reproduced the earlier control and restoring it reproduced all 240 sessions.",
        "",
        *table(
            "Key/Task/Source/Teacher/Before/After/Missed/Gained/Lost/New vs original/Lost vs original/Seconds",
            rows,
            3,
        ),
    ]


def traces():
    study = replay.study()
    results = []
    for arm in fit.EDITS:
        if not study.marker(arm).is_file():
            continue
        before = fit.PARENTS[arm]
        src = replay.lock.checked(before)
        current = study.checked(arm)
        diagnostic.results(arm, current)
        if [q.prompt for q, _ in src] != [q.prompt for q, _ in current]:
            raise ValueError("Different evidence at reply time")
        for label in ("Search", "Reading"):

            def measures(rows, group=label):
                return [
                    diagnostic.movement(case, variants[study.NATURAL][1])
                    for case, variants in rows
                    if case.group == group
                ]

            a, b = measures(src), measures(current)
            results.append(
                row(
                    arm,
                    label,
                    before,
                    len(a),
                    *(
                        sum(d[k] for d in states)
                        for k in ("correct", "self", "lost")
                        for states in (a, b)
                    ),
                )
            )
    if not results:
        return []
    return [
        "Reopen each model's own responses on identical prompts after correct requests or with evidence supplied. Right counts initial selection of the requested record. Self counts use of a generated token during a card digit. Displaced counts a correct initial selection followed by self-copying. Each pair compares the source and edited selectors. All replays reproduced the independent replies and restored their original traces.",
        "",
        *table(
            "Key/Task/Source/Cases/Right before/Right after/Self before/Self after/Displaced before/Displaced after",
            results,
            3,
        ),
    ]


def report():
    if not fit.READY.is_file():
        return []
    metrics = fit.checked()["metrics"]
    dev = []
    for name in (
        fit.BASE,
        fit.key.PLAIN,
        fit.PLAIN,
        fit.CONTROL,
        fit.key.PAIR,
        fit.PAIR,
    ):
        right, triples, moved, lost, drift = metrics[name]
        dev.append(row(name, right, triples, moved, lost, f"{drift:.4f}"))
    z = trial.stage()
    direct = isolated(earlier)
    direct.trial, direct.fit = z, fit
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-a-weight-edit-keep-generated-tokens-from-displacing-evidence). Answer protects reply prefixes during the Ordinary transfer. Paired does the same for Contrast. Prompt protects an equal number of prompt positions during Ordinary. Each changes the same 2,816 weights in the 712.7 MB file. The decoder stays unchanged.",
        "",
        '<a id="can-a-weight-edit-keep-generated-tokens-from-displacing-evidence"></a>',
        "",
        "Development only. Initial counts correct choices on 216 prompts. Three counts groups of three with every request correct. Overtaken means one of four supplied answer tokens outranks the prompt winner. Displaced counts overtaken cases that started right. Drift is the root mean squared change from Matched at the four reply positions.",
        "",
        *table("Key/Initial/Three of 72/Overtaken/Displaced/Drift", dev, 1),
        *independent(z),
        *traces(),
        *direct.direct(),
    ]
