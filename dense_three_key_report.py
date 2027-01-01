"""Development, held requests and autonomous results from one transferred selector."""

import dense_three_binding_report as earlier
import dense_three_key_trial as trial
from dense_channel_report import table
from followups import row

TITLE = "**Can one projection recover the requested record after compression?**"
fit, study = trial.fit, trial.probe.study
t, d = trial.t, trial.paired.d


def milestones():
    yield fit.READY
    yield trial.marker(fit.RESET)
    yield trial.sessions().marker(fit.RESET)
    yield earlier.external.DEST


def direct():
    if not trial.marker(fit.RESET).is_file():
        return []
    trial.checked(fit.RESET)
    panel = d.checked()["rows"][d.TRAIN :]
    qs = t.b.confirm.questions()
    br = earlier.previous.br
    goals = br.scoring.score(
        qs, t.b.confirm.study().teacher().checked(t.b.t.s.TEST)["rows"], t.b.t.KINDS
    )[1]
    records, short, performance, solved = [], [], [], {}
    for arm in fit.ORDER[:-1]:
        items, traces, sec, rss = trial.checked(arm)
        costs = trial.buffers(arm)
        total = trial.N + len(t.b.d.source.repeats(trial.N))
        performance.append(
            row(
                arm,
                *(f"{v:.2f}" for v in costs),
                f"{rss:.1f}",
                f"{sec * 1000 / total:.2f}",
            )
        )
        answers = items[-384:]
        valid, _, hits = br.score(qs, br.decode(qs, answers), None)
        if arm == fit.BASE:
            prior, base = answers, hits
        short.append(
            row(
                arm,
                sum(a != b for a, b in zip(prior, answers, strict=True)),
                valid,
                *(
                    v
                    for k in br.scoring.UNITS[:3]
                    for v in (
                        len(hits[k] & goals[k]),
                        len(hits[k] - base[k]),
                        len(base[k] - hits[k]),
                    )
                ),
            )
        )
        for j, domain in enumerate(("Quakes", "Rain")):
            cut = slice(j * d.EXAM, (j + 1) * d.EXAM)
            metrics = [
                earlier.classify(seq, gold, tokens, trace, d.positions(seq))
                for (seq, gold), (tokens, _), trace in zip(
                    panel[cut], items[cut], traces[cut], strict=True
                )
            ]
            locations = {i for i, (start, _) in enumerate(metrics) if start}
            correct = {i for i, (_, tag) in enumerate(metrics) if tag == "exact"}
            solved[arm, domain] = correct
            before = solved[fit.BASE, domain]
            records.append(
                row(
                    arm,
                    domain,
                    len(locations),
                    len(earlier.groups(locations, 3)),
                    len(correct),
                    len(earlier.groups(correct, 3)),
                    len(earlier.groups(correct, 12)),
                    len(correct - before),
                    len(before - correct),
                )
            )
    out = [
        "On 432 held-out prompts per domain, Initial counts correct pointer positions before generation. Three requires changing the requested subject across the same three cards. Twelve also requires both instructions and both sides of the threshold. Gains and losses compare all complete replies with Matched. Restoration reproduced all 1,248 replies and traces.",
        "",
        *table(
            "Key/Domain/Initial/Three pointers/Replies/Three replies/Twelve/Gained/Lost",
            records,
            2,
        ),
    ]
    if earlier.external.DEST.exists():
        ref = earlier.external.teacher().checked()["rows"]
        queries = earlier.external.exam()
        lines = []
        for j, domain in enumerate(("Quakes", "Rain")):
            cut = slice(j * d.EXAM, (j + 1) * d.EXAM)
            target = {
                i
                for i, ((_, text, _, done), q) in enumerate(
                    zip(ref[cut], queries[cut], strict=True)
                )
                if done and text.strip() == q["gold"]
            }
            for arm in fit.ORDER[:-1]:
                kept = solved[arm, domain] & target
                base = solved[fit.BASE, domain] & target
                lines.append(
                    row(
                        arm,
                        domain,
                        len(target),
                        len(kept),
                        len(target - kept),
                        len(kept - base),
                        len(base - kept),
                        len(earlier.groups(kept, 3)),
                    )
                )
        out.extend(
            [
                "Matching the independent 120B reference within its successful replies at the same limit.",
                "",
                *table("Key/Domain/Teacher/Kept/Missed/Gained/Lost/Three", lines, 2),
            ]
        )
    return [
        *out,
        "Short reasoning on 384 prompts. Changed counts different replies. Answer, Reversal and Four count retained teacher successes. Gains and losses count all changes in correctness relative to Matched.",
        "",
        *table(
            "Key/Changed/Valid/Answer/Gained/Lost/Reversal/Gained/Lost/Four/Gained/Lost",
            short,
            1,
        ),
        "Memory in MiB and mean request time in milliseconds including repeats. Device includes the KV cache.",
        "",
        *table("Key/KV/Device/All buffers/RSS/ms", performance, 1),
    ]


def independent():
    s = trial.sessions()
    if not s.marker(fit.RESET).exists():
        return []
    s.checked(fit.RESET)
    old = trial.older.stage().checked(trial.probe.parent.BOTH)
    comparison = study.previous.route
    steps = comparison.br.steps
    teacher = comparison.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[
        1
    ]
    rows, fields = [], []
    for arm in fit.ORDER[:-1]:
        hits, seq, doc, seconds, replies = s.checked(arm)
        if arm == fit.BASE and (hits != old[0] or seq != old[1] or replies != old[4]):
            raise ValueError("Starting sessions differ from translated student")
        shared = [hits[k] & teacher[k] for k in ("search", "reading")]
        if arm == fit.BASE:
            ref = shared
        outcomes = steps.stages(seq, doc, teacher["search"], shared[0])
        counts = study.terminal(doc, outcomes, steps.service, shared[0])
        fields.append(row(arm, *counts))
        rows.append(
            row(
                arm,
                *(
                    v
                    for a, b in zip(shared, ref, strict=True)
                    for v in (len(a), len(a - b), len(b - a))
                ),
                f"{seconds:.2f}",
            )
        )
    return [
        "Independent searches and readings within the teacher's 188 and 48 successes. Gains and losses are relative to the compact Matched control. Reinstalling its selector reproduced all 240 sessions.",
        "",
        *table("Key/Search/Gained/Lost/Reading/Gained/Lost/Seconds", rows, 1),
        "First reply after completing the required requests in order. Parsed counts answers with valid formatting. Details requires the card and measurement together. All includes the correct verdict.",
        "",
        *table("Key/Sequence/Parsed/Verdict/Card/Measurement/Details/All", fields, 1),
    ]


def report():
    if not fit.READY.exists():
        return []
    doc = fit.checked()
    training = []
    for arm in ("joint", *fit.ORDER[:-1]):
        correct, groups, level, change = doc["metrics"][arm]
        training.append(row(arm, correct, groups, f"{level:.4f}", f"{change:.4f}"))
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-one-projection-recover-the-requested-record-after-compression). Only one row of 2,816 weights changes. The 712.7 MB student runs independently. Joint is the 1.82B donor, Matched the starting compact file, Ordinary matches all token scores, Contrast emphasizes changes with the requested name, and Rotated pairs those changes incorrectly.",
        "",
        '<a id="can-one-projection-recover-the-requested-record-after-compression"></a>',
        "",
        "Development data only. Correct counts the requested position winning among all tokens on 216 prompts. Three requires choosing all three records as the request changes. The last columns are root mean squared errors against the donor on token scores and on changes at the same records.",
        "",
        *table("Key/Correct/Three of 72/Score error/Change error", training, 1),
        *independent(),
        *direct(),
    ]
