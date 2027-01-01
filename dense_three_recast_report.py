"""Track topic selectivity, exact next replies and independent evidence sessions."""

import array
import math
from operator import mul

import dense_three_command_fit_report as tools
import dense_three_recast_trial as trial
import dense_three_span_report as scoring
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

s = trial.fit
audit = isolated(tools)
audit.study, audit.fit = s.sessions, s.model
TITLE = "**Does matching activations across topics improve tool use?**"
ANCHOR = "does-matching-activations-across-topics-improve-tool-use"


def milestones():
    for c in s.f.cap.CUTS:
        yield s.marker(c)
        yield trial.marker(c)
        yield s.sessions.engine.marker(c)
        for p in tools.PANELS:
            yield s.sessions.test.marker(c, p)


def groups(qs):
    tags = [q["gold"].split()[0] for q in qs]
    if not set(tags) <= {"FACT", "WEB", "YES", "NO"}:
        raise ValueError("Unrecognized action")
    return {
        kind: {i for i, v in enumerate(tags) if v in types}
        for kind, types in (
            ("catalog", ("FACT",)),
            ("date", ("WEB",)),
            ("decision", ("YES", "NO")),
        )
    }


def complete(c):
    trial.verify(c)
    z = trial.stage(c)
    qs = trial.exam()
    teacher = (
        trial.reference.checked()["rows"] + trial.wind.reference().checked()["rows"]
    )
    target = scoring.success([(text, done) for _, text, n, done in teacher], qs)
    scores = {}
    costs = []
    for a in s.ORDER[:-1]:
        raw, _signals, sec, rss = z.checked(trial.PANEL, a)
        scores[a] = scoring.success(
            [(text, tokens[-1] == 2) for tokens, text in raw], qs
        )
        costs.append(row(a, f"{sec:.2f}", f"{rss:.1f}"))
    rows = []
    by_action = groups(qs)
    for j, topic in enumerate(trial.DOMAINS):
        block = set(range(j * trial.data.HELD, (j + 1) * trial.data.HELD))
        if {qs[i]["domain"] for i in block} != {(0, 1, trial.data.WIND)[j]}:
            raise ValueError("Wrong topic order")
        for k, ids in by_action.items():
            mask = ids & block
            for a, outcome in scores.items():
                rows.append(
                    row(
                        topic,
                        k,
                        a,
                        len(mask),
                        *tools.prior.retention(
                            scores[s.BASE] & mask, outcome & mask, target & mask
                        ),
                    )
                )
    return [
        "Exact next replies on 1,440 supplied histories. Each model must choose the action, write the whole response and stop. Each topic has 480 histories clustered by subject. Earthquake and rainfall share subjects. Wind has different subjects. Teacher uses direct responses with the same 24-token limit. Gained and Lost track changes on the teacher's successes relative to Original. These are previously studied panels. Earlier records are supplied, so these replies earn no independent search credit.",
        "",
        *table("Topic/Reply/Write/N/Right/Teacher/Kept/Missed/Gained/Lost", rows, 3),
        "Seconds cover generation including 60 repeats. RSS measures peak host process memory in MiB. All comparison traces were unchanged and rollback reproduced the original replies.",
        "",
        *table("Write/Seconds/RSS", costs, 1),
    ]


def choice_counts(events):
    counts = [0] * 3
    correct = [0] * 3
    for truth, scores, detector in events:
        k = max(range(23), key=scores.__getitem__)
        if (
            detector >= s.earlier.probe.diag.probe.DETECT
            and scores[k] >= s.earlier.probe.diag.probe.MINIMUM
            and k < 3
        ):
            counts[k] += 1
            correct[k] += int(k == truth)
    return counts, correct


def rainfall(c, metrics):
    # Recompute the held choices from the captured states and reloaded rows.
    d = s.f.source.D
    labels = s.orig.examples()[1][-120:]
    if [labels.count(i) for i in range(3)] != [36, 36, 48]:
        raise ValueError("Different required actions")
    with s.orig.checked(c).open("rb") as file:
        file.seek((s.orig.N - 120) * s.f.WIDTH)
        states = [array.array("f", file.read(s.f.WIDTH)) for _ in labels]
    inputs = [(v, math.hypot(*v)) for v in states]
    rows = []
    for a in s.ORDER[:-1]:
        weights = array.array("f", s.extract(s.head(c, a).read_bytes()))
        w = [weights[i : i + d] for i in range(0, len(weights), d)]
        events = []
        for truth, (x, norm) in zip(labels, inputs, strict=True):
            scores = [sum(map(mul, x, q)) / norm for q in w]
            events.append((truth, scores[:23], scores[23]))
        counts, correct = choice_counts(events)
        if sum(correct) != metrics[a][5]:
            raise ValueError("Different held action count")
        rows.append(row(a, *counts, *correct))
    return [
        "Rainfall requires 36 catalog requests, 36 date requests and 48 verdicts. The first three columns count selections after both thresholds. The last three count correct selections by required action. A verdict here means choosing to answer. Its contents are scored separately on the complete histories.",
        "",
        *table(
            "Write/Catalog/Date/Verdict/Right catalog/Right date/Right verdict", rows, 1
        ),
    ]


def report():
    cuts = [c for c in s.f.cap.CUTS if s.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
    ]
    for c in cuts:
        metrics = s.checked(c)["held"]
        out.extend(
            [
                f"**{c}**. Original starts with the joint request refit. Match each of 2,064 training positions across earthquake, tide and power. Adjust only the detector, only the action rows, both, or reverse both changes. The signed comparison, copy rows and deployment size remain fixed.",
                "",
                "Held diagnostic positions. Open and Next count earlier openings and continuations out of 384 and 372. For each topic Gate counts detector passes out of 120, Top counts correct highest action scores before either threshold and Right counts correct selections after both. Change and Same require both positions correct on 60 changed-action and 36 stable-action pairs. Pairs overlap.",
                "",
                *table(
                    "Write/Open/Next/Quake gate/Top/Right/Change/Same/Rain gate/Top/Right/Change/Same",
                    [
                        row(a, *(v[i] for i in (0, 1, 8, 9, 2, 3, 4, 10, 11, 5, 6, 7)))
                        for a in s.ORDER[:-1]
                        for v in (metrics[a],)
                    ],
                    1,
                ),
            ]
        )
        out.extend(rainfall(c, metrics))
        if trial.marker(c).exists():
            out.extend(complete(c))
        if s.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Original")
                for line in audit.tools(c)
            )
        panels = [p for p in tools.PANELS if s.sessions.test.marker(c, p).exists()]
        if panels:
            out.extend(
                [
                    "Independent reasoning controls with the same underlying comparisons. The original responses and comparison traces repeated after rollback.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [x for p in panels for x in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
