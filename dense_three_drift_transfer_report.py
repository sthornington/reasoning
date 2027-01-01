"""Matched answer, reversal and structural transfer of the physical repairs."""

import dense_three_drift_transfer as run
import dense_three_transfer_report as score
from dense_channel_report import table
from followups import row

TITLE = "**Do the repaired attention files work on new reasoning problems?**"


def teacher():
    return run.p.stage().study().teacher()


def milestones():
    yield run.marker(run.RESET)
    # The first generalization report already watches this teacher marker.
    yield teacher().marker(score.s.TEST)
    yield run.source.stage().marker(run.source.JOINT)


def sets(hits, kind=None):
    a, b, c = score.by_view(hits, kind)
    return a, b, c, a & b & c


def paired(hits, baseline, goal, kind=None):
    z = sets(hits, kind)
    b = sets(baseline, kind)
    t = sets(goal, kind)
    shared = [r & q for r, q in zip(z, t, strict=True)]
    return [
        *(len(v) for v in shared),
        len(t[-1] - shared[-1]),
        len(shared[-1] - b[-1]),
        len((b[-1] & t[-1]) - shared[-1]),
    ]


def report():
    if not run.marker(run.RESET).is_file():
        return []
    run.checked(run.RESET)
    qs = run.p.stage().questions()
    results = {}
    costs = []
    for arm in run.ORDER[:-1]:
        replies, sec, rss = run.checked(arm)
        results[arm] = score.bridge.decode(qs, replies)
        n = run.p.N + len(run.t.b.d.source.repeats(run.p.N))
        costs.append(
            row(
                arm,
                *(f"{v:.2f}" for v in run.buffers(arm)),
                f"{rss:.1f}",
                f"{sec * 1000 / n:.2f}",
            )
        )
    ref = teacher()
    if ref.marker(score.s.TEST).is_file():
        results["120B"] = ref.checked(score.s.TEST)["rows"]
    totals, views, changes = [], [], []
    hits = {}
    for arm, results0 in results.items():
        raw, h = score.bridge.scoring.score(qs, results0, run.p.FAMILIES)
        totals.append(row(arm, raw[1], raw[2], raw[3], raw[5], raw[6]))
        hits[arm] = h["both"]
        views.append(row(arm, *score.counts(h["both"])))
    for arm in run.d.CUTS:
        for kind in ("all", *run.p.FAMILIES):
            select = None if kind == "all" else kind
            a = sets(hits[arm], select)[2]
            b = sets(hits[run.d.BASE], select)[2]
            changes.append(row(arm, kind, len(a), len(a - b), len(b - a)))
    overlap = []
    if "120B" in hits:
        for arm in run.ORDER[:-1]:
            for kind in ("all", *run.p.FAMILIES):
                select = None if kind == "all" else kind
                overlap.append(
                    row(
                        arm,
                        kind,
                        *paired(hits[arm], hits[run.JOINT], hits["120B"], select),
                    )
                )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#do-the-repaired-attention-files-work-on-new-reasoning-problems). Restoring Joint reproduced all 1,152 replies. The 32 problems each use three answer conventions and three views. Students have 24 tokens and the separate teacher comparison uses 768. Four requires both instructions under both premises. Twelve requires all three answer conventions.",
        "",
        '<a id="do-the-repaired-attention-files-work-on-new-reasoning-problems"></a>',
        "",
        *table("File/Valid/Correct/Reversals/Four/Twelve", totals, 1),
        "Each view has 96 sets of four. All requires the same set in every view. Losses and gains compare with the familiar view of each file.",
        "",
        *table(
            "File/Familiar/Words/Structure/All/Lost words/Gained words/Lost structure/Gained structure",
            views,
            1,
        ),
        "Structural changes compared with Throughout on the same problems.",
        "",
        *table("File/Family/Structure/Gained/Lost", changes, 2),
        *(
            [
                "Retention among teacher successes. Missed counts sets the teacher completed across all views. Gains and losses compare those sets against Joint.",
                "",
                *table(
                    "File/Family/Familiar/Words/Structure/All/Missed/Gained/Lost",
                    overlap,
                    2,
                ),
            ]
            if overlap
            else []
        ),
        "Memory in MiB. Device includes KV. Mean request time includes repeats.",
        "",
        *table("File/KV/Device/All buffers/RSS/ms per request", costs, 1),
    ]
