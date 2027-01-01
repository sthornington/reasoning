"""Measure the saved one-pass projections against both parents and the two-run intervention."""

import math

import dense_three_crossed_report as cross
import dense_three_local_trial as t
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit = t.fit
prev = cross.prev
TITLE = "**Can one model reproduce the swapped comparison?**"
ANCHOR = "can-one-model-reproduce-the-swapped-comparison"


def milestones():
    yield fit.READY
    yield t.marker(t.REPLAY, fit.PAIRS)
    for p in t.PANELS:
        yield t.marker(p, fit.RESET)


def agreement(raw, h, reference, donor):
    if (
        not len(h)
        or len(raw) != len(h)
        or len(donor) != len(h)
        or len(reference) != len(raw)
    ):
        raise ValueError("Unmatched replay")
    total = sum(x * x for x in donor)
    error = sum((x - y) ** 2 for x, y in zip(h, donor, strict=True))
    if not 0 < total < math.inf or not math.isfinite(error):
        raise ValueError("Bad projection magnitude")
    return (
        f"{math.sqrt(error / total):.5f}",
        sum((x > 0) == (y > 0) for x, y in zip(h, donor, strict=True)),
        sum(x == y for x, y in zip(raw, reference, strict=True)),
    )


def logic(p):
    other = p == t.CROSS
    final = t.marker(p, fit.RESET).exists()
    if not final and (other or not t.marker(p, fit.PAIRS).exists()):
        return []
    z = t.stage(p)
    if final:
        z.checked(p, fit.RESET)
    data = t.crossed.cases if other else t.base.fresh
    qs = data.questions()
    teacher = [
        [q.uid, text.strip() if done else "", n, done, t.base.fresh.panel.t.DIRECT]
        for q, (_, text, n, done) in zip(
            qs, data.reference().checked()["rows"], strict=True
        )
    ]

    def scores(records):
        return (
            cross.measure(qs, records)[0]
            if other
            else prev.score.score(qs, records, data.panel.FAMILIES)[1]
        )

    targets = scores(teacher)
    old = t.earlier(p, t.base.fit.FULL)
    files = {t.base.fit.FULL: old}
    if not other:
        t.swap.stage().checked(t.swap.RESET, t.swap.RESET)
        donor = t.swap.stage().checked(t.swap.FORWARD, t.swap.FORWARD)
        files["swap"] = donor
    arms = fit.ORDER[:-1] if final else fit.ORDER[:3]
    files.update({a: z.checked(p, a) for a in arms})
    cost = isolated(prev.cost)
    cost.trial, cost.gain = z, z.gain
    timing, rows, signal = [], [], []
    outcomes = {}
    for a, (raw, h, sec, rss) in files.items():
        records = prev.direct.score.bridge.decode(qs, raw)
        outcomes[a] = scores(records)
        if a in arms:
            timing.append(cost.cost(p, a, sec, rss, len(qs)))
            if not other:
                signal.append(row(a, *agreement(raw, h, donor[0], old[1])))
    for unit, target in targets.items():
        baseline = outcomes[t.base.fit.FULL][unit] & target
        for a, hit in outcomes.items():
            kept = hit[unit] & target
            rows.append(
                row(
                    unit,
                    a,
                    len(hit[unit]),
                    len(target),
                    len(kept),
                    len(target - kept),
                    len(kept - baseline),
                    len(baseline - kept),
                )
            )
    details = []
    if not other:
        details = [
            "The reference swap uses a second run. Error is the norm of the numerical difference divided by the norm of the Ridge signal. Sign counts matching polarities. Same counts identical completed token records against the swap, including termination. All counts use 1,152 prompts.",
            "",
            *table("File/Error/Sign/Same", signal, 1),
        ]
    return [
        ("Matched relevance questions." if other else "Earlier reasoning questions.")
        + " The zero control reproduced Late. "
        + (
            "Reopening it also reproduced all replies and comparisons."
            if final
            else "Interim results. The single-group controls and final reopening are pending."
        )
        + " Gained and Lost compare each file with Ridge on teacher successes. Right includes cases the teacher missed.",
        "",
        *table("Unit/File/Right/Teacher/Kept/Missed/Gained/Lost", rows, 2),
        *details,
        *cost.cost_table(timing),
    ]


def tools():
    if not t.marker(t.TOOLS, fit.RESET).is_file():
        return []
    z = t.evidence()
    z.checked(fit.RESET)
    baseline = z.checked(fit.BASE)
    old = t.base.evidence().stage(True).checked(t.base.fit.BASE)
    if baseline[:2] != old[:2] or baseline[4] != old[4]:
        raise ValueError("Late tool histories changed")
    teacher = t.base.prior.control.logic.native.study.previous.route.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[
        1
    ]
    return [
        "The restored tool histories reproduced Late. Gains and losses compare with Late among the teacher’s successes.",
        "",
        *table(
            "File/Task/Teacher/Kept/Missed/Gained/Lost",
            [
                prev.cost.relative(a, k, z.checked(a)[0][k], baseline[0][k], teacher[k])
                for a in fit.ORDER[:-1]
                for k in ("search", "reading")
            ],
            2,
        ),
    ]


def report():
    if not fit.READY.is_file():
        return []
    g, u = fit.checked()["error"]
    original = t.base.cut.head(t.base.cut.FULL).stat().st_size
    extra = []
    for a in fit.ORDER[:-1]:
        n = fit.head(a).stat().st_size - original
        extra.append(
            row(
                a,
                (n - 8) // 4,
                n,
                fit.head(a).stat().st_size + fit.config()["parents"][0]["bytes"],
            )
        )
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Joint stores four gate and four value changes. Pairs stores two opposing gate changes and one shared value change. Their relative weight errors are "
        + f"{g:.2%} and {u:.2%}. Values and Gates test the two groups in isolation. One averages the value changes. Zero uses the same runtime with a zero vector. All six use a single copy of Late. The extra parameters belong to the output file.",
        "",
        *table("File/Extra parameters/Extra bytes/Total bytes", extra, 1),
        *logic(t.REPLAY),
        *logic(t.CROSS),
        *tools(),
    ]
