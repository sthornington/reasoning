"""Keep synthetic command selection distinct from independent searches and reading."""

import dense_three_alphabet_report as prior
import dense_three_command_trial as study
from dense_channel_report import table
from followups import row
from width_study import read

fit = study.fit
TITLE = "**Can a fixed-size command refit restore evidence sessions?**"
ANCHOR = "can-a-fixed-size-command-refit-restore-evidence-sessions"
PANELS = (study.REPLAY, *study.logic.prior.PANELS)


def milestones():
    for c in fit.cap.CUTS:
        yield fit.marker(c)
        yield study.engine.marker(c)
        for p in PANELS:
            yield study.test.marker(c, p)


def first_choices(doc, s):
    cat = read(s.g.h.x.h.SNAPSHOT)
    a = s.g.t.task.score(doc["first"]["rows"], "direct", cat, keep_reading=True)
    b = s.g.score(doc["second"]["rows"], "direct")
    unneeded = sum(
        q["need"] == "read" and v["actions"][0][0] in ("facts", "web")
        for k, bench in s.PANELS
        for q, v in zip(bench.panel(), doc[k]["rows"], strict=True)
    )
    return a["first"] + len(b["first"]), a["grounded"] + len(b["correct"]), unneeded


def tools(c):
    study.verify(c)
    z = study.engine.stage(c)
    teacher = study.logic.parent.prior.control.logic.native.study.previous.route.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[
        1
    ]
    before = z.checked(fit.BASE)[0]
    first, rows = [], []
    for a in fit.ORDER[:-1]:
        hits, _, doc, sec, _ = z.checked(a)
        first.append(
            row(
                a,
                *prior.actions(doc, [k for k, _ in z.s.PANELS]),
                *first_choices(doc, z.s),
                f"{sec:.2f}",
            )
        )
        for k in ("search", "reading"):
            rows.append(row(k, a, *prior.retention(before[k], hits[k], teacher[k])))
    return [
        "First actions on 240 independent evidence sessions. First and Grounded count correct first requests and correct grounded outcomes on 192 searches. Unneeded counts calls on 48 reading controls. Seconds cover model generation. The unmodified file repeated the earlier sessions and all histories reproduced on rollback.",
        "",
        *table(
            "Write/Web/Facts/Invalid/Other parsed action/First/Grounded/Unneeded/Seconds",
            first,
            1,
        ),
        "Complete searches and matched reading outcomes. Gained and Lost are relative to Initial on the same direct teacher successes.",
        "",
        *table("Task/Write/Right/Teacher/Kept/Missed/Gained/Lost", rows, 2),
    ]


def guard(c, p):
    study.verify_logic(c, p)
    z = study.test.stage(c, p)
    if p == study.REPLAY:
        data = study.logic.fresh
        qs = data.questions()
        ref = [
            [q.uid, text.strip() if done else "", n, done, data.panel.t.DIRECT]
            for q, (_, text, n, done) in zip(
                qs, data.reference().checked()["rows"], strict=True
            )
        ]

        def score(records):
            return prior.transfer.prev.score.score(qs, records, data.panel.FAMILIES)[1]

        target = score(ref)

        def measure(raw, h):
            return score(prior.transfer.prev.direct.score.bridge.decode(qs, raw))
    else:
        qs = prior.paired.words.data.questions()[prior.paired.words.data.section(p)]
        target = prior.paired.words.teachers()["direct"][p]

        def measure(raw, h):
            return prior.earlier.assess(qs, raw, h)

    rows = []
    before = measure(*z.checked(p, fit.BASE)[:2])
    for a in study.COMPARE[:-1]:
        hits = measure(*z.checked(p, a)[:2])
        for key in target:
            if key in (
                "answer",
                "reversal",
                "flip",
                "stable",
                "both",
                "complete",
                "all",
            ):
                rows.append(
                    row(
                        p, key, a, *prior.retention(before[key], hits[key], target[key])
                    )
                )
    return rows


def report():
    cuts = [c for c in fit.cap.CUTS if fit.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Initial includes the previous format correction. Detector replaces one command row. Coordinates replaces 23 timing and action rows. Joint replaces both. Swapped exchanges only facts and web after the joint refit. All other deployment bytes are identical.",
        "",
    ]
    for c in cuts:
        info = fit.checked(c)
        size = (
            fit.cap.export.checked()["files"][c]["bytes"]
            + fit.head(c, fit.BASE).stat().st_size
        )
        out.extend(
            [
                f"**{c}** occupies {size:,} bytes including the readout. These are internal decisions on 384 held-out synthetic openings and 372 held-out continuation histories. Open counts detector passes. Top counts correct opening coordinates before thresholds. Selected requires both thresholds and the correct coordinate. Next counts correctly selected continuation steps with the preceding tokens supplied. Guards counts unwanted activations on the 384 training controls.",
                "",
                *table(
                    "Write/Open/Top/Selected/Continue open/Next/Guards",
                    [row(a, *info["held"][a]) for a in fit.ORDER[:-1]],
                    1,
                ),
            ]
        )
        if study.engine.marker(c).exists():
            out.extend(tools(c))
        else:
            out.extend(["Independent tool sessions and rollback are pending.", ""])
        panels = [p for p in PANELS if study.test.marker(c, p).exists()]
        if panels:
            out.extend(
                [
                    "Unaided decisions with unchanged comparison signals. Replication uses the single-record transfer set. Each pair of files reproduced the original format correction before editing and after rollback.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [x for p in panels for x in guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
