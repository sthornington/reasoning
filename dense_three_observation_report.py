"""Compare measurement-only weight edits to exact byte-matched controls."""

import dense_three_mobile_report as base
import dense_three_observation_order as crossed
import dense_three_observation_sessions as transfer
import dense_three_observation_trial as z
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Does the measurement reader follow the right record?**"
ANCHOR = "does-the-measurement-reader-follow-the-right-record"
fit = z.fit
panel = base.panel
sessions = isolated(base.prior.previous)
sessions.z, sessions.fit = transfer, fit


def milestones():
    yield from (fit.READY, z.READY, panel.REF, panel.DEST)
    yield from (crossed.READY, crossed.p.REF, crossed.p.DEST)
    for p in transfer.PANELS:
        for a in transfer.ORDER:
            yield transfer.marker(p, a)


def paired(success, bit):
    return sum((i ^ bit) in success for i in success if not i & bit)


def order_score(qs, replies):
    verdict, exact = base.prior.score(qs, replies)
    value = {
        i
        for i, (s, _) in enumerate(replies)
        if s.split()[2:3] == qs[i]["gold"].split()[2:3]
    }
    first = {i for i, q in enumerate(qs) if q["above"] == q["order"]}
    return exact, (
        len(verdict),
        len(value),
        len(exact),
        len(exact & first),
        len(exact - first),
        paired(value, 1),
        paired(exact, 1),
        paired(exact, 2),
        paired(exact, 4),
        sum(all(i + d in exact for d in range(8)) for i in range(0, len(qs), 8)),
    )


def order_table():
    if not crossed.READY.is_file():
        return []
    qs = crossed.panel()
    scores = {}
    if crossed.p.REF.exists():
        scores["direct"] = order_score(
            qs, [(s, e) for _, s, _, e in crossed.p.checked(False)]
        )
    if crossed.p.DEST.exists():
        scores["deliberating"] = order_score(
            qs, [(s, e) for _, s, _, e, _ in crossed.p.deliberating()]
        )
    for a, (raw, _, _) in crossed.held().items():
        if a != fit.RESET:
            scores[a] = order_score(qs, [(s, ids[-1] == 2) for ids, s in raw])
    refs, delta = [], []
    baseline = scores[fit.BASE][0]
    for a in fit.ORDER[:-1]:
        hits = scores[a][0]
        delta.append(
            row(
                a,
                len(baseline - hits),
                len(hits - baseline),
                *base.subjects(qs, baseline, hits),
            )
        )
        for k in ("direct", "deliberating"):
            if k in scores:
                refs.append(
                    row(a, k, *base.prior.retained(scores[k][0], hits, baseline))
                )
    return [
        "On 384 new histories the two supplied measurements fall on opposite sides of a fixed threshold. Change the month on the card and in the recorded lookup together, reverse the comparison or exchange the record order. Keep the two measurement records intact. Both runs of Sorted matched token for token.",
        "",
        "First and Last count complete answers by position of the requested record out of 192 each. Value pair counts the correct third field for both requested months. Month, Instruction and Order require two complete answers for 192 pairs each. Eight requires all combinations for 48 groups.",
        "",
        *table(
            "Reader/Verdict/Value/Complete/First/Last/Value pair/Month/Instruction/Order/Eight",
            [row(a, *v[1]) for a, v in scores.items()],
            1,
        ),
        *table("Reader/Lost/Gained/Change/Low/High", delta, 1),
        *table(
            "Reader/Teacher/Right/Teacher right/Kept/Missed/Shared lost/Teacher gains/Lost/Gained",
            refs,
            2,
        ),
    ]


def results(qs, outputs, refs):
    mask = set(range(len(qs)))
    basic, detail, change = [], [], []
    for a, (raw, seconds, rss) in outputs.items():
        if a == fit.RESET:
            continue
        verdict, exact = base.prior.score(qs, [(s, ids[-1] == 2) for ids, s in raw])
        if a == fit.BASE:
            original = exact
        basic.append(
            row(
                a,
                len(verdict),
                len(exact),
                len(base.prior.paired(exact, mask, 2)),
                len(base.prior.paired(exact, mask, 1)),
                len(base.prior.chunks(exact, mask)),
                len(original - exact),
                len(exact - original),
                *base.subjects(qs, original, exact),
                f"{seconds:.2f}",
                f"{rss:.1f}",
            )
        )
        for k in (1, 2):
            group = {i for i, q in enumerate(qs) if q["user"].count("USGS ") == k}
            if len(group) != 192:
                raise ValueError("Unmatched distractors")
            observed = {
                i for i in group if raw[i][1].split()[2:3] == qs[i]["gold"].split()[2:3]
            }
            detail.append(
                row(
                    a,
                    k,
                    len(observed),
                    len(group & verdict),
                    len(group & exact),
                    len(base.prior.chunks(exact, group)),
                )
            )
        for p, v in refs.items():
            change.append(row(a, p, *base.prior.retained(v, exact, original)))
    return [
        "Reloaded outputs on the same 384 development histories. Both baseline runs reproduced Sorted. The comparison weights did not change. A pair requires two complete replies. Four requires all four combinations. Intervals resample the 12 subjects in 2,000 draws. Times and peak process RSS include repeats.",
        "",
        *table(
            "Reader/Verdict/Complete/Instruction/Observation/Four/Lost/Gained/Change/Low/High/Seconds/RSS MiB",
            basic,
            1,
        ),
        "Each condition has 192 histories. The third response field must match the requested value to receive value credit. An earlier measurement appears only in the two-record condition. These two groups cover different subjects.",
        "",
        *table("Reader/Measurements/Value/Verdict/Complete/Four", detail, 1),
        *table(
            "Reader/Teacher/Right/Teacher right/Kept/Missed/Shared lost/Teacher gains/Lost/Gained",
            change,
            2,
        ),
    ]


def report():
    if not fit.READY.is_file():
        return []
    doc = fit.checked()
    out = [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Sorted uses the original measurement reader. Zero removes four name similarity coefficients. Invert reverses them. Refit removes the same four and learns the 56 local coefficients from 384 separate training histories. The entire deployment remains 490,908,724 bytes. The requested measurement always comes last on these histories.",
        "",
        "Correct locations from 384 training and 192 earlier development histories. Sorted records the original location. For Zero and Refit we can score all positions offline from the stored local projections alone. No replies are generated for this table.",
        "",
        *table(
            "Reader/Training/Development",
            [row(a, *doc["scores"][a]) for a in (fit.BASE, fit.ZERO, fit.RETRAIN)],
            1,
        ),
    ]
    if z.READY.is_file():
        qs = panel.panel()
        refs = {}
        if panel.REF.is_file():
            refs["direct"] = base.prior.score(
                qs, [(s, e) for _, s, _, e in panel.checked(False)]
            )[1]
        if panel.DEST.is_file():
            refs["deliberating"] = base.prior.score(
                qs, [(s, e) for _, s, _, e, _ in panel.deliberating()]
            )[1]
        out += results(qs, z.held(), refs)
    out += order_table()
    out += sessions.searches()
    out += sessions.reasoning()
    return out
