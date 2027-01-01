"""Check a deployed match of residual patterns against two linear readouts."""

import dense_three_evidence_trial_report as old
import dense_three_month_report as month
import dense_three_repeat_month as replicate
import dense_three_repeat_trial as m
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row
from width_study import read

TITLE = "**Does a repeated pattern in the residual stream identify missing evidence?**"
ANCHOR = "does-a-repeated-pattern-in-the-residual-stream-identify-missing-evidence"
f = m.fit
paired = isolated(old)
paired.study = m.study
audit = isolated(old.prior.first.tools)
audit.study, audit.fit = m.sessions, m.model


def milestones():
    for c in f.a.CUTS:
        yield f.marker(c)
        yield m.trial.marker(c)
        yield replicate.marker(c)
        yield m.sessions.engine.marker(c)
        for p in old.prior.first.tools.PANELS:
            yield m.sessions.test.marker(c, p)


ORDERS = ("Initial", "Reordered")


def totals(doc):
    axes, actions = [], []
    for a in f.TRAINED:
        v = doc["rows"][a]
        for k, score in zip(("Card", "Date"), v["axes"], strict=True):
            axes.append(row(a, k, *score))
        for name, score in zip(ORDERS, v["actions"], strict=True):
            actions.append(row(a, name, *score[:7]))
    locations = [row(k, *v) for k, v in zip(ORDERS, doc["pointers"], strict=True)]
    return axes, actions, locations


def sizes(c):
    body = read(m.old.time.cap.export.READY)["data"]["files"][c]["bytes"]
    parent = f.head(c, f.BASE).stat().st_size
    out = []
    for a in (f.BASE, *f.TRAINED):
        n = f.head(c, a).stat().st_size
        out.append(
            row(a, n, body + n, 2 * (f.d.D + 1) if a == f.BASE else 18, parent - n)
        )
    return out


def transfer(c):
    replicate.verify(c)
    qs = month.data.exam()
    teacher = month.data.teacher().checked()
    _, ref = month.base.outcomes(
        qs, [(text, done) for _, text, _, done in teacher["rows"]]
    )
    z = replicate.study.stage(c)
    rows, costs, overlap, matched = [], [], [], []
    for a in f.ORDER[:-1]:
        raw, _, sec, rss = z.checked(replicate.study.PANEL, a)
        start, exact = month.base.outcomes(qs, [(s, t[-1] == 2) for t, s in raw])
        if a == f.BASE:
            parent = exact
        rows.append(row(a, len(start), *month.summary(exact, qs)))
        overlap.append(row(a, *month.base.tools.prior.retention(parent, exact, ref)))
        costs.append(row(a, f"{sec:.2f}", f"{rss:.1f}"))
        for place in (0, 2):
            mask = {i for i, q in enumerate(qs) if q["placement"] == place}
            matched.append(
                row(
                    a,
                    "First" if place == 0 else "Last",
                    *(
                        sum(qs[i]["offset"] == k and qs[i]["has"] for i in exact & mask)
                        for k in (-1, 0, 1)
                    ),
                    *month.base.tools.prior.retention(
                        parent & mask, exact & mask, ref & mask
                    ),
                )
            )
    return [
        "The same files on the [1,152 supplied histories](#"
        + month.ANCHOR
        + "). The teacher results were already known. All student heads were fixed before testing here. The residual baseline reproduced the previous Labels arm, comparison traces matched and rollback passed.",
        "",
        *month.score_table(rows),
        "Gains and losses count teacher successes relative to Residual.",
        "",
        *table("Write/Right/Teacher/Kept/Missed/Gained/Lost", overlap, 1),
        "With the requested card present, Early, Same and Late each count 96 cases per placement. The remaining columns include all 576 histories per placement.",
        "",
        *table(
            "Write/Observation/Early/Same/Late/Right/Teacher/Kept/Missed/Gained/Lost",
            matched,
            2,
        ),
        "Generation including repeated prompts. Peak RSS in MiB.",
        "",
        *table("Write/Seconds/RSS", costs, 1),
    ]


def report():
    cuts = [c for c in f.a.CUTS if f.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Residual reads two individual activations at the end of the history. Match compares sequences of activations at the learned name and date positions with other spans. It assumes two tokens per name and seven per date. Teacher weights the training signals by teacher changes. Rotated moves these weights between questions. Move-name and Move-date shift just the indicated comparison by one token while keeping the copying positions fixed.",
        "",
    ]
    for c in cuts:
        axes, actions, locations = totals(f.checked(c))
        out.extend(
            [
                f"**{c}**. Coefficients count only the two decision rows including their biases. Total bytes include the model and head. Scanning other spans adds computation and a temporary cache. Compare runtime and memory separately.",
                "",
                *table(
                    "Fit/Head bytes/Total bytes/Coefficients/Bytes saved", sizes(c), 1
                ),
                "Positions checked after fitting against the answer in the corresponding request. Each order has 384 names and 192 dates with the relevant card present. These checks use the existing selectors shared by all fits.",
                "",
                *table("Order/Name/Date", locations, 1),
                "Right counts correct signs out of 768. Move counts changes in the right direction and Both counts pairs with two correct signs, each out of 384.",
                "",
                *table("Fit/Factor/Right/Move/Both", axes, 2),
                "Predicted action from the two scores alone, before the detector, vocabulary and generation. Each order has 384 histories, 288 changed pairs, 288 stable pairs and 48 groups.",
                "",
                *table(
                    "Fit/Order/Catalog/Date/Answer/Right/Change/Stable/Groups",
                    actions,
                    2,
                ),
            ]
        )
        if m.trial.marker(c).exists():
            out.extend(
                line.replace("relative to Omit", "relative to Residual").replace(
                    "The initial omission baseline repeated",
                    "The earlier two-row baseline repeated on both orders",
                )
                for line in paired.replies(c)
            )
        if replicate.marker(c).exists():
            out.extend(transfer(c))
        if m.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Residual")
                for line in audit.tools(c)
            )
        panels = [
            p
            for p in old.prior.first.tools.PANELS
            if m.sessions.test.marker(c, p).exists()
        ]
        if panels:
            out.extend(
                [
                    "Unaided checks relative to Residual.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [r for p in panels for r in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
