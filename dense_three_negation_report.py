"""Readout diagnostics, actual exported results and losses on negation pairs."""

import dense_three_contrast_reason_report as earlier
import dense_three_negation_sort as sorting
import dense_three_negation_teacher as teacher
import dense_three_negation_trial as m
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row
from width_study import read

TITLE = "**Can two projections separate a comparison from its negation?**"
ANCHOR = "can-two-projections-separate-a-comparison-from-its-negation"
f = m.fit
fit = f.fit
audit = isolated(earlier.study.audit)
audit.study, audit.fit = m.sessions, m.model
retention = earlier.study.retention


def milestones():
    yield teacher.SHORT
    yield teacher.LONG
    for c in fit.CUTS:
        yield f.marker(c)
        yield sorting.marker(c)
        yield m.trial.marker(c)
        yield m.sessions.engine.marker(c)
        for p in audit.PANELS:
            yield m.sessions.test.marker(c, p)


def calibration(c):
    f.checked(c)
    doc = fit.checked(c)
    body = read(f.f.prior.old.time.cap.export.READY)["data"]["files"][c]["bytes"]
    rows = []
    for a in (f.BASE, *fit.METHODS):
        head = f.head(c, a).stat().st_size
        if a == f.BASE:
            results = [
                "–",
                "–",
                fit.old.checked(c)["fit"][f.BASE][2],
                "–",
                "–",
                doc["linear"],
            ]
            n = 529
        else:
            results = doc["training"][a] + doc["held"][a]
            n = 98 if a in fit.SMALL else 1058
        rows.append(row(c, a, n, head - 868172, head + body, *results))
    return rows


def units(s):
    if not s <= set(range(m.data.N)):
        raise ValueError("Unknown reply")
    pairs = {i for i in s if i % 8 < 4 and (i ^ 6) in s}
    groups = {i for i in range(0, m.data.N, 8) if all(i + k in pairs for k in range(4))}
    both = {i for i in groups if i % 32 < 16 and (i ^ 16) in groups}
    return s, pairs, groups, both


def paired(qs, ref, base, exact):
    for name, mask, target, b, a in zip(
        ("Replies", "Negation pairs", "Eight replies", "Both orders"),
        units(set(range(m.data.N))),
        units(ref),
        units(base),
        units(exact),
        strict=True,
    ):
        yield (
            name,
            len(mask),
            *retention(b, a, target),
            *earlier.interval(qs, mask, b & target, a & target),
        )


def measures(signs, exact):
    plain = {i for i in range(m.data.N) if i % 8 < 4}
    _, pairs, eight, both = units(exact)
    return (
        len(signs & plain),
        len(signs - plain),
        len(units(signs)[1]),
        len(exact & plain),
        len(exact - plain),
        len(pairs),
        len(eight),
        sum(i % 16 == 0 for i in eight),
        sum(i % 16 == 8 for i in eight),
        len(both),
    )


def clamp(signs, forced):
    out = []
    for p in (0, 1):
        mask = {i for i in range(m.data.N) if i // 4 % 2 == p}
        out.extend((len((forced - signs) & mask), len((signs - forced) & mask)))
    return out


def sort_counts(rows):
    return [
        sum(v[0] for v in rows),
        sum(v[1] for v in rows),
        sum(rows[i][2] for i in sorting.NEGATED),
        sum(rows[i][2] for i in sorting.OPPOSITE),
    ]


def variability(c):
    doc = sorting.checked(c)
    scores = doc["scores"]
    reference = sort_counts(scores[fit.RANKED])
    stable = sort_counts(scores[sorting.STABLE])
    controls = []
    for j, values in enumerate(
        zip(*(sort_counts(r) for r in doc["random"]), strict=True)
    ):
        v = sorted(values)
        if len(v) != 128:
            raise ValueError("Missing random selections")
        controls.append(
            row(
                ("Directions", "Complete", "Negation", "Opposite")[j],
                v[0],
                v[3],
                (v[63] + v[64]) / 2,
                v[124],
                v[127],
                sum(x > reference[j] for x in v),
                sum(x > stable[j] for x in v),
            )
        )
    return [
        f"**{c}**. [Sorting and activation swaps](ACTIVATIONS.md#do-selected-coordinates-transfer-across-whole-wording-pairs). Stable ranks coordinates by how consistently their fitted contributions recur across inner folds. Each numbered column counts subjects with all four directions correct out of 24 when that wording pair was omitted. Complete sums these counts across the eight folds. Directions counts individual signs out of 768.",
        "",
        *table(
            "Write/Directions/Complete/Negation/Opposite/1/2/3/4/5/6/7/8",
            [
                row(a, *sort_counts(scores[a]), *(v[1] for v in scores[a]))
                for a in sorting.ARMS
            ],
            1,
        ),
        "Negation counts successful exchanges of the modifier on four pairs out of 96 subject and wording combinations. Opposite counts exchanges of the comparison on three pairs out of 72. Require correct original signs, correct reversals in both directions, and no decision change when exchanging the other coordinate. The mixed wording pair is excluded from the swap counts. This intervention is on projected activations before generation.",
        "",
        "Distribution across 128 random choices of 48 coordinates, each reused across folds. Low and High are the fourth observations from the two ends. The final two columns count draws strictly better than the stated ranking. This measures variation in which coordinates survive. It does not estimate uncertainty across future wording.",
        "",
        *table("Metric/Min/Low/Median/High/Max/Beat ranked/Beat stable", controls, 1),
    ]


def report():
    cuts = [c for c in fit.CUTS if f.marker(c).exists()]
    if not cuts and not teacher.SHORT.exists():
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
    ]
    if cuts:
        out.extend(
            [
                "The student supplies the activations. Labels uses one row. Factor fits separate comparison and modifier rows with training annotations. Teacher uses changes in the 120B model’s direct confidence to train the comparison row. Arbitrary shifts the modifier labels by three wording pairs and compensates the comparison labels. Ranked and Random refit Factor using 48 coordinates. No inference code reads phrase labels.",
                "",
                "Each column of predictions covers 768 calibration histories. Held columns pool eight folds. Each fold omits one wording pair and refits all weights and coordinate selection. The same subjects recur. Base and Modifier score the sign of each row against its own target. Product scores the final direction against the true rule. Bytes include the intercepts and sparse indices. File bytes include the model and head.",
                "",
                *table(
                    "File/Write/Coefficients/Rule bytes/File bytes/Base/Modifier/Product/Held base/Held modifier/Held product",
                    [x for c in cuts for x in calibration(c)],
                    2,
                ),
            ]
        )
    for c in cuts:
        if sorting.marker(c).exists():
            out.extend(variability(c))
    completed = [c for c in cuts if m.trial.marker(c).exists()]
    if not completed and not teacher.SHORT.exists():
        return out
    qs = m.data.exam()
    refs = {}
    details = []
    costs = []
    times = []
    effects = []
    changes = []
    follow = []
    for long, name, marker in (
        (False, "direct", teacher.SHORT),
        (True, "deliberating", teacher.LONG),
    ):
        if not marker.exists():
            continue
        raw, seconds = teacher.checked(long)
        signs, exact = earlier.study.score.hits(
            qs, [(text, done) for _, text, _, done, _ in raw]
        )
        details.append(row("120B", name, *measures(signs, exact)))
        refs[name] = exact
        times.append(
            row(
                name,
                768 if long else 24,
                sum(not q[3] for q in raw),
                f"{sum(q[2] for q in raw) / len(raw):.1f}",
                f"{seconds:.2f}",
            )
        )
    for c in completed:
        raw = m.verify(c)
        signals = {}
        for a in f.ORDER[:-1]:
            signs, exact = earlier.study.score.hits(
                qs, [(text, ids[-1] == 2) for ids, text in raw[a]]
            )
            details.append(row(c, a, *measures(signs, exact)))
            signals[a] = signs
            if a == f.BASE:
                base = exact
            for name, ref in refs.items():
                changes.extend(
                    row(c, a, name, *v) for v in paired(qs, ref, base, exact)
                )
            _, _, sec, rss = m.trial.stage(c).checked(m.PANEL, a)
            costs.append(row(c, a, f"{sec:.2f}", f"{rss:.1f}"))
        for a in (f.POS, f.NEG):
            effects.append(row(c, a, *clamp(signals[f.BOTH], signals[a])))
        if m.sessions.engine.marker(c).exists():
            follow.extend(
                line.replace("relative to Initial", "relative to Labels")
                for line in audit.tools(c)
            )
        panels = [p for p in audit.PANELS if m.sessions.test.marker(c, p).exists()]
        if panels:
            follow.extend(
                [
                    "Unaided checks relative to Labels.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [r for p in panels for r in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    out.extend(
        [
            "Each half contains 384 questions. Signs measures the first word. Exact requires the decision, both supporting numbers and termination. Pairs require both replies when negation alone changes. Each of 96 groups crosses base directions, negation and measurement. Both orders requires all sixteen replies for a subject and family. Each family has 48 groups.",
            "",
            *table(
                "File/Write/Plain signs/Negated signs/Sign pairs/Plain exact/Negated exact/Exact pairs/Groups/Family 1/Family 2/Both orders",
                details,
                2,
            ),
        ]
    )
    if effects:
        out.extend(
            [
                "Positive and Negative set the learned modifier to a constant while preserving the base projection. Count changes in correct signs relative to Factor. Every reported student passed rollback and checks of upstream traces and continuations after identical opening tokens.",
                "",
                *table(
                    "File/Clamp/Plain gained/Plain lost/Negated gained/Negated lost",
                    effects,
                    2,
                ),
                "Student generation including repeat checks and peak host memory.",
                "",
                *table("File/Write/Seconds/RSS MiB", costs, 2),
            ]
        )
    if times:
        out.extend(
            [
                "Both teacher modes use the same evidence. Deliberation has a larger budget than direct inference. Seconds cover generation.",
                "",
                *table("Mode/Limit/Unfinished/Mean tokens/Seconds", times, 1),
            ]
        )
    if changes:
        out.extend(
            [
                "Changes compare with Labels on the same reference successes. Low and High give 95% bootstrap limits on Net using 1,000 resamples of subjects within each topic. The wordings and orders are repeated measures.",
                "",
                *table(
                    "File/Write/Reference/Unit/Total/Exact/Teacher/Kept/Missed/Gained/Lost/Net/Low/High",
                    changes,
                    4,
                ),
            ]
        )
    return out + follow
