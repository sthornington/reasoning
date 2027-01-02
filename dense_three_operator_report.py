"""Separate site screening, lexical controls and verified native generation."""

import dense_three_negation_report as prior
import dense_three_operator_trial as m
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row
from width_study import read

TITLE = "**Where is the underlying comparison readable?**"
ANCHOR = "where-is-the-underlying-comparison-readable"
f = m.fit
fit = f.fit
p = fit.p
teacher = prior.teacher
audit = isolated(prior.audit)
audit.study, audit.fit = m.sessions, m.model


def milestones():
    yield teacher.LONG
    yield teacher.SHORT
    for c in fit.CUTS:
        yield p.marker(c)
        yield fit.marker(c)
        yield f.marker(c)
        yield m.trial.marker(c)
        yield m.sessions.engine.marker(c)
        for name in audit.PANELS:
            yield m.sessions.test.marker(c, name)


def discovery(c):
    doc = p.checked(c)
    layer, width, position = doc["selection"]
    rows = []
    for k in range(14):
        for w in p.WIDTHS:
            values = [v for i, d, _, v in doc["sites"] if i == k and d == w]
            rows.append(row(k, w, *(n for v in values for n in (v[1], v[2]))))
    return [
        f"**{c}**. CPU replay of 384 distinct training prefixes, stopping before the first cutoff digit. All 16 cached repeats reproduced. For eight additional replays without prefix caching, minimum and mean cosine similarity across positions and layers were {doc['flat'][0]:.5f} and {doc['flat'][1]:.5f}. For the original block 12 sketch versus the earlier GPU capture they were {doc['gpu'][0]:.5f} and {doc['gpu'][1]:.5f}. Device and batching differences can change a decision near zero.",
        "",
        f"Selection on twelve subjects chose block {layer}, width {width}, {position}. Fit with one wording pair excluded at a time. Count both base comparisons correct per subject and wording, out of 96 pairs. Opp counts three wording pairs with opposite terms and no negation, out of 36. Selection prioritizes Opp. Pool averages the four positions before the space. Operator uses just the last of those four positions.",
        "",
        *table("Block/Width/Pool/Opp/Operator/Opp/Space/Opp", rows, 2),
        "The second twelve subjects never contribute to a fit or to site selection. Base and Modifier score 192 individual signs. Paired and Opp count base comparisons. Product scores the combined direction. Both requires two correct products. The swap columns additionally require both correct interventions and no changes under the matched control, out of 48 for Negation and 36 for Opposite.",
        "",
        *table(
            "Subjects/Read/Base/Paired/Opp/Modifier/Product/Both/Negation/Opposite",
            [
                row(label, a, *doc["arms"][a][k])
                for k, label in enumerate(("First", "Second"))
                for a in p.ARMS
            ],
            2,
        ),
    ]


def controls(c):
    doc = fit.checked(c)
    rows = []
    null = []
    for key in ("single", "family"):
        block = doc[key]
        for a in fit.CHECKS:
            scores = block["scores"][a]
            rows.append(
                row(
                    key,
                    a,
                    scores[1],
                    scores[2],
                    scores[5],
                    scores[6],
                    scores[7],
                    *block["by_pair"][a],
                )
            )
        for label, j in (("Paired", 1), ("Opp", 2), ("Both", 5), ("Opposite", 7)):
            v = sorted(u[j] for u in block["null"])
            ref = block["scores"][fit.PLAIN][j]
            null.append(
                row(
                    key,
                    label,
                    ref,
                    v[3],
                    (v[63] + v[64]) / 2,
                    v[124],
                    sum(s >= ref for s in v),
                )
            )
    out = [
        "[Lexical overlap check](ACTIVATIONS.md#did-a-shared-comparison-word-explain-the-early-advantage). Single excludes one wording pair per fit. Family excludes related wordings together. Columns 1 through 8 count paired base successes on the second twelve subjects. Early pools block 0 at full width. Plain omits balancing. Sample takes 176 coordinates at block 0. Late pools all coordinates at block 12. Context uses the earlier three-part sketch. Modifier training excludes the same withheld wordings.",
        "",
        *table("Split/Read/Paired/Opp/Both/Negation/Opposite/1/2/3/4/5/6/7/8", rows, 2),
        "Null controls permute the training phrase targets for Plain, repeating the same permutation across subjects. Low and High are the fourth observations from each end of the 128 draws. At least counts draws matching or exceeding Plain. These are diagnostics following site selection.",
        "",
        *table("Split/Metric/Plain/Low/Median/High/At least", null, 2),
    ]
    if f.marker(c).exists():
        f.checked(c)
        body = read(f.f.prior.old.time.cap.export.READY)["data"]["files"][c]
        out.extend(
            [
                f"The body and adapter have {body['parameters']:,} parameters. Only the base comparison row changes. Factor is the two-projection control. All files retain its modifier. The export sizes include the model, adapter and complete head.",
                "",
                *table(
                    "Write/Base coefficients/Head bytes/File bytes",
                    [
                        row(
                            a,
                            529 if a == f.BASE else fit.dimension(a),
                            f.head(c, a).stat().st_size,
                            body["bytes"] + f.head(c, a).stat().st_size,
                        )
                        for a in f.ORDER[:-1]
                    ],
                    1,
                ),
            ]
        )
    return out


def generated(c):
    raw = m.verify(c)
    qs = m.data.exam()
    results = []
    changes = []
    refs = {}
    for long, label, dest in (
        (False, "direct", teacher.SHORT),
        (True, "deliberating", teacher.LONG),
    ):
        if dest.exists():
            records, _ = teacher.checked(long)
            refs[label] = prior.earlier.study.score.hits(
                qs, [(s, done) for _, s, _, done, _ in records]
            )[1]
    for a in f.ORDER[:-1]:
        signs, exact = prior.earlier.study.score.hits(
            qs, [(txt, ids[-1] == 2) for ids, txt in raw[a]]
        )
        _, _, sec, rss = m.trial.stage(c).checked(m.PANEL, a)
        if a == f.BASE:
            base = exact
        results.append(
            row(a, *prior.measures(signs, exact), f"{sec:.2f}", f"{rss:.1f}")
        )
        for label, ref in refs.items():
            changes.extend(
                row(a, label, *v) for v in prior.paired(qs, ref, base, exact)
            )
    out = [
        "The reference and rollback reproduced the earlier Factor run. Initial traces and continuations following identical openings agreed. Each half contains 384 questions, with 384 matched pairs, 96 groups of eight and 48 sets in both orders. Exact requires decision, evidence and termination. Time covers generation including repeat checks. RSS measures peak host process memory.",
        "",
        *table(
            "Write/Plain signs/Negated signs/Sign pairs/Plain exact/Negated exact/Exact pairs/Groups/Family 1/Family 2/Both orders/Seconds/RSS MiB",
            results,
            1,
        ),
    ]
    if changes:
        out.extend(
            [
                "Gains and losses compare with Factor on the same teacher successes. The limits cover 95% of 1,000 subject resamples within topic.",
                "",
                *table(
                    "Write/Reference/Unit/Total/Exact/Teacher/Kept/Missed/Gained/Lost/Net/Low/High",
                    changes,
                    3,
                ),
            ]
        )
    return out


def report():
    cuts = [c for c in fit.CUTS if p.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
    ]
    for c in cuts:
        out.extend(discovery(c))
        if fit.marker(c).exists():
            out.extend(controls(c))
        if m.trial.marker(c).exists():
            out.extend(generated(c))
        if m.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Factor")
                for line in audit.tools(c)
            )
        guards = [
            name for name in audit.PANELS if m.sessions.test.marker(c, name).exists()
        ]
        if guards:
            out.extend(
                [
                    "Unaided checks relative to Factor.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [r for name in guards for r in audit.guard(c, name)],
                        3,
                    ),
                ]
            )
    return out
