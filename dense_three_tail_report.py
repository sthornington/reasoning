"""Separate late steering, prompt decisions and independent weight-only generation."""

from collections import Counter

import dense_three_tail_export as trial
import dense_three_threshold_report as reference
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Does the comparison signal keep steering the reply after a decision?**"
ANCHOR = "does-the-comparison-signal-keep-steering-the-reply-after-a-decision"
fit, mute, score = trial.fit, trial.mute, reference.score
RESTORED = mute.stage(mute.RESTORE).marker(mute.PANEL, mute.RESTORE)


def milestones():
    yield fit.READY
    yield RESTORED
    for panel in trial.PANELS:
        yield trial.marker(panel, fit.RESET)
    yield trial.fresh.DEST


def training(doc):
    energy, overlap, shuffle = doc["modes"]
    rows = []
    for name in fit.ORDER[:-1]:
        change, after, rms, peak, parcel, inventory, agree = doc["stats"][name]
        rows.append(
            row(
                name,
                f"{change:.2f}",
                *(f"{v:.6f}" for v in (after, rms, peak, parcel, inventory)),
                agree,
            )
        )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#"
        + ANCHOR
        + "). All fits use a separate calibration sample. Each of the 576 questions was followed by each possible answer token, including the wrong one. The fit uses no correctness labels.",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        f"After protecting parcel and command inputs, the first four singular directions captured {energy:.1%} of the remaining squared activation norm. The mean squared overlap of their sample subspace with four normalized token indicators was {overlap:.1%}, versus {shuffle:.1%} after a seeded shuffle. A common mean contributes to both. Token identities were used only to measure overlap.",
        "",
        "Reconstruction from stored weights, before testing generation. Quiet removes those four components of the Route update. Shuffle permutes its correction inside the same free subspace. Boost repairs Wide. Balance allows some movement on parcels to reduce changes on inventory and prior tasks. Change gives the norm of the correction from Route or from Wide for Boost and Wide. After is the root mean square comparison signal following the answer. Command RMS and Max measure input drift in eight projections from Matched. Parcel and Inventory measure signal deviations from the routed and original files respectively. Agree counts parcel signs matching the routed file out of 1,152.",
        "",
        *table("File/Change/After/Command RMS/Max/Parcel/Inventory/Agree", rows, 1),
    ]


def counts(qs, records):
    return score.comparisons(
        qs, [text if ids[-1] == 2 else "" for ids, text in records]
    )


def hits(data, label):
    return {uid for uid, state in data[label].items() if state == "correct"}


def changes(qs, kind, original, after, teacher):
    old = counts(qs, original)[kind]
    new = counts(qs, after)[kind]
    first = {
        q.uid
        for q, (ids, _) in zip(qs, original, strict=True)
        if q.kind == kind and ids[0] == fit.states.LABELS[q.answer]
    }
    invalid = {uid for uid, status in old["answer"].items() if status == "invalid"}
    a, b = hits(old, "answer"), hits(new, "answer")
    right = hits(teacher, "answer")
    before, now = hits(old, score.QUERY), hits(new, score.QUERY)
    switches = hits(teacher, score.QUERY)
    return [
        len(first),
        len(first & invalid),
        len(first & invalid & b),
        len(a),
        len(b),
        len(b - a),
        len(a - b),
        len(invalid),
        sum(v == "invalid" for v in new["answer"].values()),
    ], [
        len(right),
        len(right & a),
        len(right & b),
        len(right & (b - a)),
        len(right & (a - b)),
        len(switches),
        len(switches & before),
        len(switches & now),
        len(hits(teacher, score.EIGHT) & hits(new, score.EIGHT)),
    ]


def clustered(deltas):
    """Count all ordered eight-world bootstrap draws by their summed change."""
    if len(deltas) != 8:
        raise ValueError("Incomplete scenario panel")
    ways = {0: 1}
    for _ in deltas:
        counts = Counter()
        for total, n in ways.items():
            for value in deltas:
                counts[total + value] += n
        ways = counts

    def quantile(percent):
        observed = 0
        for change in sorted(ways):
            observed += ways[change]
            if observed * 40 >= percent * 8**8:
                return change
        raise ValueError("Incomplete bootstrap")

    return sum(deltas), quantile(1), quantile(39)


def switch_change(name, before, after, teacher):
    available = hits(teacher["parcel"], score.QUERY)
    a, b = [hits(v["parcel"], score.QUERY) & available for v in (before, after)]

    def by_world(values):
        return Counter(left[1] for left, _ in values)

    x, y = by_world(a), by_world(b)
    deltas = [y[i] - x[i] for i in range(8)]
    if sum(deltas) != len(b) - len(a):
        raise ValueError("Unexpected world index")
    return row(
        name,
        len(b - a),
        len(a - b),
        sum(v > 0 for v in deltas),
        sum(v < 0 for v in deltas),
        *clustered(deltas),
    )


def switch_table(rows):
    return [
        "Change in the count of parcel switches shared with the teacher. Plus and Minus count scenarios with gains and losses. Low and High are the 2.5th and 97.5th percentiles over all draws of eight whole scenarios with replacement. These exploratory intervals cover scenario variation within this template. Comparisons share cases.",
        "",
        *table("Comparison/Gained/Lost/Plus/Minus/Net/Low/High", rows, 1),
    ]


def intervention():
    if not RESTORED.is_file():
        return []
    mute.stage(mute.RESTORE).checked(mute.PANEL, mute.RESTORE)
    qs = score.cases.questions()
    reference_rows = reference.teacher.reference().checked()["rows"]
    teacher = score.comparisons(
        qs, [text if done else "" for _, text, _, done in reference_rows]
    )
    totals, retention, switches = [], [], []
    for name in mute.MUTED:
        old = mute.prior.stage().checked(mute.PANEL, name)[0]
        current = mute.stage(name).checked(mute.PANEL, name)[0]
        switches.append(
            switch_change(
                name + " muted vs normal", counts(qs, old), counts(qs, current), teacher
            )
        )
        for kind in score.cases.FAMILIES:
            a, b = changes(qs, kind, old, current, teacher[kind])
            totals.append(row(name, kind, *a))
            retention.append(row(name, kind, *b))
    return [
        "Causal test on the earlier numerical controls. Mute sets the output contribution to zero after the first generated token. Every first token and decision signal matched. Reopening Route with normal delivery reproduced every complete reply. First counts correct literal first tokens out of 1,152. Broken counts those followed by invalid replies. Fixed counts broken replies now correct. Before and After require complete correct answers.",
        "",
        *table(
            "File/Task/First/Broken/Fixed/Before/After/Gained/Lost/Invalid before/Invalid after",
            totals,
            2,
        ),
        "Only successes shared with the 120B teacher. Switches require both answers when changing the requested name changes the correct choice. Eight requires all eight answers across the two names and four value combinations at the middle threshold.",
        "",
        *table(
            "File/Task/Teacher/Before/After/Gained/Lost/Switches/Before/After/Eight after",
            retention,
            2,
        ),
        *switch_table(switches),
    ]


def reply_delta(qs, family, old, new, before, after):
    same = {
        q.uid
        for q, (x, _), (y, _) in zip(qs, old, new, strict=True)
        if q.kind == family and x[0] == y[0]
    }
    a, b = hits(before, "answer"), hits(after, "answer")
    invalid = {uid for uid, v in before["answer"].items() if v == "invalid"}
    if (
        before["answer"].keys() != after["answer"].keys()
        or not same <= before["answer"].keys()
    ):
        raise ValueError("Different answer panels")
    return (
        len(before["answer"]) - len(same),
        len(b - a),
        len(a - b),
        len((b - a) & same),
        len((a - b) & same),
        len(invalid & same & b),
    )


def query_totals(before, after, scope):
    """Count both sorts of name changes once, including offsetting gains and losses."""
    groups = (score.QUERY, score.SAME)
    allowed = [hits(scope, k) for k in groups]
    old = [hits(before, k) & valid for k, valid in zip(groups, allowed, strict=True)]
    new = [hits(after, k) & valid for k, valid in zip(groups, allowed, strict=True)]
    a, b = set().union(*old), set().union(*new)
    if sum(map(len, allowed)) != len(set().union(*allowed)):
        raise ValueError("Overlapping name-change pairs")
    plus = Counter(left[1] for left, _ in b - a)
    minus = Counter(left[1] for left, _ in a - b)
    delta, lo, hi = clustered([plus[i] - minus[i] for i in range(8)])
    if delta != len(b) - len(a):
        raise ValueError("Unknown scenario")
    return [
        len(allowed[0]),
        len(new[0]),
        len(allowed[1]),
        len(new[1]),
        len(b),
        len(b - a),
        len(a - b),
        delta,
        lo,
        hi,
    ]


def query_table(qs, scores, teacher):
    all_correct = score.comparisons(qs, [q.answer for q in qs])
    scopes = [("all", all_correct)]
    if teacher is not None:
        scopes.append(("teacher", teacher))
    return [
        "Changing only the requested name. Both replies must be correct. Change and Same split pairs by whether the correct reply changes. Each N is the number available in that column. All uses the known answers. Teacher restricts both columns to pairs the teacher solved. Gained and Lost compare individual pairs to Matched. Low and High resample eight whole scenarios as above. The relative counts of Change and Same reflect this test design.",
        "",
        *table(
            "Scope/File/Task/N/Change/N/Same/Total/Gained/Lost/Net/Low/High",
            [
                row(
                    label,
                    arm,
                    kind,
                    *query_totals(scores[fit.BASE][kind], outcome[kind], scope[kind]),
                )
                for label, scope in scopes
                for arm, outcome in scores.items()
                for kind in score.cases.FAMILIES
            ],
            3,
        ),
    ]


def exported(panel):
    if not trial.marker(panel, fit.RESET).is_file():
        return []
    z = isolated(reference)
    z.trial = trial.stage(panel)
    z.gain = z.trial.gain
    if panel == trial.TOOLS:
        return z.tools()
    if panel == trial.NEW:
        z.teacher = trial.fresh
    lines = z.cross()
    qs = z.trial.cases.questions()
    replies = {a: z.trial.checked(panel, a)[0] for a in fit.ORDER[:-1]}
    scores = {a: counts(qs, records) for a, records in replies.items()}
    pairs = [
        (fit.QUIET, fit.ROUTE),
        (fit.QUIET, fit.SHAM),
        (fit.BOOST, fit.WIDE),
        (fit.BOOST, fit.BASE),
        (fit.BALANCE, fit.BASE),
    ]
    changes = [
        row(
            a + " vs " + b,
            kind,
            *reply_delta(
                qs, kind, replies[b], replies[a], scores[b][kind], scores[a][kind]
            ),
        )
        for a, b in pairs
        for kind in score.cases.FAMILIES
    ]
    lines.extend(
        [
            "Changes across all 1,152 questions per family. First counts different first tokens. Gained and Lost count complete replies. Same gains and Same losses are the subsets whose first token stayed the same. Invalid fixed counts the same-token gains that previously failed to finish with a valid response. A shared first token does not guarantee unchanged internal states.",
            "",
            *table(
                "Comparison/Task/First/Gained/Lost/Same gains/Same losses/Invalid fixed",
                changes,
                2,
            ),
        ]
    )
    teacher = None
    if z.teacher.DEST.is_file():
        teacher = score.comparisons(
            qs,
            [
                text if done else ""
                for _, text, _, done in z.teacher.reference().checked()["rows"]
            ],
        )
        lines.extend(
            switch_table(
                [
                    switch_change(a + " vs " + b, scores[b], scores[a], teacher)
                    for a, b in pairs
                ]
            )
        )
    lines.extend(query_table(qs, scores, teacher))
    if panel == trial.CROSS:
        lines[0] = lines[0].replace(
            "New numerical controls.", "Previously studied numerical controls."
        )
    return [
        "Stored weights with normal output at every token.",
        "",
        *(
            s.replace(" Changing the readout left upstream signals unchanged.", "")
            for s in lines
        ),
    ]


def report():
    if not fit.READY.is_file():
        return []
    return [
        *training(fit.checked()),
        *intervention(),
        *(s for p in trial.PANELS for s in exported(p)),
    ]
