"""Aggregate comparison transfer and causal controls without publishing prompts."""

import random

import dense_three_mobile_sort as audit
import dense_three_mobile_trial as z
import dense_three_unit_report as prior
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Can two local projections follow a comparison when its words move?**"
ANCHOR = "can-two-local-projections-follow-a-comparison-when-its-words-move"
fit, panel, cap = z.fit, z.fit.panel, z.cap
sessions = isolated(prior.previous)
sessions.z, sessions.fit = z, fit


def milestones():
    yield from (
        fit.READY,
        audit.READY,
        z.READY,
        panel.REF,
        panel.DEST,
        prior.previous.metrics.words.trial.DEST,
    )
    for p in z.PANELS:
        for a in fit.ORDER:
            yield z.marker(p, a)


def subjects(qs, old, new):
    if len(qs) != panel.TEST or any(q["subject"] != i // 32 for i, q in enumerate(qs)):
        raise ValueError("Incomplete subject blocks")
    diffs = [0] * 12
    for i, q in enumerate(qs):
        diffs[q["subject"]] += int(i in new) - int(i in old)
    rng = random.Random(78131)
    samples = sorted(sum(rng.choices(diffs, k=12)) for _ in range(2000))
    return sum(diffs), samples[49], samples[1949]


def sign_table(qs, doc):
    out = []
    fields = range(4)
    for a in fit.ORDER[:-1]:
        signs = doc["signs"][a][cap.TRAIN :]
        good = {
            i
            for i, (q, s) in enumerate(zip(qs, signs, strict=True))
            if s == (1 - 2 * q["side"])
        }
        if a == fit.BASE:
            baseline = good
        mask = set(range(len(qs)))
        out.append(
            row(
                a,
                len(good),
                len(prior.chunks(good, mask)),
                *(sum(qs[i]["word"] == k for i in good) for k in fields),
                *(sum(qs[i]["unit"] == k for i in good) for k in range(2)),
                len(baseline - good),
                len(good - baseline),
            )
        )
    return table(
        "Reader/Direction/Four/Plain comparison/Known negation/Recombined/New root/No unit/With unit/Lost/Gained",
        out,
        1,
    )


def evaluation(qs, scores):
    mask = set(range(len(qs)))
    direct, groups, retention = [], [], []
    for a, (verdict, complete) in scores.items():
        direct.append(
            row(
                a,
                len(verdict),
                len(complete),
                len(prior.paired(complete, mask, 2)),
                len(prior.paired(complete, mask, 1)),
                len(prior.chunks(verdict, mask)),
                len(prior.chunks(complete, mask)),
            )
        )
        groups.append(
            row(
                a,
                *(sum(qs[i]["word"] == w for i in complete) for w in range(4)),
                *(sum(qs[i]["unit"] == u for i in complete) for u in (0, 1)),
            )
        )
        if a not in fit.ORDER:
            continue
        base = scores[fit.BASE][1]
        for ref in ("direct", "deliberating"):
            if ref in scores:
                retention.append(
                    row(a, ref, *prior.retained(scores[ref][1], complete, base))
                )
    contrasts = []
    for before, after in (
        (fit.BASE, fit.SORTED),
        (fit.FIXED, fit.EARLY),
        (fit.LATE, fit.EARLY),
        (fit.CLAMP, fit.EARLY),
        (fit.SWAP, fit.EARLY),
        (fit.LABEL, fit.EARLY),
        (fit.EARLY, fit.SORTED),
        (fit.RANDOM, fit.SORTED),
    ):
        if before in scores and after in scores:
            old, new = (scores[a][1] for a in (before, after))
            contrasts.append(
                row(
                    before,
                    after,
                    len(old - new),
                    len(new - old),
                    *subjects(qs, old, new),
                )
            )
    return [
        "There are 384 supplied histories on 12 held subjects. The verdict is the first word. A complete answer also needs the right card, measurement and stop. Instruction and Observation require both complete replies when only the question or the measurement changes. Each has 192 pairs. Four requires all four combinations in one of 96 groups.",
        "",
        *table(
            "Reader/Verdict/Complete/Instruction/Observation/Four verdicts/Four complete",
            direct,
            1,
        ),
        *table(
            "Reader/Plain comparison/Known negation/Recombined/New root/No unit/With unit",
            groups,
            1,
        ),
        "Each contrast compares complete replies. The 95% intervals for the change in count resample the 12 subjects with replacement 2,000 times, retaining all 32 variants together. These intervals condition on this small set of wordings.",
        "",
        *table("Before/After/Lost/Gained/Change/Low/High", contrasts, 2),
        *(
            [
                "Shared losses and teacher gains count changes among teacher successes relative to Joint. The last two columns cover all changes relative to Joint.",
                "",
                *table(
                    "Reader/Teacher/Right/Teacher right/Kept/Missed/Shared lost/Teacher gains/Lost/Gained",
                    retention,
                    2,
                ),
            ]
            if retention
            else []
        ),
    ]


def positions(qs, captures, seqs, signs, scores):
    counts = [[0] * 4 for _ in range(2)]
    errors = [0] * 6
    verdict, complete = scores
    for i, (q, state, seq, sign) in enumerate(
        zip(qs, captures, seqs, signs, strict=True)
    ):
        j, b, a, slot, _, gate, gap, target, _ = state
        points = cap.old.trace.decimals(seq)
        if len(points) not in (2, 3) or points[0] != target:
            raise ValueError("Missing numeric position")
        card = [1048 + int(t) for t in q["gold"].split()[1]]
        bucket = counts[len(points) - 2]
        bucket[0] += int(seq[a : a + 3] == card)
        bucket[1 if b == points[-1] else 2 if b in points[1:-1] else 3] += 1
        if i in verdict:
            errors[int(i not in complete)] += 1
        elif slot != 2 or gate < 0.7 or gap == 0:
            errors[5] += 1
        elif j != target:
            errors[2] += 1
        elif b != points[-1]:
            errors[3] += 1
        elif sign != 1 - 2 * q["side"]:
            errors[4] += 1
        else:
            errors[5] += 1
    return counts, errors


def evidence(qs, doc, scores):
    seqs = [
        list(map(int, s.split()))
        for s in cap.RAW.with_suffix(".ids").read_text().splitlines()[cap.TRAIN : cap.N]
    ]
    counts, errors = positions(
        qs,
        cap.checked()[cap.TRAIN :],
        seqs,
        doc["signs"][fit.SORTED][cap.TRAIN :],
        scores[fit.SORTED],
    )
    return [
        "The original recording shows which card and measurement positions the student selected. Only the direction reader changes between deployments. Each condition has 192 histories. Other includes any position outside the reported measurements.",
        "",
        *table(
            "Earlier measurement/Card digits/Target/Earlier value/Other",
            [row(k, *v) for k, v in zip(("absent", "present"), counts, strict=True)],
            1,
        ),
        "For Sorted, count complete answers and correct verdicts with incomplete support separately. For wrong verdicts with an active comparison and nonzero margin, assign the first discrepancy in order of threshold, observation and direction. Several errors can coexist. This is an attribution rule and gives no credit for hypothetical fixes.",
        "",
        *table(
            "Reader/Complete/Verdict only/Threshold/Observation/Direction/Other",
            [row(fit.SORTED, *errors)],
            1,
        ),
    ]


def report():
    if not fit.READY.is_file():
        return []
    doc = fit.checked()
    qs = panel.panel()
    n1, n2 = doc["training"]
    scores = {}
    if panel.REF.exists():
        scores["direct"] = prior.score(
            qs, [(s, end) for _, s, _, end in panel.checked(False)]
        )
    if panel.DEST.exists():
        scores["deliberating"] = prior.score(
            qs, [(s, end) for _, s, _, end, _ in panel.deliberating()]
        )
    generated = z.held() if z.READY.exists() else {}
    costs = []
    for a in fit.ORDER[:-1]:
        params = 98 if a in fit.SMALL else 529 if a in (fit.BASE, fit.FIXED) else 354
        size = fit.head(fit.C, a).stat().st_size
        sec = rss = "pending"
        if generated:
            data, t, m = generated[a]
            scores[a] = prior.score(qs, [(s, ids[-1] == 2) for ids, s in data])
            sec, rss = f"{t:.2f}", f"{m:.1f}"
        costs.append(row(a, params, size, size + 490040064, sec, rss))
    status = " ".join(
        p
        + (
            " rollback verified."
            if fit.RESET in sessions.available(p)
            else " rollback pending."
        )
        for p in z.PANELS
    )
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        f"Training used {n1} earlier measurement histories and {n2} command histories in complete groups with correct threshold positions. The 120B teacher's matched changes agreed with {doc['agreement']} of {n1 + n2} training signs. Evaluation always uses the student's own threshold selection.",
        "",
        "Joint is the previous deployment. Window refits its pooled comparison on the combined training set. Late and Early score each of five positions independently at blocks 12 and 0. Label replaces the teacher changes with known directions. Clamp disables Early’s negation. Swap moves its unchanged weights to block 12. Sorted selects 48 of 176 early coordinates by conditional training gain. Random uses one equally sized random subset. Both refit the two projections.",
        "",
        "First measure the internal direction. Each wording covers 96 questions. Plain comparison uses at least and less than. Known negation uses greater than and not greater than. Recombined uses not below and below. New root uses no smaller than and smaller than. Each unit condition covers 192 questions. Lost and Gained compare against Joint.",
        "",
        *sign_table(qs, doc),
        *(
            [
                "We repeated the internal test after the initial results with 128 random sets of 48 coordinates, including the random deployment above. Each refit used the same training data. Low, median and high refer to random scores. The last three columns count how many random sets scored below, equal to or above Sorted. Only one random set generated full replies.",
                "",
                *table(
                    "Comparison/Sorted/Median/Low/High/Below/Equal/Above",
                    [row(*r) for r in audit.summary()],
                    1,
                ),
            ]
            if audit.READY.exists()
            else []
        ),
        (
            "All changed replies matched the predicted sign change. Restoring Joint reproduced every reply."
            if generated
            else "Held generation and restoration pending."
        )
        + (
            " Direct teacher available with 24 reply tokens."
            if "direct" in scores
            else " Direct teacher pending."
        )
        + (
            " Deliberating teacher available with 768 tokens."
            if "deliberating" in scores
            else " Deliberating teacher pending."
        ),
        "",
        *(evaluation(qs, scores) if scores else []),
        *(evidence(qs, doc, scores) if generated else []),
        "The body and adapter retain 1,046,616,320 parameters. Parameters below count the comparison rows. Module bytes include all decision weights and indices. Total includes the body and adapter. Seconds and peak process RSS cover the supplied histories and repeat checks on the GB10.",
        "",
        *table("Reader/Parameters/Module bytes/Total bytes/Seconds/RSS MiB", costs, 1),
        status,
        "",
        *sessions.searches(),
        *sessions.reasoning(),
    ]
