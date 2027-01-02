"""Check the joint repair across changed comparisons, units and measured values."""

import math

import dense_three_receipt_report as previous
import dense_three_unit_bias as bias
import dense_three_unit_drift as drift
import dense_three_unit_reason as deliberation
import dense_three_unit_trial as z
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit = z.fit
panel = fit.panel
TITLE = "**Can the student separate the comparison words from the number?**"
ANCHOR = "can-the-student-separate-the-comparison-words-from-the-number"
sessions = isolated(previous)
sessions.z, sessions.fit = z, fit


def milestones():
    yield panel.REF
    yield deliberation.DEST
    yield bias.READY
    yield fit.READY
    yield z.READY
    yield previous.metrics.words.trial.DEST
    for p in z.PANELS:
        for a in fit.ORDER:
            yield z.marker(p, a)


def calibration():
    doc = fit.checked()
    scores = []
    for a in z.ORDER[:-1]:
        for split, record in zip(("training", "held"), doc["counts"][a], strict=True):
            scores.append(row(a, split, *record))
    agree = doc["agreement"]
    return [
        "The position edit changes 176 of the 2,816 coefficients scoring candidate thresholds. Words replaces the 529 coefficients that read the comparison relative to a threshold. Joint combines the two. Intent and Answer use the same position edit and learn direction from the 120B teacher. Bare trains the direction on the 192 histories without an intervening unit word. Reverse negates the Joint direction. Receipt is the unmodified reference.",
        "",
        f"The teacher's Intent signal agreed with the direction labels in {agree[fit.INTENT] // 4} of 96 training groups. Its Answer signal agreed in {agree[fit.DIRECT] // 4}. Every group supplies the same signed contrast to both sides with opposite signs for the two instructions.",
        "",
        "The offline reconstruction reproduced the original threshold positions and direction scores. Each direction fit sees annotated training positions. Scoring always uses predicted positions. Located and Direction count correct individual positions and directions. Joint groups requires both on all four histories. The two splits contain 384 and 192 histories.",
        "",
        *table("Edit/Split/Located/Direction/Joint groups", scores, 2),
    ]


def score(qs, replies):
    if len(qs) != len(replies) or len(qs) % 4:
        raise ValueError("Missing response")
    signs = set()
    exact = set()
    for i, (q, (answer, ended)) in enumerate(zip(qs, replies, strict=True)):
        if answer.split()[:1] == q["gold"].split()[:1]:
            signs.add(i)
        if ended and answer.strip() == q["gold"]:
            exact.add(i)
    return signs, exact


def chunks(values, mask):
    if len(mask) % 4 or any(i // 4 * 4 + j not in mask for i in mask for j in range(4)):
        raise ValueError("Split comparison group")
    return {i for i in mask if i % 4 == 0 and all(i + j in values for j in range(4))}


def paired(values, mask, change):
    if change not in (1, 2):
        raise ValueError("Invalid change")
    return {
        i
        for i in mask
        if not i & change
        and i in values
        and (i ^ change) in mask
        and (i ^ change) in values
    }


def retained(gold, now, old):
    return (
        len(now),
        len(gold),
        len(now & gold),
        len(gold - now),
        len((old & gold) - now),
        len((gold & now) - old),
        len(old - now),
        len(now - old),
    )


def summaries(qs, results):
    target = results["120B"]
    original = results.get(fit.BASE, target)
    table1, detail, overlap = [], [], []
    all_items = set(range(len(qs)))
    for a, (sign, right) in results.items():
        four = chunks(right, all_items)
        table1.append(
            row(
                a,
                len(sign),
                len(right),
                len(paired(right, all_items, 2)),
                len(paired(right, all_items, 1)),
                len(chunks(sign, all_items)),
                len(four),
            )
        )
        for alternative in (0, 1):
            for unit in (0, 1):
                mask = {
                    i
                    for i, q in enumerate(qs)
                    if (q["alternative"], q["unit"]) == (alternative, unit)
                }
                detail.append(
                    row(
                        a,
                        "novel" if alternative else "familiar",
                        "unit" if unit else "plain",
                        len(sign & mask),
                        len(right & mask),
                        len(chunks(sign, mask)),
                        len(chunks(right, mask)),
                    )
                )
        if a != "120B":
            for name, idx, group in (
                ("verdict", 0, False),
                ("complete", 1, False),
                ("four", 1, True),
            ):
                sets = [r[idx] for r in (target, (sign, right), original)]
                if group:
                    sets = [chunks(item, all_items) for item in sets]
                overlap.append(row(a, name, *retained(*sets)))
    return table1, detail, overlap


def held():
    qs = panel.panel(True)
    teacher = panel.checked(False)
    scores = {"120B": score(qs, [(t, done) for _, t, _, done in teacher])}
    if deliberation.DEST.is_file():
        slow, _ = deliberation.checked()
        scores["120B long"] = score(qs, [(t, done) for _, t, _, done, _ in slow])
    costs = []
    if z.READY.is_file():
        outputs = z.held()
        for a in z.ORDER[:-1]:
            records, sec, rss = outputs[a]
            scores[a] = score(qs, [(t, tokens[-1] == 2) for tokens, t in records])
            costs.append(row(a, f"{sec:.2f}", f"{rss:.1f}"))
        for group in zip(*(v[0] for v in outputs.values()), strict=True):
            seen = {}
            for reply in group:
                if seen.setdefault(reply[0][0], reply) != reply:
                    raise ValueError("Changed continuation for identical decision")
    primary, detail, overlap = summaries(qs, scores)
    direct_rows = [
        row(a, *(sum(i in exact for i in range(side, len(qs), 4)) for side in range(4)))
        for a, (_, exact) in scores.items()
    ]
    budget = (
        "The 120B long comparison reserves time to reply within a 768-token budget. "
        if "120B long" in scores
        else "The longer teacher comparison is pending. "
    )
    out = [
        "New supplied histories on 12 held subjects. All participants receive the same recorded evidence with no calls remaining. The direct teacher and students have 24 reply tokens. "
        + budget
        + "Verdict requires the correct first word. Complete also requires the correct card, value and stop. Instruction pairs reverse the comparison while fixing the evidence. Observation pairs change only the measured value. Four requires all four combinations. There are 192 histories, 96 pairs of each kind and 48 groups of four.",
        "",
        *table(
            "Edit/Verdict/Complete/Instruction pairs/Observation pairs/Four verdicts/Four complete",
            primary,
            1,
        ),
        "Each row below covers 48 histories and 12 groups. Familiar uses at least and less than. Novel uses no smaller than and smaller than. Unit places magnitude immediately before the threshold. Neither novel phrase appears in this experiment's training histories.",
        "",
        *table(
            "Edit/Words/Layout/Verdict/Complete/Four verdicts/Four complete", detail, 3
        ),
        "Complete answers out of 48 in each condition. Upper asks for a value above the threshold. Lower asks for one below. Low and High indicate the actual observation. There are no ties.",
        "",
        *table("Edit/Upper low/Upper high/Lower low/Lower high", direct_rows, 1),
    ]
    if "120B long" in scores and fit.BASE in scores:
        combined = {**scores, "120B": scores["120B long"]}
        del combined["120B long"]
        long_rows = summaries(qs, combined)[2]
        out.extend(
            [
                "Retention against the teacher with deliberation.",
                "",
                *table(
                    "Edit/Unit/Right/Teacher right/Kept/Missed/Shared lost/Teacher gains/Lost/Gained",
                    long_rows,
                    2,
                ),
            ]
        )
    if costs:
        out.extend(
            [
                "Direct teacher retention on the same histories. Shared lost and Teacher gains compare against Receipt within the teacher successes. Lost and Gained count all changes in success. Timing and peak process memory include repeated cases. The unmodified file reproduced every original reply at rollback.",
                "",
                *table(
                    "Edit/Unit/Right/Teacher right/Kept/Missed/Shared lost/Teacher gains/Lost/Gained",
                    overlap,
                    2,
                ),
                *table("Edit/Seconds/RSS MiB", costs, 1),
            ]
        )
    return out


def recovered(positive, negative, mask, flags):
    good = mask & ((positive & flags) | (negative - flags))
    return (
        len(good),
        len(paired(good, mask, 2)),
        len(paired(good, mask, 1)),
        len(chunks(good, mask)),
    )


def ceilings(values, positive, negative, mask):
    """Per-metric maxima over strict global cuts, with labels used only in scoring."""
    if (
        not all(map(math.isfinite, values))
        or not mask
        or not mask <= set(range(len(values)))
    ):
        raise ValueError("Missing threshold data")
    cuts = sorted({values[i] for i in mask})
    outcomes = [recovered(positive, negative, mask, mask)]
    for v in cuts:
        outcomes.append(
            recovered(positive, negative, mask, {i for i in mask if values[i] > v})
        )
    best = tuple(map(max, zip(*outcomes, strict=True)))
    free = recovered(positive, negative, mask, positive)
    if any(a > b for a, b in zip(best, free, strict=True)):
        raise ValueError("Impossible branch selection")
    return best, free


def bias_report():
    if not bias.READY.exists():
        return []
    qs = panel.panel(True)
    armed = bias.held()
    values = drift.paired()[fit.JOINT]
    raw = z.held()
    pos, neg = bias.branches(values, raw[fit.JOINT][0], raw[fit.REVERSE][0])

    def grade(data):
        return score(qs, [(t, ids[-1] == 2) for ids, t in data])

    actual = {a: grade(armed[a][0]) for a in bias.ORDER[:-1]}
    right, left = grade(pos), grade(neg)
    rows = []
    for label, key in (("all", None), ("familiar", 0), ("novel", 1)):
        mask = {i for i, q in enumerate(qs) if key is None or key == q["alternative"]}
        for i, kind in enumerate(("verdict", "complete")):
            for a, scores in actual.items():
                rows.append(
                    row(label, kind, a, *recovered(scores[i], set(), mask, mask))
                )
            upper, free = ceilings(values, right[i], left[i], mask)
            rows.append(row(label, kind, "best cut", *upper))
            rows.append(row(label, kind, "either branch", *free))
    return [
        "After inspecting the held scores, change the final bias of Joint by minus one (Lower) or plus one (Raise). These use the deployment file with a single float changed. Both runs reproduced every token predicted from the original and sign-reversed replies. Restoring the bias reproduced the original replies.",
        "",
        "Best cut is a separate retrospective maximum per column over all non-tied thresholds of the reconstructed direction scores. Either branch gives each history whichever of its two possible continuations succeeds. Both bounds use evaluation answers. Neither earns independent credit. Instruction and Observation require both members of a pair. Each subgroup contains 96 histories and 24 groups of four.",
        "",
        *table("Words/Metric/Condition/Right/Instruction/Observation/Four", rows, 3),
    ]


def report():
    if not panel.REF.exists():
        return []
    size = (
        fit.cap.HEAD.stat().st_size
        + z.prior.h.s.w.fit.cap.runner().deployment(fit.C)[1]["bytes"]
    )
    state = " ".join(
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
        f"The 491 MB student uses {size:,} bytes throughout. {state}",
        "",
        *(calibration() if fit.READY.exists() else []),
        *(drift.report() if fit.READY.exists() else []),
        *held(),
        *bias_report(),
        *sessions.searches(),
        *sessions.reasoning(),
    ]
