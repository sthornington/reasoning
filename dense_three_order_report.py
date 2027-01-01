"""Distinguish record-order effects, teacher behavior, and exact conservation."""

import array
import math
from operator import mul

import dense_three_domain_report as first
import dense_three_order_distill as study
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Can teacher confidence carry an evidence change across record orders?**"
ANCHOR = "can-teacher-confidence-carry-an-evidence-change-across-record-orders"
fit = study.study
panel, coach = study.panel, study.coach
audit = isolated(first.tools)
audit.study, audit.fit = fit.sessions, fit.model


def milestones():
    yield coach.REF
    yield coach.SOFT
    for c in fit.f.cap.CUTS:
        yield panel.measurement.marker(c)
        yield study.marker(c)
        yield study.trial.marker(c)
        yield fit.sessions.engine.marker(c)
        for p in first.tools.PANELS:
            yield fit.sessions.test.marker(c, p)


def placement(topic, swapped):
    return "First" if bool(topic) ^ bool(swapped) else "Last"


def summarize(scores):
    results = list(first.movement(scores))
    return *(sum(t[j] for t in results) for j in (3, 4, 5)), results[-1][-1]


def contrasts(c, method):
    for swapped, (source, start) in enumerate(
        ((panel.first, panel.data.TRAIN), (panel.measurement, panel.TRAIN))
    ):
        d = fit.f.source.D
        with source.checked(c).open("rb") as file:
            file.seek(start * fit.f.WIDTH)
            seq = [
                array.array("f", file.read(fit.f.WIDTH)) for _ in range(panel.data.HELD)
            ]
        if any(len(x) != d for x in seq):
            raise ValueError("Truncated capture")
        lengths = [math.hypot(*x) for x in seq]
        for a in method.ORDER[:-1]:
            w = array.array("f", method.head(c, a).read_bytes()[fit.ROWS])
            weights = [w[i : i + d] for i in range(0, len(w), d)]
            scores = [
                [sum(map(mul, x, v)) / n for v in weights]
                for x, n in zip(seq, lengths, strict=True)
            ]
            for k, label in enumerate(first.DOMAINS):
                yield row(
                    label,
                    placement(k, swapped),
                    a,
                    *summarize(scores[192 * k : 192 * (k + 1)]),
                )


def counts(roles, hits):
    return [
        sum(int(i in hits and r == k) for i, r in enumerate(roles)) for k in range(3)
    ]


def teacher():
    roles = first.fit.held_roles()
    q, outcomes = first.reference()
    targets = [outcomes]
    questions = [q]
    if coach.REF.exists():
        questions.append(panel.exam())
        targets.append(
            first.outcomes(
                questions[-1],
                [(text, done) for _, text, n, done in coach.checked(False)],
            )
        )
    rows = []
    for i, (firsts, hits) in enumerate(targets):
        for k, name in enumerate(first.DOMAINS):
            block = set(range(k * 192, (k + 1) * 192))
            rows.append(
                row(
                    name,
                    placement(k, i),
                    len(firsts & block),
                    *counts(roles, hits & block),
                    *first.scores(roles, hits, k * 192),
                )
            )
    return questions, targets, rows


def replies(c, qs, teacher_results, method=study, *, description=None):
    if len(qs) != 2:
        raise ValueError("Missing teacher order")
    t = method.trial
    t.verify(c)
    z = t.stage(c)
    roles = first.fit.held_roles()
    before = {}
    matches, groups, costs = [], [], []
    for a in method.ORDER[:-1]:
        raw, _, seconds, rss = z.checked(t.PANEL, a)
        costs.append(row(a, f"{seconds:.2f}", f"{rss:.1f}"))
        for index in (0, 1):
            cut = raw[384 * index : 384 * (index + 1)]
            if (
                not index
                and a == method.BASE
                and cut
                != method.original_trial.stage(c).checked(
                    method.original_trial.PANEL, method.baseline.BASE
                )[0]
            ):
                raise ValueError("Original answers changed on replay")
            _, hits = first.outcomes(
                qs[index], [(text, tok[-1] == 2) for tok, text in cut]
            )
            before.setdefault(index, hits)
            for k, name in enumerate(first.DOMAINS):
                groups.append(
                    row(
                        name,
                        placement(k, index),
                        a,
                        *first.scores(roles, hits, 192 * k),
                    )
                )
            for k, name in enumerate(first.ROLES):
                mask = {i for i, r in enumerate(roles) if r == k}
                matches.append(
                    row(
                        "Reordered" if index else "Initial",
                        name,
                        a,
                        len(mask),
                        *first.tools.prior.retention(
                            before[index] & mask,
                            hits & mask,
                            teacher_results[index][1] & mask,
                        ),
                    )
                )
    if description is None:
        description = "Teacher uses the soft labels, Labels the exact actions and Displaced the teacher distribution from the opposite card condition."
    return [
        f"Exact next replies on 768 supplied histories. {description} The original baseline replies repeated under both replay and rollback. All comparison traces matched.",
        "",
        *table("Topic/Observation/Write/Exact/Change/Stable/Groups", groups, 3),
        "Teacher overlap by required action, pooled across the two topics for each order. Gains and losses are against Original on the same teacher successes.",
        "",
        *table(
            "Panel/Action/Write/N/Right/Teacher/Kept/Missed/Gained/Lost", matches, 3
        ),
        "Generation time in seconds includes repeated controls. RSS measures peak host process memory in MiB.",
        "",
        *table("Write/Seconds/RSS", costs, 1),
    ]


def teacher_shifts(items):
    if not items or len(items) % 8:
        raise ValueError("Missing training groups")
    # Keep the actual greedy token, including tokens outside the four choices.
    decisions = [
        min(2, coach.TOKENS.index(i)) if i in coach.TOKENS else -1
        for _, i, *scores in items
    ]
    logits = [
        (a, b, max(y, n) + math.log1p(math.exp(-abs(y - n))))
        for _, _, a, b, y, n in items
    ]
    counts = []
    for start, stop, left, right in ((0, 4, 0, 1), (2, 6, 0, 2), (4, 6, 1, 2)):
        progress = both = n = 0
        for base in range(0, len(logits), 8):
            for noise in (0, 1):
                a, b = base + start + noise, base + stop + noise
                n += 1
                progress += int(
                    logits[b][right] - logits[b][left]
                    > logits[a][right] - logits[a][left]
                )
                both += int(decisions[a] == left and decisions[b] == right)
        counts.append((first.ROLES[left], first.ROLES[right], n, progress, both))
    return counts


def teacher_orders(qs, targets):
    if len(qs) != 2:
        return []
    roles = first.fit.held_roles()
    results = []
    for k, role in enumerate(first.ROLES):
        present = {i for i, r in enumerate(roles) if r == k}

        def wins(which, block=present):
            return {i for i in block if i in targets[which ^ (i // 192)][1]}

        last, early = wins(0), wins(1)
        results.append(
            row(
                role,
                len(present),
                len(early),
                len(last),
                len(early & last),
                len(last - early),
                len(early - last),
            )
        )
    return [
        "Same 120B questions with the observation moved. Each row pools both topics. Both counts complete correct replies in both orders on the same question. Added and Lost compare placing the observation last against placing it first.",
        "",
        *table("Action/N/First/Last/Both/Added/Lost", results, 1),
    ]


def report():
    cuts = [c for c in fit.f.cap.CUTS if panel.measurement.marker(c).exists()]
    if not cuts:
        return []
    questions, targets, reference = teacher()
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Move the observation from last to first or first to last, holding the question, records, answers and token count fixed. Original oxygen uses last and original solar uses first. The 120B teacher receives the same history with a 24-token allowance. First action counts the source or an attempt to answer. The following columns require a complete exact reply and stop. Each topic has 96 catalog, 48 date and 48 verdict cases, 144 changed and 144 stable pairs, and 24 groups.",
        "",
        *table(
            "Topic/Observation/First action/Catalog/Date/Answer/Total/Change/Stable/Groups",
            reference,
            2,
        ),
    ]
    out.extend(teacher_orders(questions, targets))
    if coach.SOFT.exists():
        items = coach.checked(True)
        out.extend(
            [
                "Training comparisons only. Moved means the log probability of the newly required action increased relative to the old one. Both requires the actual top token to start the right action on both sides. Pool the two verdict probabilities to score the answer action. These pairs overlap.",
                "",
                *table(
                    "From/To/N/Moved/Both",
                    [row(*result) for result in teacher_shifts(items)],
                    2,
                ),
            ]
        )
        labels = [q["gold"].split()[0] for q in coach.examples()]
        right = sum(
            v[1] == coach.TOKENS[coach.OPTIONS.index(k)]
            for v, k in zip(items, labels, strict=True)
        )
        valid = sum(v[1] in coach.TOKENS for v in items)
        out.extend(
            [
                f"Teacher training only. Of {len(items):,} first tokens, {valid:,} were among the four operation tokens and {right:,} matched the exact required token including the direction of the verdict. Training pools both verdict tokens before softening the action scores.",
                "",
            ]
        )
    for c in cuts:
        study.baseline.checked(c)
        out.extend(
            [
                f"**{c}**. Original and the three previously frozen edits. Move counts a positive margin shift toward the new action. Larger also exceeds the unrelated digit change at both endpoints. Both requires the correct first rank among the three openings at both endpoints. Each is out of 144 overlapping pairs. Conditional compares the date effect with and without the requested card over 48 pairs. These are score diagnostics before generation.",
                "",
                *table(
                    "Topic/Observation/Write/Move/Larger/Both/Conditional",
                    list(contrasts(c, study.baseline)),
                    3,
                ),
            ]
        )
        if study.marker(c).exists():
            study.checked(c)
            out.extend(
                [
                    "Same measurements after training with 1,536 separate examples. No parameters added.",
                    "",
                    *table(
                        "Topic/Observation/Write/Move/Larger/Both/Conditional",
                        list(contrasts(c, study)),
                        3,
                    ),
                ]
            )
        if study.trial.marker(c).exists():
            out.extend(replies(c, questions, targets))
        if fit.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Original")
                for line in audit.tools(c)
            )
        panels = [
            p for p in first.tools.PANELS if fit.sessions.test.marker(c, p).exists()
        ]
        if panels:
            out.extend(
                [
                    "Independent unaided reasoning checks with restoration.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [v for p in panels for v in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
