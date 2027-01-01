"""Under equal token counts, measure causal action choice and teacher retention."""

import dense_three_command_fit_report as tools
import dense_three_domain_trial as trial
import dense_three_span_report as scoring
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit, data = trial.fit, trial.data
audit = isolated(tools)
audit.study, audit.fit = fit.sessions, fit.model
TITLE = "**Can three rows separate missing evidence from a change of subject?**"
ANCHOR = "can-three-rows-separate-missing-evidence-from-a-change-of-subject"
DOMAINS = ("Oxygen", "Solar")
ROLES = ("Catalog", "Date", "Answer")


def milestones():
    yield data.REF
    for c in fit.f.cap.CUTS:
        yield fit.marker(c)
        yield trial.marker(c)
        yield fit.sessions.engine.marker(c)
        for p in tools.PANELS:
            yield fit.sessions.test.marker(c, p)


def outcomes(qs, replies):
    exact = scoring.success(replies, qs)

    def words(v):
        return v.strip().split(maxsplit=1)[:1]

    first = {
        i
        for i, ((text, _), q) in enumerate(zip(replies, qs, strict=True))
        if words(text) == words(q["gold"])
        or (words(text) in (["YES"], ["NO"]) and words(q["gold"]) in (["YES"], ["NO"]))
    }
    return first, exact


def scores(roles, hits, offset):
    return fit.paired(
        [i in hits for i in range(offset, offset + 192)], roles[offset : offset + 192]
    )


def reference():
    qs = data.questions(data.checked()["names"])
    replies = [(text, done) for _, text, n, done in data.teacher().checked()["rows"]]
    return qs, outcomes(qs, replies)


def generated(c):
    trial.verify(c)
    z = trial.stage(c)
    answers = {}
    for a in fit.ORDER[:-1]:
        raw, _, sec, rss = z.checked(trial.PANEL, a)
        answers[a] = ([(text, tok[-1] == 2) for tok, text in raw], sec, rss)
    return answers


def first_difference(before, after):
    if len(after) != 5 or tuple(after[:2]) != (19267, 4061) or after[-1] != 2:
        return 5
    return next(
        (i for i, (a, b) in enumerate(zip(before, after, strict=False)) if a != b), 5
    )


def divergence(c, roles, parsed):
    z = trial.stage(c)
    before = z.checked(trial.PANEL, fit.BASE)[0]
    rows = []
    for a in fit.EDITS:
        raw = z.checked(trial.PANEL, a)[0]
        cases = [i for i in parsed[a][1] - parsed[fit.BASE][1] if roles[i] == 0]
        diff = [first_difference(before[i][0], raw[i][0]) for i in cases]
        rows.append(row(a, len(cases), *(diff.count(i) for i in range(6))))
    return [
        "Among new exact catalog replies, locate the first token that differed from Original. Command 1 and 2 form the catalog operation. Name 1 and 2 form its argument. Other includes different tokenizations.",
        "",
        *table("Write/Gained/Command 1/Command 2/Name 1/Name 2/Stop/Other", rows, 1),
    ]


def comparison(c, qs, targets):
    answers = generated(c)
    parsed = {a: outcomes(qs, v[0]) for a, v in answers.items()}
    roles = fit.held_roles()
    results = []
    changes = []
    for k, name in enumerate(DOMAINS):
        offset = 192 * k
        for a, (first, exact) in parsed.items():
            changes.append(
                row(
                    name,
                    a,
                    *scores(roles, first, offset),
                    *scores(roles, exact, offset),
                )
            )
        for r, role in enumerate(ROLES):
            block = {i for i in range(offset, offset + 192) if roles[i] == r}
            for a, (_, exact) in parsed.items():
                results.append(
                    row(
                        name,
                        role,
                        a,
                        len(block),
                        *tools.prior.retention(
                            parsed[fit.BASE][1] & block,
                            exact & block,
                            targets[1] & block,
                        ),
                    )
                )
    return [
        "Freely generated replies to supplied histories. First recognizes the opening word, treating either verdict as an attempt to answer. Exact requires the whole correct command or judgment followed by a stop, ignoring surrounding whitespace. Both measures count changed pairs, stable pairs and groups separately. Every comparison trace repeated, and the restored file reproduced the original replies.",
        "",
        *table(
            "Topic/Write/First/Change/Stable/Group/Exact/Change/Stable/Group",
            changes,
            2,
        ),
        "Exact teacher successes retained and missed. Gains and losses are among teacher successes, relative to Original. The teacher and student get the same history and 24 tokens. These replies do not count as independent multi-turn searches.",
        "",
        *table(
            "Topic/Action/Write/N/Right/Teacher/Kept/Missed/Gained/Lost", results, 3
        ),
        *divergence(c, roles, parsed),
        "Generation time includes 16 repeated prompts. RSS reports peak host process memory in MiB.",
        "",
        *table(
            "Write/Seconds/RSS",
            [row(a, f"{v[1]:.2f}", f"{v[2]:.1f}") for a, v in answers.items()],
            1,
        ),
    ]


def movement(scores):
    """For every transition compare its margin change with a decoy digit change."""
    if len(scores) % 8 or not scores:
        raise ValueError("Incomplete evidence groups")
    for start, stop, left, right in ((0, 4, 0, 1), (2, 6, 0, 2), (4, 6, 1, 2)):
        n = moved = larger = switched = conditional = 0
        for i in range(0, len(scores), 8):
            part = scores[i : i + 8]
            margin = [v[right] - v[left] for v in part]

            def wins(j, k, part=part):
                return max(range(3), key=part[j].__getitem__) == k

            for offset in (0, 1):
                a, b = start + offset, stop + offset
                shift = margin[b] - margin[a]
                nuisance = max(
                    abs(margin[a ^ 1] - margin[a]), abs(margin[b ^ 1] - margin[b])
                )
                n += 1
                moved += int(shift > 0)
                larger += int(shift > nuisance)
                switched += int(wins(a, left) and wins(b, right))
                if start == 4:
                    conditional += int(shift > abs(margin[2 + offset] - margin[offset]))
        yield (
            ROLES[left],
            ROLES[right],
            n,
            moved,
            larger,
            switched,
            conditional if start == 4 else "–",
        )


def movements(c, info):
    import array
    import math
    from operator import mul

    d = fit.f.source.D
    with fit.capture.checked(c).open("rb") as file:
        file.seek(data.TRAIN * fit.f.WIDTH)
        seq = [array.array("f", file.read(fit.f.WIDTH)) for _ in range(data.HELD)]
    if any(len(x) != d for x in seq):
        raise ValueError("Incomplete held activations")
    norms = [math.hypot(*x) for x in seq]
    rows = []
    for a in fit.ORDER[:-1]:
        w = array.array("f", fit.head(c, a).read_bytes()[fit.ROWS])
        weights = [w[i : i + d] for i in range(0, len(w), d)]
        scores = [
            [sum(map(mul, x, v)) / n for v in weights]
            for x, n in zip(seq, norms, strict=True)
        ]
        for j, name in enumerate(DOMAINS):
            part = scores[192 * j : 192 * (j + 1)]
            results = list(movement(part))
            # The full 23-way thresholded selection cannot beat the restricted ranking.
            if sum(v[5] for v in results) < info[a][11 + 6 * j]:
                raise ValueError("Inconsistent opening ranks")
            rows.extend(row(name, a, *result) for result in results)
    return [
        "Exploratory changes in the three opening scores. Move counts positive changes in the new action minus the old action. Larger requires a shift greater than changing the unrelated digit at either endpoint. Both requires each action to rank first on its own side among the three opening scores, before thresholds or competition with continuations. Conditional also tests the date shift against the absolute shift from changing that date without the requested card. Each transition includes both values of the unrelated digit. These are overlapping observations on 12 subjects.",
        "",
        *table("Topic/Write/From/To/N/Move/Larger/Both/Conditional", rows, 4),
    ]


def report():
    cuts = [c for c in fit.f.cap.CUTS if fit.marker(c).exists()]
    if not cuts and not data.REF.exists():
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Two new topics each test 192 histories in 24 groups of eight. Independently vary the requested name on a card, one date digit and an irrelevant card digit. Length stays fixed. Change requires both answers in 144 pairs with different required actions. Stable requires both in 144 pairs where the action stays the same. Groups require all eight. Each topic uses the same 12 held subjects. Pairs overlap within a group and topics differ in record order.",
        "",
    ]
    if data.REF.exists():
        qs, target = reference()
        roles = fit.held_roles()
        out.extend(
            [
                "Direct local 120B teacher. First counts the correct opening action. Exact requires the whole response and termination.",
                "",
                *table(
                    "Topic/First/Change/Stable/Group/Exact/Change/Stable/Group",
                    [
                        row(
                            name,
                            *scores(roles, target[0], k * 192),
                            *scores(roles, target[1], k * 192),
                        )
                        for k, name in enumerate(DOMAINS)
                    ],
                    1,
                ),
            ]
        )
    for c in cuts:
        info = fit.checked(c)["held"]
        diagnostics = []
        for i, name in enumerate(DOMAINS):
            for a in fit.ORDER[:-1]:
                diagnostics.append(row(name, a, *info[a][8 + 6 * i : 14 + 6 * i]))
        out.extend(
            [
                f"**{c}**. Original uses the combined topic adjustment. Direct refits the differences among three opening rows. Projected makes these differences insensitive to the mean shifts across 16 calibration topics. Mixed shuffles topics separately inside each matched history before projection. No change to the deployment size or the other rows.",
                "",
                "Capture diagnostics before measuring free generation. Gate counts detector passes. Top counts the correct operation with all continuation rows competing before thresholds. Right also requires both thresholds. A correct operation to answer earns no verdict credit.",
                "",
                *table(
                    "Topic/Write/Gate/Top/Right/Change/Stable/Group", diagnostics, 2
                ),
                "Earlier tests retain the original 384 opening and 372 continuation positions. Earthquake and Rainfall count 120 openings each with 60 changed-action pairs and 36 stable pairs.",
                "",
                *table(
                    "Write/Open/Next/Earthquake/Change/Stable/Rainfall/Change/Stable",
                    [row(a, *info[a][:8]) for a in fit.ORDER[:-1]],
                    1,
                ),
            ]
        )
        out.extend(movements(c, info))
        if data.REF.exists() and trial.marker(c).exists():
            out.extend(comparison(c, qs, target))
        if fit.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Original")
                for line in audit.tools(c)
            )
        panels = [p for p in tools.PANELS if fit.sessions.test.marker(c, p).exists()]
        if panels:
            out.extend(
                [
                    "Unaided reasoning controls with rollback. Gains and losses compare matched successes against Original.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [x for p in panels for x in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
