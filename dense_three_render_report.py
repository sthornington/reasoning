"""Disentangle a stored controller edit from serializing the learned pointers."""

from functools import partial
from types import SimpleNamespace

import dense_three_render_sessions as z
import dense_three_subset_report as prior
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit = z.fit
TITLE = "**Can reweighting a controller recover decisions after the cut?**"
ANCHOR = "can-reweighting-a-controller-recover-decisions-after-the-cut"


def milestones():
    yield fit.READY
    for c in fit.MODELS:
        for a in fit.ORDER:
            yield fit.marker(c, a)
            for p in z.PANELS:
                yield z.marker(c, p, a)


def check_render(tokens, trace, old, actual, scale):
    slot, _, _, v, k, _, gate, _ = trace
    expected = old
    if (
        slot == 2
        and gate * scale >= 0.7
        and old[0] in (57445, 14089)
        and max(v, k) + 2 < len(tokens)
    ):
        expected = [old[0], 1032, *tokens[k : k + 3], 1032, *tokens[v : v + 3], 2]
        expected = expected[: expected.index(2) + 1]
    if list(actual) != list(expected):
        raise ValueError("Generated fields do not match the pre-recorded selections")


def mechanism(c, records):
    traces, _, inputs = fit.route.checked(c)
    for key, other, factor in (
        (fit.FORMAT, fit.BASE, 1),
        (fit.BOTH, fit.WEIGHT, fit.SCALE),
    ):
        if key not in records:
            continue
        for ids, points, (before, _), (after, _) in zip(
            inputs,
            traces,
            records[other][0][-192:],
            records[key][0][-192:],
            strict=True,
        ):
            check_render(ids, points, before, after, factor)


def openings(qs, data):
    valid = correct = lost = 0
    for q, (ids, text) in zip(qs, data, strict=True):
        word = q["gold"].split()[0]
        right = ids[0] == (57445 if word == "YES" else 14089)
        valid += ids[0] in (57445, 14089)
        correct += right
        lost += right and text.split()[:1] != [word]
    return valid, correct, lost


def reading(c):
    arms = [a for a in fit.ORDER if fit.marker(c, a).exists()]
    if not arms:
        return []
    if arms != list(fit.ORDER[: len(arms)]):
        raise ValueError("Incomplete regeneration")
    records = {a: fit.checked(c, a) for a in arms}
    mechanism(c, records)
    details, timing, compare, teacher, tokens = [], [], [], [], []
    start = 0
    for name, p in (
        ("crossed", fit.trial.prior.dev.p),
        ("digit", fit.trial.prior.cap.panel.p),
        ("distractor", fit.trial.panel.p),
    ):
        qs = p.panel()
        refs = prior.previous.reference(p, qs)
        hits = {}
        intact = fit.trial.checked(fit.trial.GPU, fit.plan.BASE)[0]
        targets = prior.previous.score(qs, intact[start : start + len(qs)])[0]
        for a, (items, sec, rss) in records.items():
            if not start:
                timing.append(row(c, a, f"{sec:.2f}", f"{rss:.1f}"))
            if a == fit.RESET:
                continue
            hits[a], v = prior.previous.score(qs, items[start : start + len(qs)])
            tokens.append(
                row(c, name, a, *openings(qs, items[start : start + len(qs)]), v[0])
            )
            details.append(
                row(
                    c,
                    name,
                    a,
                    len(qs),
                    *v[:3],
                    prior.previous.old.paired(hits[a], 1),
                    len(targets - hits[a]),
                    len(hits[a] - targets),
                )
            )
            if a != fit.BASE:
                for other in (
                    (fit.BASE, fit.WEIGHT, fit.FORMAT) if a == fit.BOTH else (fit.BASE,)
                ):
                    compare.append(
                        row(c, name, a, other, *prior.change(qs, hits[other], hits[a]))
                    )
            for k, (ref, _) in refs.items():
                teacher.append(
                    row(
                        c,
                        name,
                        a,
                        k,
                        *prior.scores.metrics.retention(hits[fit.BASE], hits[a], ref),
                    )
                )
        start += len(qs)
    if start != 960:
        raise ValueError("Wrong evaluation count")
    return [
        (
            "Exact baseline and restoration verified for "
            if fit.RESET in records
            else "Pending restoration for "
        )
        + c
        + ".",
        "",
        "The first token can be correct even if later text runs into it. Lost word counts correct initial tokens that no longer form the correct standalone word. Verdict scores that word in the final decoded reply.",
        "",
        *table(
            "Model/Panel/Arm/YES or NO token/Correct token/Lost word/Verdict", tokens, 3
        ),
        *table(
            "Model/Panel/Arm/Count/Verdict/Value/Complete/Both months/Lost vs 491 MB/New vs 491 MB",
            details,
            3,
        ),
        *table("Model/Panel/Arm/Against/Lost/Gained/Change/Low/High", compare, 4),
        *table(
            "Model/Panel/Arm/Teacher/Right/Teacher right/Kept/Missed/Shared lost/Teacher gains/Lost/Gained",
            teacher,
            4,
        ),
        *table("Model/Arm/Seconds/RSS MiB", timing, 2),
    ]


def transfer(c, p):
    if not z.marker(c, p, fit.RESET).exists():
        return []
    metrics = isolated(prior.scores)
    metrics.fit = fit
    metrics.z = SimpleNamespace(
        ORDER=fit.ORDER,
        TOOLS=z.TOOLS,
        LOGIC=z.LOGIC,
        stage=SimpleNamespace(stage=lambda panel: z.stage(c, panel, fit.BASE)),
        checked=partial(z.checked, c),
        marker=partial(z.marker, c),
    )
    return [
        f"Restoration verified for {c} on {p}.",
        "",
        *(metrics.searches() if p == z.TOOLS else metrics.reasoning()),
    ]


def contrast(qs, joint, single):
    by_family = [0] * 12
    for i, q in enumerate(qs):
        by_family[q["subject"]] += int(i in joint) - int(i in single)
    return (
        len(joint),
        len(single),
        len(joint & single),
        *prior.change(qs, single, joint),
        sum(d > 0 for d in by_family),
        sum(d < 0 for d in by_family),
    )


def matched():
    comparisons = []
    for n in fit.plan.BUDGETS:
        files = [m + str(n) for m in fit.plan.METHODS]
        if not all(fit.marker(c, fit.RESET).is_file() for c in files):
            continue
        for c in files:
            fit.checked(c, fit.RESET)
        start = 0
        for label, p in (
            ("crossed", fit.trial.prior.dev.p),
            ("digit", fit.trial.prior.cap.panel.p),
            ("distractor", fit.trial.panel.p),
        ):
            qs = p.panel()
            hits = [
                prior.previous.score(
                    qs, fit.checked(c, fit.BOTH)[0][start : start + len(qs)]
                )[0]
                for c in files
            ]
            comparisons.append(row(n, label, *contrast(qs, *hits)))
            start += len(qs)
    if not comparisons:
        return []
    return [
        "Compare Joint with Single under identical controller scaling and formatting, after restoration. Lost and Gained count changes from Single to Joint. Up and Down count the name families that improved or worsened. Panels reuse the same families and are reported separately.",
        "",
        *table(
            "Groups removed/Panel/Joint/Single/Shared/Lost/Gained/Change/Low/High/Up/Down",
            comparisons,
            2,
        ),
    ]


def report():
    if not fit.READY.exists():
        return []
    fit.weights()
    rows = [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Replay uses the original cut. Weight doubles the 8,448 coefficients of the activation detector. Format fixes the response structure after an active answer decision. Both combines these changes. Card and measurement locations still come from the reader. The model and head files keep the same size. The formatter changes the runtime.",
        "",
        "These are follow-ups on previously inspected cases. The distractor panel informed the edit. Both months requires complete replies to both requests. Losses compare against the intact 491 MB reader. Intervals use 2,000 resamples of 12 name families. Times and memory cover 960 prompts plus repeats. Teacher retention compares against Replay at the same size.",
        "",
    ]
    for c in fit.MODELS:
        rows.extend(reading(c))
        for p in z.PANELS:
            rows.extend(transfer(c, p))
    return rows + matched()
