"""Report conditional preferences separately from the independently generated answers."""

import statistics

import dense_three_branch_swap as trial
from dense_channel_report import table
from followups import row

q, n = trial.q, trial.native
TITLE = "**Can the compressed body still distinguish the permitted moves?**"
ANCHOR = "can-the-compressed-body-still-distinguish-the-permitted-moves"
LABELS = [s.strip() for s in n.CHOICES]


def milestones():
    for c in trial.MODELS:
        for a in trial.ARMS:
            yield trial.marker(c, a)


def outcome(scores, options):
    # Ties cannot select an action.
    best = max(scores[i + 2] for i in options)
    wins = [i for i in options if scores[i + 2] == best]
    return wins[0] if len(wins) == 1 else -1


def decision(x, label, options):
    i = LABELS.index(label)
    if i not in options:
        raise ValueError("Label outside protocol")
    return (
        x[0] == n.TOKENS[i],
        outcome(x, options) == i,
        x[1] - max(x[j + 2] for j in options),
    )


def options(skill):
    if skill == q.PLAY:
        return (5, 6)
    if skill in (q.SEARCH, q.READ):
        return (0, 1, 2)
    if skill in q.SKILLS:
        return (0, 1)
    raise ValueError("Unknown capability")


def opening(cases, solo):
    if len(solo) != 3 * q.N:
        raise ValueError("Wrong move count")
    out = {}
    for skill, values, mask in [
        (q.PLAY, solo[: q.N], (3, 4)),
        (q.SEARCH, solo[2 * q.N :], (5, 6)),
    ]:
        need = [r.move[-1] for r in cases if r.skill == skill and r.version == 0]
        out[skill] = [decision(x, y, mask) for x, y in zip(values, need, strict=True)]
    return out


def pairs(skill, items):
    kind = options(skill)
    hits = set()
    top = complete = 0
    prefs = []
    changes = [[] for _ in range(n.LAYERS)]
    gaps = []
    for i, (a, b, first, second) in enumerate(items):
        if (
            a.target == b.target
            or a.pair != i
            or b.pair != i
            or a.skill != skill
            or b.skill != skill
        ):
            raise ValueError("Incorrectly paired decisions")
        ia, ib = LABELS.index(a.target), LABELS.index(b.target)
        for j, (answer, expected) in enumerate([(first, a.target), (second, b.target)]):
            exact, right, gap = decision(answer[0], expected, kind)
            top += exact
            gaps.append(gap)
            if right:
                hits.add((i, j))
        complete += int((i, 0) in hits and (i, 1) in hits)

        # Margin always points toward version one. Compare donor-directed
        # changes with the original two-way separation.
        def margin(x, left=ia, right=ib):
            return x[2 + right] - x[2 + left]

        base = margin(second[0]) - margin(first[0])
        prefs.append(base)
        for k, (x, y) in enumerate(zip(first[1:], second[1:], strict=True)):
            fwd = margin(x) - margin(first[0])
            rev = margin(second[0]) - margin(y)
            changes[k].append(
                (fwd, rev, outcome(x, kind) == ib and outcome(y, kind) == ia, base)
            )
    if len(items) != q.N:
        raise ValueError("Missing pairs")
    by_site = []
    for values in changes:
        # The final-site score swap must recover the undisturbed donor.
        toward = sum(fwd > 0 and rev > 0 for fwd, rev, _, _ in values)
        away = sum(fwd < 0 and rev < 0 for fwd, rev, _, _ in values)
        match = sum(correct for _, _, correct, _ in values)
        typical = statistics.median((x + y) / 2 for x, y, _, _ in values)
        by_site.append((toward, away, match, f"{typical:.4f}"))
    plus, minus = sum(x > 0 for x in prefs), sum(x < 0 for x in prefs)
    if by_site[-1][:3] != (plus, minus, complete):
        raise ValueError("Wrong last-block intervention")
    return (
        hits,
        (top, len(hits), complete, plus, minus, f"{statistics.median(gaps):.3f}"),
        by_site,
    )


def analyze(result):
    cases = q.panel()
    traces, solo, sec, rss = result
    groups = {k: [] for k in q.SKILLS}
    for (a, b), (left, right) in zip(
        zip(cases[::2], cases[1::2], strict=True), traces, strict=True
    ):
        groups[a.skill].append((a, b, left, right))
    return {k: pairs(k, groups[k]) for k in q.SKILLS}, opening(cases, solo), sec, rss


def report():
    summary, actions, patch, perf, delta = [], [], [], [], []
    for c in trial.MODELS:
        active = [a for a in trial.ARMS if trial.marker(c, a).exists()]
        if active != list(trial.ARMS[: len(active)]):
            raise ValueError("Missing adapter control")
        if trial.RESET not in active:
            continue
        result = {a: analyze(trial.checked(c, a)) for a in active}
        if result[trial.ON][:2] != result[trial.RESET][:2]:
            raise ValueError("Rollback changed")
        for a, (data, moves, sec, rss) in result.items():
            perf.append(row(c, a, f"{sec:.1f}", f"{rss:.1f}"))
            if a == trial.RESET:
                continue
            for skill, items in moves.items():
                actions.append(
                    row(
                        c,
                        a,
                        skill,
                        sum(x[0] for x in items),
                        sum(x[1] for x in items),
                        f"{statistics.median(x[2] for x in items):.3f}",
                    )
                )
            for skill, (hits, stats, sites) in data.items():
                summary.append(row(c, a, skill, *stats))
                for k, measure in enumerate(sites):
                    patch.append(row(c, a, skill, k, *measure))
                if a == trial.ON:
                    other = result[trial.OFF][0][skill][0]
                    delta.append(
                        row(
                            c,
                            skill,
                            len(other),
                            len(hits),
                            len(other - hits),
                            len(hits - other),
                        )
                    )
    if not summary:
        return []
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "The controller is bypassed. Adapter leaves the trained low-rank weights in place. Body disconnects them. Results require exact restoration. Every score below is a diagnostic. The independent task scores above still stand.",
        "",
        "Each task has 48 answers in 24 pairs. Lookup and game receive the required observation even if the opening move failed. Top counts the correct canonical token winning over the entire vocabulary. Restricted counts victories within the allowed choices. Both requires two restricted wins. Positive and Negative count pairs where the relative preference between the two target tokens moved with or against the change in evidence. Gap is the median logit deficit of the best permitted token behind the vocabulary winner.",
        "",
        *table(
            "Model/Weights/Skill/Top/Restricted/Both/Positive/Negative/Gap", summary, 3
        ),
        "There are 24 opening prompts per interactive task. The lookup choice here gets the fixed word LOOKUP. It must select the correct register. The game must choose the working scanner.",
        "",
        *table("Model/Weights/Move/Top/Restricted/Gap", actions, 3),
        "Paired changes in restricted answers when connecting the trained adapter.",
        "",
        *table("Model/Skill/Body/Adapter/Lost/Gained", delta, 2),
        "Swap the final prompt position in both directions at one block. Toward and Away require changes in the donor’s correct margin in the stated direction for both recipients. Both counts pairs where each recipient selects its donor’s answer from the allowed choices. Shift is the median over pairs after averaging their two margin changes. Block 14 copies the final residual and verifies the measurement.",
        "",
        *table("Model/Weights/Skill/Block/Toward/Away/Both/Shift", patch, 3),
        "Time covers the full probe including layer swaps and repeated passes. RSS is peak process memory. These timings do not predict deployment latency.",
        "",
        *table("Model/Weights/Seconds/RSS MiB", perf, 2),
    ]
