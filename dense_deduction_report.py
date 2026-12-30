"""Distinguish a response to the relevant clue from an irrelevant change."""

import math
from statistics import mean, median

import dense_deduction as t
import dense_deduction_fit as fit
from followups import row

LABELS = ("Teacher panel", "Other structures")


def group(questions, results, tokens):
    a, b, c, d = (q.gold for q in questions)
    if len({a, b, c}) != 3 or c != d or len(results) != 4:
        raise ValueError("Not a matched group")
    right = []
    first = []
    margins = []
    for q, (_, top, values, end) in zip(questions, results, strict=True):
        ok = top == tokens[ord(q.gold) - 65]
        first.append(ok)
        right.append(ok and end == 2)
        margins.append(values[ord(a) - 65] - values[ord(b) - 65])
    flip = (margins[0] - margins[1]) / 2
    stable = (margins[2] - margins[3]) / 2
    return {
        "flip": all(right[:2]),
        "stable": all(right[2:]),
        "both": all(right),
        "first": sum(first),
        "right": sum(right),
        "relevant": flip,
        "irrelevant": stable,
        "interaction": flip - stable,
    }


def panels(data):
    questions = t.rows(t.BASE)
    values = data["results"]
    if len(values) != len(questions) or len(values) % 4:
        raise ValueError("Incomplete reply set")
    groups = [
        group(questions[j : j + 4], values[j : j + 4], data["letters"])
        for j in range(0, len(values), 4)
    ]
    n = len(t.g.panel("test")) // 4
    return [groups[:n], groups[n:]]


def hits(panel, kind):
    return {i for i, v in enumerate(panel) if v[kind]}


def passed(scores):
    name = t.SAVED[0]
    if set(scores) != set(t.ORDER):
        raise ValueError("Missing comparisons")
    for j in range(2):
        arm = scores[name][j]
        if hits(scores[t.BASE][j], "stable") - hits(arm, "stable"):
            return False
        for k in (t.BASE, *t.SAVED[1:]):
            if len(hits(arm, "flip")) <= len(hits(scores[k][j], "flip")):
                return False
    return True


def minimum_change(values, goal):
    """Squared Euclidean distance to a weak win over all competing scores."""
    if not 0 <= goal < len(values) or not all(map(math.isfinite, values)):
        raise ValueError("Invalid candidate")
    total = values[goal]
    count = 1
    for value in sorted(values[:goal] + values[goal + 1 :], reverse=True):
        if value <= total / count:
            break
        total += value
        count += 1
    threshold = total / count
    return (threshold - values[goal]) ** 2 + sum(
        max(0, x - threshold) ** 2 for x in values
    )


def movement(before, after):
    delta = [b - a for a, b in zip(before, after, strict=True)]
    if not delta or not all(map(math.isfinite, delta)):
        raise ValueError("Invalid output change")
    offset = mean(delta)
    return sum((v - offset) ** 2 for v in delta)


def reach(base, candidate, questions, start, stop):
    if start % 4 or stop % 4 or not 0 <= start < stop <= len(questions):
        raise ValueError("Incomplete quartets")
    missed = reachable = actual = 0
    ratios = []
    for i in range(start, stop, 4):
        old = new = True
        need = budget = 0.0
        for j in (i, i + 1):
            goal = ord(questions[j].gold) - 65
            _, top, x, end = base["results"][j]
            _, other, y, finish = candidate["results"][j]
            token = base["letters"][goal]
            old &= top == token and end == 2
            new &= other == token and finish == 2
            need += minimum_change(x, goal)
            budget += movement(x, y)
        if old:
            continue
        missed += 1
        possible = budget >= need or math.isclose(
            budget, need, rel_tol=1e-10, abs_tol=1e-16
        )
        if new and not possible:
            raise ValueError("Repair outside necessary bound")
        actual += int(new)
        reachable += int(possible)
        if need > 0:
            ratios.append(math.sqrt(budget / need))
    return missed, reachable, actual, median(ratios) if ratios else None


def bounds(results):
    base = results[t.BASE]
    qs = t.rows(t.BASE)
    cut = len(t.g.panel("test"))
    lines = [
        "### Did the letter scores move far enough to change the answers?",
        "",
        "After the trial we measured the [minimum movement needed to tie for first](ACTIVATIONS.md#how-far-must-the-scores-move-to-change-a-pair) among the 26 letter tokens. We allow any direction of movement and pool the observed squared displacement across both prompts in a missed changing pair. We ignore all nonletter tokens and the need to stop. Even with those advantages, pairs above the available displacement cannot be repaired by redirecting that same amount of movement.",
        "",
        "Possible is an upper bound for that observed output displacement, with no claim that a weight edit can reach it. Actual counts complete repairs. The median is the ratio of observed length to required length among missed pairs with a positive requirement.",
        "",
        "| Panel | File | Missed changing pairs | Possible | Actual | Median ratio |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label, (a, b) in zip(LABELS, ((0, cut), (cut, len(qs))), strict=True):
        for name in (t.LAST, t.ALL, *t.SAVED):
            lost, possible, wins, ratio = reach(base, results[name], qs, a, b)
            lines.append(
                row(
                    label,
                    name,
                    lost,
                    possible,
                    wins,
                    "—" if ratio is None else f"{ratio:.2%}",
                )
            )
    return [*lines, ""]


def report():
    if not t.FIT.is_file():
        return []
    params = fit.records()
    site = params["site"]
    summary = params["sites"][site]
    groups = t.verified("test")
    lines = [
        "### Can a small change preserve the distinction between relevant and irrelevant clues?",
        "",
        f"We used the [teacher’s verified answers](ACTIVATIONS.md#can-a-teacher-show-the-student-which-clue-matters) from {len(t.verified('fit'))} of 48 training groups. The predicted effect selected layer {site} counting from zero. Its mean prediction across discovery folds was {summary['mean']:+.5f} logit units. This estimate includes layer selection.",
        "",
        f"We raised 64 channels and lowered 64 by a quarter. The three files each contain {t.d.packed()['parameters']:,} parameters in {t.d.packed()['bytes']:,} bytes. All three had a squared weight displacement of {params['energy'][0]:.8f} after decoding. The last and all rows intervene directly on activations at the last prompt position or throughout the sequence. The signed, inverse and permuted rows use saved weights with the chosen, reversed or shuffled directions. Reopen repeats the unedited file.",
        "",
    ]
    scores = {}
    results = {}
    for k in t.ORDER:
        if not t.marker(k).is_file():
            break
        results[k] = t.checked(k)
        scores[k] = panels(results[k])
    if not scores:
        return lines + ["No held student measurements have completed.", ""]
    lines.extend(
        [
            "The teacher answered with up to 768 tokens. It solved both changing questions in 14 of the 24 teacher groups, both stable questions in 15 and all four questions in 13. The student must emit a letter and then stop immediately. First scores the letter alone and Complete also requires the stop. Flip and Stable count pairs. Group counts all four. Missed counts complete teacher groups the student missed. The other 30 groups have no matched teacher results.",
            "",
            "| Panel | File | First | Complete | Flip | Stable | Group | Missed | Flip gained | Flip lost | Stable lost |",
            "|---|---|" + "---:|" * 9,
        ]
    )
    effects = []
    for j, name in enumerate(LABELS):
        base = scores[t.BASE][j]
        n = len(base)
        for k, entries in scores.items():
            panel = entries[j]
            counts = [f"{sum(x[z] for x in panel)}/{4 * n}" for z in ("first", "right")]
            pairs = [f"{len(hits(panel, z))}/{n}" for z in ("flip", "stable", "both")]
            gained = hits(panel, "flip") - hits(base, "flip")
            lost = hits(base, "flip") - hits(panel, "flip")
            lines.append(
                row(
                    name,
                    k,
                    *counts,
                    *pairs,
                    len(set(groups) - hits(panel, "both")) if not j else "—",
                    len(gained),
                    len(lost),
                    len(hits(base, "stable") - hits(panel, "stable")),
                )
            )
            diffs = [
                [x[z] - y[z] for x, y in zip(panel, base, strict=True)]
                for z in ("relevant", "irrelevant", "interaction")
            ]
            effects.append(
                row(
                    name,
                    k,
                    *(f"{mean(a):+.6f}" for a in diffs),
                    sum(v > 0 for v in diffs[2]),
                    sum(v == 0 for v in diffs[2]),
                    sum(v < 0 for v in diffs[2]),
                )
            )
    lines.extend(
        [
            "",
            "Each margin compares the two letters that would solve the changing pair. We take half the difference in that margin between the two clues under each rule. Interaction subtracts the stable response from the changing response. The table gives the change from uniform compression in logit units. The last three columns count groups by change in interaction.",
            "",
            "| Panel | File | Changing | Stable | Interaction | Higher | Same | Lower |",
            "|---|---|" + "---:|" * 6,
            *effects,
            "",
        ]
    )
    if t.RESET in scores:
        lines += [
            "Reloading the original file reproduced the letter scores, first tokens and termination checks exactly.",
            "",
        ]
        lines += [
            (
                "The saved edit passed the screen for a new comparison."
                if passed(scores)
                else "The saved edit failed the screen for a new comparison."
            )
            + " It must beat uniform compression and both sign controls on complete changing pairs on both panels while retaining every stable success of the original.",
            "",
        ]
        lines.extend(bounds(results))
    return lines
