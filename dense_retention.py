"""Compare paired reasoning outcomes while keeping changes of premise together."""

from collections import Counter

from followups import row

SKILLS = ("balance", "order", "grid", "logic", "riddle", "rule")


def interval(strata):
    """Exact central 95% of the empirical paired bootstrap, by skill and draw."""
    dist = {0: 1}
    for n, wins, losses in strata:
        if min(wins, losses) < 0 or n <= 0 or wins + losses > n:
            raise ValueError("Inconsistent paired counts")
        for _ in range(n):
            mass = Counter()
            for net, weight in dist.items():
                for change, count in ((-1, losses), (0, n - wins - losses), (1, wins)):
                    if count:
                        mass[net + change] += weight * count
            dist = mass
    total = sum(dist.values())
    quantiles = []
    cdf = 0
    for net, weight in sorted(dist.items()):
        cdf += weight
        while len(quantiles) < 2 and cdf * 40 >= total * (1 if not quantiles else 39):
            quantiles.append(net)
    return tuple(quantiles)


def compare(before, after, teacher, draws):
    wins = losses = teacher_wins = teacher_losses = 0
    contributions = Counter()
    strata = []
    for scores in (before, after, teacher):
        if set.union(*(scores[k] for k in SKILLS)) != scores["unaided"] or sum(
            len(scores[k]) for k in SKILLS
        ) != len(scores["unaided"]):
            raise ValueError("Overlapping or missing skills")
    for kind in SKILLS:
        for prefix, n in draws:

            def select(data, name=kind, start=prefix):
                return {k for k in data[name] if k.startswith(start)}

            a, b, g = map(select, (before, after, teacher))
            if len(a | b | g) > n:
                raise ValueError("Unmatched comparisons")
            added = b - a
            dropped = a - b
            contributions[kind] += len(added) - len(dropped)
            strata.append((n, len(added), len(dropped)))
            wins += len(added)
            losses += len(dropped)
            teacher_wins += len(added & g)
            teacher_losses += len(dropped & g)
    if wins != len(after["unaided"] - before["unaided"]) or losses != len(
        before["unaided"] - after["unaided"]
    ):
        raise ValueError("Incomplete draw selection")
    low, high = interval(strata)
    net = wins - losses
    best = max(contributions.values())
    strongest = ", ".join(k for k in SKILLS if contributions[k] == best)
    return (
        wins,
        losses,
        teacher_wins,
        teacher_losses,
        net,
        low,
        high,
        strongest,
        net - best,
    )


def report(scores, teacher, comparisons, *, fresh=False):
    rows = []
    outcomes = []
    if fresh:
        regions = (
            ("A", (("draw0-", 8),)),
            ("B", (("draw1-", 8),)),
            ("Both", (("draw0-", 8), ("draw1-", 8))),
        )
    else:
        regions = (("Development", (("", 16),)),)
    for start, end in comparisons:
        if start not in scores or end not in scores:
            continue
        for label, draws in regions:

            def subset(values, allowed=tuple(p for p, n in draws)):
                return {
                    kind: {q for q in values[kind] if q.startswith(allowed)}
                    for kind in (*SKILLS, "unaided")
                }

            w, l, g, h, diff, lo, hi, best, rest = compare(
                subset(scores[start]), subset(scores[end]), subset(teacher), draws
            )
            rows.append(
                row(
                    label,
                    start,
                    end,
                    w,
                    l,
                    g,
                    h,
                    f"{diff:+d}",
                    f"{lo:+d} to {hi:+d}",
                    best,
                    f"{rest:+d}",
                )
            )
            if (
                label in ("A", "B")
                and end == "restored-ffn"
                and start in ("uniform", "matched-ffn")
            ):
                outcomes.append(diff > 0)
    if not rows:
        return []
    text = [
        "We count complete unaided pairs. Each row compares the second file with the first. Teacher gains and losses restrict those changes to pairs the teacher solved. Strongest is the skill with the largest net gain. Remainder removes one such skill. The 95% range resamples pairs within each skill and draw, retaining both versions of each question together. We compute the empirical bootstrap distribution exactly. It measures variation across these examples and cannot establish equivalence or transfer to new task families.",
        "",
        "| Set | First | Second | Won | Lost | Teacher gains | Teacher losses | Net | 95% range | Strongest | Remainder |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|---:|",
        *rows,
        "",
    ]
    if fresh and len(outcomes) == 4:
        text.extend(
            [
                "The correction beat uniform compression and the matched edit on each draw. This meets the registered test for a repeated advantage in unaided pairs."
                if all(outcomes)
                else "The correction failed to beat both controls on each draw. The registered test for a repeated advantage in unaided pairs did not pass.",
                "",
            ]
        )
    return text
