"""Measure separate contributions from bias, comparison and date binding."""

import math
from statistics import fmean

import dense_value_lesson as lesson
from followups import row

base = lesson.base
START = "**How much of the verdict score follows each rule?**"


def functions(q):
    l, r = q["left"], q["right"]
    a = 1 if q["above"] else -1
    o, c = 1 - 2 * q["order"], 1 - 2 * q["choice"]
    y = a * (l + r) / 2
    z = a * o * c * (l - r) / 2
    if y * z != 0 or y + z != (1 if q["gold"] == "YES" else -1):
        raise ValueError("Answer is inconsistent with the factorial design")
    return (1, y, z)


def split(margins, design):
    if len(margins) != 32 or len(design) != 32:
        raise ValueError("Incomplete station")
    cols = list(zip(*design, strict=True))

    def dot(x, y):
        return math.fsum(a * b for a, b in zip(x, y, strict=True))

    sizes = [dot(c, c) for c in cols]
    if sizes != [32, 16, 16] or any(
        dot(c, d) != 0 for j, c in enumerate(cols) for d in cols[j + 1 :]
    ):
        raise ValueError("Unbalanced station")
    coef = [dot(margins, c) / n for c, n in zip(cols, sizes, strict=True)]
    res = [m - dot(x, coef) for x, m in zip(design, margins, strict=True)]
    parts = [v * v * n for v, n in zip(coef, sizes, strict=True)] + [dot(res, res)]
    if not math.isclose(sum(parts), dot(margins, margins), abs_tol=1e-9, rel_tol=1e-10):
        raise ValueError("Score energy lost")
    return coef, parts


def aggregate(orders, design, arm):
    if len(orders) != 2 or len(design) != 384:
        raise ValueError("Wrong panel")
    stats = []
    for order in orders:
        margin = [m for _, m in order[arm]]
        if len(margin) != 384:
            raise ValueError("Incomplete order")
        stats.append(
            [split(margin[j : j + 32], design[j : j + 32]) for j in range(0, 384, 32)]
        )
    stable = sum(x[0][2] > 0 and y[0][2] > 0 for x, y in zip(*stats, strict=True))
    records = [v for group in stats for v in group]
    means = [fmean(v) for v in zip(*(c for c, _ in records), strict=True)]
    sums = [math.fsum(v) for v in zip(*(e for _, e in records), strict=True)]
    return [*means, *[100 * v / sum(sums) for v in sums], stable]


def panel(label):
    train = label == "first"
    j = 0 if train else 384
    design = [functions(q) for q in list(base.cases.cases())[j : j + 384]]
    for k, study in [
        ("2.20B", base),
        *((k, lesson.layout.stage(k)) for k in lesson.layout.FILES),
    ]:
        if not study.marker(label).is_file():
            continue
        obs = study.checked(label)
        arms = ["standard", "keys", "values", "both", "reverse", "wrong"]
        if k == "2.20B":
            arms.insert(0, "wide")
        for arm in arms:
            yield k, arm, aggregate(obs, design, arm)
        if train and k in lesson.layout.FILES and lesson.marker(k).is_file():
            extra = lesson.checked(k, verify_trace=False)
            for arm in ("center", "full", "swapped"):
                yield k, arm, aggregate(extra, design, arm)


def report():
    rows = []
    for label in ("first", "last"):
        for k, arm, v in panel(label):
            rows.append(
                row(
                    label,
                    k if arm != "wide" else "3.25B",
                    arm,
                    *(f"{a:.3f}" for a in v[:3]),
                    *(f"{a:.2f}" for a in v[3:-1]),
                    v[-1],
                )
            )
    if not rows:
        return []
    return [
        START
        + " [Split the score into independent components](ACTIVATIONS.md#which-part-of-the-comparison-reaches-the-score) per station and order. Bias is the mean YES minus NO score. Equal and Conflict give the mean signed score where the readings agree or disagree. Percentages divide the total squared scores across these three components and the residual. Positive counts stations with a positive conflict coefficient in both orders. These are score measurements only.",
        "",
        "| Set | File | Change | Bias | Equal | Conflict | Bias % | Equal % | Conflict % | Residual % | Positive /12 |",
        "|---|---|---|" + "---:|" * 8,
        *rows,
        "",
    ]
