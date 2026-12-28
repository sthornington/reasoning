"""Separate response along the teacher from response perpendicular to it."""

import math
import random

import writer_effect as e
from followups import row
from width_study import read


def split(values):
    projection, magnitude, error = e.scores(values)
    if magnitude <= 0:
        raise ValueError("No response")
    parallel = (1 - projection) ** 2
    perpendicular = max(0, magnitude**2 - projection**2)
    if not math.isclose(error**2, parallel + perpendicular, abs_tol=1e-6):
        raise ValueError("Inconsistent components")
    return projection, projection / magnitude, parallel, perpendicular, error**2


def contrast(actual, reverse, ids):
    def take(parts):
        return split([[v[i] for i in ids] for v in parts])

    a, b = take(actual), take(reverse)
    return [x - y for x, y in zip(a, b, strict=True)]


def compare(actual, reverse, draws=2000):
    if len(actual[0]) != e.PAIRS or actual[0] != reverse[0]:
        raise ValueError("Different teacher responses")
    ids = list(range(e.PAIRS))
    rng = random.Random(e.SEED)
    boot = [
        contrast(actual, reverse, [i // 8 * 8 + rng.randrange(8) for i in ids])
        for _ in range(draws)
    ]
    out = []
    for i, v in enumerate(contrast(actual, reverse, ids)):
        values = sorted(t[i] for t in boot)
        out.append((v, values[int(0.025 * draws) - 1], values[int(0.975 * draws) - 1]))
    return out


def report():
    table = []
    tests = []
    for n, label in e.t.WIDTHS.items():
        if not e.marker(n).exists():
            continue
        data = e.verify(read(e.marker(n)), e.config(n))
        for teacher, keys in e.files(n).items():
            values = [data[k][teacher] for k in keys]
            for arm, parts in zip(
                ("Ordinary", "Actual", "Zero", "Reversed"), values, strict=True
            ):
                table.append(
                    row(label, teacher, arm, *(f"{v:.5f}" for v in split(parts)))
                )
            for name, (effect, lo, hi) in zip(
                ("Projection", "Cosine", "Along", "Perpendicular", "Squared error"),
                compare(values[1], values[3]),
                strict=True,
            ):
                tests.append(
                    row(
                        label,
                        teacher,
                        name,
                        f"{effect:+.5f}",
                        f"{lo:+.5f} to {hi:+.5f}",
                    )
                )
    if not table:
        return []
    return [
        "### Why can following the teacher more closely increase error?",
        "",
        "This exploratory calculation uses the same 64 pairs. The projection measures the response along the teacher direction relative to the teacher's own response. Cosine compares directions after removing length. We divide squared error into two parts. The first is the square of one minus the projection. The second measures the squared length perpendicular to the teacher, in the same units. Their sum is the square of the relative error reported above. A perpendicular change may still be useful for answering a question.",
        "",
        "| Width | Teacher | Training | Projection | Cosine | Along | Perpendicular | Squared error |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *table,
        "",
        "Differences subtract reversed from actual training. Positive values favor actual training for projection and cosine. Negative values favor it for the three error measures. Descriptive 95% intervals resample the same pairs for both conditions within each skill and difficulty.",
        "",
        "| Width | Teacher | Measure | Difference | 95% interval |",
        "|---|---|---|---:|---:|",
        *tests,
        "",
    ]
