"""Separate changes associated with wording from the crossed document decision."""

from math import fsum, isclose, isfinite

import dense_family_trial as t
from followups import row

WIDTH = 16
WORDING, MATCH, ANSWER, ORDER = 4, 3, 7, 8


def sign(i, mask):
    return -1 if (i & mask).bit_count() % 2 else 1


def contrast(z, mask):
    return fsum(sign(i, mask) * x for i, x in enumerate(z)) / WIDTH


def summary(items, base, changed):
    if (
        not items
        or len(items) % WIDTH
        or len(items) != len(base)
        or len(items) != len(changed)
        or not all(map(isfinite, [*base, *changed]))
    ):
        raise ValueError("Unpaired document scores")
    keys = [1 if q.yes else -1 for q in items]
    powers = [0.0] * WIDTH
    wording = []
    delta = [x - b for x, b in zip(changed, base, strict=True)]
    for j in range(0, len(delta), WIDTH):
        if any(keys[j + i] != keys[j] * sign(i, ANSWER) for i in range(WIDTH)):
            raise ValueError("Expected an answer reversal for each name and question")
        z = delta[j : j + WIDTH]
        for mask in range(WIDTH):
            coef = contrast(z, mask)
            powers[mask] += WIDTH * coef**2
            if mask == WORDING:
                wording.extend(sign(i, mask) * coef for i in range(WIDTH))
    energy = fsum(x * x for x in delta)
    if not isclose(fsum(powers), energy, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("Invalid contrast decomposition")

    def correct(scores):
        return sum(q.yes == (x >= 0) for q, x in zip(items, scores, strict=True))

    def mean_margin(scores):
        return fsum(s * x for s, x in zip(keys, scores, strict=True)) / len(keys)

    reconstructed = [x - d for x, d in zip(changed, wording, strict=True)]
    if not isclose(mean_margin(changed), mean_margin(reconstructed), abs_tol=1e-9):
        raise ValueError("Unexpected change in the signed mean")
    return (
        *(
            100 * x / energy if energy else 0.0
            for x in (
                powers[WORDING],
                powers[MATCH],
                powers[ANSWER],
                fsum(powers[ORDER:]),
            )
        ),
        mean_margin(changed),
        correct(changed),
        correct(reconstructed),
    )


def margins(doc):
    return [s[0] - s[1] for _, _, s in doc["rows"][-t.N :]]


def report():
    r = t.f.r
    if not t.marker(r.RESET).is_file():
        return []
    items = t.challenge()
    base = margins(t.checked(r.PAD))
    rows = []
    for k in t.f.ORDER:
        values = margins(t.checked(k))
        if k == r.RESET and values != base:
            raise ValueError("Missing document rollback")
        parts = summary(items, base, values)
        rows.append(row(k, *(f"{v:.3f}" for v in parts[:5]), *parts[5:]))
    return [
        "### Did the refit track the question independently of the facts?",
        "",
        "For each set of 16 questions we split the change in YES minus NO into 16 orthogonal contrasts. Percentages give shares of squared change from Pad. Question changes sign with the question alone. Match follows name agreement regardless of the question. Answer follows both together. Order includes everything that changes when the two statements trade places. Other effects are omitted. Pad and Reopen have no change to divide up.",
        "",
        "Margin is the average score favoring the right answer in logits. The last column removes just the Question component from each measured change. This exploratory calculation needs all 16 variants together. It cannot score a single new question independently.",
        "",
        "| File | Question % | Match % | Answer % | Order % | Margin | Right /256 | Reconstructed /256 |",
        "|---|" + "---:|" * 7,
        *rows,
        "",
    ]
