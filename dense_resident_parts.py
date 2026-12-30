"""Diagnose a measured shift of the answer scores using paired changes of both clues."""

from math import fsum, isclose
from statistics import mean

from followups import row

JOINT = (1, -1, -1, 1)


def parts(delta):
    if not delta or len(delta) % 4:
        raise ValueError("Incomplete groups")
    same, one, both = [], [], []
    for start in range(0, len(delta), 4):
        z = delta[start : start + 4]
        bias = fsum(z) / 4
        cross = fsum(a * s for a, s in zip(z, JOINT, strict=True)) / 4
        for a, s in zip(z, JOINT, strict=True):
            same.append(bias)
            both.append(s * cross)
            one.append(a - bias - s * cross)
    return same, one, both


def energy(z):
    return fsum(x * x for x in z)


def measure(items, reference, actual):
    if len(items) != len(reference) or len(items) != len(actual) or len(items) % 4:
        raise ValueError("Unpaired scores")
    signs = [1 if q.yes else -1 for q in items]
    for i in range(0, len(signs), 4):
        if (
            signs[i : i + 4] != [signs[i] * s for s in JOINT]
            or len({q.domain for q in items[i : i + 4]}) != 1
        ):
            raise ValueError("Expected both clues to change the decision")
    delta = [new - old for old, new in zip(reference, actual, strict=True)]
    norm = energy(delta)
    same, one, both = parts(delta)
    power = [energy(z) for z in (same, one, both)]
    if not isclose(fsum(power), norm, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("Orthogonal components failed")
    signed = mean(s * x for s, x in zip(signs, delta, strict=True))
    if not isclose(
        signed, mean(s * x for s, x in zip(signs, both, strict=True)), abs_tol=1e-9
    ):
        raise ValueError("Main effects do not cancel")
    rows = []
    for name, values in (
        ("Original", reference),
        ("Whole", actual),
        ("Shared only", [z + x for z, x in zip(reference, same, strict=True)]),
        ("No joint", [z - x for z, x in zip(actual, both, strict=True)]),
        ("Joint only", [z + x for z, x in zip(reference, both, strict=True)]),
        ("No shared", [z - x for z, x in zip(actual, same, strict=True)]),
    ):
        hits = {i for i, z in enumerate(values) if (z >= 0) == items[i].yes}
        if name == "Original":
            prior = hits
        groups = sum(
            all(j in hits for j in range(i, i + 4)) for i in range(0, len(values), 4)
        )
        rows.append((name, len(hits), len(hits - prior), len(prior - hits), groups))
    return (tuple(100 * x / norm if norm else 0.0 for x in power), signed, rows)


def report(batches, values, f):
    if f.RESET not in values:
        return []
    summary = []
    contrast = []
    detail = []
    length = sum(map(len, batches))
    if (
        len(batches) != 5
        or any(len(x) != length for x in values.values())
        or values[f.PAD] != values[f.RESET]
    ):
        raise ValueError("Missing score replay")
    start = 0
    for name, subset in (("Recent", batches[:2]), ("Earlier", batches[2:4])):
        items = [q for block in subset for q in block]
        ix = slice(start, start + len(items))
        start += len(items)
        before = values[f.PAD][ix]
        for k in (f.OLD, *f.ARMS):
            after = values[k][ix]
            power, signed, rows = measure(items, before, after)
            summary.append(
                row(
                    name,
                    k,
                    *(f"{x:.2f}" for x in power),
                    f"{signed:+.4f}",
                    *(n for _, n, *_ in rows),
                )
            )
            if k in (f.EFFECT, f.ANSWER):
                contrast.extend(row(name, k, *z) for z in rows)
            if k == f.EFFECT:
                for domain in sorted({q.domain for q in items}):
                    ids = [i for i, q in enumerate(items) if q.domain == domain]
                    selected = [items[i] for i in ids]
                    power, signed, rows = measure(
                        selected, [before[i] for i in ids], [after[i] for i in ids]
                    )
                    detail.append(
                        row(
                            name,
                            domain,
                            len(ids),
                            f"{power[2]:.2f}",
                            f"{signed:+.4f}",
                            *(n for _, n, *_ in rows),
                        )
                    )
    return [
        "### Which part of the measured weight change helped?",
        "",
        "This [diagnostic](ACTIVATIONS.md#which-part-of-a-weight-edit-changed-the-choices) separates the change in each deployed YES minus NO score into three components. Shared moves all four variants together, Single combines the separate effects of each clue, and Joint depends on their combination. The percentages divide the squared score change. Mean change is in logits favoring the correct answer. Original and Whole are measured. The other counts reconstruct scores using all four variants and cannot count as independent performance.",
        "",
        "| Panel | File | Shared % | Single % | Joint % | Mean change | Original | Whole | Shared only | No joint | Joint only | No shared |",
        "|---|---|" + "---:|" * 10,
        *summary,
        "",
        "Each panel has 256 questions and 64 groups. Each family has 64 questions. These family rows are for the intervention refit.",
        "",
        "| Panel | Family | N | Joint % | Mean change | Original | Whole | Shared only | No joint | Joint only | No shared |",
        "|---|---|" + "---:|" * 9,
        *detail,
        "",
        "| Panel | File | Components | Right | Gained | Lost | Groups |",
        "|---|---|---|" + "---:|" * 4,
        *contrast,
        "",
    ]
