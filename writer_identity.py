"""Measure teacher specificity under a matched change of supervision."""

import math
import random
from functools import lru_cache

import writer_effect as e
from followups import row
from width_study import read

ARMS = ("Ordinary", "Actual", "Zero", "Reversed")
TEACHERS = ("14B", "8B")


def cosine(parts, ids):
    a, b, c = (sum(v[i] for i in ids) for v in parts)
    if a <= 0 or b <= 0 or not abs(c) <= math.sqrt(a * b) * (1 + 1e-5):
        raise ValueError("Undefined response direction")
    return c / math.sqrt(a * b)


def advantage(data, keys, ids):
    if len(keys) != 2 or keys[0] == keys[1]:
        raise ValueError("Need distinct teachers")
    gains = []
    for i, label in enumerate(TEACHERS):
        first, second = (data[k][label] for k in keys)
        if first[0] != second[0]:
            raise ValueError("Different target responses")
        if data[keys[i]][label][1] != data[keys[i]][TEACHERS[1 - i]][1]:
            raise ValueError("Different student responses")
        gains.append((cosine(first, ids) - cosine(second, ids)) * (1 - 2 * i))
    return (*gains, sum(gains) / 2)


def trial(data, files, ids):
    means = [
        advantage(data, keys, ids)[2]
        for keys in zip(*(files[k] for k in TEACHERS), strict=True)
    ]
    if len(means) != len(ARMS):
        raise ValueError("Missing controls")
    return [*means, *(means[1] - means[i] for i in (0, 2, 3))]


def evaluate(data, files, draws=2000):
    ids = list(range(e.PAIRS))
    controls = list(zip(*(files[k] for k in TEACHERS), strict=True))
    actual = trial(data, files, ids)
    leave = [trial(data, files, ids[:i] + ids[i + 1 :]) for i in ids]
    rng = random.Random(e.SEED)
    replicates = [
        trial(data, files, [i // 8 * 8 + rng.randrange(8) for i in ids])
        for _ in range(draws)
    ]
    result = []
    for i, value in enumerate(actual):
        omit = [v[i] for v in leave]
        samples = sorted(v[i] for v in replicates)
        result.append(
            (
                value,
                samples[int(0.025 * draws) - 1],
                samples[int(0.975 * draws) - 1],
                min(omit),
                max(omit),
            )
        )
    return [advantage(data, keys, ids)[:2] for keys in controls], result


@lru_cache(maxsize=4)
def results(n, signature):
    doc = read(e.marker(n))
    if doc["digest"] != signature:
        raise ValueError("Changed response panel")
    return evaluate(e.verify(doc, e.config(n)), e.files(n))


def report():
    table = []
    for n, label in e.t.WIDTHS.items():
        if not e.marker(n).exists():
            continue
        components, measures = results(n, read(e.marker(n))["digest"])
        for i, arm in enumerate(
            (
                *ARMS,
                "Actual minus ordinary",
                "Actual minus zero",
                "Actual minus reversed",
            )
        ):
            avg, lo, hi, low, high = measures[i]
            cells = (
                [f"{c:+.5f}" for c in components[i]] if i < len(ARMS) else ["–", "–"]
            )
            table.append(
                row(
                    label,
                    arm,
                    *cells,
                    f"{avg:+.5f}",
                    f"{lo:+.5f} to {hi:+.5f}",
                    f"{low:+.5f} to {high:+.5f}",
                )
            )
    if not table:
        return []
    return [
        "### Can we identify the training teacher from a response to a new premise?",
        "",
        "On the [same 64 pairs](ACTIVATIONS.md#can-we-identify-the-training-teacher-from-a-response-to-a-new-premise), compare the direction of each teacher's response with the responses of two students trained identically except for their teacher. Each teacher column subtracts the cosine for the other teacher's student from that for its own. A positive number indicates an advantage from matching teachers. The mean gives both teachers equal weight. We resample the same pairs together across all conditions within skill and difficulty. The last column omits one pair at a time. A distinctive response can include a teacher's errors.",
        "",
        "| Width | Training | 14B | 8B | Mean advantage | 95% interval | Omit one |",
        "|---|---|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]
