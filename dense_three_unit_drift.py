"""Reconstruct the sign and ordering of local projections without changing replies."""

import math
import operator
import struct
from functools import cache
from statistics import fmean

import dense_three_unit_fit as f
from dense_channel_report import table
from followups import row

FIELD = struct.Struct("<180f")
BLOCK = struct.Struct("<176f")
READOUT = struct.Struct("<529f")


def features(x, j):
    empty = (0.0,) * 176

    def offset(d):
        return x[j - d][4:] if j >= d else empty

    return (
        offset(2)
        + offset(1)
        + tuple(
            (a + b + c) / 3
            for a, b, c in zip(offset(3), offset(4), offset(5), strict=True)
        )
    )


def direction(w, x):
    if len(w) != 529 or len(x) != 528:
        raise ValueError("Changed reader width")
    return w[-1] + sum(map(operator.mul, w, x))


def positions(rows, delta):
    result = []
    for n, loc, _, _, _, _, target, raw in rows:
        x = list(FIELD.iter_unpack(raw))
        if len(x) != n or max(range(n), key=lambda j: x[j][1]) != loc:
            raise ValueError("Stale activation capture")
        values = [s[1] + s[0] * sum(map(operator.mul, s[4:], delta)) for s in x]
        j = max(range(n), key=values.__getitem__)
        result.append((features(x, loc), features(x, j), loc, j, target[0]))
    return result


@cache
def paired():
    doc = f.checked()
    after = f.head(f.C, f.JOINT).read_bytes()
    raw = f.cap.HEAD.read_bytes()
    delta = [
        a - b
        for a, b in zip(
            BLOCK.unpack(f.subset(after)), BLOCK.unpack(f.subset(raw)), strict=True
        )
    ]
    states = positions(f.cap.checked()[f.cap.TRAIN :], delta)
    out = {}
    for arm in f.ORDER[:-1]:
        changed = arm not in (f.BASE, f.OPERATOR)
        w = READOUT.unpack(f.head(f.C, arm).read_bytes()[f.TAIL :])
        values = [direction(w, x[int(changed)]) for x in states]
        good = [(v if i % 4 < 2 else -v) > 0 for i, v in enumerate(values)]
        located = [x[2 + int(changed)] == x[4] for x in states]
        groups = sum(
            all(good[i : i + 4]) and all(located[i : i + 4])
            for i in range(0, len(values), 4)
        )
        if [sum(located), sum(good), groups] != doc["counts"][arm][1] or not all(
            map(math.isfinite, values)
        ):
            raise ValueError(
                "Reconstructed projection disagrees with installed weights"
            )
        out[arm] = values
    return out


def measures(x):
    if not x:
        raise ValueError("Empty comparison")
    return [
        len(x),
        sum(a > b for a, b in x),
        sum(a > 0 > b for a, b in x),
        sum(a > 0 and b > 0 for a, b in x),
        sum(a < 0 and b < 0 for a, b in x),
        f"{fmean(a for a, b in x):.4f}",
        f"{fmean(b for a, b in x):.4f}",
    ]


def report():
    rows = []
    for a, v in paired().items():
        for i, name in enumerate(("familiar", "novel")):
            pairs = [
                (v[j], v[j + 2]) for j in range(len(v)) if j % 4 < 2 and j // 8 % 2 == i
            ]
            if len(pairs) != 48:
                raise ValueError("Changed held split")
            rows.append(row(a, name, *measures(pairs)))
    return [
        "Reconstructed direction scores at the predicted threshold. Each pair keeps the evidence fixed and reverses the instruction. Ordered counts pairs where the upper comparison has a higher direction score. Separated requires a positive score for the upper comparison and a negative score for the lower one. Means are internal scores. This diagnostic supplies no information to the decoder.",
        "",
        *table(
            "Edit/Words/Pairs/Ordered/Separated/Both positive/Both negative/Upper mean/Lower mean",
            rows,
            2,
        ),
    ]
