"""Test donor specificity with unrelated interactions and orientation-free controls."""

import math
import sys
from collections import defaultdict
from pathlib import Path

import dense_scale_factor_patch as p
from binding_portable import checksum
from width_study import read

tr = p.tr
SCRIPT = Path(__file__)
TARGET = "joint7"
ORDER = (
    "before",
    "self",
    "copy",
    "foreign",
    "average",
    "double",
    "erase",
    "length",
    "back",
)


def marker(m, name):
    return p.marker(m, name).with_name("specificity-" + m + "-" + name + ".json")


def config(m, name):
    return {
        **p.config(m, name),
        "control": checksum(SCRIPT),
        "first": read(p.marker(m, name))["digest"],
    }


def unrelated(qs, groups):
    by = defaultdict(list)
    for g, ids in enumerate(groups):
        q = qs[ids[0]]
        if any(
            (qs[i].kind, qs[i].group, qs[i].code) != (q.kind, q.group, q.code)
            for i in ids
        ):
            raise ValueError("Mixed questions")
        by[q.code].append((q.kind, str(q.group), g))
    result = {}
    for items in by.values():
        ordered = sorted(items)
        kinds = {t[0] for t in items}
        shift = len(items) // len(kinds)
        if len(kinds) < 2 or any(
            sum(q == k for q, _, _ in items) != shift for k in kinds
        ):
            raise ValueError("Unbalanced family control")
        for (k, _, g), (v, _, other) in zip(
            ordered, ordered[shift:] + ordered[:shift], strict=True
        ):
            if k == v:
                raise ValueError("Family unchanged")
            result[g] = other
    if sorted(result.values()) != list(range(len(groups))):
        raise ValueError("Not a permutation")
    return result


def vectors(name, m, groups):
    start = p.offset(name)
    stride = tr.c.trace.stride(tr.c.W)
    with p.trace(m).open("rb") as handle:
        for ids in groups:
            rows = []
            for i in ids:
                handle.seek((start + i) * stride + p.SITE * p.VEC.size)
                rows.append(p.VEC.unpack(handle.read(p.VEC.size)))
            yield rows


def interaction(rows):
    return tuple(
        (v0 - v1 - v2 + v3) * 0.25 for v0, v1, v2, v3 in zip(*rows, strict=True)
    )


def difference(x, y):
    return interaction(
        [
            tuple(v - u for u, v in zip(left, right, strict=True))
            for left, right in zip(x, y, strict=True)
        ]
    )


def training_average(m):
    qs = tr.questions("train")
    groups = p.groups(qs)
    by = defaultdict(list)
    for ids, x, y in zip(
        groups,
        vectors("train", m, groups),
        vectors("train", p.BASE, groups),
        strict=True,
    ):
        by[qs[ids[0]].code].append(difference(x, y))
    return {
        code: tuple(math.fsum(row) / len(items) for row in zip(*items, strict=True))
        for code, items in by.items()
    }


def variants(x, y, foreign, average):
    delta = difference(x, y)
    own = interaction(x)
    scale = math.hypot(*interaction(y)) / math.hypot(*own)
    for row, sign in zip(x, p.a.H[3], strict=True):
        yield [
            row,
            *[
                tuple(
                    u + sign * weight * v for u, v in zip(row, direction, strict=True)
                )
                for weight, direction in [
                    (1, delta),
                    (1, foreign),
                    (1, average),
                    (1, own),
                    (-1, own),
                    (scale - 1, own),
                ]
            ],
        ]


def prepare(file, m, name):
    qs = tr.questions(name)
    groups = p.groups(qs)
    other = unrelated(qs, groups)
    constants = training_average(m)
    corrections = [
        difference(x, y)
        for x, y in zip(
            vectors(name, m, groups), vectors(name, p.BASE, groups), strict=True
        )
    ]
    recorded = [None] * p.N
    for g, (ids, x, y) in enumerate(
        zip(
            groups, vectors(name, m, groups), vectors(name, p.BASE, groups), strict=True
        )
    ):
        edits = variants(x, y, corrections[other[g]], constants[qs[ids[0]].code])
        for i, vecs in zip(ids, edits, strict=True):
            recorded[i] = b"".join(p.VEC.pack(*v) for v in vecs)
    for i in (*range(p.N), *p.REPEATS):
        file.write(recorded[i])
    file.flush()
    return checksum(Path(file.name))


replay = tr.j.d.previous.isolate(p)
replay.SCRIPT = SCRIPT
replay.marker = marker
replay.prepare = prepare
replay.config = config
original_check = replay.checked


def checked(m, name, path=None):
    data = original_check(m, name, path)
    old = p.checked(m, name)
    if any(x[2] != y[5] for x, y in zip(data, old, strict=True)):
        raise ValueError("Failed replication of actual vector intervention")
    return data


replay.checked = checked


def jobs():
    from campaign import Work

    deps = [p.marker(TARGET, k) for k in p.PANELS]
    for name in p.PANELS:
        dest = marker(TARGET, name)
        yield Work(
            "factor-donor-" + name,
            dest,
            (*tr.j.c.d.job().command[:-2], SCRIPT.name, name),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        replay.run(TARGET, sys.argv[1])
