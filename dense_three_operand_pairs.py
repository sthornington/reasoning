"""Independent near-boundary pairs and two answer-preserving controls for each operand."""

import random
from functools import cache
from pathlib import Path

import dense_three_policy_tiles as tiles
from skills_probe import digest

SCRIPT = Path(__file__)
c, n, p, q = tiles.c, tiles.n, tiles.p, tiles.q
ROOT = tiles.ROOT / "operands"
ROLES = ("red", "blue", "removed", "minimum")
TRAIN, HELD, TRANSFER = ("balance", "repeat", "transfer")
OLD, OTHER = p.TEST
ALL = (TRAIN, HELD, TRANSFER, OLD, OTHER)
N = 16
LEARN = 32
SEED = 900573


def outcomes(v):
    x, y, u, t = v
    return q.answer(x + y - u >= t)


def make(rng, training):
    x, y = rng.sample(range(19, 59), 2)
    u = rng.randrange(14, 29)
    t = x + y - u
    if t < 17 or t > 90:
        return []
    a = [x, y, u, t]
    out = []
    for i in range(4):
        d = rng.randint(1, 4) if training else rng.randint(1, 3)
        for control in (0,) if training else (0, -1, 1):
            b = a.copy()
            j = (i + 1) % 4
            b[j] += control * (1 if j < 2 else -1) * (d + 2)
            # Quantities increase from first to second in every pair.
            for s in (-d, d):
                values = b.copy()
                values[i] += s
                out.append(tuple(values))
    return out


def wording(split, row):
    if split in (TRAIN, HELD):
        return tiles.template(p.FRESH, row)
    if split != TRANSFER:
        raise ValueError("Unknown arithmetic frame")
    x, y, u, t = row
    return (
        q.YESNO,
        f"The morning delivery contained {x} parcels and the afternoon delivery added {y}. We sent {u} of them onward. Do we have at least {t} parcels remaining?",
    )


def verify(rows, training):
    group = 8 if training else 24
    if len(rows) % group or not rows:
        raise ValueError("Broken arithmetic groups")
    for k in range(0, len(rows), group):
        for i in range(4):
            start = k + i * group // 4
            for j in range(group // 8):
                a, b = rows[start + j * 2 : start + j * 2 + 2]
                expected = (
                    (("NO", "YES") if i < 2 else ("YES", "NO"))
                    if j == 0
                    else (("NO", "NO") if j == 1 else ("YES", "YES"))
                )
                if (
                    (outcomes(a), outcomes(b)) != expected
                    or any(v < 1 for v in a + b)
                    or a[i] >= b[i]
                    or any(a[l] != b[l] for l in range(4) if i != l)
                ):
                    raise ValueError("Broken signed intervention")
                if (a[i], b[i]) != (rows[start][i], rows[start + 1][i]):
                    raise ValueError("Unmatched quantity")


@cache
def data():
    used = {
        tiles.quantities(r) for s in (p.TRAIN, *p.TEST) for r in tiles.math_items(s)
    }
    used.update(tiles.rows())
    panels = {}
    for i, s in enumerate((TRAIN, HELD, TRANSFER)):
        rng = random.Random(SEED + i)
        training = s == TRAIN
        rows = []
        for _ in range(5000):
            block = make(rng, training)
            if not block or len(set(block)) != len(block) or not used.isdisjoint(block):
                continue
            used.update(block)
            rows.extend(block)
            if len(rows) == (LEARN * 8 if training else N * 24):
                break
        else:
            raise ValueError("No distinct arithmetic panel")
        verify(rows, training)
        panels[s] = rows
    return panels


@cache
def requests(s):
    if s in p.TEST:
        return p.all_requests(p.panel(s))
    return [wording(s, v) for v in data()[s]]


@cache
def validate():
    groups = [requests(s) for s in ALL]
    if (
        list(map(len, groups)) != [256, 384, 384, 384, 384]
        or len({r for g in groups for r in g}) != 1792
    ):
        raise ValueError("Overlap between splits")
    return digest(groups)
