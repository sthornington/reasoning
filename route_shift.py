"""Change which stop a teacher answer describes without changing the answer."""

import itertools
import random
import re
from collections import Counter
from functools import lru_cache

from relay_study import DIRECT, panel
from skills_probe import digest

ARMS = {"shift": "Even and odd stops", "permuted": "Even stops, relabeled"}
SALT = 2731314
FIT = "depth_fit"


def transform(prefix, group):
    """Rename all non-target stages. Construct a matched suffix after the last stage."""
    maps = [
        dict(re.findall(r"([A-Z]) -> ([A-Z])", line)) for line in prefix.splitlines()
    ]
    if (
        len(maps) != 6
        or any(len(t) != 3 or len(set(t.values())) != 3 for t in maps)
        or any(set(t.values()) != set(n) for t, n in itertools.pairwise(maps))
    ):
        raise ValueError("Not a chain of bijections")
    stages = [sorted(maps[0]), *(sorted(t.values()) for t in maps)]
    if len(set().union(*stages)) != 21:
        raise ValueError("Overlapping letters")
    rng = random.Random(SALT + group)
    movable = [a for k in (0, 1, 3, 5) for a in stages[k]]
    rename = dict(zip(movable, rng.sample(movable, len(movable)), strict=True))

    def ren(a):
        return rename.get(a, a)

    # Moving the first step to the back frees its input alphabet. Use a
    # separately sampled assignment there to avoid encoding the missing start.
    suffix = dict(zip(stages[6], rng.sample(stages[0], 3), strict=True))
    cards = []
    for table in [*maps, suffix]:
        cards.append(
            ", ".join(
                f"{ren(k)} -> {ren(table[k])}" for k in rng.sample(sorted(table), 3)
            )
        )
    return cards, {a: (ren(a), ren(maps[0][a])) for a in stages[0]}


@lru_cache(maxsize=2)
def rewrite(arm):
    if arm not in ARMS:
        raise ValueError("Unknown shift")
    offset = int(arm == "shift")
    seen = {}
    result = {}
    for q in panel(FIT):
        group, d, _ = map(int, q.uid.split("-")[-3:])
        if group not in seen:
            seen[group] = (q.prefix, *transform(q.prefix, group))
        prefix, cards, starts = seen[group]
        if prefix != q.prefix or d not in (2, 4, 6):
            raise ValueError("Unexpected training panel")
        initial = re.search(r"Start at ([A-Z])\.", q.prompt)[1]
        start = starts[initial][offset]
        steps = d - offset
        lines = "\n".join(
            f"Step {k}: {line}." for k, line in enumerate(cards[offset : offset + 6], 1)
        )
        unit = "step" if steps == 1 else "steps"
        prompt = f"{lines}\nStart at {start}. Follow the first {steps} {unit} in order. Give only the letter reached."
        result[q.prompt] = (prompt, steps)
    if len(result) != 288 or len({a for a, b in result.values()}) != len(result):
        raise ValueError("Lost teacher prompt alignment")
    return result


def paired(rows, arm):
    mapping = rewrite(arm)
    if (
        len(rows) != len(mapping)
        or {r["user"] for r in rows} != mapping.keys()
        or any(r["system"] != DIRECT for r in rows)
    ):
        raise ValueError("Need the complete training panel")
    return [dict(r, user=mapping[r["user"]][0]) for r in rows]


def description(rows, arm):
    extra = paired(rows, arm)
    counts = Counter(d for _, d in rewrite(arm).values())
    return {
        "salt": SALT,
        "variant": digest(extra),
        "counts": [counts[k] for k in range(1, 7)],
    }


def training(tok, rows, arm, spec, epochs):
    from transfer import encode

    if description(rows, arm) != spec or epochs != 3:
        raise ValueError("Changed training protocol")
    extra = paired(rows, arm)
    for row, changed in zip(rows, extra, strict=True):
        x, y = encode(tok, row)
        u, v = encode(tok, changed)
        if len(x) != len(u) or y != v:
            raise ValueError("Unmatched prompt budget or answer")
    return rows + extra + rows
