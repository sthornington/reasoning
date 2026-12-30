"""Locate differing verification tokens without exposing any private examples."""

from collections import Counter

import dense_scale_train as f

EVEN, DECISION, NEAR = ("even", "decision", "nearby")
EDITS = (DECISION, NEAR)
ORDER = ("command", "verdict", "logic", "riddle", "arithmetic", "ordering")


def pairs(kind):
    return f.r.pairs(kind) if kind in f.r.SLOTS else [(0, 1)]


def first(a, b):
    for index, (p, q) in enumerate(zip(a, b)):
        if p != q:
            return index
    if a != b:
        raise ValueError("Unequal length without a distinguishing token")
    return None


def events(kind, group):
    """Each record contains a pair and its first unequal continuation and answer positions."""
    result = []
    used = []
    for i, j in pairs(kind):
        (x, a), (y, b) = group[i], group[j]
        if x == y or any(z[-1:] != [2] or z.count(2) != 1 for z in (a, b)):
            raise ValueError("Unmatched pair")
        used.extend((i, j))
        delta = first(a, b)
        if kind == "tools":
            stable = i in (0, 1, 3)
            if (delta is None) != stable or (not stable and delta != 0):
                raise ValueError("Tool decision moved")
            result.append(("command" if stable else "verdict", i, j, 0, 0, 0))
            continue
        if delta is None:
            raise ValueError("Missing contrast")
        k, l = f.native.lessons.work.split(a)
        m, n = f.native.lessons.work.split(b)
        pos = first(l, n)
        if pos is None or max(delta - k - pos, delta - m - pos) > 0:
            raise ValueError("Missing answer change")
        name = ("logic" if i == 0 else "riddle") if kind == "puzzles" else kind
        result.append((name, i, j, delta, k + pos, m + pos))
    if sorted(used) != list(range(len(group))):
        raise ValueError("Incomplete pair coverage")
    return result


def choices(size, targets):
    """One identical sample budget and identical removed positions for both edits."""
    initial = set(f.sample_positions(size))
    targets = set(targets)
    if not targets or not all(0 <= x < size for x in targets):
        raise ValueError("Missing or out-of-bounds target")
    missing = sorted(targets - initial)
    eligible = initial - targets - {0, size - 1}
    alternatives = set(range(size)) - initial - targets
    fixed = initial.copy()
    neighbors = set()
    for t in missing:
        if not eligible or not alternatives:
            raise ValueError("Insufficient positions to match")
        remove = min(eligible, key=lambda x: (abs(x - t), x))
        near = min(alternatives, key=lambda x: (abs(x - t), x))
        eligible.remove(remove)
        fixed.remove(remove)
        alternatives.remove(near)
        neighbors.add(near)
    return {
        EVEN: sorted(initial),
        DECISION: sorted(fixed | targets),
        NEAR: sorted(fixed | neighbors),
    }


def plans(kind, group):
    slots = [None] * len(group)
    for _, i, j, delta, a, b in events(kind, group):
        for idx, pos in ((i, a), (j, b)):
            slots[idx] = choices(len(group[idx][1]), (delta, pos))
    return slots


def coverage(steps):
    counts = {name: Counter() for name in ORDER}
    for step in steps:
        for kind, group in step.items():
            slots = plans(kind, group)
            for name, i, j, delta, ai, aj in events(kind, group):
                stat = counts[name]
                stat["pairs"] += 1
                for method in (EVEN, DECISION, NEAR):
                    stat["first " + method] += int(
                        delta in slots[i][method] and delta in slots[j][method]
                    )
                    stat["answer " + method] += int(
                        ai in slots[i][method] and aj in slots[j][method]
                    )
                for idx in (i, j):
                    s = slots[idx]
                    even = set(s[EVEN])
                    stat["positions"] += len(even)
                    stat["moved"] += len(set(s[DECISION]) - even)
                    if len({len(x) for x in s.values()}) != 1 or even - set(
                        s[DECISION]
                    ) != even - set(s[NEAR]):
                        raise ValueError("Unmatched budget")
    for count in counts.values():
        for k in ("first ", "answer "):
            if (
                count[k + DECISION] != count["pairs"]
                or count[k + NEAR] != count[k + EVEN]
            ):
                raise ValueError("Mistargeted replacements")
    return counts
