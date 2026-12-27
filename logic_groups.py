"""Matched flips with stable controls and a structural holdout for deduction."""

import itertools
import random
from collections import Counter, defaultdict
from functools import cache, lru_cache
from string import ascii_uppercase
from typing import NamedTuple

from cognition import DIRECT, OUT
from skills_probe import digest

BASE = OUT / "decision-logic"
COUNTS = tuple(itertools.permutations((1, 2, 3), 2))
SPLITS = {"fit": 8, "map": 2, "rep": 3, "test": 4}
SEED = 1582901
ORDERS = tuple(itertools.permutations(range(4)))
RENAMES = tuple(p for p in ORDERS if set(p[:2]) == {0, 1})


class Question(NamedTuple):
    uid: str
    prompt: str
    choices: tuple
    gold: str
    counts: tuple
    need: int


def counts(signs):
    return tuple(sum((i in group) != neg for group, neg in signs) for i in range(4))


def rename(signs, permutation):
    return tuple(
        sorted(
            (tuple(sorted(permutation[j] for j in side)), neg) for side, neg in signs
        )
    )


def change(rule, side):
    fixed, extra, neg = rule
    return fixed + (((side, *extra), neg),)


def signature(signs):
    # Independent of the order of the signs, the candidate letters or their order.
    return min(rename(signs, p) for p in ORDERS)


@lru_cache(maxsize=1)
def designs():
    groups = [g for k in [1, 2] for g in itertools.combinations(range(4), k)]
    rules = defaultdict(set)
    for fixed in itertools.combinations(groups, 3):
        for extra in ((), (2,), (3,)):
            if {(0, *extra), (1, *extra)} & set(fixed):
                continue
            for flags in itertools.product((False, True), repeat=4):
                source = (tuple(zip(fixed, flags[:3], strict=True)), extra, flags[3])
                left, right = [counts(change(source, i)) for i in (0, 1)]
                unique = {
                    k: (left.index(k), right.index(k))
                    for k in (1, 2, 3)
                    if left.count(k) == right.count(k) == 1
                }
                for flip, stable in COUNTS:
                    if (
                        flip in unique
                        and stable in unique
                        and set(unique[flip]) == {0, 1}
                        and unique[stable][0] == unique[stable][1]
                        and unique[stable][0] >= 2
                    ):
                        rule = min(
                            (rename(source[0], p), tuple(p[j] for j in extra), flags[3])
                            for p in RENAMES
                        )
                        rules[rule].add((flip, stable))
    # A single question can belong to multiple possible interventions. Keep the
    # entire connected component on one side of every split.
    graph = defaultdict(set)
    pairs = {}
    for rule in rules:
        a, b = [signature(change(rule, i)) for i in (0, 1)]
        graph[a].add(b)
        graph[b].add(a)
        pairs[rule] = (a, b)
    components = {}
    for root in sorted(graph):
        if root in components:
            continue
        seen = {root}
        while seen:
            node = seen.pop()
            components[node] = root
            seen.update(graph[node] - components.keys())
    choices = defaultdict(lambda: defaultdict(list))
    for rule in sorted(rules):
        for pair in sorted(rules[rule]):
            choices[pair][components[pairs[rule][0]]].append(rule)
    rng = random.Random(SEED)
    used = set()
    result = {k: {} for k in SPLITS}
    for pair in sorted(COUNTS, key=lambda c: len(choices[c])):
        available = sorted(choices[pair].keys() - used)
        chosen = rng.sample(available, len(SPLITS))
        for key, cluster in zip(SPLITS, chosen, strict=True):
            used.add(cluster)
            result[key][pair] = tuple(choices[pair][cluster])
    if len(used) != len(COUNTS) * len(SPLITS):
        raise ValueError("Reused clue structure")
    return result


def quartet(split, group, rule, needs, rng):
    alphabet = ascii_uppercase[6 * list(SPLITS).index(split) :][:6]
    labels = rng.sample(alphabet, 4)
    options = tuple(rng.sample(labels, 4))
    signs = rng.sample(range(4), 4)
    reverse = [rng.choice((True, False)) for _ in signs]
    sides = rng.sample((0, 1), 2)
    for condition, need in enumerate(needs):
        for i, side in enumerate(sides):
            parts = change(rule, side)
            values = counts(parts)
            answer = labels[values.index(need)]
            clues = []
            for j in signs:
                names, neg = parts[j]
                words = [labels[k] for k in names]
                if reverse[j]:
                    words.reverse()
                clues.append(
                    f"The holder is {'not ' if neg else ''}one of [{', '.join(words)}]."
                )
            prompt = (
                f"One of {', '.join(options)} holds a key. The number of true statements must be {need}. "
                + " ".join(clues)
                + " Who holds it? Give only the letter."
            )
            yield Question(
                f"{split}-{group}-{condition}-{i}",
                prompt,
                options,
                answer,
                tuple(values[labels.index(k)] for k in options),
                need,
            )


@cache
def panel(split):
    rng = random.Random(SEED + 100 + list(SPLITS).index(split))
    plan = list(COUNTS) * SPLITS[split]
    rng.shuffle(plan)
    rows = []
    for i, needs in enumerate(plan):
        rule = rng.choice(designs()[split][needs])
        group = list(quartet(split, i, rule, needs, rng))
        a, b, c, d = group
        if (
            a.gold == b.gold
            or c.gold != d.gold
            or c.gold in {a.gold, b.gold}
            or any(
                sum(x != y for x, y in zip(u.prompt, v.prompt, strict=True)) != 1
                for u, v in ((a, b), (c, d), (a, c), (b, d))
            )
        ):
            raise ValueError("Unmatched intervention")
        rows.extend(group)
    if len({r.prompt for r in rows}) != len(rows) or Counter(
        r.need for r in rows
    ) != dict.fromkeys((1, 2, 3), len(rows) // 3):
        raise ValueError("Duplicated or unbalanced logic panel")
    return tuple(rows)


def identity(split):
    return digest((DIRECT, panel(split)))
