"""Named deduction probes with interchangeable two-clue prefixes.

Generate privately from a registration seed. No model files or previous panels
are needed. A group is identified by (split, group). The endings split reuses
the first eight fit groups' names, instructions and two-clue prefixes.
"""

import itertools
import random
from collections import Counter, defaultdict
from functools import cache
from typing import NamedTuple

from cognition import DIRECT
from logic_groups import ORDERS, counts, rename, signature

NAMES = (
    "Ava",
    "Ben",
    "Cleo",
    "Dan",
    "Elio",
    "Fran",
    "Gus",
    "Hana",
    "Izzy",
    "Jules",
    "Kai",
    "Lou",
)
SPLITS = {"fit": 96, "endings": 48, "structures": 48, "negation": 32}
SUBSETS = tuple(g for n in (1, 2) for g in itertools.combinations(range(4), n))
CLAUSES = tuple(itertools.product(SUBSETS, (False, True)))


class Case(NamedTuple):
    uid: str
    system: str
    prompt: str
    split: str
    answer: str
    group: str
    prefix: str
    suffix: str
    boundary: int  # prompt[:boundary] includes the period after clue two.


class Panel(NamedTuple):
    prefixes: tuple
    endings: tuple
    signatures: frozenset


def distinct(clues):
    return len({g for g, _ in clues}) == len(clues)


def winner(clues):
    values = counts(clues)
    return values.index(1) if values.count(1) == 1 else None


def shape(clues):
    return sorted((len(g), neg) for g, neg in clues)


def triple_key(prefixes):
    # Ignore which prefix was called A, B or C as well as the order of
    # statements within each. The same renaming must apply to all three.
    return min(tuple(sorted(rename(t, p) for t in prefixes)) for p in ORDERS)


def triples():
    by_count = defaultdict(list)
    for pair in itertools.permutations(CLAUSES, 2):
        if distinct(pair):
            by_count[counts(pair)].append(pair)
    seen = set()
    for equivalent in by_count.values():
        for a, c in itertools.permutations(equivalent, 2):
            if not distinct(a + c) or shape(a) != shape(c):
                continue
            for clause in CLAUSES:
                b = (a[0], clause)
                if not distinct(b) or shape(a) != shape(b):
                    continue
                if len(set(a[1][0]) ^ set(clause[0])) != 2:
                    continue
                key = triple_key((a, b, c))
                if key not in seen:
                    seen.add(key)
                    yield a, b, c


@cache
def question_key(clues):
    return signature(clues)


def choices(prefixes):
    flips, stable = [], []
    for ending in itertools.combinations(CLAUSES, 2):
        if not all(distinct(p + ending) for p in prefixes):
            continue
        a, b, c = (winner(p + ending) for p in prefixes)
        if a is None or b is None or a != c:
            continue
        (flips if a != b else stable).append((ending, {a, b}))
    for (x, flip_names), (y, stable_names) in itertools.product(flips, stable):
        # An opposite-ending donor's own answer must always be wrong for
        # the hybrid question. This also applies to stable recipients.
        if flip_names & stable_names:
            continue
        keys = frozenset(
            question_key(tuple(sorted(p + e))) for p in prefixes for e in (x, y)
        )
        yield Panel(prefixes, (x, y), keys)


@cache
def catalogue():
    # Only abstract, anonymous designs are cached, never prompts or seeds.
    return tuple(group for t in triples() if (group := tuple(choices(t))))


@cache
def negations():
    """Distinct single-negation pairs modulo names and clue order."""
    pairs = {}
    for a in itertools.combinations(CLAUSES, 4):
        if not distinct(a) or winner(a) is None:
            continue
        for pos in range(4):
            b = tuple((g, neg ^ (i == pos)) for i, (g, neg) in enumerate(a))
            if winner(b) is None:
                continue
            keys = frozenset(question_key(tuple(sorted(x))) for x in (a, b))
            pairs.setdefault(keys, (a, b))
    return pairs


def allocate(rng):
    """Allocate disjoint complete questions in addition to distinct triples."""
    pool = catalogue()
    paired = {}
    for j, group in enumerate(pool):
        pairs = [
            (x, y)
            for x, y in itertools.permutations(group, 2)
            if x.signatures.isdisjoint(y.signatures)
        ]
        if pairs:
            # In this catalogue the two flip answers are fixed once the
            # prefix triple is known. Change the stable answer where possible.
            stable = {p: winner(p.prefixes[0] + p.endings[1]) for p in group}
            changed = [(x, y) for x, y in pairs if stable[x] != stable[y]]
            paired[j] = changed or pairs
    eligible = list(paired)
    # Favor reuse within a split and avoid consuming structures common to
    # many potential negation pairs. Never reuse an item across splits.
    frequency = Counter(k for pair in negations() for k in pair)

    def cost(x, used):
        return sum(frequency[k] for k in x.signatures - used) + rng.random()

    for _ in range(4096):
        fit, endings, structures = [], [], []
        used, training, held, tests = set(), set(), set(), set()
        for j in rng.sample(eligible, len(eligible)):
            options = [
                (x, y)
                for x, y in paired[j]
                if x.signatures.isdisjoint(held) and y.signatures.isdisjoint(training)
            ]
            if not options:
                continue
            x, y = min(
                options,
                key=lambda pair: (
                    len(pair[0].signatures - training)
                    + len(pair[1].signatures - held)
                    + rng.random()
                ),
            )
            fit.append(x)
            endings.append(y)
            training.update(x.signatures)
            held.update(y.signatures)
            used.add(j)
            if len(fit) == 8:
                break
        if len(fit) < 8:
            continue
        remaining = [j for j in range(len(pool)) if j not in used]
        rng.shuffle(remaining)
        for j in remaining:
            options = [x for x in pool[j] if x.signatures.isdisjoint(training | held)]
            if options:
                x = min(options, key=lambda item: cost(item, tests))
                structures.append(x)
                tests.update(x.signatures)
                used.add(j)
            if len(structures) == 8:
                break
        if len(structures) < 8:
            continue
        for j in remaining:
            if j in used:
                continue
            options = [x for x in pool[j] if x.signatures.isdisjoint(tests | held)]
            if options:
                x = min(options, key=lambda item: cost(item, training))
                fit.append(x)
                training.update(x.signatures)
            if len(fit) == 16:
                used_keys = training | held | tests
                pairs = [v for k, v in negations().items() if k.isdisjoint(used_keys)]
                if len(pairs) >= 16:
                    return fit, endings, structures, rng.sample(pairs, 16)
                break
    raise ValueError("Cannot separate complete question structures")


def render(split, group, prefix, suffix, clues, names, order):
    people = ", ".join(names[i] for i in order)
    text = f"One of {people} holds a key. Exactly one of these four statements is true."
    for j, (subset, neg) in enumerate(clues):
        words = ", ".join(names[i] for i in subset)
        text += f" The holder is {'not ' if neg else ''}one of [{words}]."
        if j == 1:
            boundary = len(text)
    text += " Who holds it? Give only the name."
    answer = names[winner(clues)]
    uid = f"{split}-{group}-{suffix}-{prefix}"
    return Case(uid, DIRECT, text, split, answer, group, prefix, suffix, boundary)


def ordered_prefixes(rng, prefixes):
    # Align both clauses of C to A's pattern. In A and B, preserve the
    # position of the unchanged word even when the changed clue has two names.
    a, b, c = prefixes
    old, neg = a[1]
    new = b[1][0]
    replacement = next(iter(set(new) - set(old)))
    b = (b[0], (tuple(i if i in new else replacement for i in old), neg))
    if shape(c[:1]) != shape(a[:1]):
        c = c[::-1]
    if rng.randrange(2):
        a, b, c = a[::-1], b[::-1], c[::-1]
    return a, b, c


def generate(seed: int) -> tuple[Case, ...]:
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative registration seed")
    rng = random.Random(seed)
    fit, endings, structures, pairs = allocate(rng)
    rows = {k: [] for k in SPLITS}
    names = rng.sample(list(itertools.combinations(NAMES, 4)), 40)
    for j, panel in enumerate(fit + structures):
        group = f"g{j:02d}"
        people = rng.sample(names[j], 4)
        order = rng.choice(ORDERS)
        prefixes = ordered_prefixes(rng, panel.prefixes)
        views = [("fit" if j < 16 else "structures", panel)]
        if j < 8:
            views.append(("endings", endings[j]))
        for split, view in views:
            for suffix, end in zip(("flip", "stable"), view.endings, strict=True):
                if rng.randrange(2):
                    end = end[::-1]
                for p, start in zip("ABC", prefixes, strict=True):
                    rows[split].append(
                        render(split, group, p, suffix, start + end, people, order)
                    )
    for j, pair in enumerate(pairs):
        order = rng.choice(ORDERS)
        people = rng.sample(names[24 + j], 4)
        positions = rng.choice(ORDERS)
        if rng.randrange(2):
            pair = pair[::-1]
        for p, clues in zip("AB", pair, strict=True):
            clues = tuple(clues[i] for i in positions)
            rows["negation"].append(
                render("negation", f"n{j:02d}", p, "flip", clues, people, order)
            )
    result = tuple(q for group in rows.values() for q in group)
    if {k: len(v) for k, v in rows.items()} != SPLITS or any(
        len({getattr(q, attr) for q in result}) != len(result)
        for attr in ("uid", "prompt")
    ):
        raise ValueError("Missing or duplicate questions")
    return result
