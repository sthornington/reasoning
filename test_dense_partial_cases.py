"""Check the public generation procedure from rendered questions only."""

import itertools
import re
import unittest
from collections import Counter, defaultdict

from cognition import DIRECT
from dense_partial_cases import generate


def decode(q):
    header, body = q.prompt.split(
        " holds a key. Exactly one of these four statements is true."
    )
    people = tuple(header.removeprefix("One of ").split(", "))
    if len(set(people)) != 4 or len(people) != 4:
        raise ValueError("Expected four candidates")
    matches = list(
        re.finditer(r" The holder is (not )?one of \[([A-Za-z, ]+)\]\.", body)
    )
    tail = " Who holds it? Give only the name."
    if len(matches) != 4 or "".join(m[0] for m in matches) + tail != body:
        raise ValueError("Unexpected clue format")
    if q.boundary != len(q.prompt) - len(body) + matches[1].end():
        raise ValueError("Wrong two-clue boundary")
    groups, truth = [], []
    for m in matches:
        names = tuple(m[2].split(", "))
        selected = frozenset(names)
        if not 1 <= len(selected) == len(names) <= 2 or not selected < set(people):
            raise ValueError("Invalid clause")
        groups.append((names, bool(m[1])))
        truth.append(set(people) - selected if m[1] else selected)
    if len({frozenset(names) for names, _ in groups}) != 4:
        raise ValueError("Repeated subset")
    # Independently enumerate all four hypothetical holders using sets of
    # names satisfying a clue. Do not rely on the generator's counts or IDs.
    winners = [name for name in people if sum(name in t for t in truth) == 1]
    if winners != [q.answer]:
        raise ValueError("Incorrect or ambiguous answer")
    partial = tuple(sum(name in t for t in truth[:2]) for name in people)
    return people, groups, partial


def canonical(people, sets):
    def encode(order):
        def clause(names, negative):
            return (16 if negative else 0) + sum(1 << order.index(n) for n in names)

        return tuple(sorted(tuple(sorted(clause(*c) for c in group)) for group in sets))

    return min(encode(order) for order in itertools.permutations(people))


class PartialCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = generate(77)
        cls.groups = defaultdict(list)
        cls.details = {}
        for q in cls.rows:
            cls.details[q.uid] = decode(q)
            cls.groups[q.split, q.group].append(q)

    def test_reproducible(self):
        self.assertTrue(generate(77) == self.rows)
        other = generate(78)
        self.assertTrue(
            {q.prompt for q in other}.isdisjoint(q.prompt for q in self.rows)
        )
        for seed in (None, True, -1, "default"):
            self.assertRaises(ValueError, generate, seed)
        self.assertEqual({q.system for q in self.rows}, {DIRECT})
        self.assertEqual(len({q.uid for q in self.rows}), 224)
        self.assertEqual(len({q.prompt for q in self.rows}), 224)
        self.assertEqual(
            Counter(q.split for q in self.rows),
            {"fit": 96, "endings": 48, "structures": 48, "negation": 32},
        )

    def test_triples(self):
        for (split, group), rows in self.groups.items():
            if split == "negation":
                continue
            self.assertEqual(
                [(q.suffix, q.prefix) for q in rows],
                list(itertools.product(("flip", "stable"), "ABC")),
            )
            self.assertEqual(len({self.details[q.uid][0] for q in rows}), 1)
            self.assertEqual(
                [q.prompt[: q.boundary] for q in rows[:3]],
                [q.prompt[: q.boundary] for q in rows[3:]],
            )
            for part in (rows[:3], rows[3:]):
                self.assertEqual(len({q.prompt[q.boundary :] for q in part}), 1)
            a, b, c = (self.details[q.uid] for q in rows[:3])
            self.assertEqual(a[2], c[2])
            self.assertNotEqual(a[2], b[2])
            self.assertNotEqual(a[1][:2], c[1][:2])
            self.assertEqual(
                len(
                    {
                        tuple((len(names), neg) for names, neg in d[1][:2])
                        for d in (a, b, c)
                    }
                ),
                1,
            )
            # Exactly one name changes in place, including in two-name lists.
            words = [q.prompt.split() for q in rows[:2]]
            self.assertEqual(sum(x != y for x, y in zip(*words, strict=True)), 1)
            self.assertEqual(rows[0].answer, rows[2].answer)
            self.assertEqual(len({q.answer for q in rows[:3]}), 2)
            self.assertEqual(len({q.answer for q in rows[3:]}), 1)
            self.assertTrue(
                {q.answer for q in rows[:3]}.isdisjoint(q.answer for q in rows[3:])
            )
            if split == "endings":
                fit = self.groups["fit", group]
                self.assertEqual(
                    [q.prompt[: q.boundary] for q in rows],
                    [q.prompt[: q.boundary] for q in fit],
                )

    def test_answer_overlap_on_new_endings(self):
        changed = 0
        for (split, group), rows in self.groups.items():
            if split != "endings":
                continue
            fit = self.groups["fit", group]
            self.assertEqual([q.answer for q in fit[:3]], [q.answer for q in rows[:3]])
            changed += rows[-1].answer != fit[-1].answer
        # Six of the eleven eligible prefix classes allow the stable winner
        # to change, so a draw of eight has at least three such groups.
        self.assertGreaterEqual(changed, 3)

    def test_negation(self):
        for (split, _), rows in self.groups.items():
            if split != "negation":
                continue
            a, b = rows
            self.assertEqual(
                (a.prefix, b.prefix, a.suffix, b.suffix), ("A", "B", "flip", "flip")
            )
            self.assertNotEqual(a.answer, b.answer)
            left, right = (self.details[q.uid] for q in rows)
            self.assertEqual(left[0], right[0])
            self.assertEqual([g for g, _ in left[1]], [g for g, _ in right[1]])
            self.assertEqual(sum(x != y for x, y in zip(left[1], right[1])), 1)

    def test_no_structure_leakage(self):
        full, prefixes, negations = defaultdict(set), set(), set()
        for (split, _), rows in self.groups.items():
            data = [self.details[q.uid] for q in rows]
            keys = frozenset(canonical(names, [clues]) for names, clues, _ in data)
            full[split].update(keys)
            if split == "negation":
                negations.add(keys)
            if split in ("fit", "structures"):
                prefixes.add(canonical(data[0][0], [t[1][:2] for t in data[:3]]))
        self.assertEqual(len(prefixes), 24)
        self.assertEqual(len(negations), 16)
        for a, b in itertools.combinations(full.values(), 2):
            self.assertTrue(a.isdisjoint(b))


if __name__ == "__main__":
    unittest.main()
