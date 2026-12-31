"""Verify matched interventions and signed effect contrasts on synthetic records."""

import unittest

import dense_card_layers_report as r

d = r.d


class CardEffects(unittest.TestCase):
    def setUp(self):
        self.base = sorted(group[0] for group in d.m.rank.buckets())
        self.masks = d.sweep(self.base)

    def test_interventions(self):
        self.assertEqual(len(self.masks), 50)
        self.assertEqual(self.masks[:2], self.masks[-2:][::-1])
        self.assertEqual(len(set(self.masks)), 48)
        self.assertEqual(self.masks[2:28], [1 << i for i in range(26)])
        for k in self.masks[28:-2]:
            self.assertEqual(k.bit_count(), 19)
            self.assertEqual(k & self.masks[1], k)

    def test_harm_and_repair(self):
        data = {
            k: [
                [sum(i + 1 for i in range(26) if not k & (1 << i)), 0, k.bit_count()]
                for _ in range(12)
            ]
            for k in self.masks
        }
        effects = d.effects(self.base, data)
        for j, rows in effects[d.REPAIR].items():
            self.assertEqual(rows[0], [j + 1, 0, -1])
            self.assertEqual(rows, effects[d.HARM][j])
        choices = d.choose(self.base, effects)
        expected = [[max(g), min(g)] for g in d.candidates(self.base)]
        self.assertEqual(choices, {name: expected for name in d.METRICS})
        gap = sum(a - b for a, b in expected) / 6
        self.assertEqual(
            r.contrast(expected, effects[d.REPAIR]), [[gap, 0.0, 0.0]] * 12
        )
        tables = [
            p
            for p in "\n".join(r.compare(choices, effects)).split("\n\n")
            if p.startswith("|")
        ]
        self.assertEqual(len(tables), 3)
        for table, width in zip(tables, (7, 7, 6), strict=True):
            self.assertTrue(
                all(line.count("|") == width for line in table.splitlines())
            )
        for line in r.split("check", self.base, data, effects):
            if line.startswith("|"):
                self.assertEqual(line.count("|"), 9)

    def test_equal_topic_weight(self):
        labels = d.cases.TOKENS
        xs = [([], labels[j]) for j in (0, 0, 0, 1, 0, 0, 0, 2)]
        values = [[y, [3.0, 3.0, 3.0, 3.0]] for _, y in xs]
        values[1][1][1] = 7.0
        values[3][1][1] = 1.0
        values[7][1][2] = 1.0
        self.assertEqual(d.scores(xs, values), [[3.0, -0.5, 2.0]])
        with self.assertRaises(ValueError):
            d.scores(xs[:-1], values)

    def test_dependencies(self):
        prompt, fit, check = d.jobs()
        self.assertIn(prompt.marker, fit.requires)
        self.assertEqual(check.requires, (fit.marker,))
        self.assertEqual(len(set(d.NAMES)), 24)
        self.assertFalse(set(d.NAMES) & set(d.cases.NAMES))
