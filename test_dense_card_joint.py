"""Paired physical versus simulated repair checks without GPU inference."""

import unittest

import dense_card_joint_report as r
from test_dense_source_swap import make_cases

j, u, d = r.j, r.u, r.d


class Joint(unittest.TestCase):
    def setUp(self):
        self.base = [4, 5, 8, 17, 21, 22]
        self.pairs = dict(
            zip(u.ARMS, ([0, 25], [0, 7], [10, 12], [3, 12]), strict=True)
        )
        self.kept = {k: sorted(self.base + v) for k, v in self.pairs.items()}
        self.masks, self.selected, self.sweep = j.layout(self.base, self.kept)
        self.inputs = make_cases()
        self.rows = [[105, [3.0] * 4] for _ in self.inputs]

    def test_paired_masks(self):
        self.assertEqual(self.pairs, self.selected)
        self.assertEqual(len(set(self.sweep)), 12)
        self.assertEqual(self.sweep[:2], self.sweep[-2:][::-1])
        for name in u.ARMS:
            self.assertEqual(self.masks[name].bit_count(), 18)
            self.assertEqual(self.masks[name] & self.masks[u.C], self.masks[name])
        self.kept[u.LOW] = [0, 3, 4, 7, 8, 17, 21, 22]
        with self.assertRaises(ValueError):
            j.layout(self.base, self.kept)

    def test_repeated_individuals(self):
        doc = {
            "physical": {name: self.rows for name in j.ORDER},
            "gated": {str(k): self.rows for k in self.sweep},
        }
        prior = [{k: self.rows[: d.N] for k in d.sweep(self.base)} for _ in range(2)]
        vals = j.validate(doc, self.inputs, self.base, self.kept, prior)
        self.assertEqual(vals[0], self.pairs)
        bad = self.masks[u.C] ^ (1 << 7)
        prior[1][bad] = [[121, [3.0] * 4]] * d.N
        with self.assertRaises(ValueError):
            j.validate(doc, self.inputs, self.base, self.kept, prior)
        del doc["physical"][u.DAMAGE]
        with self.assertRaises(ValueError):
            j.validate(doc, self.inputs, self.base, self.kept, prior)

    def test_nonadditive(self):
        data = {arm: self.rows[: d.N] for arm in j.ORDER}
        effects = {k: [[1.0, 0.0, 0.0]] * 12 for k in range(26)}
        lines = r.compare(self.inputs[: d.N], self.pairs, data, data, effects)
        self.assertTrue(any("| +2.0000 | +0.0000 | -2.0000 |" in z for z in lines))
        for section in "\n".join(lines).split("\n\n"):
            if section.startswith("|"):
                self.assertEqual(
                    len({line.count("|") for line in section.splitlines()}), 1
                )
