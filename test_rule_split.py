"""The projected updates must depend on the operator, not its factor coordinates."""

import unittest

import torch

import campaign
import rule_split as m

r = m.r


class Split(unittest.TestCase):
    def test_interaction_cancels_additive_changes(self):
        rng = torch.Generator().manual_seed(541)
        offset, clue, rule, cross = torch.randn(4, 3, 15, generator=rng).double()
        values = torch.stack(
            [
                offset + p * clue + q * rule + p * q * cross
                for p in [1, -1]
                for q in [1, -1]
            ],
            dim=1,
        ).reshape(12, 15)
        got = m.interaction(values, [2, 1])
        torch.testing.assert_close(got[:2] * 2**0.5, cross[:2])
        torch.testing.assert_close(got[2], cross[2])
        self.assertRaises(ValueError, m.interaction, values[:-1], [2, 1])

    def test_reconstruct_and_change_of_basis(self):
        gen = torch.Generator().manual_seed(20261228)

        def rand(*args):
            return torch.randn(*args, dtype=torch.float64, generator=gen)

        a, b, x = rand(8, 23), rand(16, 8), rand(56, 23)
        change = rand(8, 8) + 5 * torch.eye(8)
        first, rec = m.split((a, b), x, [8, 6])
        second, _ = m.split((change @ a, b @ change.inverse()), x, [8, 6])
        dense = {}
        for k in r.REDUCED:
            u, v = first[k]
            self.assertEqual((u.shape, v.shape), ((4, 23), (16, 4)))
            dense[k] = v.double() @ u.double()
            other = second[k][1].double() @ second[k][0].double()
            torch.testing.assert_close(dense[k], other)
        err = ((dense[m.KEEP] + dense[m.REST]) - b @ a).norm() / (b @ a).norm()
        self.assertAlmostEqual(float(err), rec["error"], places=10)
        self.assertLess(err, 0.002)
        energy = rec["energy"]
        self.assertGreater(energy[m.KEEP][0], energy[m.SVD][0])
        self.assertGreater(energy[m.SVD][1], energy[m.KEEP][1])
        self.assertRaises(ValueError, m.split, (a, b), x * 0, [8, 6])
        self.assertRaises(ValueError, m.split, (a, b * 0), x, [8, 6])

    def test_teaching_groups_exclude_incomplete_or_held_out_pairs(self):
        def examples(split):
            rows = [(q.uid, q.prompt, q.answer) for q in r.panels()[split][:16]]
            return [rows[i : i + 2] for i in range(0, len(rows), 2)]

        train = examples("train")
        selected, counts = m.families(train[1:][::-1])
        self.assertEqual(counts, [1, 2])
        self.assertEqual(selected[:2], train[4:6])
        self.assertRaises(ValueError, m.families, train + examples("eval")[:1])
        self.assertRaises(ValueError, m.families, train + train[:1])
        self.assertRaises(ValueError, m.families, train[:2])

    def test_freeze_before_scoring(self):
        tasks = list(campaign.plan())
        test = m.job()
        self.assertIn(r.marker("teacher", "train"), test.requires)
        self.assertNotIn(r.marker("teacher"), test.requires)
        self.assertIn(m.f.marker(m.PARENT), test.requires)
        for k in r.REDUCED:
            self.assertRaises(ValueError, m.f.configuration, k)
            self.assertEqual(test.marker, m.f.marker(k))
            ordered = [t for t in tasks if t.key.endswith("-" + k)]
            self.assertEqual(len(ordered), 9)
            rotation = next(t for t in ordered if t.key == "rule-rename-" + k)
            self.assertIn(ordered[0].marker, rotation.requires)
            self.assertLess(tasks.index(test), tasks.index(ordered[0]))
            self.assertIn(test.marker, r.trial(k).requires)
            self.assertIn(test.marker, ordered[0].requires)
