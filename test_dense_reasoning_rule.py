import unittest

import numpy as np

import dense_reasoning_rule as r


class RuleTransfer(unittest.TestCase):
    def test_action_relabeling(self):
        for layout in r.g.LAYOUTS:
            for x in r.g.cases(r.g.PLAIN, r.b.FORMS[0]):
                text = r.t.transform(x.user, layout)
                self.assertEqual(text, r.g.permute(x, layout).user)
        with self.assertRaises(ValueError):
            r.t.transform("unknown", r.g.PLAIN)

    def test_conditional_contrast_and_bias(self):
        sign = np.repeat([1, -1, 1, -1], 24)
        feature = np.repeat(sign, 2) * np.tile([1, -1], 96)
        noise = np.random.default_rng(17).normal(size=192)
        z = np.stack([np.ones(192), feature, noise], axis=1)
        v = np.ones(192)
        axis = np.array([1.0, 0])
        updates = r.corrections(z, v, sign, z, axis)
        gaps = {k: r.metrics(v + z @ u[0], sign) for k, u in updates.items()}
        self.assertEqual([x[3] for x in gaps[r.FIT]], [24] * 4)
        self.assertEqual([x[3] for x in gaps[r.BIAS]], [0] * 4)
        self.assertLess(sum(x[3] for x in gaps[r.CONTROL]), 48)
        self.assertAlmostEqual(
            np.linalg.norm(updates[r.CONTROL] - updates[r.BIAS]),
            np.linalg.norm(updates[r.FIT] - updates[r.BIAS]),
        )
        # With no nuisance feature the balanced sham cancels exactly.
        with self.assertRaisesRegex(ValueError, "Empty comparison"):
            r.corrections(z[:, :2], v, sign, z[:, :2], axis)
        with self.assertRaises(ValueError):
            r.corrections(z, v, sign * 0, z, axis)
        with self.assertRaises(ValueError):
            r.split(z[:-1])

    def test_assigned_jobs(self):
        games = r.gameplay()
        self.assertIs(games.m.r, r.m.r)
        self.assertIs(games.m.runtime(), r.runtime())
        self.assertNotEqual(games.ROOT, r.g.ROOT)
        self.assertNotEqual(r.runtime().ROOT, r.m.runtime().ROOT)
        self.assertEqual(games.ARMS, r.ARMS)
        work = [*r.t.jobs(), *r.jobs()]
        self.assertEqual(len(work), 12)
        sequence = {item.marker: i for i, item in enumerate(work)}
        self.assertEqual(len(sequence), len(work))
        for i, item in enumerate(work):
            self.assertTrue(
                all(sequence[k] < i for k in item.requires if k in sequence)
            )

    def test_new_rooms(self):
        import dense_reasoning_rule_fresh as s

        unit = s.game()
        self.assertFalse(set(s.PALETTE) & set(s.PALETTE.values()))
        self.assertEqual(len(set(s.PALETTE.values())), 8)
        seen = set()
        for layout, form in unit.parts():
            cases = unit.cases(layout, form)
            self.assertEqual(len(cases), 48)
            for c in cases:
                key = c.observation.split()[-1].rstrip(".")
                self.assertIn(key, s.PALETTE.values())
                self.assertEqual(dict(unit.RULE.findall(c.user))[key], c.target)
                seen.add(key)
        self.assertEqual(seen, set(s.PALETTE.values()))
        self.assertEqual(len(list(s.jobs())), 6)
