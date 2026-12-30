import itertools
import unittest

import dense_family_report as a
import dense_resident_parts as d

v = a.t
f = v.f


class FamilyInterventions(unittest.TestCase):
    def test_crossed_cases(self):
        items = v.challenge()
        self.assertEqual(len(items), 256)
        self.assertEqual(len({q.prompt for q in items}), 256)
        answers = [q.yes for q in items]
        for order in (0, 1):
            self.assertEqual(a.count(order, items, answers), (64, 64, 64, 64, 16, None))
            self.assertEqual(
                a.count(order, items, [True] * 256), (32, 32, 0, 0, 0, None)
            )
            for i, j in a.pairs(order):
                self.assertNotEqual(answers[i], answers[j])
                self.assertEqual(
                    items[i].prompt.rsplit(". ", 1)[0],
                    items[j].prompt.rsplit(". ", 1)[0],
                )
        self.assertTrue(
            all(answers[i] == answers[i + 8] for i in range(256) if i % 16 < 8)
        )

    def test_zero_target_reproduces_direct_fit(self):
        import numpy as np

        rng = np.random.default_rng(520)
        x = rng.normal(size=(16, 35))
        guard = rng.normal(size=(4, 35))
        base, goal = rng.normal(size=(2, 16))
        names = list(f.DOMAINS) * 4
        a = f.separate(x, guard, base, goal, names)
        copy = goal.copy()
        copy[np.asarray(names) == "logic"] *= 2
        b = f.separate(x, guard, base, copy, names)
        for k in (f.r.ZERO, "logic"):
            np.testing.assert_array_equal(a[k], b[k])
        self.assertFalse(np.array_equal(a[f.r.EFFECT], b[f.r.EFFECT]))

    def test_known_contrasts(self):
        shift, main, joint = d.parts([8, 0, -2, 2])
        self.assertEqual(shift, [2] * 4)
        self.assertEqual(main, [3, 1, -1, -3])
        self.assertEqual(joint, [3, -3, -3, 3])
        items = [v.c.Item("x", "", x > 0) for x in d.JOINT]
        power, signed, rows = d.measure(items, [-1.0] * 4, [7, -1, -3, 1])
        self.assertAlmostEqual(sum(power), 100)
        self.assertAlmostEqual(signed, 3)
        self.assertEqual(rows[4], ("Joint only", 4, 2, 0, 1))
        with self.assertRaises(ValueError):
            d.measure(items[:3], [-1.0] * 3, [1.0] * 3)

    def test_required_control_loses_tie(self):
        values = {k: [0, 0, 0, 0, 1, 1] for k in (f.r.EFFECT, *f.DOMAINS)}
        values["logic"] = [0, 0, 0, 0, 2, 2]
        old = {f.r.EFFECT: 1, "logic": 2}
        self.assertTrue(a.confirms(old, [values, values]))
        values["evidence"][4] = 2
        self.assertFalse(a.confirms(old, [values, values]))

    def test_enrollment(self):
        jobs = list(v.jobs())
        self.assertEqual(len(jobs), 11)
        self.assertEqual(jobs[-1].marker, v.marker(v.TEACHER))
        self.assertEqual(jobs[-1].requires, (v.SEAL,))
        for left, right in itertools.pairwise(jobs[:-1]):
            self.assertIn(left.marker, right.requires)
