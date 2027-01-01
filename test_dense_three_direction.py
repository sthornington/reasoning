import unittest

import numpy as np

import dense_three_direction_report as r

s = r.study


class DirectionTest(unittest.TestCase):
    def test_single_row_and_negative_control(self):
        f = s.f
        parent = b"a" * (f.LENGTH + 8 + 9 * 4 * f.source.W)
        w = np.linspace(-1, 1, 8448, dtype="<f4")
        edits = s.install(parent, w.tobytes())
        for arm, sign in ((s.FIT, 1), (s.NEG, -1)):
            target = edits[arm]
            self.assertEqual(len(parent), len(target))
            self.assertEqual(target[: s.ROW.start], parent[: s.ROW.start])
            self.assertEqual(target[s.ROW.stop :], parent[s.ROW.stop :])
            np.testing.assert_array_equal(
                np.frombuffer(target[s.ROW], dtype="<f4"), sign * w
            )
        w[1] = np.nan
        with self.assertRaises(ValueError):
            s.install(parent, w.tobytes())

    def test_held_labels_and_activations_excluded(self):
        rng = np.random.default_rng(2849)
        x = rng.standard_normal((768, 12))
        y = rng.choice([-1, 1], size=768)
        before = s.learn(x, y)
        x[384:] *= 5
        y[384:] *= -1
        np.testing.assert_array_equal(before, s.learn(x, y))

    def test_decision_factorization_and_ties(self):
        g = ("read", "YES", "123", 7.3)
        yes, card, mag = r.previous.prior.labels(g)
        no = s.diag.NO
        seq = [1, 17, *card, 1032, 1055, 1046, 1048, 1032, *mag]
        t = [[3, 3, 3, yes, yes, no, 2, 2, 4, 6, 10, yes, 0.9, 1.0]]
        item = ((yes, 1032, *card, 1032, *mag, 2), "YES 123 7.3")
        scores = r.measure({"above": True}, g, seq, item, t)
        for k in (
            "ref",
            "value",
            "located",
            "rule",
            "non_tie",
            "observed",
            "aligned",
            "all",
        ):
            self.assertEqual(scores[k], 1)
        t[0][9] = 10
        tied = r.measure({"above": True, "threshold": 7.3}, g, seq, item, t)
        self.assertEqual(
            (tied["same"], tied["equal"], tied["non_tie"], tied["aligned"]),
            (1, 1, 0, 0),
        )

    def test_arm_dependencies(self):
        self.assertEqual(len(set(r.milestones())), 12)
        for c in s.f.cap.CUTS:
            jobs = list(s.jobs(c))
            self.assertIn(s.layout.marker(c), jobs[0].requires)
            self.assertIn(s.assisted(c), jobs[2].requires)
            self.assertIn(s.layout.sessions.engine.marker(c), jobs[2].requires)
            self.assertEqual(s.sessions.engine.marker(c), jobs[5].marker)
            self.assertEqual(s.head(c, s.RESET), s.head(c, s.BASE))
