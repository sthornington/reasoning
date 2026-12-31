import unittest

import dense_recall_trial as trial

s, f = trial.s, trial.f


class ShortTrial(unittest.TestCase):
    def test_disjoint(self):
        rows = s.cases()[1]
        test = rows[s.N :]
        actions = [
            [
                "answer",
                f"{s.a.e.target(q, cat)} {q['card']} {cat[q['month']]['magnitude']}",
                7,
            ]
            for _, q, cat, _ in test
        ]
        self.assertEqual(
            trial.evaluate(test, actions)[0], [0, 96, 96, 96, 96, 48, 48, 24]
        )
        actions[0] = ["invalid", "", 2]
        self.assertEqual(
            trial.evaluate(test, actions)[0], [0, 95, 95, 95, 95, 47, 47, 23]
        )
        with self.assertRaises(ValueError):
            trial.evaluate(rows[: s.N], actions)
        with self.assertRaises(ValueError):
            trial.evaluate(test, actions[:-1])

    def test_rollback(self):
        jobs = list(trial.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 21)
        for w in f.j.WIDTHS:
            for mode in (trial.HELD, trial.TOOLS):
                target = trial.marker(w, f.RESET, mode)
                job = next(q for q in jobs if q.marker == target)
                for arm in f.arms(w):
                    self.assertIn(trial.marker(w, arm, mode), job.requires)
                if mode == trial.TOOLS:
                    self.assertIn(trial.marker(w, f.RESET), job.requires)
                    self.assertIn(trial.original(w), job.requires)

    def test_sealed(self):
        from unittest.mock import patch

        import numpy as np

        with patch.object(s, "N", 4), patch.object(f.tr, "HEAD", 10):
            rng = np.random.default_rng(98)
            x = rng.normal(size=(28, 11, 10))
            y = rng.normal(size=(28, 11, 12))
            first, stat, _ = f.fit(f.j.WIDE, x, y, None, None)
            y[12:24] *= 3
            again, other, _ = f.fit(f.j.WIDE, x, y, None, None)
            self.assertNotEqual(stat[f.OWN], other[f.OWN])
            for k in f.arms(f.j.WIDE):
                for a, b in zip(first[k], again[k], strict=True):
                    self.assertTrue(np.array_equal(a, b))
            self.assertTrue(np.all(first[f.ZERO][1] == 0))
