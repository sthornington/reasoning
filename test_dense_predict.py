import itertools
import random
import unittest

import dense_predict_check as diagnostic
import dense_predict_trial as trial

fit, m, c = trial.fit, trial.fit.m, trial.c


class PredictionTest(unittest.TestCase):
    def test_no_domain_leakage_in_ridge(self):
        import numpy as np

        names = [d for d in c.c.DOMAINS for _ in range(4)]
        z = np.eye(len(names))
        targets = np.arange(1.0, 5.0).reshape(4, 1)
        np.testing.assert_allclose(m.errors(z, targets, names), 1)
        np.testing.assert_allclose(m.t.joint(m.expand(targets)), targets)
        names[4], names[1] = names[1], names[4]
        with self.assertRaises(ValueError):
            m.errors(z, targets, names)

    def test_protection_and_predictions_in_original_coordinates(self):
        import numpy as np

        rng = np.random.default_rng(211)
        x, g = rng.normal(size=(28, 44)), rng.normal(size=(13, 44))
        g[:, 0] = 0
        y = rng.normal(size=(28, 5))
        for mode in m.MODES:
            z, scale = m.design(x, g, mode)
            left = m.ridge(z, y) / scale[:, None]
            np.testing.assert_allclose(g @ left, 0, atol=1e-10)
            np.testing.assert_allclose(x @ left, z @ m.ridge(z, y), atol=1e-10)
            z2, _ = m.design(x[:-4], g, mode)
            np.testing.assert_allclose(z[:-4], z2, atol=1e-10)

    def test_ranking(self):
        records = [[layer, mode, [1.0] * 4] for layer, mode in m.METHODS]
        self.assertEqual(m.select(records), [0, m.RAW])
        records[3][2][1] = 0.1
        self.assertEqual(m.select(records), [1, m.RMS])
        with self.assertRaises(ValueError):
            m.select(records[1:])
        records[3][2][1] = float("nan")
        with self.assertRaises(ValueError):
            m.select(records)

    def test_decomposition(self):
        import numpy as np

        given = m.expand(np.ones((6, 3)))
        v = diagnostic.describe(given, given + 2)
        np.testing.assert_allclose(v[:4], [0.8, 0, 0, 0.2], atol=1e-10)
        self.assertAlmostEqual(v[-1], 4)
        self.assertAlmostEqual(v[4], 1)
        self.assertAlmostEqual(v[6], 1 / 5**0.5)

    def test_unseen_questions_and_balance(self):
        first = c.generate([])
        again = c.generate([])
        self.assertEqual(first, again)
        for batch in first.values():
            self.assertEqual(len(batch), 128)
            self.assertEqual(len({q.prompt for q in batch}), 128)
            for i in range(0, 128, 4):
                a, b, x, y = batch[i : i + 4]
                self.assertEqual((a.yes, b.yes), (y.yes, x.yes))
                self.assertNotEqual(a.yes, b.yes)
                self.assertEqual({q.domain for q in batch[i : i + 4]}, {a.domain})
        replacement = c.generate(first[c.A])
        text = lambda q: q.prompt.split(". ", 1)[1]
        self.assertFalse(
            {text(q) for q in first[c.A]} & {text(q) for q in replacement[c.A]}
        )
        with self.assertRaises(ValueError):
            c.group("bad", c.A, random.Random(1), 1001)

    def test_matching_tools(self):
        import numpy as np

        layer = 23
        a, b = fit.keys(layer)

        def make(n):
            return {
                a: np.ones((n, m.net.WIDTHS[layer]), dtype="f2"),
                b: np.ones((m.net.DIM, n), dtype="f2"),
            }

        old, change = make(4), make(8)
        both = fit.combine(old, change, layer)
        self.assertEqual(both[a].shape[0], 16)
        self.assertEqual(float(both[b][0] @ both[a][:, 0]) * 8 / 16, 16)
        with self.assertRaises(ValueError):
            fit.combine(old, change, 20)
        pad = fit.combine(old, {}, layer)
        self.assertEqual(float(pad[b][0] @ pad[a][:, 0]) * 8 / 16, 8)

    def test_independent_rollbacks(self):
        tasks = list(trial.jobs())
        self.assertEqual(len(tasks), len({w.marker for w in tasks}))
        self.assertEqual(tasks[3].requires[0], c.SEAL)
        self.assertEqual(tasks[4].requires, (c.SEAL, fit.DONE))
        self.assertNotIn(trial.a.DONE, tasks[4].requires)
        self.assertIsNone(trial.adapter(trial.RESET))
        self.assertEqual(
            trial.adapter(trial.tool.RESET, True), trial.tool.path(trial.tool.RESET)
        )
        self.assertEqual(trial.adapter(trial.PRIOR), trial.f.path(trial.f.TRANSFER))
        for w, v in itertools.pairwise(tasks[4:]):
            self.assertIn(w.marker, v.requires)

    def test_teacher_preservation_precedes_net_gain(self):
        from dense_predict_report import gate

        hits = {
            trial.BASE: {1},
            trial.PRIOR: {1},
            trial.f.SHUFFLE: {2},
            trial.f.TRANSFER: {1, 2},
        }
        good = ({1, 2}, hits)
        self.assertTrue(gate([good, good]))
        self.assertFalse(gate([good]))
        self.assertFalse(gate([good, ({1, 3}, hits)]))
        hits[trial.f.SHUFFLE] = {1, 2}
        self.assertFalse(gate([good, good]))
