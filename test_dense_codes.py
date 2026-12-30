"""Check calibration separation, the intervention and its independent tests."""

import itertools
import unittest

import numpy as np

import dense_report as report
import dense_signal as signal
import dense_trial as t

e = t.edits
d = t.d


class DenseCodeTest(unittest.TestCase):
    def test_size_is_exact_for_the_matrix_layout(self):
        self.assertEqual(len(set(d.KEYS)), 53)
        self.assertEqual(d.SIZE - d.SAVED, 1521970080)
        self.assertEqual(
            d.SAVED, (210 - 110) * 131072 * 12 + (144 - 110) * 52 * 8448 * 12
        )
        a, b, c, z, f = [e.selection(k) for k in d.ARMS]
        self.assertEqual(set(a), set(b))
        self.assertEqual(set(c), set(z))
        self.assertFalse(set(a) & set(c))
        self.assertEqual(f, a | c)
        self.assertEqual(set(f), set(d.KEYS))
        self.assertEqual(set(f.values()), {0})
        self.assertEqual(set((b | z).values()), {1})
        self.assertRaises(ValueError, e.selection, d.PACKED)
        self.assertRaises(ValueError, d.model, "invalid")

    def test_same_native_update(self):
        self.assertEqual(e.source().replace("<=8448", "<=7680"), e.earlier.source())
        self.assertNotIn("llama_adapter_lora_init", d.code())
        self.assertIn("state.last.data()", d.code())

    def test_no_held_rows_in_balanced_map(self):
        x = np.random.default_rng(817).normal(size=(768, 17))
        views = e.views(x[:512])
        self.assertEqual([len(v) for v in views], [128] * 4 + [64] * 4)
        np.testing.assert_array_equal(views[4][0], x[0] - x[1])
        np.testing.assert_array_equal(views[7][0], x[384] - x[386])
        np.testing.assert_array_equal(views[7][3], x[391] - x[389])
        result = e.calibration(x[:512])
        self.assertEqual(result.shape, (768, 17))
        for group in np.split(result, [128, 256, 384, 512, 576, 640, 704]):
            self.assertAlmostEqual(float(np.linalg.norm(group)), 1)
        self.assertRaises(ValueError, e.calibration, x)
        self.assertRaises(ValueError, e.calibration, x[512:])
        self.assertRaises(ValueError, e.calibration, np.ones((512, 4)))
        np.testing.assert_allclose(
            signal.powers(x[512:] * 2), 4 * signal.powers(x[512:])
        )

    def test_error_attribution_is_sequential(self):
        need = [("facts", "x"), ("web", "y")]
        for extra, case in [
            ([], "first"),
            ([["facts", "x", 2]], "later"),
            ([["facts", "x", 2], ["web", "q", 1]], "later"),
            ([*need, ["web", "z", 1]], "extra"),
            ([*need, ["answer", "a", 3]], "answer"),
            ([*need, ["invalid", "", 1]], "invalid"),
        ]:
            self.assertEqual(report.failure(need, extra), case)

    def test_all_runs_reachable_with_restores(self):
        import campaign

        jobs = list(campaign.plan())
        by_key = {j.key: j for j in jobs}
        self.assertEqual(len(by_key), len(jobs))
        experiment = [*t.early(), *t.later()]
        self.assertEqual(len(experiment), sum(map(len, t.PANELS.values())))
        self.assertEqual(by_key[d.job().key], d.job())
        for job in experiment:
            self.assertEqual(by_key[job.key], job)
        for mode, order in t.PANELS.items():
            self.assertEqual(order[0], d.ORIGINAL)
            self.assertEqual(order[-1], t.LAST)
            for a, b in itertools.pairwise(order):
                self.assertIn(t.marker(a, mode), t.job(b, mode).requires)
            for k in order:
                if mode in t.ADAPTED:
                    self.assertIn(t.trained.DONE, t.job(k, mode).requires)
        self.assertEqual(t.model(t.LAST), t.model(d.ORIGINAL))
        self.assertRaises(ValueError, t.marker, "unregistered", "tools")
