import itertools
import unittest
from unittest.mock import patch

import dense_scale_lookup_report as report

trial = report.t
fit, trace, p = report.fit, report.tr, report.p


class LookupTests(unittest.TestCase):
    def test_whole_name(self):
        lines = [
            "How does Cart compare?",
            "Art exhibit. Sample month 2001-03. Catalog card 9.",
            "Card 1",
            "Card 2",
            "USGS item",
            "Question",
        ]
        parts = p.variants("system", lines)
        self.assertEqual(len(set(parts)), 5)
        self.assertNotIn("2001-03", parts[0])
        self.assertLess(parts[2].index("Service note"), parts[2].index("Card 1"))
        self.assertGreater(parts[4].index("Service note"), parts[4].index("Card 2"))
        for item in ("Art?", "2001-03?"):
            with self.assertRaises(ValueError):
                p.variants("system", [item, *lines[1:]])

    def test_panels_and_targets(self):
        import numpy as np

        cases = p.cases()
        self.assertEqual(len(cases), 192)
        self.assertEqual([k % 8 for k, *_ in cases], [0, 1, 2, 3] * 48)
        swaps = np.arange(96) - 9
        active, gate, source, w = fit.targets(np.zeros((288, 4)), swaps)
        self.assertEqual(len(active), 216)
        np.testing.assert_array_equal(gate[::3], 0.0)
        np.testing.assert_array_equal(gate[2::3], 0.0)
        self.assertTrue(np.all(active // 3 % 4 < 3))
        self.assertEqual(w[source > 0].sum(), w[source < 0].sum())
        self.assertEqual(set(source), {-3, 3})
        np.testing.assert_allclose(gate.sum(axis=0), gate[:, 0].sum())
        np.testing.assert_allclose(gate[1::3, 2], np.roll(gate[1::3, 0], 6))
        with self.assertRaises(ValueError):
            fit.targets(np.zeros((288, 4)), [-1] * 96)

    def test_protected_design(self):
        import numpy as np

        rng = np.random.default_rng(525)
        x = rng.normal(size=(8, 22))
        guard = rng.normal(size=(10, 22))
        guard[-1] = guard[0]
        gates = rng.normal(size=(8, 3))
        y = rng.normal(size=8)
        coef = fit.regression(x, guard, gates, y, np.ones(8))
        np.testing.assert_allclose(guard @ coef, 0.0, atol=1.0e-9)
        self.assertLess(np.linalg.norm(x @ coef[:, -1] - y), np.linalg.norm(y))

    def test_rank_and_cross_effects(self):
        import numpy as np

        rng = np.random.default_rng(62)
        a, b = rng.normal(size=(8, 20)), rng.normal(size=(14, 8))
        a[-1], b[:, -1] = 0, 0
        head = rng.normal(size=(4, 14))
        gate, coef, _ = fit.directions(head, b[:, :7])
        old = {fit.A: a, fit.B: b}
        weights = rng.normal(size=(20, 4))
        data = np.eye(20)

        def change(method):
            new = fit.modify(old, method, weights, gate, coef)
            return fit.response(head, data, new) - fit.response(head, data, old)

        both = change(fit.BOTH)
        np.testing.assert_allclose(
            both, change(fit.SOURCE) + change(fit.GATE), atol=1e-11
        )
        np.testing.assert_allclose(both[:, 2:], 0, atol=1e-11)
        np.testing.assert_allclose(both[:, :2].mean(axis=1), weights[:, 0])
        np.testing.assert_allclose(both[:, 0] - both[:, 1], weights[:, 3])
        with self.assertRaises(ValueError):
            fit.directions(head, np.zeros((14, 7)))
        a[-1, 0] = 1
        with self.assertRaises(ValueError):
            change(fit.GATE)

    def test_independent_endpoint_required(self):
        scores = [(8.0, 3.0, 2.0, -1.0, float(p.GOLD[0]), 8.0)] * 288
        block = trace.earlier.REC.pack(8.0, 2.0, float(p.GOLD[0]), 8.0) * 8
        raw = block * (96 + len(trace.duplicates(96)))
        self.assertEqual(trace.donors(raw, scores), [0.0] * 96)
        scores[1] = (7.0, 2.0, 1.0, 0.0, float(p.GOLD[0]), 7.0)
        with self.assertRaises(ValueError):
            trace.donors(raw, scores)
        with self.assertRaises(ValueError):
            trace.validate(raw[:-1], 96, trace.BLOCK)

    def test_unrestricted_scores_and_completed(self):
        labels = [p.GOLD[0], p.GOLD[0], p.GOLD[1], p.GOLD[2]] * 66
        rows = [[0, 0, 0, 0, y] for y in labels[:96] for _ in range(5)] + [
            [0, 0, 0, 0, y] for y in labels[96:]
        ]
        rows[1][4] = p.GOLD[1]
        rows[16][4] = p.GOLD[0]
        values, extra = report.held(rows, labels)
        self.assertEqual(len(extra), 168)
        look, right, verdicts, complete = values["card first"]
        self.assertEqual((look, right, len(verdicts), len(complete)), (72, 71, 23, 23))
        self.assertEqual(len(values["card last"][-1]), 24)

    def test_control_tie_fails(self):
        def result(n):
            return {k: (0, 0, set(), set(range(n))) for k in p.c.MODES}

        counts = {
            name: result(2)
            for name in (fit.BASE, fit.SOURCE, fit.GATE, fit.MEAN, fit.SHIFT)
        }
        counts[fit.BOTH] = result(3)
        self.assertTrue(report.passed(counts))
        counts[fit.SHIFT] = result(3)
        self.assertFalse(report.passed(counts))

    def test_jobs(self):
        with patch.object(trace, "base", return_value=None):
            for size in trace.SIZES:
                for mode in (trial.HELD, *trial.TOOLS):
                    jobs = list(trial.jobs(size, mode))
                    self.assertEqual(jobs[-1].command[-1], fit.RESTORE)
                    if mode != trial.HELD:
                        self.assertIn(
                            trial.marker(size, trial.HELD, fit.RESTORE),
                            jobs[0].requires,
                        )
                    for left, right in itertools.pairwise(jobs):
                        self.assertIn(left.marker, right.requires)
                    self.assertTrue(
                        all(item.command[1] == ".local/gpu.lock" for item in jobs)
                    )
