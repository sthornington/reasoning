"""Tests of sign, orthogonality, serialization, matching, and trial rollbacks."""

import unittest

import numpy as np

import dense_scale_offset_fit as d
import dense_scale_offset_report as report

g, trial = d.g, report.trial


class Offsets(unittest.TestCase):
    def test_guard(self):
        rng = np.random.default_rng(73)
        x = rng.normal(size=(7, 26))
        z = rng.normal(size=(13, 26))
        p = rng.normal(size=(13, 2)) * 8
        h = d.direction(x, z, p)
        np.testing.assert_allclose(x @ h, 0, atol=1e-7)
        self.assertLessEqual((p - z @ h[:, None]).max(), -d.MARGIN + 1e-5)
        self.assertGreater((p + z @ h[:, None]).max(), 10)
        np.testing.assert_array_equal(h, d.direction(x, z, p))
        self.assertRaises(ValueError, d.direction, x, z, x[:, :2])
        self.assertRaises(ValueError, d.direction, x, z, p * np.nan)
        self.assertRaises(ValueError, d.direction, x, x, p[: len(x)])

    def test_original_span(self):
        x = np.array([[1.0, 0, 0], [2.0, 0, 0]])
        z = np.array([[0.0, 1, 1], [0.0, 0, 1]])
        p = np.array([[2.0, -2.0], [1.0, -1.0]])
        h = d.direction(x, z, p)
        self.assertLessEqual((p - z @ h[:, None]).max(), -d.MARGIN + 1e-5)
        self.assertAlmostEqual(h[0], 0)

    def test_patch(self):
        key = d.a.GATE + d.a.A
        x = np.array([[2, 4, 6], [-2, -4, -6]], dtype="<f2")
        src = {key: x, "keep": x.copy()}
        result = d.write(src, np.array([1, 2, 3]))
        np.testing.assert_array_equal(result[key], np.array([[1, 2, 3], [-3, -6, -9]]))
        self.assertEqual(result[key].dtype, np.dtype("<f2"))
        self.assertIs(result["keep"], src["keep"])
        np.testing.assert_array_equal(src[key], src["keep"])

    def test_partial(self):
        original = [[i, *range(7, 37 + i)] for i in range(12)]
        a = g.subset(original, 7)
        self.assertEqual(a, g.subset(original, 7))
        self.assertEqual(len(set(map(tuple, a))), 7)
        for p in a:
            self.assertNotIn(p, original)
            self.assertGreater(len(p), 4)
            self.assertTrue(any(s[: len(p)] == p for s in original))
        self.assertRaises(ValueError, g.subset, original * 2, 2)
        self.assertRaises(ValueError, g.subset, original, 200)
        self.assertRaises(ValueError, g.subset, [[1, 2, 3, 4, 5]], 1)

    def test_dependencies(self):
        records = list(g.jobs())
        self.assertEqual(len(records), 4)
        self.assertEqual({i.marker for i in records}, set(d.job().requires))
        for size in g.WIDTHS:
            z = g.stage(size)
            self.assertLessEqual(z.TOTAL + len(z.REPEATS), 1536)
            self.assertIn(
                z.marker(d.c.BASE),
                next(k for k in records if k.marker == z.marker(d.c.RESET)).requires,
            )
            for tag in d.TREATMENTS:
                self.assertEqual(
                    report.context_refs(size + "-" + tag),
                    ("fit", "own") if size == g.SMALL else ("padded", d.CONTROL),
                )
        self.assertEqual(len(trial.MODES), 4)
        alljobs = []
        for mode in trial.MODES:
            jobs = list(trial.jobs(mode))
            self.assertEqual(len(jobs), 8)
            self.assertTrue(all(j.marker in jobs[-1].requires for j in jobs[:-1]))
            self.assertTrue(all(d.READY in j.requires for j in jobs))
            alljobs += jobs
        self.assertEqual(len({j.marker for j in alljobs}), 32)
        self.assertEqual(len({j.key for j in alljobs}), 32)

    def test_held_magnitude(self):
        import dense_scale_offset_held as held

        reference = np.array([[0.0, 2.0], [1.0, 0.0], [0.0, 3.0]])
        peak = np.array([-12.0, -5.0, -16.0])
        after = reference.copy()
        after[2] = 0
        med, p90, diff, tiny, off = held.summarize(reference, after, peak, 2.0)
        self.assertEqual([med, diff, tiny, off], [0.5, 0, 1, 2])
        self.assertAlmostEqual(p90, 0.9)
        self.assertRaises(ValueError, held.summarize, reference, after, peak, 0)
        self.assertRaises(ValueError, held.summarize, reference, after, peak[:2], 1)
        self.assertIn(held.h.READY, held.job().requires)
