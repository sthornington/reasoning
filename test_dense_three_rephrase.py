import unittest
from itertools import pairwise, product

import numpy as np

import dense_three_rephrase_report as r

fit = r.fit
f = fit.factors
t = r.test
data = fit.inputs


class PairedLearning(unittest.TestCase):
    def setUp(self):
        self.keys = list(
            product(
                ["demo"], range(4), *(range(2) for _ in range(4)), ("word", "ab", "ba")
            )
        )
        n = len(self.keys)
        rng = np.random.default_rng(913)
        self.x = rng.normal(size=(2, n, 32))
        self.guard = rng.normal(size=(3, 32))
        self.h = rng.normal(size=(2, n, 8))
        self.w = rng.normal(size=(32, 8)).astype("<f4")
        self.args = (self.x, self.h, self.w, self.guard, self.keys)
        self.votes = rng.uniform(-1, 1, size=n)

    def test_matched_controls(self):
        w = f.learn(*self.args, self.votes)
        for a in (f.GATE, f.VALUE, f.SHUFFLE, f.SIGNAL, f.JOINT, f.HYBRID):
            self.assertEqual(w[a].dtype, "<f4")
            np.testing.assert_allclose(self.guard @ (w[a] - self.w), 0, atol=1e-4)
        old = w[f.ORIGINAL]
        np.testing.assert_array_equal(w[f.GATE][:, :4], w[f.JOINT][:, :4])
        np.testing.assert_array_equal(w[f.GATE][:, 4:], old[:, 4:])
        np.testing.assert_array_equal(w[f.VALUE][:, :4], old[:, :4])
        np.testing.assert_array_equal(w[f.VALUE][:, 4:], w[f.JOINT][:, 4:])
        np.testing.assert_array_equal(w[f.HYBRID][:, :4], w[f.JOINT][:, :4])
        np.testing.assert_array_equal(w[f.SIGNAL][:, :4], old[:, :4])
        np.testing.assert_allclose(
            np.linalg.norm(w[f.JOINT] - old),
            np.linalg.norm(w[f.SHUFFLE] - old),
            rtol=1e-5,
        )
        self.assertFalse(np.array_equal(w[f.SHUFFLE], w[f.JOINT]))

    def test_both_views_held_together(self):
        held, w = f.study(*self.args, self.votes)
        changed = self.votes.copy()
        take = np.array([k[1] == 0 for k in self.keys])
        changed[take] *= -1
        other, fresh = f.study(*self.args, changed)
        for a in held:
            np.testing.assert_array_equal(held[a][:, take], other[a][:, take])
        self.assertFalse(np.array_equal(w[f.JOINT], fresh[f.JOINT]))
        with self.assertRaises(ValueError):
            f.learn(*self.args, self.votes[:-1])
        with self.assertRaises(ValueError):
            f.learn(*self.args, self.votes + 4)

    def test_training_descriptions(self):
        left, right = data.prior.questions(), data.questions()
        self.assertEqual(len(right), 1536)
        self.assertEqual(data.prior.pairs(left), data.prior.pairs(right))
        self.assertEqual([q.answer for q in left], [q.answer for q in right])
        seen = {q.prompt for q in right}
        self.assertEqual(len(seen), len(right))
        for panel in (data.prior, data.known, data.recorder.data, data.graphs):
            self.assertTrue(seen.isdisjoint(q.prompt for q in panel.questions()))

    def test_coverage(self):
        jobs = [
            *data.jobs(),
            *t.calibration(),
            *t.pairs(),
            *t.external(),
            *t.jobs(t.trial.REPLAY),
            *t.jobs(t.trial.TOOLS),
        ]
        self.assertEqual(len(jobs), 109)
        for attr in ("key", "marker"):
            self.assertEqual(len({getattr(j, attr) for j in jobs}), len(jobs))
        self.assertEqual(set(r.milestones()) - {j.marker for j in jobs}, set())
        for cut in fit.CUTS:
            seq = [j for j in t.pairs() if j.command[-2] == cut]
            self.assertEqual(
                [j.command[-1] for j in seq[:4]], [f.JOINT] * 2 + [fit.BASE] * 2
            )
            for prev, nex in pairwise(seq):
                self.assertIn(prev.marker, nex.requires)
            for p in t.words:
                self.assertNotEqual(
                    t.trial.marker(p, cut, fit.BASE), t.prior.marker(p, cut, fit.BASE)
                )
                self.assertEqual(
                    t.trial.stage(p, cut).fit.head(f.JOINT), fit.head(cut, f.JOINT)
                )
            for p in t.other.data.PANELS:
                self.assertEqual(
                    t.other.stage(p, cut).fit.head(f.JOINT), fit.head(cut, f.JOINT)
                )

    def test_intersection(self):
        a, b = t.words
        x = {a: {f.JOINT: {"answer": {1, 2}}}, b: {f.JOINT: {"answer": {2, 3}}}}
        self.assertEqual(r.combine(x, t.words), {f.JOINT: {"answer": {2}}})
        x[a].clear()
        with self.assertRaises(ValueError):
            r.combine(x, t.words)


if __name__ == "__main__":
    unittest.main()
