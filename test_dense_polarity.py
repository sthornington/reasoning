import itertools
import unittest

import dense_document_parts as d
import dense_polarity_trial as v

f = v.f


class QuestionProjection(unittest.TestCase):
    def test_crossing(self):
        panels = f.panels()
        self.assertEqual(len({q.prompt for group in panels for q in group}), 384)
        for items in panels:
            self.assertEqual(len(items), 128)
            score = [1 if q.yes else -1 for q in items]
            z = [x + 3 * d.sign(i, 4) + 2 * d.sign(i, 8) for i, x in enumerate(score)]
            details = d.summary(items, [0.0] * 128, z)
            for measured, units in zip(details[:4], (9, 0, 1, 4), strict=True):
                self.assertAlmostEqual(measured, 100 * units / 14)
            self.assertEqual(details[4], 1.0)
            self.assertEqual(details[-1], 64)
            without_order = [x + 3 * d.sign(i, 4) for i, x in enumerate(score)]
            self.assertEqual(
                d.summary(items, [0.0] * 128, without_order)[-2:], (64, 128)
            )
            with self.assertRaises(ValueError):
                d.summary(items[::-2], score[:64], score[:64])

    def test_protected(self):
        import numpy as np

        rng = np.random.default_rng(9)
        x = rng.normal(size=(128, 48))
        w = rng.normal(size=48)
        g = rng.normal(size=(5, 48))
        fitted = f.project(x, g, w)
        for z in fitted.values():
            np.testing.assert_allclose(g @ (z - w), 0, atol=1e-11)
        for k, mask in ((f.QUESTION, 4), (f.ORDER, 8)):
            contrasts = (
                (x * np.array([d.sign(i, mask) for i in range(128)])[:, None])
                .reshape(8, 16, -1)
                .mean(axis=1)
            )
            q = np.linalg.qr(g.T)[0]
            np.testing.assert_allclose(
                (contrasts - (contrasts @ q) @ q.T) @ fitted[k], 0, atol=1e-11
            )
        for a in (w, 0):
            self.assertAlmostEqual(
                np.linalg.norm(fitted[f.QUESTION] - a),
                np.linalg.norm(fitted[f.RANDOM] - a),
            )
        with self.assertRaises(ValueError):
            f.project(x * 0, g, w)

    def test_registered(self):
        jobs = list(v.jobs())
        self.assertEqual(len(jobs), 15)
        self.assertEqual(len({j.marker for j in jobs}), 15)
        for a, b in itertools.pairwise(jobs):
            self.assertIn(a.marker, b.requires)
        self.assertEqual(jobs[-1].marker, v.marker(v.t.TEACHER))

    def test_mechanism_needs_both_outcomes_on_each_wording(self):
        import dense_polarity_report as b

        z = [d.sign(i, 4) * 2 + d.sign(i, 7) for i in range(128)]
        self.assertEqual(b.question_rms([0] * 128, z), 2)
        scores = {k: [({1}, 1), ({2}, 1)] for k in (f.r.EFFECT, f.RANDOM)}
        scores[f.QUESTION] = [({1, 2}, 0.1), ({2, 3}, 0.2)]
        self.assertTrue(b.passes(scores))
        scores[f.RANDOM][1] = ({3}, 0.2)
        self.assertFalse(b.passes(scores))
        scores[f.RANDOM][1] = ({2, 3}, 1)
        self.assertFalse(b.passes(scores))

    def test_transfer_requires_each_wording(self):
        import dense_additive_transfer as h

        scores = {
            h.r.PAD: [5, 5],
            h.r.EFFECT: [2, 2],
            h.a.HALF: [4, 4],
            h.a.EFFECT: [6, 7],
        }
        self.assertTrue(h.repeats(scores))
        scores[h.a.HALF][1] = 2
        self.assertFalse(h.repeats(scores))
        jobs = list(h.jobs())
        self.assertEqual(len(jobs), 5)
        self.assertIn(v.marker(v.t.TEACHER), jobs[0].requires)
        for a, b in itertools.pairwise(jobs):
            self.assertIn(a.marker, b.requires)
