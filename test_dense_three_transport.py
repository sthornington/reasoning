"""The predictions are signals on earlier prompts, separately checked against replies."""

from unittest import TestCase

import dense_three_boundary_cases as base
import dense_three_transport_report as r

z = r.trial


class SignalTest(TestCase):
    def test_predict_linear(self):
        import numpy as np

        rng = np.random.default_rng(67134)
        x = rng.normal(size=(40, 17))
        g = rng.normal(size=(40, 4))
        u = rng.normal(size=(40, 4))
        diff = rng.normal(size=(4, 17))
        expected = z.fit.parent.mux.signal(g, u + x @ diff.T / 2)
        np.testing.assert_allclose(z.estimate(x, g, u, diff), expected, atol=1e-11)
        with self.assertRaises(ValueError):
            z.estimate(x, g, u, diff[:3])

    def test_counts(self):
        qs = base.questions()
        gold = [q.answer for q in qs]
        scores = [1 if a in ("A", "YES") else -1 for a in gold]
        changed = gold.copy()
        i = next(i for i, q in enumerate(qs) if q.kind == "inventory" and q.limit == 0)
        changed[i] = ""
        obs = {a: scores for a in z.ARMS}
        texts = {a: gold for a in z.ARMS}
        texts[z.fit.LONG] = changed
        self.assertIn(
            "| inventory | thought | 0.000000 | 0.000000 | 0 | 1152 | 1151 | 1 | 0 |",
            r.fidelity(qs, obs, obs, texts),
        )
        self.assertIn(
            "| inventory | thought | 1152 | 1151 | 1 | 0 | 1 | 96 | 96 | 480 | 479 | 575 |",
            r.transfer(qs, gold, texts),
        )
        self.assertTrue(
            any(
                v.startswith(
                    "| reply | inventory | thought | 1151 | 767 | 192 | 192 | 0 | 1 | -1 |"
                )
                for v in r.breakdown(qs, texts, "reply")
            )
        )
        self.assertRaises(ValueError, r.correct, qs, gold[:-1])

    def test_inputs_and_rollback(self):
        jobs = list(z.jobs())
        self.assertEqual(jobs[-1].marker, z.marker(z.fit.RESET))
        self.assertIn(z.fit.READY, jobs[0].requires)
        self.assertIn(z.READY, jobs[-1].requires)
        for i, j in enumerate(jobs[1:]):
            self.assertIn(jobs[i].marker, j.requires)
            self.assertNotIn(z.fit.QUIET, j.command)
