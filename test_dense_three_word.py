"""Counterfactual pair integrity, gate controls, fresh prompts and rollback."""

from itertools import pairwise, product
from unittest import TestCase

import numpy as np

import dense_three_word_patch as probe
import dense_three_word_replay as replay
import dense_three_word_trial as study

fit = study.fit


class WordTests(TestCase):
    def test_sign_audit(self):
        from dense_three_word_report import signs

        q = study.fresh.questions()[0]._replace(code="ba", direction=1, side=1)
        self.assertEqual(
            signs(q, [1] * 4, [0, 0, 1, 1], [0, 0, 1, 1], -2),
            (True, True, True, False),
        )
        with self.assertRaises(ValueError):
            signs(q, [1] * 4, [0, 0, 1, 1], [0, 0, 1, 1], -1)

    def test_decomposition(self):
        qs = [q._replace(prompt="", answer="") for q in probe.donor.fresh.questions()]

        def raw(q):
            x = 1 if "-words-" in q.group else 0
            return 5 + 7 * x + (2 * q.side - 1) * (3 + 2 * x)

        values = list(map(raw, qs))
        for op in probe.PATCH:
            result = probe.paired(qs, values, op)
            for q, s in zip(qs, result, strict=True):
                if "-structure-" in q.group:
                    self.assertIsNone(s)
                    continue
                x = int("-words-" in q.group)
                flip = 2 * q.side - 1
                other = 5 + 7 * (1 - x)
                expected = {
                    probe.COPY: other + flip * (5 - 2 * x),
                    probe.OPPOSITE: other - flip * (5 - 2 * x),
                    probe.MEAN: other + flip * (3 + 2 * x),
                    probe.CHANGE: 5 + 7 * x + flip * (5 - 2 * x),
                    probe.CENTER: flip * (3 + 2 * x),
                }
                self.assertEqual(s, expected[op])
        for bad in (qs[:-1], qs + [qs[0]]):
            with self.assertRaises(ValueError):
                probe.paired(bad, list(map(raw, bad)), probe.MEAN)
        with self.assertRaises(ValueError):
            probe.paired(qs, [float("nan")] * len(qs), probe.MEAN)

    def test_drift(self):
        old = [((1, 2), "old")]
        new = [((4, 2), "new")]
        signal = [1]
        probe.validate((new, signal), (old, signal), [[1]])
        for current, values, flag in (
            (new, signal, 0),
            (old, [2], 1),
            ([((1, 3, 2), "drift")], signal, 1),
        ):
            with self.assertRaises(ValueError):
                probe.validate((current, values), (old, signal), [[flag]])

    def test_conventions(self):
        q = study.fresh.questions()[0]._replace(answer="hidden", prompt="")
        qs = [
            q._replace(code=code, direction=rule)
            for code, rule in product(("word", "ab", "ba"), (0, 1))
        ]
        target = np.array([-1, 1, -1, 1, 1, -1])
        y = np.array([-2, 3, 1, 0, 2, -1], dtype=float)
        a, b, unit = fit.goals(qs, np.ones(6), y)
        for g in (a, b):
            np.testing.assert_array_equal(
                np.sign(fit.mux.signal(g, np.ones_like(g))), target
            )
        np.testing.assert_array_equal(np.sign(unit), np.sign(y))
        self.assertAlmostEqual(float(np.mean(unit**2)), 1.0)
        with self.assertRaises(ValueError):
            fit.goals(qs, np.ones(6), np.zeros(6))

    def test_row_controls(self):
        arms = fit.variants(("g", "u"), ("g", "donor"), "factor", "single", "unit")
        self.assertEqual(arms[fit.FACTOR], ("factor", "donor"))
        self.assertEqual(arms[fit.UNIT], ("g", "unit"))
        self.assertEqual(arms[fit.JOINT], ("factor", "unit"))
        self.assertEqual(arms[fit.SINGLE], ("single", "unit"))

    def test_unseen_draw(self):
        qs = study.fresh.questions()
        self.assertEqual(len(qs), 1152)
        self.assertFalse(
            {q.prompt for q in qs} & {q.prompt for q in probe.donor.fresh.questions()}
        )
        self.assertEqual(len(probe.logic.profile.indices(qs)), 288)
        for q in qs:
            self.assertRegex(q.prompt, r"\b[A-Z]7\d\d\b")

    def test_job_order(self):
        self.assertIn(replay.audit.READY, replay.job().requires)
        self.assertNotIn(replay.audit.READY, fit.job().requires)
        self.assertIn(fit.READY, study.fresh.job().requires)
        self.assertIn(study.fresh.READY, study.fresh.reference_job().requires)
        for jobs in (list(probe.jobs()), *(list(study.jobs(p)) for p in study.PANELS)):
            for first, second in pairwise(jobs):
                self.assertIn(first.marker, second.requires)
            self.assertTrue(jobs[-1].key.endswith("-restore"))
