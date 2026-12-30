from unittest import TestCase

import rule_vote_decode as d


class HiddenComparisons(TestCase):
    def test_centering_matches_independent_fits(self):
        import numpy as np

        rng = np.random.default_rng(303)
        x = rng.normal(size=(216, 17))
        y = np.tile(np.array([-1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0]), 24)
        x[:18] += 25
        result = d.leave_one(x, y)
        test = np.arange(216) < 18
        mean, b, bias = d.fit(x[~test], y[~test])
        np.testing.assert_allclose(
            result[test], (x[test] - mean) @ b + bias, rtol=1e-8, atol=1e-8
        )
        flipped = y.copy()
        flipped[:18] *= -1
        np.testing.assert_allclose(result[test], d.leave_one(x, flipped)[test])
        np.testing.assert_allclose(
            result[test],
            d.project(x[~test], y[~test], x[~test] * 2 + 5, x[test] * 2 + 5),
            rtol=1e-8,
            atol=1e-8,
        )
        self.assertEqual(d.score(y, y), [48, 24, 216])
        self.assertEqual(d.score(-y, y), [0, 0, 0])

    def test_selection_priorities(self):
        scores = [[4, 0, 112] for _ in range(52)]
        scores[35] = [12, 1, 180]
        scores[32] = [12, 1, 180]
        self.assertEqual(d.choose(scores), 32)
        scores[47] = [12, 2, 170]
        self.assertEqual(d.choose(scores), 47)
        scores[48] = [13, 1, 169]
        self.assertEqual(d.choose(scores), 48)
        self.assertRaises(ValueError, d.choose, scores[:-1])

    def test_crossed_sets(self):
        from unittest.mock import patch

        answers = [
            d.v.YES if (i % 12 >= 4) == (i % 4 == 0) else d.v.NO for i in range(864)
        ]
        with patch.object(d.pos, "inputs", return_value=[([], x) for x in answers]):
            groups = d.summary(answers)
            self.assertEqual(len(groups["All"]), 864)
            self.assertEqual(len(groups["Wind Twelve"]), 24)
            answers[24] = d.v.YES
            changed = d.summary(answers)
            for word in ("Below", "Less than", "Strictly under", "Twelve"):
                self.assertEqual(len(changed["Wind " + word]), 23)
            self.assertEqual(len(changed["Quake Twelve"]), 24)
            self.assertRaises(ValueError, d.summary, answers[1:])

    def test_frozen_before_capture(self):
        import campaign

        jobs = list(campaign.plan())
        self.assertEqual(len({j.key for j in jobs}), len(jobs))
        by_key = {j.key: j for j in jobs}
        for w in d.WIDTHS:
            self.assertIn(d.TRAIN, by_key["vote-decode-" + w].requires)
            self.assertIn(d.marker(w), by_key["vote-decode-score"].requires)
        self.assertNotEqual(d.trace("low"), d.trace("compact"))

    def test_best_possible_cutoffs(self):
        from itertools import product

        xs = (-1.0, 0.0, 0.0, 1.0, 3.0)
        for ys in product((True, False), repeat=len(xs)):
            rows = list(zip(xs, ys, strict=True))

            def hits(t, rows=rows):
                return sum((x > t) == y for x, y in rows)

            self.assertEqual(hits(d.threshold(rows)), max(hits(t) for t in (-2.0, *xs)))
        self.assertEqual(d.threshold([(-1.0, False), (1.0, True)]), 0.0)
        self.assertRaises(ValueError, d.threshold, [])
        self.assertRaises(ValueError, d.threshold, [(float("nan"), True)])
