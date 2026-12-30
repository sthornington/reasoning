from unittest import TestCase
from unittest.mock import patch

import rule_verdict_grid as g


def scores(values):
    return [(x, -x, 31, -10.0) for x in values]


class Interaction(TestCase):
    def test_controlled_contrast(self):
        rows = list(g.prompts())
        g.validate(rows)
        self.assertEqual(len(rows), 216)
        wrong = [(k, dict(item)) for k, item in rows]
        wrong[0][1]["user"] = rows[2][1]["user"]
        self.assertRaises(ValueError, g.validate, wrong)
        wrong = [(k, dict(item)) for k, item in rows]
        wrong[4][1]["gold"] = "NO"
        self.assertRaises(ValueError, g.validate, wrong)

    def test_double_centering_cancels_both_offsets(self):
        signal = [-1.0, 1.0, 1.0, -1.0]
        self.assertEqual(g.residual([2, 3, 5, 6]), (0, 0, 0, 0))
        self.assertEqual(list(g.residual([1, 4, 6, 5])), signal)
        self.assertEqual(list(g.residual(signal)), signal)
        self.assertTrue(all(g.evidence(scores(signal + [1, -1])).values()))
        moved = g.evidence(scores([1, 4, 6, 5, 6, 5]))
        self.assertTrue(moved["cross"])
        self.assertFalse(moved["four"])
        self.assertFalse(moved["respond"])

    def test_excludes_stability_and_held_records_from_fit(self):
        rows = [[i, *s] for i, s in enumerate(scores([-1, 1, 1, -1, 1, -1]) * 36)]
        controls = [[0] * 5] * 24
        with patch.object(g.f, "fit_response") as fit:
            g.fit(rows, controls)
            actual, targets, _ = fit.call_args.args
        self.assertEqual(
            [r[0] for r in actual[:48]], [i for i in range(72) if i % 6 < 4]
        )
        self.assertEqual(targets, [0.0] * 72)
        self.assertEqual(actual[48:], controls)
        self.assertRaises(ValueError, g.fit, rows, controls[:-1])

    def test_ties_are_not_successes_on_pairs(self):
        parent = g.stats(scores([-1, 1, 1, -1, 1, -1]) * 36)
        current = g.stats(scores([0] * 6) * 36)
        data = g.summarize({"parent": parent, "center": current, "reverse": parent})
        self.assertIn(("check", "center", 0, 0, 0, 0, 0, 0, 0, 12, 0, 12), data)
        self.assertRaises(ValueError, g.stats, [])
