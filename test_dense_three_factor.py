"""Synthetic checks for the teacher readout and grouped measurements."""

from itertools import product
from unittest import TestCase
from unittest.mock import patch

import dense_three_factor as f


def examples(n=2):
    qs, rows = [], []
    for i, code, side, rule in product(range(n), f.tr.s.CODES, (0, 1), (0, 1)):
        uid = str(len(qs))
        answer = f.tr.s.CODES[code][int(side != rule)]
        qs.append(
            f.tr.s.Case(uid, f"train-test-{i}", "test", side, rule, code, "", answer)
        )
        rows.append([uid, answer, 3, True, "closed"])
    return qs, rows


class ThreeFactorTests(TestCase):
    def test_conventional_signs_and_control(self):
        import numpy as np

        qs, rows = examples()
        y = f.targets(qs, rows)
        expected = [1 if q.answer in ("A", "YES") else -1 for q in qs]
        for scores in f.scores(y).values():
            np.testing.assert_array_equal(scores, expected)
        self.assertTrue(np.array_equal(y[:12, 5:7], -y[:12, [1, 3]]))
        self.assertTrue(np.array_equal(y[12:, 5:7], y[12:, [1, 3]]))

    def test_target_comes_from_teacher_response(self):
        qs, rows = examples()
        before = f.targets(qs, rows)
        rows[0][1] = "NO"
        after = f.targets(qs, rows)
        self.assertEqual(after[0, 1], -before[0, 1])
        self.assertTrue((before[:, 2:5] == after[:, 2:5]).all())
        rows[0][3] = False
        self.assertRaises(ValueError, f.targets, qs, rows)
        self.assertRaises(ValueError, f.targets, qs, rows[::-1])

    def test_channels_have_correct_sign_including_ties(self):
        import numpy as np

        grid = [-20, -1, -0.125, 0, 0.125, 1, 20]
        premise, rule, code = np.array(list(product(grid, repeat=3))).T
        actual = f.four_channels(premise, rule, code)
        np.testing.assert_array_equal(np.sign(actual), np.sign(premise * rule * code))
        self.assertRaises(ValueError, f.scores, np.zeros((3, 6)))
        self.assertRaises(ValueError, f.scores, np.full((3, 7), np.nan))

    def test_premise_pairs_are_not_instruction_pairs(self):
        import numpy as np

        index = np.arange(8).reshape(2, 4)
        right = np.array([True, True, False, False, True, False, True, False])
        _, pairs, complete = f.units(right, index)
        self.assertEqual(pairs.tolist(), [[False, False], [True, False]])
        self.assertFalse(complete.any())

    def test_measurement_excludes_teacher_misses_and_counts_losses(self):
        qs, rows = examples()
        y = f.targets(qs, rows)
        y[0, 3] = 0  # Only the three-factor reader ties.
        y[4, 2] *= -1  # Only the two-factor reader misses.
        rows[8][3] = False
        result = f.evaluate(qs, rows, y)
        self.assertEqual(result["teacher"]["answers"], 23)
        self.assertEqual(result["correct"]["three"]["quartets"], 5)
        self.assertEqual(result["shared_with_teacher"]["three"]["quartets"], 4)
        for delta in result["three_vs_two_on_teacher_successes"].values():
            self.assertEqual(delta, {"gained": 1, "lost": 1, "grouped_95": [0, 0]})
        self.assertRaises(ValueError, f.evaluate, qs, rows[::-1], y)
        self.assertRaises(ValueError, f.evaluate, qs, rows, y[1:])

    def test_cross_validation_holds_out_whole_problems(self):
        import numpy as np

        qs, rows = examples(8)
        y = f.targets(qs, rows)
        # One independent coordinate per problem gives no signal on held folds.
        ids = [f.product.fold(q) for q in qs]
        x = (np.eye(8)[ids] * y[:, :1])[:, None, :]
        with patch.object(f.product, "LAYERS", (0,)):
            cv = f.training_scan(x, qs, y)
            self.assertRaises(ValueError, f.training_scan, x[:-1], qs, y)
        self.assertEqual(cv[0]["direct"]["answers"], 0)
        self.assertEqual(cv[0]["three"]["answers"], 0)

    def test_layer_selection_prioritizes_quartets_and_breaks_ties_early(self):
        cv = [
            {"three": dict(zip(f.UNITS, row, strict=True))}
            for row in ((90, 42, 3), (80, 32, 4), (80, 32, 4))
        ]
        self.assertEqual(f.select(cv, "three"), 1)
