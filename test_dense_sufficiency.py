import unittest
from unittest.mock import patch

import dense_curve_transfer as transfer
import dense_sufficiency_fit as f


class Sufficiency(unittest.TestCase):
    @staticmethod
    def examples(n):
        import numpy as np

        y = np.tile([1] * 4 + [0] * 4 + [1, 0] * 2 + [0] * 4 + [1] * 4 + [1, 0] * 2, n)
        x = np.column_stack((y, np.repeat(np.arange(n), 24), np.ones(len(y))))
        return x, y

    def test_fit(self):
        import numpy as np

        x, y = self.examples(4)
        w = f.train(x, y)
        self.assertEqual(w.shape, (2, 3))
        np.testing.assert_array_equal(w[:, 1:], 0)
        x, y = self.examples(8)
        result = f.agreement(x, y, w[0])
        self.assertEqual(result[:3], [64, 8, 0])
        self.assertGreater(result[3], 0)
        self.assertEqual(f.agreement(x, y, -w[0])[:2], [0, 0])
        with self.assertRaises(ValueError):
            f.train(x, y)
        y[0] = 0
        with self.assertRaises(ValueError):
            f.contrast(x, y)

    def test_train_only_teacher(self):
        game = f.game
        example = list(game.game.tasks())
        rows = [[v, len(v), True] for _, _, v in example]
        with patch.object(
            game.teacher, "checked", return_value=({"2048": {"rows": rows}}, None)
        ):
            samples = list(game.items())
            self.assertEqual(len(samples), game.N)
            self.assertEqual(sum(s[-1] for s in samples[:96]), 48)
            rows[1][0] = "0000" if rows[1][0] != "0000" else "????"
            with self.assertRaises(ValueError):
                list(game.items())

    def test_search(self):
        import numpy as np

        s = np.tile([0, 1, 1, 3], (12, 2, 1))
        self.assertEqual(f.search(s), [12, 12])
        s[0, 0, 3] = 1
        s[1, 1, 3] = 2
        self.assertEqual(f.search(s), [11, 10])
        with self.assertRaises(ValueError):
            f.search(s[:11])
        records = {k: [31, 0, 0, 0, 3, 0] for k in f.RULES}
        records["game"] = [48, 4, 1, 1, 9, 0]
        self.assertTrue(f.passed(records))
        records["reversed"][4] = 9
        self.assertFalse(f.passed(records))

    def test_scoring(self):
        import numpy as np

        target = np.arange(1, 25)
        cols = np.stack([target * 0.25, target * 0.75], axis=1)
        y = transfer.relative(cols, target, [[0], [1], [0, 1]])
        np.testing.assert_allclose(y[0], 0.75**2)
        np.testing.assert_allclose(y[1], 0.25**2)
        np.testing.assert_allclose(y[2], 0)
        with self.assertRaises(ValueError):
            transfer.relative(cols, np.zeros_like(target), [[0]])
        scores = {k: [[0.3, 0.3]] * 9 for k in transfer.FILES}
        scores["ordinary"] = [[0.05, 0.25]] * 9
        scores["joint"] = [[0.12, 0.13]] * 9
        self.assertEqual(transfer.evaluate(scores), ([8, 8, 8], True))
        scores["joint"][1:4] = [[0.2, 0.15]] * 3
        self.assertEqual(transfer.evaluate(scores), ([8, 8, 5], False))

    def test_dependencies(self):
        jobs = list(f.jobs())
        self.assertEqual(len(jobs), 5)
        for i in (1, 2):
            self.assertIn(jobs[i].marker, jobs[i + 2].requires)
            self.assertIn(f.game.READY, jobs[i].requires)
        self.assertIn(transfer.pack.DONE, transfer.job().requires)
