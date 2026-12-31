import unittest

import dense_game_signed as study


def panel(n):
    import numpy as np

    row = [-1, 1, -1, 1, 0, 0, 0, 0, 0, 0, -1, 1]
    return np.tile([*row, *row[4:8], *row[:4], *row[8:]], n).astype(float)


class TestSigned(unittest.TestCase):
    def test_all_balanced_sign_reversals(self):
        import numpy as np

        y = panel(4)
        control = study.controls(y)
        self.assertEqual(control.shape, (96, 1296))
        self.assertEqual(len(np.unique(control, axis=1).T), 1296)
        self.assertTrue(np.all(control**2 == y[:, None] ** 2))
        self.assertTrue(np.all(control.sum(1) == 0))
        self.assertTrue(np.all(control.reshape(4, 2, 3, 4, -1).sum(3) == 0))
        self.assertTrue(np.all((control != y[:, None]).sum(0) == 24))
        y[0] = 1
        with self.assertRaises(ValueError):
            study.controls(y)

    def test_global_flip_preserves_certainty(self):
        import numpy as np

        y = panel(8)
        correct, flip, tie = study.score(y, np.column_stack([y, -y, 0.5 * y]))
        self.assertEqual(correct.tolist(), [64, 96, 48, 192, 32, 8, 192])
        self.assertEqual(flip.tolist(), [64, 0, 16, 192, 32, 0, 96])
        self.assertEqual(tie.tolist(), [64, 96, 16, 96, 16, 0, 96])
        with self.assertRaises(ValueError):
            study.score(y, np.full((192, 1), float("nan")))

    def test_input_must_beat_all_controls_on_all_three_measures(self):
        entry = {
            "signed": [48, 60, 8, 160, 10, 0, 123],
            "middle": [0] * 7,
            "high": [47, 59, 7, 161, 11, 1, 155],
            "direct": [47, 46],
        }
        self.assertTrue(study.passes(entry))
        for i in range(3):
            entry["high"][i] += 1
            self.assertFalse(study.passes(entry))
            entry["high"][i] -= 1
        entry["direct"][1] = 48
        self.assertFalse(study.passes(entry))
        entry["signed"][0] = 65
        with self.assertRaises(ValueError):
            study.passes(entry)

    def test_jobs_reuse_validated_deployments(self):
        jobs = list(study.jobs())
        self.assertEqual(len(jobs), 2)
        for k, j in zip(study.game.FILES, jobs, strict=True):
            self.assertEqual(j.requires, (study.base.marker(k),))
            self.assertEqual(j.marker, study.marker(k))
