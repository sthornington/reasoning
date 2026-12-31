import unittest

import dense_stream_sensitivity as study


class SensitivityTests(unittest.TestCase):
    def test_single_large_loss(self):
        import numpy as np

        base = np.ones((32, 1))
        edit = np.zeros_like(base)
        edit[-1] = 8
        gain, count, low, high = study.influence(base, edit, -1)
        self.assertEqual((gain, count, high), (-1, 31, 1))
        self.assertAlmostEqual(low, 1 - 64 / 31)

    def test_no_mass_after_exclusion(self):
        import numpy as np

        base = np.zeros((32, 2))
        base[0] = 1
        with self.assertRaises(ValueError):
            study.influence(base, base, 0)

    def test_changed_record(self):
        import numpy as np

        base = np.ones((32, 2))
        with self.assertRaises(ValueError):
            study.influence(base, base, 1)
