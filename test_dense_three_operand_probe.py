import unittest
from itertools import product

import numpy as np

import dense_three_operand_probe as probe


class OperandSignals(unittest.TestCase):
    def setUp(self):
        self.keys = list(
            product(
                ["demo"], range(4), *(range(2) for _ in range(4)), ("word", "ab", "ba")
            )
        )
        self.y = probe.targets(self.keys)

    def test_semantic_targets(self):
        for i, key in enumerate(self.keys):
            _, _, a, b, q, r, c = key
            yes = bool((b if q else a) == r)
            positive = yes != (c == "ba")
            self.assertEqual(self.y[i, -1] > 0, positive)
        out = probe.analyze(self.keys, self.y, self.y)
        for name, v in out.items():
            if name == "other-query":
                self.assertEqual(v, [384, 384, 0, 96, 0, 0])
            else:
                self.assertEqual(v, [768, 384, 384, 192, 192, 48])
        with self.assertRaises(ValueError):
            probe.groups(self.keys[1:])

    def test_threshold_offset(self):
        shifted = self.y.copy()
        shifted[:, 3] += 2
        stats = probe.analyze(self.keys, shifted, self.y)
        self.assertEqual(stats["asked"], [384, 192, 192, 96, 0, 0])
        self.assertEqual(stats["centered"], [768, 384, 384, 192, 192, 48])
        self.assertEqual(
            probe.changes(self.keys, shifted)["asked-change"],
            [384, 96, 192, 192, 48, 0],
        )
        shifted[:, 3] = self.y[:, 4]
        self.assertEqual(probe.changes(self.keys, shifted)["asked-change"], [0] * 6)

    def test_exclude_held_targets(self):
        rng = np.random.default_rng(314)
        for d in (4, 40):
            x = rng.normal(size=(32, d))
            y = rng.normal(size=(32, 5))
            folds = np.arange(32) % 4
            a = probe.predict(x, y, folds)
            y[folds == 0] *= -1
            b = probe.predict(x, y, folds)
            np.testing.assert_array_equal(a[folds == 0], b[folds == 0])
            self.assertFalse(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main()
