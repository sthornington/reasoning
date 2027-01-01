"""Check isolation and rank scaling of the stopping repair."""

from unittest import TestCase

import dense_three_finish as f


class FinishTests(TestCase):
    def test_repeated_guards_remain_fixed(self):
        import numpy as np

        x = np.eye(12)[:7]
        x[1] = x[0]
        x[3:] += 3 * x[0] + x[2]
        y = np.array([1.0, 0.0, -1.0, 4.0])
        coef = f.solve(x, y, 3)
        np.testing.assert_allclose(x[:3] @ coef, 0, atol=1e-10)
        np.testing.assert_allclose(x[3:] @ coef, y / (1 + f.RIDGE), atol=1e-10)
        self.assertRaises(ValueError, f.solve, x, y[:-1], 3)
        self.assertRaises(ValueError, f.solve, x * 0, y, 3)

    def test_doubled_rank_keeps_the_original_and_adds_one_direction(self):
        import numpy as np

        rng = np.random.default_rng(1403)
        a = rng.normal(size=(8, 20)).astype("<f2")
        b = rng.normal(size=(13, 8)).astype("<f2")
        v = rng.normal(size=13)
        u = rng.normal(size=20)
        base = b.astype(float) @ a.astype(float) / 4
        for gain in f.GAINS.values():
            left, right = f.augment(a, b, u, v, gain)
            actual = right.astype(float) @ left.astype(float) / 8
            np.testing.assert_array_equal(
                right[:, :8].astype(float) @ left[:8].astype(float) / 8, base
            )
            ideal = gain * np.outer(v, u)
            self.assertLess(
                np.linalg.norm(actual - base - ideal),
                1e-3 * max(1, np.linalg.norm(ideal)),
            )
            self.assertFalse(left[9:].any() or right[:, 9:].any())
        self.assertRaises(ValueError, f.augment, a, b, u, v, 4)

    def test_capture_uses_the_last_block_at_every_depth(self):
        for n in (0, 4, 7):
            code = f.d.program(n)
            self.assertIn(f"ffn_swiglu-{25 - n}", code)
            self.assertIn(f"l_out-{25 - n}", code)
            self.assertIn("ffn_swiglu-13", code)
            self.assertIn("bridge.stage==3", code)
            self.assertNotIn("reply.push_back", code)
        self.assertRaises(ValueError, f.d.program, 9)
