"""Algebra and pairing tests for the distractor projection."""

from unittest import TestCase

import dense_three_nuisance as f


class NuisanceTests(TestCase):
    def test_orthogonal_with_guards(self):
        import numpy as np

        p = np.array([2.0, -3.0, 4.0, 5.0])
        guard = np.array([[1.0, 1.0, 0.0, 0.0]])
        d = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0]])
        q = f.basis(guard)
        protected = f.change(p, d, q)
        plain = f.change(p, d)
        np.testing.assert_allclose(d @ (protected + p), 0, atol=1e-11)
        np.testing.assert_allclose(guard @ protected, 0, atol=1e-11)
        self.assertGreater(np.linalg.norm(protected), np.linalg.norm(plain))
        self.assertAlmostEqual(protected[-1], 0)
        self.assertRaises(ValueError, f.change, p, guard, q)
        self.assertRaises(ValueError, f.basis, np.vstack([guard, guard]))

    def test_direction_and_reflection(self):
        import numpy as np

        p = np.arange(1.0, 7.0)
        delta = np.eye(6)[:2]
        useful = np.eye(6)[2:4]
        out = f.corrections(p, delta, useful, f.basis(np.eye(6)[4:]))
        np.testing.assert_allclose(delta @ (p + out[f.MIRROR]), -delta @ p)
        np.testing.assert_allclose(useful @ (p + out[f.WRONG]), 0, atol=1e-9)
        np.testing.assert_allclose(delta @ (p + out[f.WRONG]), delta @ p)

    def test_held_out_problems_and_counterfactuals(self):
        import numpy as np

        qs = f.x.generate(124)[f.x.s.TEST]
        noise, real = f.pairs(qs)
        self.assertEqual(noise.shape, (192, 2))
        self.assertEqual(real.shape, (192, 2))
        for i, (a, b) in enumerate(noise):
            one, two = qs[a], qs[b]
            self.assertTrue(one.kind.endswith("low"))
            self.assertTrue(two.kind.endswith("high"))
            self.assertEqual(one.answer, two.answer)
            self.assertEqual(
                (one.side, one.direction, one.code), (two.side, two.direction, two.code)
            )
            for ix in [a, b, *real[i]]:
                self.assertEqual(int(qs[ix].group.rsplit("-", 1)[1]), i // 24)
        artificial = np.array([2 * q.side - 1 for q in qs])
        self.assertEqual(f.effects(artificial, noise, real), [0, 192, 192, 0])
        self.assertEqual(f.effects(-artificial, noise, real), [0, 0, 0, 192])
        self.assertRaises(ValueError, f.pairs, qs[1:] + [qs[2]])
