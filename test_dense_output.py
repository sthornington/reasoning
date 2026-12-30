"""Check minimum movements, signed down targets and tool preservation."""

import unittest

import dense_deduction_report as bound
import dense_output_effect as effect
import dense_output_trial as out

fit = out.fit


class MinimumMovement(unittest.TestCase):
    def test_projection(self):
        self.assertEqual(bound.minimum_change([6, 1, 2], 0), 0)
        self.assertEqual(bound.minimum_change([2, 2, 2], 0), 0)
        self.assertAlmostEqual(bound.minimum_change([2, 6, 1], 0), 8)
        self.assertAlmostEqual(bound.minimum_change([0, 3, 3, 0], 0), 6)
        self.assertAlmostEqual(bound.minimum_change([3, 0, 3, 0], 1), 6)
        self.assertAlmostEqual(bound.minimum_change([40, 43, 43, 40], 0), 6)
        self.assertAlmostEqual(bound.movement([0, 1, 2], [5, 6, 7]), 0)
        self.assertAlmostEqual(bound.movement([0, 3, 3], [2, 2, 2]), 6)
        self.assertRaises(ValueError, bound.minimum_change, [0, 1, 2], 3)
        self.assertRaises(ValueError, bound.movement, [1, 2], [0])

    def test_pair_pool(self):
        from types import SimpleNamespace

        qs = [SimpleNamespace(gold="A")] * 4
        base = {"letters": [4, 5], "results": [[41, 5, [0, 2], 2]] * 4}
        other = {"results": [[41, 4, [2, 0], 2], [41, 5, [0, 2], 2]] * 2}
        missed, possible, actual, ratio = bound.reach(base, other, qs, 0, 4)
        self.assertEqual((missed, possible, actual), (1, 1, 0))
        self.assertAlmostEqual(ratio, 2**0.5)
        self.assertRaises(ValueError, bound.reach, base, other, qs, 1, 4)


class Output(unittest.TestCase):
    def test_separate_overshoot_from_orthogonal_motion(self):
        import numpy as np

        start = np.zeros(2)
        goal = np.array([1.0, 0.0])
        self.assertEqual(effect.components(goal, start, goal), [1, 0, 0])
        self.assertEqual(effect.components(goal, start, 2 * goal), [2, 0, 1])
        self.assertEqual(effect.components(goal, start, np.ones(2)), [1, 1, 1])
        self.assertEqual(
            effect.components(goal, start, np.array([0.0, 1.0])), [0, 1, 2]
        )
        self.assertRaises(ValueError, effect.components, goal, goal, start)
        self.assertRaises(ValueError, effect.check, [1, 1, 0])

    def test_cancellation(self):
        import numpy as np

        u = np.ones((4, 8))
        incoming, branch = fit.components(u, u * 3, u * 2, u * 3)
        np.testing.assert_array_equal(incoming, -u)
        np.testing.assert_array_equal(branch, u)
        np.testing.assert_array_equal(branch + incoming, u * 0)
        self.assertRaises(ValueError, fit.components, u, u, u, u[:3])

    def test_reconstruct_all_directions(self):
        import numpy as np

        x = np.random.default_rng(61).normal(size=(512, 8))
        a, matrices = fit.solve(x, 2 * x, 3 * x)
        for name, sign in fit.DIRECTIONS.items():
            np.testing.assert_allclose(
                x @ a.T @ matrices[name].T, (3 + 2 * sign) * x, atol=0.01
            )
        self.assertRaises(ValueError, fit.solve, x[:256], x[:256], x[:256])
        self.assertRaises(ValueError, fit.solve, x * 0, x, x)

    def test_error_scale(self):
        import numpy as np

        x = np.random.default_rng(88).normal(size=(256, 4))
        np.testing.assert_allclose(fit.error(x, 3 * x), [4] * 8)
        np.testing.assert_allclose(
            fit.fixed.compare([(x, x)], [(x, 2 * x)]), [[0.5] * 8]
        )
        self.assertRaises(ValueError, fit.error, x * 0, x)

    def test_combination_preserves_both_products(self):
        import numpy as np

        rng = np.random.default_rng(115)

        def matrices(layers, rank):
            return {
                f"blk.{i}.ffn_down.weight.lora_{side}": rng.normal(size=shape).astype(
                    "f2"
                )
                for i in range(layers)
                for side, shape in (("a", (rank, 8448)), ("b", (3072, rank)))
            }

        tool = matrices(16, 4)
        change = matrices(26, 8)
        stack = out.stack.combine(tool, change)
        self.assertEqual(sum(a.size for a in stack.values()), out.stack.PARAMS)
        x = rng.normal(size=(8448,))

        def value(mats, i):
            name = f"blk.{i}.ffn_down.weight.lora_"
            return mats[name + "b"] @ (mats[name + "a"] @ x)

        np.testing.assert_allclose(
            value(stack, 3), 2 * value(tool, 3) + value(change, 3), rtol=1e-9
        )
        np.testing.assert_allclose(value(stack, 25), value(change, 25), rtol=1e-9)
        zero = out.stack.combine(tool, {})
        np.testing.assert_allclose(value(zero, 3), 2 * value(tool, 3), rtol=1e-9)
        np.testing.assert_allclose(value(zero, 25), np.zeros(3072))

    def test_replay_gates(self):
        for mode, arms in out.PANELS.items():
            jobs = list(out.jobs(mode))
            self.assertEqual(jobs[-1].marker, out.marker(out.RESET, mode))
            for i, k in enumerate(arms[1:]):
                job = next(z for z in jobs if z.marker == out.marker(k, mode))
                self.assertIn(out.marker(arms[i], mode), job.requires)
        self.assertIn(
            out.marker(out.RESET, "tools"), next(out.jobs("reserve")).requires
        )
