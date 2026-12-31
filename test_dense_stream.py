"""Guard the width change, control selection and real inference dependencies."""

import unittest

import dense_stream_trial as trial

pack = trial.p
plan = pack.plan


class StreamTests(unittest.TestCase):
    def test_choice_minimizes_worst_change_separately(self):
        table = [[0.2] * 8 for _ in range(12)]
        table[3][:4] = [0.01] * 4
        table[5][4:] = [0.05] * 4
        table[1][4:] = [0.01, 0.01, 0.01, 0.11]
        table[8][6] = 0.72
        result = plan.choose(table)
        self.assertEqual(
            (result[plan.ENERGY], result[plan.PAIR], result[plan.WORST]), (3, 5, 8)
        )
        self.assertNotIn(result[plan.RANDOM], (3, 5, 8))
        self.assertEqual(result, plan.choose(table))
        table[4][3] = float("nan")
        with self.assertRaises(ValueError):
            plan.choose(table)

    def test_read_uses_smaller_rms_denominator(self):
        import numpy as np

        x = np.ones((3, plan.FULL))
        g = np.arange(1, plan.FULL + 1, dtype=float)
        x[:, : plan.CUT] = 20
        eps = 1e-5
        y = plan.reads(x, g, eps, 0)
        self.assertEqual(y.shape, x.shape)
        self.assertFalse(y[:, : plan.CUT].any())
        self.assertTrue(
            np.allclose(y[:, plan.CUT :], g[None, plan.CUT :] / np.sqrt(1 + eps))
        )
        self.assertFalse(
            np.allclose(plan.reads(x, g, eps)[:, plan.CUT :], y[:, plan.CUT :])
        )
        self.assertEqual(x[0, 0], 20)

    def test_check_surviving_bits_even_at_partition_boundaries(self):
        import numpy as np

        for dtype in ("f4", "u1", "f2"):
            x = np.arange(12 * 24, dtype=dtype).reshape(12, 24)
            for axis in (0, 1):
                for j in (0, 1, 4, 11):
                    b = pack.keep(x, axis, j)
                    self.assertTrue(pack.matches(x, b, axis, j))
                    b[-1, -1] = 0
                    self.assertFalse(pack.matches(x, b, axis, j))
                    self.assertFalse(pack.matches(x, b[:-1], axis, j))
        x = np.zeros((24, 3), dtype="f4")
        b = pack.keep(x, 0, 5)
        b[0, 0] = -0.0
        self.assertFalse(pack.matches(x, b, 0, 5))

    def test_storage_and_identity(self):
        self.assertEqual(pack.PARAMS - pack.SMALL, 270415104 + 16 * plan.CUT * 4)
        self.assertEqual(pack.EXPECTED[plan.ENERGY], pack.EXPECTED[plan.PAIR])
        self.assertEqual(pack.paths(pack.RESET), pack.paths(pack.BASE))
        self.assertEqual(len({pack.paths(k) for k in pack.ARMS}), 3)
        self.assertNotEqual(pack.paths(plan.RANDOM), pack.paths(pack.BASE))
        with self.assertRaises(ValueError):
            pack.paths(plan.ENERGY)

    def test_per_skill_losses_cannot_cancel(self):
        parent = {"a": {1, 2}, "b": {3}}
        scores = {
            pack.BASE: parent,
            plan.PAIR: parent,
            plan.RANDOM: {"a": {1}, "b": {3}},
        }
        self.assertTrue(trial.compare(scores, parent, plan.RANDOM))
        scores[plan.PAIR] = {"a": {1, 2, 4, 5}, "b": set()}
        self.assertFalse(trial.compare(scores, parent, plan.RANDOM))
        with self.assertRaises(ValueError):
            trial.compare(scores, {"b": {3}}, plan.RANDOM)

    def test_every_reasoning_run_follows_its_action_test(self):
        jobs = {j.marker: j for j in trial.jobs()}
        for k in pack.ORDER:
            tools = trial.marker(k, trial.TOOLS)
            think = trial.marker(k, trial.THINK)
            self.assertIn(tools, jobs[think].requires)
            self.assertNotEqual(think, tools)
            self.assertEqual(trial.stage().marker(k, trial.TOOLS), tools)
        self.assertIn(
            trial.load.DONE, jobs[trial.marker(pack.BASE, trial.TOOLS)].requires
        )
