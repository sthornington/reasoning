import unittest
from unittest.mock import patch

import numpy as np

import dense_reasoning_protect_replay as replay
import reasoning_launch as launch

k, t = replay.k, replay.t
f = k.f


class ProtectedDecisions(unittest.TestCase):
    def test_dependent_guard_inputs(self):
        guards = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0]], dtype=float)
        x = np.array([[1.0, 2.0, -3.0], [4.0, 0.0, 5.0]])
        remaining, soft, rank = f.subtract(x, guards)
        self.assertEqual(rank, 2)
        np.testing.assert_allclose(remaining[:, :2], 0, atol=1e-12)
        np.testing.assert_array_equal(remaining[:, 2], x[:, 2])
        self.assertGreater(np.linalg.norm(soft[:, :2]), 0)
        self.assertLess(np.linalg.norm(soft[:, :2]), 0.1)
        with self.assertRaisesRegex(ValueError, "Zero"):
            f.subtract(x, x * 0)

    def test_missing_margin_and_strongest_competitor(self):
        x = np.array([[10, 1], [1, 2], [1, 4], [5, 4]])
        rival = np.array([0, 4, -1, -1])
        labels = np.array([0, 1, 0, 1])
        expected = [[0, 0], [0, 5], [6, 0], [0, 4]]
        np.testing.assert_array_equal(f.desired(x, rival, labels), expected)
        with self.assertRaises(ValueError):
            f.desired(x, rival, labels * 0)

    def test_integer_bounds_and_zero_scale(self):
        codes = np.array([[31, -32, 7, 0], [-32, 31, -2, 0]], dtype=np.int16)
        step = np.ones_like(codes, dtype=float)
        step[:, 2] = 0
        shift = np.array([[4, -4], [-4, 4], [1, 2], [1, -1]], dtype=float)
        out = f.polish(codes, step, codes, np.eye(2), shift)
        np.testing.assert_array_equal(out[:, :3], codes[:, :3])
        np.testing.assert_array_equal(out[:, 3], [1, -1])
        self.assertFalse(codes[:, 3].any())

    def test_native_replay_separates_lost_and_gained(self):
        parent = [[1, 0.0, 1.0] for _ in range(t.N)]
        parent[48] = [0, 0.0, 1.0]
        current = parent.copy()
        current[48] = [1, 0.0, 1.0]
        current[192] = [0, 2.0, 1.0]
        current[-1] = [0, 0.0, 1.0]
        stats = replay.summarize(parent, current, [1] * t.N)
        self.assertEqual(stats["A first"][3:6], [1, 0, 1])
        self.assertEqual(stats["A first"][-1], 2)
        self.assertEqual(stats["B first"][3:6], [0, 1, 1])
        self.assertEqual(stats["scanner"][3:6], [1, 0, 1])
        self.assertEqual(stats["stop"][:6], [384, 384, 384, 0, 0, 0])

    def test_jobs_and_launcher(self):
        jobs = [*t.jobs(), *k.jobs(), *replay.jobs()]
        self.assertEqual(len({w.marker for w in jobs}), 28)
        self.assertEqual(len({w.key for w in jobs}), 28)
        self.assertEqual(launch.prepare_command(jobs[0].command), jobs[0].command)
        for job in replay.jobs():
            command = launch.prepare_command(job.command)
            self.assertEqual(command[:4], launch.PY_LOCK)
            self.assertEqual(command[4], "reasoning_launch.py")
            self.assertEqual(command[5:], job.command[4:])
            self.assertIn(k.DONE, job.requires)
        with (
            patch.object(launch.cache, "available", return_value=0),
            self.assertRaises(RuntimeError),
        ):
            launch.prepare()
