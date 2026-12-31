import unittest

import dense_joint_compact_report as r

u = r.u


class Packing(unittest.TestCase):
    def weights(self):
        import numpy as np

        x = {}
        for i in range(15):
            x[f"{i}.lora_a"] = np.ones((4, 2), dtype="<f2")
            x[f"{i}.lora_b"] = np.full((3, 4), 2**-24, dtype="<f2")
        x[u.LEFT] = np.zeros((32, 2), dtype="<f2")
        x[u.RIGHT] = np.zeros((3, 32), dtype="<f2")
        x[u.LEFT][:7] = x[u.RIGHT][:, :7] = 2**-24
        return x

    def test_exact(self):
        x = self.weights()
        y = u.pack(x)
        u.verify(x, y, 2.0)
        self.assertEqual(y[u.LEFT].shape[0], 8)
        self.assertEqual(y[u.RIGHT].shape[1], 8)
        self.assertEqual(float(y["0.lora_b"][0, 0]), 2**-22)
        with self.assertRaises(ValueError):
            u.verify(x, y, 8.0)
        y[u.LEFT][1] = 0
        with self.assertRaises(ValueError):
            u.verify(x, y, 2.0)

    def test_do_not_cut_active_weights(self):
        for direction in (u.LEFT, u.RIGHT):
            x = self.weights()
            x[direction].flat[-1] = 1
            with self.assertRaises(ValueError):
                u.pack(x)
        x = self.weights()
        x[u.LEFT][3] = 0
        with self.assertRaises(ValueError):
            u.pack(x)

    def test_trajectories(self):
        a = {"first": {"rows": [1, 2], "games": [3, 4], "calls": [[5, [6, 7]]]}}
        b = {"first": {"rows": [1, 2], "games": [2, 4], "calls": [[9, [1, 7]]]}}
        self.assertEqual(r.compare(a, b), {"first": [0, 1, 1]})
        with self.assertRaises(ValueError):
            r.compare(a, {})
        with self.assertRaises(ValueError):
            r.changes([1], [])

    def test_rollback(self):
        jobs = list(r.t.jobs())
        self.assertEqual(len({x.marker for x in jobs}), 7)
        for i in (1, 2):
            self.assertIn(jobs[i].marker, jobs[i + 2].requires)
            self.assertIn(jobs[i + 2].marker, jobs[i + 4].requires)
