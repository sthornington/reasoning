import unittest

import numpy as np

import dense_three_card_prefix_report as r

s = r.study


class PrefixTest(unittest.TestCase):
    def test_negative_control(self):
        x = np.arange(60).reshape(3, 10, 2)
        n = np.array([3, 4, 5])
        short, ns = s.treatment(x, n, s.SHORT)
        sham, nc = s.treatment(x, n, s.CONTROL)
        full, nf = s.treatment(x, n, s.FULL)
        np.testing.assert_array_equal(ns + 1, nc)
        np.testing.assert_array_equal(nc, nf)
        np.testing.assert_array_equal(short, full)
        for i, size in enumerate(n):
            np.testing.assert_array_equal(sham[i, : size + 2], x[i, : size + 2])
            np.testing.assert_array_equal(sham[i, size + 2], x[i, size + 1])
        self.assertFalse(np.shares_memory(x, full))

    def test_stop_requires_a_specific_position_and_fallback(self):
        gold = ("read", "YES", "123", 7.3)
        v, d, m = r.prior.labels(gold)
        ids = [1, 17, *d, 1032, *m]
        reply = ((v, 1032, d[0], 2), "YES 1")
        trace = [
            [2, v, v, v, v, s.diag.NO, 2, 2, 0, 4, 6, v, 0.99, 1.0] for _ in range(4)
        ]
        trace[3][7] = len(ids) + 2
        trace[3][11] = 2
        a = r.classify(gold, ids, reply, trace)
        self.assertEqual((a["stopped"], a["lost"], a["explained"]), (1, 1, 1))
        trace[3][0] = 4
        self.assertFalse(r.classify(gold, ids, reply, trace)["stopped"])
        trace[3][0] = 2
        trace[3][7] -= 1
        self.assertFalse(r.classify(gold, ids, reply, trace)["new"])

    def test_replay_and_guards_follow_baselines(self):
        self.assertEqual(len(set(r.milestones())), 12)
        for c in s.f.cap.CUTS:
            jobs = list(s.jobs(c))
            self.assertEqual(len(jobs), 11)
            self.assertIn(s.earlier.probe.assisted(c), jobs[2].requires)
            self.assertIn(s.earlier.sessions.engine.marker(c), jobs[3].requires)
            self.assertEqual(jobs[7].marker, s.sessions.engine.marker(c))
            self.assertEqual(s.head(c, s.RESET), s.earlier.head(c, s.earlier.BOTH))
            self.assertNotEqual(s.probe.assisted(c), s.earlier.probe.assisted(c))
