import unittest

import dense_opening_small as s


class Narrow(unittest.TestCase):
    def test_total_does_not_hide_losses(self):
        self.assertEqual(
            s.counts({1, 2, 3, 4, 5}, {1, 2, 3}, {1, 5}, {2, 3, 4, 8}),
            [5, 3, 2, 2, 2, 1, 1],
        )

    def test_replay_ignores_time(self):
        doc = {"rows": [], "games": [0], "calls": [[1, [[3, "early"]]]]}
        other = {**doc, "calls": [[2, [[3, "early"]]]]}
        self.assertTrue(s.replay(doc, other))
        self.assertFalse(s.replay(doc, {**other, "games": [1]}))
        self.assertFalse(s.replay(doc, {**other, "calls": [[2, [[3, "closed"]]]]}))

    def test_widths(self):
        jobs = list(s.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 6)
        for j in jobs[-2:]:
            k = j.command[-2]
            self.assertIn(s.marker(k, s.m.FULL), j.requires)
            self.assertIn(s.marker(k, s.m.OTHER), j.requires)
        self.assertNotIn(s.b.K, s.LAYOUTS)
