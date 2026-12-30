import unittest
from types import SimpleNamespace as NS

import dense_turn_broad_report as r


class Broader(unittest.TestCase):
    def test_catalog_changes_and_missing_steps(self):
        rows = [{"uid": i, "actions": [i]} for i in range(240)]
        old = [rows[:96], rows[96:]]
        alt = [rows[:96], rows[96:]]
        alt[1][1] = {"uid": 97, "actions": [97, 1]}
        self.assertEqual(r.different(old, alt), 1)
        self.assertEqual(r.different(old, old), 0)
        with self.assertRaises(ValueError):
            r.different(old, [rows[:96]])
        alt[1][1] = {"uid": 4, "actions": [97]}
        with self.assertRaises(ValueError):
            r.different(old, alt)

    def test_shuffled_paths(self):
        a, c = r.p.ORDERS
        x = {"games": {0, 1}, "logic": {"x", "y"}, "unaided": {"x", "y"}}
        runs = {a: (x, {}, {0: "old", 1: "ok"}), c: (x, {}, {0: "new", 1: "ok"})}
        qs = [NS(uid=i) for i in ("x-0", "x-1", "y-0", "y-1")]
        stable, n, games = r.stable(runs, {c: {"divergence": [0, 4, 0, 0]}}, qs)
        self.assertEqual(stable, {"games": {1}, "logic": {"y"}, "unaided": {"y"}})
        self.assertEqual((n, games), (1, 1))

    def test_dependencies(self):
        jobs = list(r.trial.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 7)
        for i in range(3):
            self.assertIn(jobs[i].marker, jobs[3].requires)
            self.assertIn(jobs[i].marker, jobs[4 + i].requires)
        with self.assertRaises(ValueError):
            r.trial.path(r.trial.RESET, r.trial.PANEL)
