import unittest

import dense_live_guard as g


class LiveGuard(unittest.TestCase):
    def test_excludes_all_probes(self):
        import numpy as np

        rng = np.random.default_rng(1103)
        a = rng.normal(size=(768, 32))
        b = rng.normal(size=(768, 32))
        old = g.guard_sets(a.copy(), b.copy())
        a[512:] *= 70
        b[512:] *= -1
        new = g.guard_sets(a, b)
        for k, v in old.items():
            np.testing.assert_array_equal(v, new[k])
        self.assertEqual(new[g.ACTIVE].shape, (512, 32))
        self.assertEqual(new[g.BOTH].shape, (1024, 32))
        self.assertFalse(np.array_equal(new[g.BOTH], new[g.PERMUTE]))
        np.testing.assert_allclose(
            np.linalg.norm(new[g.BOTH], axis=1), np.linalg.norm(new[g.PERMUTE], axis=1)
        )

    def test_normalize_with_matching_residual(self):
        import numpy as np

        x = np.ones((768, 4))
        v = {k: np.ones(4) for k in (g.FULL, *g.ARMS)}
        changes = np.full(len(x), 8 / (16 + 1e-5) ** 0.5)
        result = g.profile(x, x * 3, x * 2, x * 4, x * 2, changes, v)
        for stats in result.values():
            self.assertAlmostEqual(stats["unmodified"], 4 / (9 + 1e-5) ** 0.5)
            self.assertAlmostEqual(stats["feature_change"], 1.0)
            self.assertAlmostEqual(stats["measured"], stats[g.FULL])
            self.assertAlmostEqual(stats["error"], 0.0)
        with self.assertRaises(ValueError):
            g.profile(x, x * 3, x * 2, x * 4, x, changes, v)

    def test_schedule(self):
        jobs = list(g.jobs())
        self.assertEqual(jobs[-1].marker, g.DONE)
        self.assertEqual(jobs[0].requires, (g.previous.marker(g.previous.RESET),))
        self.assertEqual(len(jobs), 4)


class Deployment(unittest.TestCase):
    def test_jobs(self):
        import itertools

        import dense_live_trial as d

        jobs = list(d.jobs())
        self.assertIn(g.DONE, jobs[0].requires)
        for a, b in itertools.pairwise(jobs):
            self.assertIn(a.marker, b.requires)
        self.assertEqual(jobs[-1].marker, d.marker(d.RESET, True))
        for k in g.ARMS:
            self.assertEqual(d.adapter(k, True), g.path(k, True))
            self.assertEqual(d.adapter(k), g.path(k))
        self.assertIsNone(d.adapter(d.RESET))
        self.assertEqual(d.adapter(d.RESET, True), d.tools.path(d.tools.RESET))
        self.assertEqual(d.adapter(d.FULL), d.f.path(d.FULL))


class Preservation(unittest.TestCase):
    def test_teacher_repeats_have_disjoint_counts(self):
        import dense_live_report as m

        hits = {k: {0, 2, 5} for k in m.v.ORDER}
        hits[g.FULL] = {1, 3, 4}
        lines = m.agreement({0, 1, 2}, {0, 1, 3}, hits, 7)
        self.assertIn("| Correct twice (2) | Right | Gained | Lost |", lines)
        self.assertIn("| Incorrect twice (3) | Right | Gained | Lost |", lines)
        self.assertIn("| Split (2) | Right | Gained | Lost |", lines)
        self.assertEqual(lines.count("| full | 1 | 1 | 1 |"), 3)
        with self.assertRaises(ValueError):
            m.agreement({7}, set(), hits, 7)

    def test_critical_loss_cannot_be_offset(self):
        import dense_live_report as m

        totals = {
            g.ACTIVE: [90, 77, 80, 81],
            g.FULL: [90, 77, 78, 79],
            g.PERMUTE: [91, 78, 79, 80],
        }
        tools = {
            "original": {"search": {1}, "reading": {2}},
            g.ACTIVE: {"search": {1, 2}, "reading": {2}},
        }
        self.assertTrue(m.passes(totals, tools, g.ACTIVE))
        tools[g.ACTIVE]["search"] = {2, 3}
        self.assertFalse(m.passes(totals, tools, g.ACTIVE))
        tools[g.ACTIVE]["search"] = {1, 2}
        totals[g.ACTIVE][2] = 79
        self.assertFalse(m.passes(totals, tools, g.ACTIVE))
