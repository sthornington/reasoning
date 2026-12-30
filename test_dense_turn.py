import unittest

import dense_turn as m


class Turn(unittest.TestCase):
    def test_sort_and_fit(self):
        import torch

        g = torch.Generator().manual_seed(342)

        def rand(*shape):
            return torch.randn(*shape, generator=g)

        pair = (rand(4, 31), rand(14, 4))
        guards = rand(16, 31)
        a, b, e = m.organize(pair, guards)
        torch.testing.assert_close(b @ a, pair[1] @ pair[0])
        torch.testing.assert_close(b.T @ b, torch.eye(4))
        self.assertEqual(e, sorted(e, reverse=True))
        cut, last, span, energy = m.remove(pair, guards)
        lost = 2 * (pair[1] @ pair[0] - cut[1] @ cut[0])
        self.assertAlmostEqual(
            float(
                (lost @ guards.T).square().sum()
                / (2 * pair[1] @ pair[0] @ guards.T).square().sum()
            ),
            energy[-1],
            places=5,
        )
        x, d = rand(7, 31), rand(7, 14)
        pref, proj, align = m.axes(d, span)
        self.assertAlmostEqual(float(pref @ proj), align, places=5)
        torch.testing.assert_close(span @ (span.T @ proj), proj)
        key = m.row(x, guards, d, last, pref, torch.full((7,), -3.0))
        self.assertLess(abs(float(key @ last)), 1e-4 * float(key.norm() * last.norm()))
        fresh, old = [m.insert(cut, key, v, 2.0) for v in (pref, proj)]
        self.assertTrue(torch.equal(fresh[0], old[0]))
        self.assertEqual(cut[0][-1].count_nonzero(), 0)
        torch.testing.assert_close(
            2 * fresh[1][:, -1, None] @ fresh[0][-1, None, :],
            2 * pref[:, None] @ key[None, :],
        )
        self.assertAlmostEqual(
            m.f.strength(fresh, pair), m.f.strength(old, pair), places=4
        )
        with self.assertRaises(ValueError):
            m.insert(pair, key, pref, 1.0)
        with self.assertRaises(ValueError):
            m.axes(torch.zeros_like(d), span)

    def test_control(self):
        records = {
            k: {
                m.NEW: [0, 50, 50, 0, 51, 3.0, 49],
                m.OLD: [0, 3, 3, 0, 8, 0.1, 7],
                m.DROP: [0, 1, 1, 0, 3, 0.1, 0],
            }
            for k in m.w.SPLITS
        }
        m.verify(records)
        records["tools"][m.NEW][-1] = 0
        with self.assertRaises(ValueError):
            m.verify(records)
        self.assertIn(m.w.DONE, m.job().requires)

    def test_reports_and_native_sources(self):
        import dense_turn_report as report

        records = {
            k: {
                m.NEW: [0, 50, 50, 0, 51, 3.0, 49],
                m.OLD: [0, 3, 3, 0, 8, 0.1, 7],
                m.DROP: [0, 1, 1, 0, 3, 0.1, 0],
            }
            for k in m.w.SPLITS
        }
        d = report.d
        trials = {
            arm: {k: [1, 2, 3] for k in m.w.SPLITS} for arm in (m.z.SELF, *m.ARMS)
        }
        native = d.metrics(trials, 3, m)
        plan = {
            "energy": [0.6, 0.3, 0.08, 0.02],
            "fraction": 0.3,
            "grid": [25, 88, 95, 96],
            "scale": 2,
            "files": {arm: {"hits": 95, "change": 8.0, "slot": 2.0} for arm in m.ARMS},
        }
        sections = (
            report.fitting(plan) + report.table(records) + report.r.first(native, m)
        )
        self.assertIn("| tools | rotated | 64 | 0 | 50 | 51 | 49 | +3.000 |", sections)
        for table in "\n".join(sections).split("\n\n"):
            if table.startswith("|"):
                self.assertEqual(
                    len({line.count("|") for line in table.splitlines()}), 1
                )
        jobs = list(d.jobs(m))
        self.assertEqual(len(jobs), 7)
        self.assertEqual(len({j.marker for j in [*jobs, *d.jobs()]}), 12)
        for job in jobs:
            self.assertIn("turn", job.command)
            self.assertTrue(job.marker.is_relative_to(m.ROOT))
        self.assertIn(m.DONE, jobs[0].requires)
        with self.assertRaises(ValueError):
            d.marker(d.RULES, m.NEW)
