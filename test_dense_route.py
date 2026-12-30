import unittest

import dense_route_audit as r
import dense_route_trial as u

a, f = u.a, u.f


class Routing(unittest.TestCase):
    def test_disjoint_first_failures(self):
        q = {
            "name": "unit",
            "need": "both",
            "month": "May",
            "above": True,
            "card": "503",
        }
        cat = {"May": {"magnitude": 8}}
        first = ("facts", "unit", 1)
        second = ("web", "May", 1)
        done = ("answer", "YES 503 8.0", 1)
        records = {
            "source": [second],
            "answer": [done],
            "format": [("cutoff", "", 1)],
            "key": [("facts", "other", 1)],
            "later": [first, done],
            "extra": [first, second, second],
            "invalid": [first, second, ("invalid", "", 1)],
            "citation": [first, second, ("answer", "YES 505 8", 1)],
            "verdict": [first, second, ("answer", "NO 503 8", 1)],
            "success": [first, second, done],
        }
        results = {k: r.classify(q, v, cat) for k, v in records.items()}
        self.assertEqual(results, {k: k for k in r.CODES})
        self.assertEqual(r.counts(results, set(results)), [1] * len(r.CODES))
        with self.assertRaises(ValueError):
            r.counts(results, {"other"})

    def test_actions_are_unconstrained(self):
        self.assertEqual(u.action([7, 6, 19267, 8]), 19267)
        self.assertEqual(u.action([8, 6, 19267, 8]), 19267)
        self.assertEqual(u.action([8, 7, 456, 8]), 456)
        self.assertEqual(u.action([8, 9, 1488, 6]), 14089)
        with self.assertRaises(ValueError):
            u.action([9, 10, 14089, 11])

    def test_transplants_have_no_independent_score(self):
        jobs = list(a.jobs())
        self.assertEqual(len(jobs), 18)
        self.assertEqual(len({j.marker for j in jobs}), 18)
        self.assertIn(jobs[-1].marker, u.score_job().requires)
        for k in f.LAYOUTS:
            for arm in (a.PATCH, a.SELF, a.RESET):
                self.assertEqual(a.paths(k, arm), a.paths(k, f.RAW))
            for arm in (a.PATCH, a.SELF):
                with self.assertRaises(ValueError):
                    u.marker(k, arm, u.v.TOOLS)
            self.assertEqual(len({a.paths(k, arm) for arm in a.ARMS}), 5)
        for mode in u.MODES:
            self.assertEqual(len({j.marker for j in u.jobs(mode)}), 12)

    def test_ridge_matches_primal(self):
        import torch

        gen = torch.Generator().manual_seed(2314)
        x = torch.randn(14, 18, generator=gen, dtype=torch.float64)
        d = torch.randn(14, 4, generator=gen, dtype=torch.float64)
        ref = x.T @ x
        ref.diagonal().add_(f.RIDGE * torch.sum(x * x) / len(x))
        torch.testing.assert_close(f.solve(x, d).T, torch.linalg.solve(ref, x.T @ d))
        with self.assertRaises(ValueError):
            f.solve(x, d[:6])

    def test_held_responses_do_not_change_fit(self):
        import torch

        gen = torch.Generator().manual_seed(8833)

        def sample(*shape):
            return torch.randn(*shape, generator=gen, dtype=torch.float64)

        wide, live, a0 = sample(1, 768, 12), sample(1, 768, 12), sample(4, 12)
        ref = live @ a0.T * 1.75
        fit = f.corrections(wide, live, ref, a0)
        for z in (live, wide, ref):
            z[:, 512:] = torch.nan
        again = f.corrections(wide, live, ref, a0)
        for arm in f.ARMS:
            self.assertEqual(fit[arm].tobytes(), again[arm].tobytes())
        self.assertTrue((fit[f.OFF] == 0).all())
        self.assertLess(abs(fit[f.LIVE] + fit[f.REVERSE] - 2 * fit[f.RAW]).max(), 0.01)

    def test_gains_losses_and_teacher_subset(self):
        import dense_position_report as report

        matches = {}
        for layout in report.e.LAYOUTS:
            matches[layout, report.t.initial.PROTECT] = {
                "search": {1, 2, 3},
                "reading": {1, 2},
            }
            for arm in (report.t.initial.SHAM, report.t.initial.PLAIN, report.n.OFF):
                matches[layout, arm] = {"search": {1, 4}, "reading": {1, 2, 4}}
        rows = report.initial_overlap(matches, {"search": {1, 3}, "reading": {4}})
        self.assertEqual(
            sum(x.endswith("| search | 1 | 2 | 1 | 1 | 0 |") for x in rows), 6
        )
        self.assertEqual(
            sum(x.endswith("| reading | 2 | 0 | 1 | 0 | 1 |") for x in rows), 6
        )
