import unittest

import dense_repair_year as r


class YearTransfer(unittest.TestCase):
    def test_counts_same_cases_across_wordings(self):
        key = "Both Search"
        variant = {
            "Familiar Search": {1, 2, 3, 4},
            "Reworded Search": {1, 2, 5},
            key: {1, 2},
        }
        base = {key: {2, 3, 4}}
        live = {key: {2}}
        wide = {key: {1, 3}}
        teacher = {key: {2, 3, 4}}
        self.assertEqual(
            r.compare("Search", variant, base, live, wide, teacher),
            (4, 3, 2, 1, 2, 1, 0, 2, 1, 3, 2, 1),
        )
        variant[key] = {1, 4}
        with self.assertRaises(ValueError):
            r.compare("Search", variant, base, live, wide, teacher)

    def test_rejects_tied_layout(self):
        scores = {
            (k, arm): {"Both Search": {1, 2} if arm == r.s.LEVEL else {1}}
            for k in r.u.LAYOUTS
            for arm in r.u.ORDER
        }
        self.assertTrue(r.passes(scores))
        scores[r.u.LAYOUTS[1], r.s.LEVEL] = {"Both Search": {4}}
        self.assertFalse(r.passes(scores))

    def test_replays_and_prerequisites(self):
        jobs = list(r.jobs())
        self.assertEqual(len(jobs), 10)
        self.assertEqual(len({x.key for x in jobs}), 10)
        for i, k in enumerate(r.u.LAYOUTS):
            prev = r.t.marker(r.PARENT, r.MODE)
            for job, arm in zip(jobs[i * 5 : (i + 1) * 5], r.u.ORDER, strict=True):
                self.assertIn(prev, job.requires)
                self.assertIn(r.u.marker(k, arm, r.v.TOOLS), job.requires)
                self.assertIn(r.u.marker(k, r.u.RESET, r.v.TOOLS), job.requires)
                self.assertEqual(job.command[-2:], (k, arm))
                prev = job.marker
        with self.assertRaises(ValueError):
            r.config("local/levels", "tools")

    def test_mixed_rank_controls(self):
        jobs = list(r.jobs(shared=True))
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({job.marker for job in jobs + list(r.jobs())}), 22)
        self.assertEqual(len({job.key for job in jobs + list(r.jobs())}), 22)
        scores = {
            (k, arm): {"Both Search": {1, 2} if arm == r.edits.SHARED else {1}}
            for k in r.u.LAYOUTS
            for arm in r.ADAPTERS
        }
        self.assertTrue(r.wins(scores))
        for n, k in enumerate(r.u.LAYOUTS):
            self.assertEqual(r.source(k, r.CALIBRATED), r.source(k, r.REOPEN))
            first = jobs[n * 6]
            self.assertIn(
                r.transfer.transfer.marker(k, r.transfer.f.LIVE, r.v.TOOLS),
                first.requires,
            )
            self.assertIn(r.t.marker(r.PARENT, r.MODE), first.requires)
            for j in range(1, 6):
                self.assertIn(jobs[n * 6 + j - 1].marker, jobs[n * 6 + j].requires)
        scores[r.u.LAYOUTS[0], r.edits.TOKEN] = {"Both Search": {1, 3}}
        self.assertFalse(r.wins(scores))
