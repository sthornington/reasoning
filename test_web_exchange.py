"""Test crossed interventions on the final projection and independent deployments."""

import unittest

import torch

import web_exchange as w


class WebChoice(unittest.TestCase):
    def test_keep_distinct_runs_and_dependencies(self):
        from pathlib import Path

        import identical_trials as it
        from campaign import Work

        jobs = [
            Work(task + "-" + role, Path(task + role), ())
            for role in ("selected", "alias")
            for task in (*it.TASKS, "short")
        ]
        self.assertEqual(
            it.filter_trials(jobs, "selected", ["alias"]), jobs[:4] + jobs[-1:]
        )
        self.assertEqual(it.filter_trials(jobs, "absent", ["alias"]), jobs)
        jobs.append(Work("external", Path("other"), (), (jobs[4].marker,)))
        self.assertEqual(it.filter_trials(jobs, "selected", ["alias"]), jobs)

    def test_exact_reversal(self):
        import web_reverse as r
        from web_reverse_report import compare

        base = [[1, 3, 5], [0, 2, 5]]
        self.assertEqual(r.reverse(base, [0, 1, 4]), [[3, 4, 5], [0, 2, 5]])
        self.assertRaises(ValueError, r.reverse, base, [0, 4, 1])
        self.assertRaises(ValueError, r.reverse, base, [0, 1, 3])
        self.assertEqual(compare({1, 2}, {2, 3}, {1, 3, 4}), [2, 2, 3, 1, 1, 1])

    def test_reversal_jobs(self):
        import campaign
        import web_reverse as r

        order = {j.key: i for i, j in enumerate(campaign.plan())}
        for guide in r.ARMS:
            trial = r.job(guide)
            self.assertLess(order[w.job().key], order[trial.key])
            for k in r.keys(guide):
                self.assertEqual(w.t.receipt(k), trial.marker)
                for name in (
                    "state-tool-direct",
                    "independent-direct",
                    "independent-deliberating",
                    "work-repeat",
                    "layer-reserve",
                ):
                    self.assertLess(order[trial.key], order[name + "-" + k])

    def test_pair_delta(self):
        original = torch.tensor([[1.0], [3.0], [5.0], [7.0]])
        changed = torch.tensor([[3.0], [6.0], [2.0], [8.0]])
        self.assertEqual(
            w.transplant(original, original, changed).tolist(),
            [[4.0], [5.0], [6.0], [4.0]],
        )
        self.assertRaises(
            ValueError, w.transplant, original[:-1], original[:-1], changed[:-1]
        )

    def test_same_shift_both_states(self):
        def scores(a, b):
            return [[a, True], [b, False]] * 24

        panel = {
            w.s.BASE: scores(1, -2),
            w.EARLY: scores(3, -1),
            w.LATE: scores(5, 2),
            w.BOTH: scores(8, 2),
            "base-paired": scores(5, 2),
            "early-paired": scores(6, 4),
        }
        shifts, tests = w.deltas(panel)
        self.assertEqual(shifts, ([2, 1], [4, 4], [7, 4], [1, -1]))
        self.assertEqual(tests, [(4, 4, 0, 0), (4, 4, 2, -2)])
        panel[w.LATE].pop()
        self.assertRaises(ValueError, w.deltas, panel)

    def test_prior_and_order(self):
        import campaign

        by_id = {j.key: i for i, j in enumerate(campaign.plan())}
        for k in (w.EARLY, w.LATE):
            self.assertEqual(w.t.receipt(k), w.DONE)
            for name in (
                "state-tool-direct",
                "independent-direct",
                "independent-deliberating",
                "work-repeat",
                "layer-reserve",
            ):
                self.assertLess(by_id[w.job().key], by_id[name + "-" + k])
        self.assertLess(by_id["preserve-14B"], by_id[w.job().key])
        self.assertLess(by_id["trajectory-14"], by_id["argument-14-14B"])
        self.assertLess(by_id["trajectory-14"], by_id["argument-14-8B"])
        for name in ("independent-deliberating", "layer-reserve"):
            position = by_id[name + "-track-14-local"]
            self.assertGreater(position, by_id["independent-direct-track-14-local"])
            self.assertLess(position, by_id["argument-14-14B"])
