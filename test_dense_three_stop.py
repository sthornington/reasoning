import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dense_three_gate_trial as trial
import dense_three_stop as stop
import dense_three_stop_report as report

g = trial.g


class StopTrace(unittest.TestCase):
    def test_two_continuations(self):
        row = [1, 17, 3, 23, 4, 38]
        both = [stop.b.LABELS[k] for k in ("YES", "NO")]
        for train in (False, True):
            a, b = stop.suffixes(row, both, train)
            self.assertEqual(a[3:-2], row)
            self.assertEqual([a[-2], b[-2]], both)
            self.assertEqual(a[:2], [2, 3 if train else both[0]])
        with self.assertRaises(ValueError):
            stop.suffixes(row, both[:1] * 2, False)
        with self.assertRaises(ValueError):
            stop.suffixes(row * 100, both, True)

    def test_scores_and_repeat(self):
        blob = stop.REC.pack(4, 2, 2) * 8
        self.assertEqual(stop.parse(blob), [(2, 2)] * 8)
        for invalid in [
            blob[:-1],
            stop.REC.pack(1, 2, 2) * 8,
            stop.REC.pack(float("nan"), 2, 1) * 8,
        ]:
            with self.assertRaises(ValueError):
                stop.parse(invalid)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results"
            path.write_bytes(blob * 2)
            self.assertEqual(stop.validate(path, stop.TEST, [[1]])[0], stop.parse(blob))
            for invalid in [blob, blob * 2 + b"!", blob + stop.REC.pack(1, 2, 3) * 8]:
                path.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    stop.validate(path, stop.TEST, [[1]])

    def test_masks_match_live_and_forced(self):
        with patch.object(report, "row", lambda *args: args):
            record = [(1, 2)] * 4 + [(-1, 5)] * 4
            cases = report.summarize("panel", [record, [(1, 2)] * 8], [(0, False)])
            self.assertEqual(cases[0][2:7], (1, 1, 0, 0, 1))
            self.assertEqual(cases[-1][2:7], (0, 1, 1, 0, 0))
            self.assertEqual(cases[-1][-2:], (1, 0))
            with self.assertRaises(ValueError):
                report.summarize("panel", [record], [(1, False)])
        text = stop.code()
        self.assertIn("for (int mask:{0,3,4,7,8,11,12,15})", text)
        self.assertIn("n-2, n-1, n", text)
        self.assertIn("Rollback failed", text)
        self.assertIn("Reverse exchange failed", text)

    def test_gate_fit(self):
        import numpy as np

        x = np.eye(6)[:2]
        groups = [np.array([v + 0.05 * x[0], v - 0.05 * x[1]]) for v in np.eye(6)[2:5]]
        delta = g.offsets(x, groups)
        self.assertTrue(np.allclose(x @ delta, 0))
        self.assertTrue(np.all(np.diag(delta[2:5]) < -9))
        self.assertTrue(np.allclose(delta[2:5] - np.diag(np.diag(delta[2:5])), 0))
        with self.assertRaises(ValueError):
            g.offsets(x, [*groups[:-1], groups[-1][:0]])

    def test_job_isolation_and_restore(self):
        _, train, swap = stop.jobs()
        self.assertEqual(train.marker, stop.TRACE)
        self.assertEqual(swap.marker, stop.READY)
        self.assertIn(train.marker, g.job().requires)
        for mode in trial.t.MODES:
            jobs = list(trial.jobs(mode))
            self.assertIn(g.READY, jobs[0].requires)
            self.assertEqual(len(jobs), len(g.ARMS) + 2)
            self.assertTrue(all(job.marker in jobs[-1].requires for job in jobs[:-1]))
            self.assertTrue(all(job.command[-3] == trial.SCRIPT.name for job in jobs))
            self.assertEqual(jobs[-1].marker, trial.stage().marker(mode, g.RESET))
            self.assertNotEqual(jobs[-1].marker, trial.t.marker(mode, g.RESET))
        self.assertIs(trial.t.w, stop.w)
        self.assertIs(trial.stage().w, g)


class SearchFailures(unittest.TestCase):
    def test_first_failed_stage(self):
        import dense_scale_lookup_steps as steps

        calls = [("facts", "topic"), ("web", "month")]
        for expected, (opening, actions) in zip(
            steps.STAGES,
            [
                ("web", calls[1:]),
                ("facts", [("facts", "other")]),
                ("facts", [calls[0], ("answer", "")]),
                ("facts", [*calls, calls[0]]),
                ("facts", [*calls, ("cutoff", "")]),
                ("facts", [*calls, ("answer", "")]),
                ("facts", [*calls, ("answer", "")]),
            ],
            strict=True,
        ):
            self.assertEqual(
                steps.failure(opening, calls, actions, expected == "success"), expected
            )
        with self.assertRaises(ValueError):
            steps.failure("web", calls, calls, True)
