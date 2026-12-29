"""Tests for separating token input, output and first-turn effects."""

import io
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import campaign
import verb_factor as f
import verb_factor_report as r


class TestRoles(unittest.TestCase):
    def test_ties_and_raw_scores(self):
        self.assertEqual(f.winner([1, 1, 1, 90]), 90)
        self.assertEqual(f.winner([1, 1, -2, 90]), 1488)
        self.assertRaises(ValueError, f.winner, [1, 0, 1, 1488])
        self.assertRaises(ValueError, f.winner, [float("nan"), 0, 1, 90])
        p = f.Probe.__new__(f.Probe)
        p.metrics = []
        p.process = SimpleNamespace(
            stdout=io.BytesIO(b"SCORE -0x1p+2 0x1.8p+1 0x0p+0 2\nOK\n")
        )
        self.assertEqual(p.line(), "OK")
        self.assertEqual(p.metrics, [[-4, 3, 0, 2]])

    def test_same_opening_and_rollback(self):
        model = SimpleNamespace(metrics=[])
        calls = []

        def fake(server, mode, panels):
            calls.append(mode)
            self.assertEqual(mode[-1], "8")
            server.metrics.extend([[5, -2, 1, 0] for _ in range(240)])
            ans = {}
            tokens = {}
            for label, n in zip(f.t.LABELS, [96, 144], strict=True):
                ans[label] = {"rows": [0] * n}
                tokens[label] = [[(19267, 2)] * n]
            if len(calls) == 16:
                tokens["first"][0][0] = (19267, 7, 2)
            return ans, tokens

        with patch.object(f.s, "trial", side_effect=fake):
            trials = f.compare(model, "prior")
            f.check_scores(trials, 240)
            self.assertRaises(ValueError, f.compare, model, "prior")
        bad = deepcopy(trials)
        bad["5"]["scores"][1][0] += 0.5
        self.assertRaises(ValueError, f.check_scores, bad, 240)
        for arm in ("4", "7"):
            trials[arm]["scores"][1][2] += 0.5
        self.assertRaises(ValueError, f.check_scores, trials, 240)

    def test_matched_evidence_removes_constant_preference(self):
        qs = f.panels("prior")["second"]

        def make(q, bias):
            a = 4 if q["need"] == "catalog" else -3
            b = 4 if q["need"] == "web" else -3
            return [a + bias, b, 0, 2]

        a, b = [r.contrasts(qs, [make(q, bias) for q in qs]) for bias in (0, 10)]
        self.assertEqual(a[:6], [24, 24, 24, 24, 24, 14])
        self.assertEqual(b[:6], [24, 0, 0, 0, 0, 14])
        self.assertRaises(
            ValueError, r.contrasts, qs[:24], [make(q, 0) for q in qs[:24]]
        )

    def test_aggregate_counts_teacher_solutions_lost(self):
        scores = {
            k: {
                "first": {"first": 3, "tools": set(), "pairs": set(), "reading": set()},
                "second": {
                    "first": set(),
                    "minimal": set(),
                    "pairs": set(),
                    "reading": set(),
                },
            }
            for k in f.MODES
        }
        q = f.panels("prior")["second"][0]
        scores["0"]["second"]["minimal"].add((q["name"], q["condition"], q["above"]))
        data = {"trials": {k: {"scores": [[1, 2, 0, 2]] * 240} for k in f.MODES}}
        rows, select, inter = r.analyze("prior", "Test", scores, data, scores["0"])
        self.assertEqual((len(rows), len(select), len(inter)), (7, 4, 1))
        self.assertIn("| Output, token | 3 | 0 | 0 | 1 | 0 | 1 |", rows[5])

    def test_jobs_are_independent_of_teacher_replies(self):
        jobs = list(campaign.plan())
        self.assertIn("rows.inspect(mode", f.program())
        for n in f.s.r.vote.slots.SIZES:
            for panel in f.SIZES:
                job = f.job(n, panel)
                self.assertEqual(jobs.count(job), 1)
                parent = f.s.job(n) if panel == "prior" else f.t.job(f"{n}-matched")
                self.assertEqual(job.requires, (parent.marker,))
                self.assertLess(jobs.index(parent), jobs.index(job))
