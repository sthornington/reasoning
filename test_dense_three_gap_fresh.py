"""Count lost problems even when overall performance is unchanged."""

from itertools import pairwise
from unittest import TestCase

import dense_three_boundary_cases as base
import dense_three_gap_fresh_report as r

z = r.run


class FreshTest(TestCase):
    def test_errors_and_missing_replies(self):
        qs = z.panel.generate(z.SEED)[z.s.TEST]
        gold = [[q.uid, q.answer, 2, True, z.panel.t.DIRECT] for q in qs]
        parent = [v[:] for v in gold]
        for i, q in enumerate(qs[:3]):
            parent[i][1] = next(v for v in z.s.CODES[q.code] if v != q.answer)
        child = [v[:] for v in parent]
        child[1][3] = False
        child[2] = gold[2]
        child[3][1] = "?"
        out = {r.TEACHER: gold, z.fit.BASE: parent, z.fit.MATCH: child}
        lines = r.retention(qs, out, True)
        self.assertIn("| late | 1149 | 1148 | 1 | 1 | 3 | 1 | 1 |", lines)
        self.assertIn("| late | answer | 1152 | 1149 | 1149 | 3 | 1 | 1 |", lines)

    def test_score(self):
        qs = z.panel.generate(z.SEED)[z.s.TEST]
        self.assertEqual(z.s.CODES, base.s.CODES)
        self.assertEqual(len(qs), z.N)
        z.logic.profile.indices(qs)
        gold = [[q.uid, q.answer, 2, True, z.panel.t.DIRECT] for q in qs]
        changed = [a[:] for a in gold]
        changed[0][1] = ""
        kind = qs[0].kind
        model = z.fit.MATCH
        results = {r.TEACHER: gold, z.fit.BASE: gold, model: changed}
        lines = r.paired(qs, results, True)
        self.assertIn(f"| {kind} | {model} | 288 | 287 | 287 | 143 | 71 | 23 |", lines)
        self.assertIn(
            f"| {kind} | complete | {model} | 24 | 24 | 23 | 1 | 1 | 0 |", lines
        )
        self.assertFalse(
            any(
                "120B" in line
                for line in r.paired(qs, {z.fit.BASE: gold, model: changed}, False)
            )
        )

    def test_study_order(self):
        jobs = list(z.jobs())
        self.assertIn(z.fit.READY, jobs[0].requires)
        self.assertEqual(jobs[0].marker, z.READY)
        self.assertIn(z.repair.marker(z.repair.PILOT, z.fit.RESET), jobs[1].requires)
        self.assertEqual(jobs[-1].marker, z.DEST)
        for x, y in pairwise(jobs):
            self.assertIn(x.marker, y.requires)
        self.assertEqual(z.reference().N, 1152)
        self.assertEqual(z.reference().LIMIT, 24)
