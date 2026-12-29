"""Validate the training contrast and both perturbations of each unseen problem."""

import unittest
from collections import Counter

import campaign
import rule_invariant as m
import rule_invariant_report as report
import rule_rewrite as w
import rule_transplant as transplant


class Invariance(unittest.TestCase):
    def test_branch_selectivity_needs_both_effects_in_the_same_family(self):
        base = [1.0] * 96
        base[0] = -1.0
        v = {
            change: {branch: base[:] for branch in transplant.PATHS}
            for change in transplant.MASKS
        }
        v["Base"] = base
        v["Reverse rule"]["Instruction"] = [x - 2 for x in base]
        v["Reverse clues"]["Clues"] = [x - 1 for x in base]
        self.assertEqual(report.pathways(v), [12, 12, 12, 11, 11, 0])
        v["Equivalent"]["Instruction"][8] += 16
        v["Reverse rule"]["Clues"][16] += 9
        v["Reverse clues"]["Clues"][24:32] = [2.0] * 8
        self.assertEqual(report.pathways(v), [11, 10, 9, 11, 8, 0])
        v["Reverse clues"]["Clues"][24:32] = [-1, 2] * 4
        self.assertEqual(report.pathways(v)[-1], 1)
        v["Base"].pop()
        self.assertRaises(ValueError, report.pathways, v)

    def test_truth_and_role_reversal(self):
        for q in m.r.panels()["train"]:
            if q.domain != "logic":
                continue
            a = m.transform(q.prompt, complement=True)
            b = m.transform(q.prompt, complement=False)
            expect = m.f.names.solve(q.prompt)
            self.assertEqual(expect, m.f.names.solve(a))
            self.assertNotEqual(expect, m.f.names.solve(b))
            self.assertEqual(m.transform(a, complement=True), q.prompt)
            self.assertEqual(m.transform(b, complement=False), q.prompt)
        self.assertRaises(ValueError, m.transform, "Bad", complement=True)

    def test_training_fold(self):
        rows = []
        for j in range(19):
            first = 8 * j
            group = m.r.panels()["train"][first : first + 4]
            for i in (0, 2) if j < 17 else (0,):
                rows.extend(
                    m.f.expand([(q.uid, q.prompt, q.answer) for q in group[i : i + 2]])
                )
        rewrites, links = m.paired(rows)
        self.assertEqual(len(links), 1632)
        self.assertTrue(
            all(
                rows[i][1] != rewrites[j][1] and rows[i][1] == rewrites[i][1]
                for i, j in links
            )
        )
        self.assertRaises(ValueError, m.paired, rows[:-2])

    def test_matched_regularizers(self):
        import torch

        gen = torch.Generator().manual_seed(891)
        a, b = [
            torch.randn(12, 9, generator=gen, dtype=torch.float64) for _ in range(2)
        ]
        y = torch.randn(12, 4, generator=gen, dtype=torch.float64)
        sa, sb = torch.rand(2, 12, generator=gen, dtype=torch.float64) + 1
        u, v = m.differences(a, sa, b, sb, [(i, i ^ 1) for i in range(12)])
        torch.testing.assert_close(u.square().sum(), v.square().sum())
        check = (a / sa[:, None] - b / sb[:, None]) * (sa * sb).sqrt()[:, None]
        torch.testing.assert_close(u, check)
        ridge = 0.05
        fits = m.solve(a, y, u, v, ridge)
        diag = a.square().sum(0)
        penalty = torch.diag(ridge * diag.clamp_min(0.01 * diag.mean()) + 1e-10)
        for k, d in ((m.PLAIN, torch.zeros_like(u)), (m.TIED, u), (m.REVERSE, v)):
            mat = a.T @ a + penalty + m.PENALTY * d.T @ d
            expected = torch.linalg.solve(mat, a.T @ y).T
            torch.testing.assert_close(fits[k], expected)
            self.assertLessEqual((d @ fits[k].T).norm(), (d @ fits[m.PLAIN].T).norm())
        self.assertRaises(ValueError, m.differences, a, sa, b, -sb, [(1, 2)])
        self.assertRaises(ValueError, m.solve, a, y, u, v[:-1], ridge)

    def test_bytes_outside_rows(self):
        import numpy as np

        base = np.zeros(60, dtype=np.uint8)
        edited = base.copy()
        edited[12:16] = 1
        edited[24:28] = 1
        m.verify_bytes(base, edited, 8, 4, [1, 4])
        for index in (0, 11, 16, 23, 28, 59):
            bad = edited.copy()
            bad[index] = 2
            self.assertRaises(ValueError, m.verify_bytes, base, bad, 8, 4, [1, 4])
        self.assertRaises(ValueError, m.verify_bytes, base, base, 8, 4, [1, 4])

    def test_unseen_families(self):
        qs = w.questions()
        previous = {frozenset(m.f.names.roles(q.prompt)) for q in w.s.questions()}
        previous.update(
            frozenset(m.f.names.roles(q.prompt))
            for group in m.r.panels().values()
            for q in group
            if q.domain == "logic"
        )
        self.assertEqual(len(qs), 144)
        for i in range(0, 144, 12):
            self.assertNotIn(frozenset(m.f.names.roles(qs[i].prompt)), previous)
            for j in range(4):
                a, b, c = qs[i + j : i + 12 : 4]
                self.assertEqual(a.answer, b.answer)
                self.assertEqual(b.answer, c.answer)
                p, t, u = [m.f.names.CLAIM.findall(v.prompt) for v in (a, b, c)]
                self.assertEqual(sum(x != y for x, y in zip(p, t, strict=True)), 2)
                self.assertCountEqual(t, u)
                self.assertTrue(all(x != y for x, y in zip(t, u, strict=True)))
                self.assertEqual(len({x[0] for x in t}), 1)
        self.assertEqual(
            Counter(q.prompt.count("not ") for q in qs), {0: 48, 2: 48, 4: 48}
        )
        self.assertRaises(ValueError, w.verified, {})

    def test_activation_pairs_and_rollback(self):
        import torch

        for panel in transplant.PANELS.values():
            self.assertEqual(len(transplant.cases(panel)), 96)
        y = torch.arange(8 * 5 * 7).reshape(8, 5, 7)
        original = y.clone()
        pos = torch.arange(8), torch.arange(8) % 5
        for mask in (0, 1, 2, 4):
            f = transplant.exchange(pos, [2, 6], mask)
            swapped = f(None, (), y)
            self.assertTrue(torch.equal(y, original))
            self.assertTrue(torch.equal(f(None, (), swapped), original))
            expected = y.clone()
            for i in range(8):
                j = i ^ mask
                expected[i, i % 5, [2, 6]] = y[j, j % 5, [2, 6]]
            self.assertTrue(torch.equal(swapped, expected))
        self.assertRaises(ValueError, transplant.exchange, pos, [2, 6], 5)

    def test_report_rewrite_and_pair_losses(self):
        qs = w.questions()
        rows = [
            {"uid": q.uid, "pred": q.answer, "done": True, "correct": True} for q in qs
        ]
        self.assertEqual(report.frequency(qs, rows), [48, 0, 48, 0])
        base = report.scores.analyze(rows, w)
        rows[4].update(pred="", done=False, correct=False)
        trial = report.scores.analyze(rows, w)
        scores = {(24, m.TIED): trial, (768, m.f.BOTH): base}
        self.assertFalse(report.scores.refit_comparison(scores))
        scores[24, m.f.BOTH] = base
        lines = report.scores.refit_comparison(scores)
        self.assertIn(
            "Partial | 48 | 47 | 0 | 1 | 24 | 23 | 0 | 1 | 12 | 11 | 0 | 1",
            next(v for v in lines if "Partial" in v),
        )
        self.assertEqual(report.frequency(qs, rows)[0::2].count(47), 1)
        self.assertEqual(
            report.effects([1] * 96, [-1, 1] * 48),
            ["1.000", "+1.000", "+2.000", "+0.000", 0, 48],
        )

    def test_dependencies(self):
        jobs = list(campaign.plan())
        self.assertEqual(len(jobs), len({j.marker for j in jobs}))
        self.assertEqual(jobs.count(m.job()), 1)
        self.assertLess(jobs.index(m.job()), jobs.index(transplant.job()))
        self.assertLess(jobs.index(w.prepare()), jobs.index(transplant.job()))
        for k in m.FILES:
            self.assertEqual(m.t.receipt(k), m.DONE)
            tasks = [
                m.job(),
                w.s.direct.job(k),
                w.s.job(k, 24),
                w.job(k, 24),
                w.job(k, 768),
            ]
            indices = [jobs.index(t) for t in tasks]
            self.assertEqual(indices, sorted(indices))
            for i, t in enumerate(tasks[1:], 1):
                self.assertIn(tasks[i - 1].marker, t.requires)
        self.assertRaises(ValueError, w.job, "teacher", 24)
