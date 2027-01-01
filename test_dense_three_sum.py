"""Tests for preserving the question while moving one numerical change."""

import itertools
from unittest import TestCase

import dense_three_boundary_cases as base
import dense_three_sum_report as r

t = r.trial
f, c = t.fit, t.cases


class RemovalTest(TestCase):
    def test_equivalent_changes(self):
        for training in (True, False):
            original, shifted = c.original(training), c.questions(training)
            self.assertEqual(len(shifted), 1152)
            for q, z in zip(original, shifted, strict=True):
                left, right = (c.PATTERN.fullmatch(x.prompt) for x in (q, z))
                self.assertEqual(
                    int(left[5]) + int(left[7]), int(right[5]) + int(right[7])
                )
                self.assertEqual(
                    [i for i in range(1, 10) if left[i] != right[i]],
                    [] if q.limit == 1 else [5, 7],
                )
                self.assertEqual(q._replace(prompt=z.prompt), z)
            masked = c.transform([q._replace(answer="hidden") for q in original])
            self.assertEqual([q.prompt for q in masked], [q.prompt for q in shifted])
        self.assertFalse(
            {q.prompt for q in c.questions(True)}
            & {q.prompt for q in c.questions(False)}
        )
        with self.assertRaises(ValueError):
            c.transform(original + [original[0]])

    def test_targets(self):
        import numpy as np

        qs = base.questions()
        seen = {q.uid: i for i, q in enumerate(qs)}
        targets = f.targets([q._replace(answer="x") for q in qs], np.arange(len(qs)))
        expected = [
            [i, seen[q._replace(limit=1).uid], seen[q._replace(limit=2 - q.limit).uid]]
            for i, q in enumerate(qs)
            if q.kind == "inventory"
        ]
        np.testing.assert_array_equal(targets, expected)
        self.assertRaises(ValueError, f.targets, qs, np.arange(len(qs) - 1))

    def test_same_data_same_update(self):
        import numpy as np

        qs = [
            q
            for q in base.questions()
            if q.world == q.query == q.left == q.right == q.direction == 0
            and q.code == "word"
        ]
        self.assertEqual(len(qs), 6)
        idx = [i for i, q in enumerate(qs) if q.kind == "inventory"]
        rng = np.random.default_rng(245)
        h, a, u = (rng.normal(size=(6, w)) for w in (11, 4, 4))
        y = rng.normal(size=6)
        w = f.learn(h, a, u, (h[idx], a[idx], u[idx]), qs, y)[0]
        baseline = f.prev.solve(h, a, (y - (a * u).sum(1))[:, None], np.ones(6))[0]
        np.testing.assert_allclose(w, baseline, atol=1e-10)

    def test_must_change_answer(self):
        qs = c.original(False)
        gold = [q.answer for q in qs]
        lookup = {q.uid: q.answer for q in qs}
        ignore = [lookup[q._replace(limit=1).uid] for q in qs]
        self.assertEqual(r.measure(qs, gold, gold)[0], (768, 768, 384, 384, 384))
        self.assertEqual(r.measure(qs, gold, ignore)[0], (768, 384, 384, 0, 0))
        self.assertRaises(ValueError, r.measure, qs, gold, ignore[:-1])
        lines = r.comparisons(
            qs,
            {
                r.budget.stock_report.pairs.TEACHER: (gold, gold),
                f.LONG: (gold, ignore),
                f.SHIFT: (gold, gold),
            },
        )
        self.assertIn("| moved | both | 384 | 384 | 0 | 384 | 0 |", lines)

    def test_restore_first(self):
        jobs = {p: list(t.jobs(p)) for p in t.PANELS}
        for p, group in jobs.items():
            self.assertIn(f.READY, group[0].requires)
            self.assertEqual(group[-1].marker, t.marker(p, f.RESET))
            for earlier, later in itertools.pairwise(group):
                self.assertIn(earlier.marker, later.requires)
        self.assertIn(jobs[t.KNOWN][-1].marker, jobs[t.CHANGED][0].requires)
        self.assertIn(t.budget.marker(t.STOCK, f.RESET), jobs[t.STOCK][0].requires)
        self.assertIn(jobs[t.CHANGED][-1].marker, jobs[t.TOOLS][0].requires)
        self.assertRaises(ValueError, t.order, "invalid")
