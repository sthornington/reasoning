"""Test paired supervision without importing any data from the evaluation set."""

import unittest

import dense_polar_report as r

p = r.training


class Donor(unittest.TestCase):
    @staticmethod
    def prompts():
        return [
            "A month over 2",
            "B month over 3",
            "A month below 2",
            "B month below 3",
        ]

    def test_consistency_does_not_consult_truth_or_citations(self):
        rows = [[w + " 111 9.0", 9, True] for w in ("YES", "YES", "NO", "YES")]
        labels = p.paired(rows, self.prompts())
        self.assertEqual(
            [v[3:] for v in labels], [[1, 1, 1], [0, 1, 0], [1, -1, -1], [0, -1, 0]]
        )
        rows[0][0] = "YES 345 8.3"
        self.assertEqual(p.paired(rows, self.prompts()), labels)
        rows[0][2] = False
        self.assertTrue(all(v[-1] == 0 for v in p.paired(rows, self.prompts())))
        rows[0][2] = True
        rows[0][0] = "NO 111 9.0"
        rows[2][0] = "YES 222 7.0"
        self.assertEqual([v[-1] for v in p.paired(rows, self.prompts())], [-1, 0, 1, 0])
        other = self.prompts()
        other[2] += " changed"
        with self.assertRaises(ValueError):
            p.paired(rows, other)

    def test_isolation_and_dependencies(self):
        jobs = list(r.ready.sequence())
        for name in p.SOURCES:
            run = r.experiment.driver(name)
            group = list(r.experiment.jobs(name))
            self.assertEqual(len(group), 86)
            for w in group[:2]:
                self.assertIn(p.evidence(name), w.requires)
            for w in group[2:]:
                self.assertIn(name, w.command)
            for k in run.fit.FILES:
                for panel in run.PANELS:
                    test = run.panel(panel)
                    self.assertEqual(
                        test.marker(run.check.TEACHER),
                        r.ready.panel(panel).marker(run.check.TEACHER),
                    )
                    baseline = k + "-" + run.check.JOINT
                    self.assertEqual(
                        test.marker(baseline), r.ready.panel(panel).marker(baseline)
                    )
            jobs.extend(group)
        self.assertEqual(len({w.marker for w in jobs}), len(jobs))
        self.assertEqual(len({w.key for w in jobs}), len(jobs))

    def test_full_agreement_reproduces_supervised_weights(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Use the offline study image")
        rng = np.random.default_rng(19531)
        x = rng.normal(size=(p.n + 11, 15))
        step, q = rng.choice([-1, 1], size=(2, p.n))
        labels = np.column_stack([step, q, step * q])
        start = rng.normal(size=p.n)
        scale = np.ones(len(x))
        a = p.train_design(x, labels, start, scale)
        b = p.ready.design(x, labels, start, scale)
        for before, after in zip(a, b, strict=True):
            np.testing.assert_array_equal(before, after)
        labels[:4] = 0
        c = p.train_design(x, labels, start, scale)
        start[:4] += 1e5
        d = p.train_design(x, labels, start, scale)
        for before, after in zip(c, d, strict=True):
            np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(a[0][2], c[0][2])
        labels[0] = [1, 1, 1]
        with self.assertRaises(ValueError):
            p.train_design(x, labels, start, scale)

    def test_reversed_and_incomplete_pairs(self):
        labels = [1, -1, -1, 1, 0, 1, 0, -1]
        truth = [1, 1, -1, -1, -1, 1, 1, -1]
        self.assertEqual(r.audit_pairs(labels, truth), ({0: 1, 1: -1, 5: 1}, {0, 5}))
        labels[2] = 1
        with self.assertRaises(ValueError):
            r.audit_pairs(labels, truth)

    def test_matched_changes(self):
        self.assertEqual(r.changes({1, 2}, {2, 3, 4}, {1, 3, 5}), [3, 2, 1, 2, 2])
