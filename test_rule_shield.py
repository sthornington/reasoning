import unittest

import numpy as np

import rule_shield as s
import rule_time_gate_trial as t


class ProtectionTests(unittest.TestCase):
    def test_single_step_optimal(self):
        rng = np.random.default_rng(48)
        x = rng.normal(size=(19, 17))
        target = rng.normal(size=(19, 5))
        q = rng.integers(16, size=(5, 17), dtype=np.int16)
        unit = rng.uniform(0.03, 0.09, size=q.shape)
        actual = s.solve(q, unit, x.T @ x, target.T @ x, 1)
        for i in range(5):
            errors = [np.sum(target[:, i] ** 2)]
            for j in range(17):
                if q[i, j] in (0, 15):
                    continue
                for v in (-1, 1):
                    errors.append(
                        np.sum((target[:, i] - x[:, j] * unit[i, j] * v) ** 2)
                    )
            error = np.sum((target[:, i] - x @ (actual[i] * unit[i])) ** 2)
            self.assertAlmostEqual(error, min(errors))

    def test_protection_changes_selected_feature(self):
        q = np.full((1, 2), 7, dtype=np.int16)
        unit = np.ones_like(q, dtype=float)
        x = np.array([[1.0, 0.7]])
        cross = x.copy()
        first = s.solve(q, unit, x.T @ x, cross, 1)
        protected = s.solve(q, unit, x.T @ x + np.diag([1.0, 0.0]), cross, 1)
        self.assertEqual(first.tolist(), [[1, 0]])
        self.assertEqual(protected.tolist(), [[0, 1]])

    def test_narrow_and_reversible(self):
        rng = np.random.default_rng(49)
        q = rng.integers(16, size=(24, 256), dtype=np.int16)
        u = rng.uniform(0.01, 0.15, size=q.shape)
        groups = [rng.normal(size=(23, 256)) for _ in s.SIZES]
        target = rng.normal(size=(23, 24))
        changes = s.propose(q, u, groups, target)
        self.assertEqual(set(changes), set(s.METHODS))
        np.testing.assert_array_equal(changes["protected"], -changes["opposite"])
        for k, d in changes.items():
            self.assertLessEqual(abs(d).max(), 1)
            self.assertLessEqual(abs(d).sum(1).max(), s.LIMIT)
            self.assertTrue(
                np.all((q + d >= 0) & (q + d <= 15) & (q - d >= 0) & (q - d <= 15))
            )
            if k != "opposite":
                costs = s.metrics(groups, target, u * d)
                n = 2 if k == "unprotected" else len(s.SIZES)
                self.assertLess(sum(v * v for v in costs[:n]), np.mean(target**2))

    def test_no_leakage_and_identical_runners(self):
        self.assertNotIn(s.r.marker("Fifth"), s.job().requires)
        with self.assertRaises(ValueError):
            s.trace.job("Fifth")
        for k in s.METHODS:
            self.assertIs(t.study_for(k), s)
            for task in t.TASKS:
                baseline = t.job("matched", task)
                job = t.job(k, task)
                self.assertEqual(job.command[:-2], baseline.command[:-2])
                self.assertIn(s.DONE, job.requires)
                self.assertNotEqual(job.marker, baseline.marker)
        for panel in s.trace.TRAIN:
            self.assertIn(s.trace.marker(panel), s.job().requires)
        with self.assertRaises(ValueError):
            t.study_for("missing")

    def test_capture_boundaries(self):
        _, code = s.trace.sources()
        self.assertEqual(code.count("capture.begin(Batch)"), 1)
        self.assertIn("if(controls) training(gain,batch,argv[3]);", code)
        for t0 in s.trace.TIMES:
            self.assertIn(f"t=={t0}", code)
        self.assertEqual(2 * 144 * len(s.trace.TIMES), s.SIZES[2])
        examples = [[[i], 1] for i in range(64)] + [[[1058, i], 2] for i in range(72)]
        s.trace.lesson.check(examples)
        examples[-1][0][0] = 123
        with self.assertRaises(ValueError):
            s.trace.lesson.check(examples)


class RepeatTests(unittest.TestCase):
    def test_recoveries_use_original_immediate_successes(self):
        from rule_shield_report import split

        arms = ({0, 1, 2}, {1, 2, 3}, {1, 2, 4}, {0, 1, 4})
        self.assertEqual(split(*arms, set(range(5))), [3, 1, 1, 3, 1, 1, 1, 1])
        self.assertEqual(split(*arms, {0, 1, 3}), [1, 0, 1, 2, 1, 0, 0, 1])
        with self.assertRaises(ValueError):
            split(*arms, {72})

    def test_recovery_uses_frozen_deployments(self):
        import rule_recovery as now
        import rule_sixth as later

        for k in later.STATIC:
            full, brief = later.job(k), now.job(k)
            self.assertIn(full.marker, brief.requires)
            self.assertEqual(full.command[:-2], brief.command[:-2])
            self.assertNotIn(later.marker("teacher"), brief.requires)
            self.assertNotEqual(full.marker, brief.marker)
        for k in (*later.SWAP, "teacher"):
            with self.assertRaises(ValueError):
                now.job(k)

    def test_family_exchange_keeps_variations_together(self):
        from rule_family_stats import grouped

        groups = [set(range(i, i + 6)) for i in (0, 6, 12)]
        self.assertEqual(grouped(groups, set(), groups[0]), [6, 0, 1, 0, 2, 1.0])
        self.assertEqual(grouped(groups, set(), {0, 6, 12}), [3, 0, 3, 0, 0, 0.25])
        self.assertEqual(grouped(groups, {1, 3}, {0, 4}), [2, 2, 0, 0, 3, 1.0])
        with self.assertRaises(ValueError):
            grouped([groups[0], groups[0]], {1}, set())
        with self.assertRaises(ValueError):
            grouped(groups, set(), {35})

    def test_sixth_panel_independence(self):
        import rule_family_stats as stats
        import rule_sixth as x

        self.assertEqual(len(stats.families(x)), 12)
        qs = x.questions()
        before = (*x.prior.t.PANELS.values(), x.prior)

        def groups(qs):
            return {frozenset(x.prior.s.f.names.roles(q.prompt)) for q in qs}

        self.assertEqual(len(qs), 144)
        self.assertFalse(
            groups(qs) & groups(q for panel in before for q in panel.questions())
        )
        self.assertEqual(len({q.prompt for q in qs}), 144)
        with self.assertRaises(ValueError):
            x.verified({"direct": [], "deliberating": []})

    def test_frozen_before_scoring(self):
        import rule_sixth as x

        self.assertIn(s.DONE, x.prepare().requires)
        for k in (*x.STATIC, *x.SWAP, "teacher"):
            job = x.job(k)
            self.assertIn(s.DONE, job.requires)
            self.assertIn(x.INPUTS, job.requires)
            self.assertNotIn(x.marker("teacher"), job.requires)
            if k in x.SWAP:
                self.assertIn(x.marker(x.SWAP[k]), job.requires)
                self.assertIn(x.marker("project"), job.requires)
        self.assertNotIn(x.marker("teacher"), s.job().requires)
        with self.assertRaises(ValueError):
            x.marker("protected", 24)


class ClueTests(unittest.TestCase):
    def test_protected_rule_reused_and_frozen(self):
        import rule_clue_fit as clue
        import rule_sixth

        self.assertEqual(clue.GATED, s.path("protected"))
        self.assertFalse(set(clue.METHODS) & set(rule_sixth.STATIC))
        self.assertIn(s.DONE, clue.job().requires)
        self.assertNotIn(rule_sixth.INPUTS, clue.job().requires)
        for k in clue.METHODS:
            self.assertIs(t.study_for(k), clue)
            for task in t.TASKS:
                self.assertIn(clue.DONE, t.job(k, task).requires)
                self.assertTrue(t.job(k, task).key.startswith("rule-clue-"))
                self.assertNotEqual(
                    t.job(k, task).marker, t.job("protected", task).marker
                )

    def test_same_protected_objective(self):
        import rule_clue_fit as clue

        rng = np.random.default_rng(417)
        q = rng.integers(0, 16, size=(3, 128))
        unit = rng.uniform(0, 0.1, size=(3, 128))
        groups = [rng.normal(size=(10, 128)) for _ in s.SIZES]
        y = rng.normal(size=(10, 3))
        expected = s.propose(q, unit, groups, y)["protected"]
        np.testing.assert_array_equal(clue.solve(q, unit, groups, y), expected)
