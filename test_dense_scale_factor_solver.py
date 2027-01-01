"""Verify signed single-input learning, guarded dimensions and independent jobs."""

from unittest import TestCase

import dense_scale_factor_trial as trial

d = trial.d
s = d.s


class SolverTest(TestCase):
    def test_recovery(self):
        import numpy as np

        rng = np.random.default_rng(422)
        idx = rng.permutation(24).reshape(6, 4)
        x = rng.normal(size=(24, 4, 176))
        history = rng.normal(size=(6, 4, 176))
        current = rng.normal(size=(24, 9))
        donor = rng.normal(size=(24, 9))
        pairs = s.learn(x, history, current, donor, idx, rank=6)
        for name, pair in pairs.items():
            positive = s.audit(x, idx, current, donor, pair, name)
            negative = s.audit(x, idx, current, donor, (-pair[0], pair[1]), name)
            self.assertLess(positive[0], 0.01)
            self.assertGreater(negative[0], 3.5)
            self.assertEqual(negative[1:], positive[1:])
            self.assertLess(max(s.protected(x, history, idx, pair)), 1.0e-20)
        self.assertRaises(
            ValueError, s.learn, x, history, current, donor, idx[:5], rank=6
        )
        self.assertRaises(
            ValueError, s.learn, x, history * 0, current, donor, idx, rank=6
        )
        self.assertRaises(
            ValueError, s.learn, x, history, current, current, idx, rank=6
        )

    def test_cost_and_roundtrip(self):
        import numpy as np

        rng = np.random.default_rng(901)
        base = {
            d.b.A: rng.normal(size=(4, 8)).astype("f2"),
            d.b.B: rng.normal(size=(5, 4)).astype("f2"),
        }
        left = rng.normal(size=(8, s.RANK))
        right = rng.normal(size=(s.RANK, 5))
        for sign in (0, 1, -1):
            mats = d.EXPAND.expand(base, sign * left, right)
            a, b = d.weights(mats)
            np.testing.assert_allclose(a, sign * left, rtol=0.001, atol=1.0e-7)
            np.testing.assert_allclose(b, right, rtol=0.001, atol=1.0e-7)
            expected = (
                base[d.b.A].T.astype(float) @ base[d.b.B].T.astype(float) / 2 + a @ b
            )
            found = mats[d.b.A].T.astype(float) @ mats[d.b.B].T.astype(float) / 8
            np.testing.assert_allclose(found, expected, atol=1e-12)

    def test_consistency(self):
        doc = {k: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0] for k in d.PLAN}
        d.validate(doc)
        doc["neggain"][1] = 0.1
        self.assertRaises(ValueError, d.validate, doc)
        self.assertRaises(ValueError, d.validate, {})

    def test_dependencies(self):
        jobs = list(trial.jobs())
        self.assertEqual(len(jobs), 30)
        self.assertEqual(len({j.marker for j in jobs}), 30)
        sources = [*d.h.jobs(), *d.jobs()]
        self.assertEqual(sources[-2].requires, (sources[1].marker,))
        for job in jobs:
            self.assertIn(d.READY, job.requires)
            self.assertIn(d.HELD, job.requires)
            self.assertIn(trial.SCRIPT.name, job.command)
            self.assertIn(d.ROOT, job.marker.parents)
            self.assertNotIn(job.marker, job.requires)

    def test_rule(self):
        import dense_scale_factor_file_report as r

        x = {"zero": (6, 2, 0), "copy": (6, 3, 1), "negcopy": (7, 1, 0)}
        y = {"zero": (5, 4), "copy": (5, 4)}
        controls = [True] * 5
        self.assertTrue(r.passes([x, x], y, controls, "copy"))
        self.assertFalse(r.passes([x, x], y | {"copy": (6, 3)}, controls, "copy"))
        for v in [(5, 4, 2), (9, 2, 1), (9, 3, 0)]:
            self.assertFalse(r.passes([x, x | {"copy": v}], y, controls, "copy"))
        controls[-1] = False
        self.assertFalse(r.passes([x, x], y, controls, "copy"))
        self.assertRaises(ValueError, r.passes, [x], y, controls, "copy")
        self.assertEqual(set(r.reporter().comparisons()), set(r.comparisons()))
        self.assertIs(r.reporter().trial.prior.prior, trial.source)

    def test_capture_contract(self):
        self.assertTrue(callable(d.tr.r.t.a.verify))
        self.assertIs(d.tr.r.t.a, d.h.bridge.r.t.a)
        self.assertEqual(d.h.stage().N, 1440)
        self.assertEqual(len(d.h.stage().DUP), 30)
        self.assertEqual(d.h.stage().DUP, d.tr.stage().REPEATS)

    def test_redundant_constraints(self):
        from unittest.mock import patch

        import numpy as np

        rows = np.array([[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 1.0, -3.0]])
        guard = np.eye(4)[[0, 1, 0, 1, 0, 0]]
        want = rows.copy()
        want[:, :2] = 0
        np.testing.assert_allclose(
            s.protected_complement(rows, guard), want, atol=1e-12
        )
        with patch.object(
            s.split, "remove", side_effect=np.linalg.LinAlgError("SVD did not converge")
        ):
            np.testing.assert_allclose(
                s.protected_complement(rows, guard), want, atol=1e-12
            )

    def test_control_depth(self):
        import dense_scale_factor_null_report as null

        self.assertIsNone(null.first(b"aaaa", b"aaaa", 2))
        self.assertEqual(null.first(b"aaaa", b"aaab", 2), 1)
        self.assertEqual(null.first(b"aaaa", b"bbaa", 2), 0)
        self.assertRaises(ValueError, null.first, b"a", b"ab", 2)
        jobs = list(null.test.jobs())
        self.assertIn(jobs[0].marker, jobs[1].requires)
        self.assertEqual(null.test.stage().REPEATS, d.tr.stage().REPEATS)
        self.assertIn("ba", d.a.SYMBOLS)

    def test_separate_panel_references(self):
        from unittest.mock import patch

        with (
            patch.object(trial.source.d, "deployment", return_value="early"),
            patch.object(d, "deployment", return_value="edit"),
        ):
            self.assertEqual(trial.deployment(trial.c.RESET), "early")
            self.assertEqual(trial.deployment(trial.c.BASE), "early")
            self.assertEqual(trial.deployment("copy"), "edit")
            for name in trial.MODES[2:]:
                self.assertEqual(trial.stage(name).t.deployment(trial.c.RESET), "early")
        self.assertTrue(
            all(
                k.marker.is_relative_to(trial.secondary.ROOT)
                for k in list(trial.jobs())[12:]
            )
        )

    def test_fresh_rule(self):
        import dense_scale_factor_fresh_report as fresh

        f = fresh.f
        scores = {
            f.c.BASE: (6, 1, 1),
            f.d.SOURCE: (5, 1, 1),
            "copy": (6, 2, 2),
            "negcopy": (7, 0, 0),
        }
        self.assertTrue(fresh.passes(scores))
        for v in [(5, 3, 3), (6, 1, 4), (6, 2, 1)]:
            self.assertFalse(fresh.passes(scores | {"copy": v}))
        prompts = f.generate(7193)[f.t.s.TEST]
        self.assertEqual(len(prompts), 384)
        self.assertEqual(len(d.p.groups(prompts)), 96)
        work = list(f.jobs())
        self.assertEqual(len(work), 18)
        self.assertEqual(len({k.marker for k in work}), 18)
        self.assertIn(work[8].marker, work[9].requires)
        self.assertIn(work[9].marker, work[10].requires)
        self.assertEqual(work[9].command[0], "./vllm-run")
