from unittest import TestCase

import rule_vote_span as study


class SpanFit(TestCase):
    def test_gain_excludes_check_split_and_requires_positive_shifts(self):
        idx = list(range(13, 156, 18))
        base = {i: [3.0, 0.0] for i in idx}
        moved = {str(i): [1.0, 0.0] for i in idx}
        self.assertEqual(study.calibrate(idx, base, moved), 2.0)
        self.assertRaises(ValueError, study.calibrate, idx[1:] + [229], base, moved)
        for i in idx[:4]:
            moved[str(i)] = [3.0, 0.0]
        self.assertRaises(ValueError, study.calibrate, idx, base, moved)

    def test_scaling_and_weighted_output_svd(self):
        import numpy as np

        rng = np.random.default_rng(342)
        x = rng.standard_normal((30, 17)) * np.geomspace(0.001, 1, 17)
        g = x.T @ x
        a = rng.standard_normal((4, 17))
        b = rng.standard_normal((9, 4))
        k, u = rng.standard_normal(17), rng.standard_normal(9)
        zero, add, reverse, active, weight = list(study.factors(a, b, k, u, g))
        old = 2 * b @ a
        target = old + np.outer(u, k)
        np.testing.assert_allclose(zero[1] @ zero[0], old)
        np.testing.assert_allclose(add[1] @ add[0], target)
        np.testing.assert_allclose(reverse[1] @ reverse[0], old - np.outer(u, k))
        for (left, right), z, cov in ((active, x.T, g), (weight, np.eye(17), None)):
            self.assertEqual(left.shape, a.shape)
            self.assertEqual(right.shape, b.shape)
            exact = target @ z
            u, s, h = np.linalg.svd(exact, full_matrices=False)
            np.testing.assert_allclose(
                2 * right @ left @ z, (u[:, :4] * s[:4]) @ h[:4], atol=1e-10
            )
            expected = (s[4:] ** 2).sum() / (s**2).sum()
            self.assertAlmostEqual(
                study.residual(left, 2 * right, add[0], add[1], cov),
                expected,
                places=10,
            )
        self.assertLess(
            np.linalg.norm((2 * active[1] @ active[0] - target) @ x.T),
            np.linalg.norm((2 * weight[1] @ weight[0] - target) @ x.T),
        )
        self.assertLess(
            np.linalg.norm(2 * weight[1] @ weight[0] - target),
            np.linalg.norm(2 * active[1] @ active[0] - target),
        )

    def test_key_targets_and_zero_controls(self):
        import numpy as np
        import torch

        final = torch.eye(9, dtype=torch.float64)
        y, stats = study.key(final, final.T @ final * 2, [1, 2])
        np.testing.assert_allclose(y, [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(stats["other"], 0.0)
        self.assertAlmostEqual(stats["prefix"], (2 / 9) ** 0.5)

    def test_rollback_paths_and_dispatch(self):
        import campaign
        import rule_anchor_trial as t
        import rule_vote_finish as fin
        import rule_vote_unseen as u

        tasks = list(campaign.plan())
        positions = {j.key: i for i, j in enumerate(tasks)}
        self.assertEqual(len(positions), len(tasks))
        for arm in (*study.ARMS, study.reset):
            self.assertEqual(t.family(arm), (study, study.reset))
            self.assertIn("vote-check-" + arm, positions)
            self.assertIn("vote-independent-" + arm, positions)
            self.assertEqual(fin.STUDIES[arm], study)
            self.assertNotEqual(u.marker(arm), fin.marker(arm, "direct"))
            for panel in t.live.PANELS:
                self.assertIn(study.DONE, t.job(arm, panel).requires)
                self.assertNotEqual(
                    t.marker(arm, panel), t.marker(t.spaces.reset, panel)
                )
            if arm != study.reset:
                for panel in ("fresh", "locked"):
                    self.assertLess(
                        positions[t.job(study.PARENT, panel).key],
                        positions[t.job(arm, panel).key],
                    )
                self.assertIn(arm, u.ARMS)
        for study_jobs, fn in [
            (list(fin.attention_jobs(study)), lambda a: fin.marker(a, "direct")),
            (
                [j for j in u.jobs() if j.key.startswith("vote-independent-span-")],
                u.marker,
            ),
        ]:
            self.assertEqual(study_jobs[-1].marker, fn(study.reset))
            self.assertTrue(
                {fn(a) for a in study.ARMS}.issubset(study_jobs[-1].requires)
            )
