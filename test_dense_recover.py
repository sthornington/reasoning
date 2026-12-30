import itertools
import unittest

import dense_recover_trial as v

p = v.p
f = p.f


class RecoverableDeletion(unittest.TestCase):
    def test_selection_changes_when_the_anchors_predict_loss(self):
        import numpy as np
        import torch

        # The first two columns carry a large reconstructible change and small novel change.
        y = torch.tensor(
            [[5, 0, 0], [0, 1, 0], [0, 3, 1], [0, 0, 0]], dtype=torch.float64
        )[:, :, None]
        raw = f.kernel(y, np.eye(3))
        residual = f.kernel(y, np.eye(3), np.eye(3)[:, :1])
        self.assertEqual(f.choose(raw, [2], 2), [1, 3])
        self.assertEqual(f.choose(residual, [2], 2), [0, 3])
        with self.assertRaises(ValueError):
            f.choose(residual, [3], 2)
        with self.assertRaises(ValueError):
            f.choose(residual, [1, 2], 3)

    def test_joint_cancellation(self):
        import numpy as np

        z = np.array([[10, 0], [-10, 0], [0, 2], [0, 0]], dtype="d")
        self.assertEqual(f.choose(z @ z.T, [], 3), [0, 1, 3])

    def test_principal_axes_and_views(self):
        import numpy as np

        g = np.random.default_rng(4829)
        x = g.normal(size=(256, 12))
        y = g.normal(size=(256, 6))
        w = f.metric(y)
        a, u = f.pca(x, w, rank=3)
        np.testing.assert_allclose(w @ x @ a, u, atol=1e-10)
        np.testing.assert_allclose(u.T @ u, np.eye(3), atol=1e-10)
        delta = x[:, :6]
        self.assertAlmostEqual(
            np.linalg.norm(w @ delta) ** 2, sum(f.losses(y, delta)) / 2
        )
        np.testing.assert_allclose(
            f.losses(y, delta), v.error(y.tolist(), (y + delta).tolist())
        )
        with self.assertRaises(ValueError):
            f.pca(x * 0, w, 3)

    def test_factors_keep_search_output(self):
        import numpy as np

        g = np.random.default_rng(48)
        a, b = f.names(0)
        left = g.normal(size=(4, f.FULL)).astype("<f2")
        right = g.normal(size=(f.HIDDEN, 4)).astype("<f2")
        keep = f.columns(range(2, 25))
        mats = f.factors(0, {a: left, b: right}, keep)
        z = g.normal(size=(7, f.WIDTH))
        np.testing.assert_allclose(
            (z @ mats[a].T) @ mats[b].T / 4,
            2 * (z @ left[:, keep].T) @ right.T,
            atol=1e-8,
        )
        self.assertEqual(p.PARAMS, 2631564288)
        self.assertEqual(p.SIZE, 1258392480)
        self.assertEqual(26 * (mats[a].size + mats[b].size), p.ADAPTER_PARAMS)

    def test_depends_on_verified_parent(self):
        jobs = [p.c.job(), p.native.job(), p.job()]
        for task in (v.TRACE, v.TOOLS, v.THINK):
            jobs.extend(v.jobs(task))
        self.assertEqual(len({j.marker for j in jobs}), 20)
        for a, b in itertools.pairwise(jobs):
            self.assertIn(a.marker, b.requires)
        self.assertEqual(jobs[-1].marker, v.marker(p.RESET, v.THINK))

    def test_mechanism_selection_never_sees_later_layers_or_tools(self):
        import dense_recover_early as early

        scores = {1: [7, 1, 2, 8], 2: [1, 3, 2, 1], 4: [9, 2, 2, 8], 8: [7, 0, 2, 8]}
        self.assertEqual(early.rank(scores), 1)
        self.assertEqual(set(early.MASKS), set(range(9)))
        jobs = list(early.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 28)
        for a, b in itertools.pairwise(jobs):
            self.assertIn(a.marker, b.requires)
        self.assertEqual(jobs[-1].marker, early.tool_marker(p.FIT, "reopen"))

    def test_advantage_needs_each_draw(self):
        import dense_recover_report as r

        outcomes = {
            k: {"unaided": {"draw0-x", "draw1-y"}}
            for k in (p.RAW_FIT, p.FIT, p.CONDITIONAL)
        }
        outcomes[p.FIT]["unaided"].update(["draw0-a", "draw0-b"])
        self.assertFalse(r.advanced(outcomes))
        outcomes[p.FIT]["unaided"].add("draw1-c")
        self.assertTrue(r.advanced(outcomes))
        outcomes[p.RAW_FIT]["unaided"].add("draw1-e")
        self.assertFalse(r.advanced(outcomes))
