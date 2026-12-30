import io
import unittest
from unittest.mock import patch

import dense_survivor_fit as s

c = s.cap


class CompactForecast(unittest.TestCase):
    def test_collect_only_expected_width_and_replay(self):
        self.assertNotIn("8448", c.source())
        self.assertEqual(c.source().count("5888"), c.a.code().count("8448"))
        self.assertEqual(list(c.jobs())[-1].marker, c.marker(c.LAYOUTS[-1]))
        rows = [bytes([j % 251, 9, 2]) for j in range(768)]
        raw = b"".join(rows + rows[::64])
        ref = b"".join(x[1:] for x in rows[512:])
        with patch.object(c, "SIZE", 1), patch.object(c.n, "STRIDE", 2):
            out = io.BytesIO()
            c.split(io.BytesIO(raw), out, io.BytesIO(ref))
            self.assertEqual(out.getvalue(), bytes(x[0] for x in rows))
            for bad, source in (
                (raw, ref[::-1]),
                (raw[:-1] + b"x", ref),
                (raw + b"x", ref),
            ):
                with self.assertRaises(ValueError):
                    c.split(io.BytesIO(bad), io.BytesIO(), io.BytesIO(source))

    def test_reduced_rank_optimum(self):
        import torch

        rng = torch.Generator().manual_seed(521)

        def draw(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.float64)

        x, y, omega = draw(32, 12), draw(32, 11), torch.eye(12, dtype=torch.float64)
        a, b = s.solve(x, y, omega, rank=4)
        penalized = x.T @ x
        penalized.diagonal().add_(s.RIDGE * penalized.diagonal().mean())
        chol = torch.linalg.cholesky(penalized)
        projected = torch.linalg.solve_triangular(chol, x.T @ y, upper=False)
        u, w, vt = torch.linalg.svd(projected, full_matrices=False)
        optimum = torch.linalg.solve_triangular(
            chol.T, (u[:, :4] * w[:4]) @ vt[:4], upper=True
        )
        torch.testing.assert_close(a @ b, optimum)
        with self.assertRaises(ValueError):
            s.solve(x, y, omega, rank=30)
        with self.assertRaises(ValueError):
            s.solve(0 * x, y, omega, rank=4)

    def test_fit_uses_no_check_history(self):
        import numpy as np
        import torch

        g = np.random.default_rng(455)
        for positions in (1, 6):
            y = g.normal(size=(positions, 768, 9))
            y[:, 512:] = np.nan
            for paired in (False, True):
                z = s.transform(torch.as_tensor(y), s.weights(y, paired))
                self.assertAlmostEqual(float((z * z).sum()), 1 if positions == 1 else 2)
                self.assertTrue(torch.isfinite(z).all())

    def test_decision_rule_needs_both_controls(self):
        import dense_survivor_report as r

        u = r.u
        scores = {
            u.key(k, arm): {g: [0.9, 0.3 if arm == s.LIVE else 0.5] for g in u.m.SETS}
            for k in u.LAYOUTS
            for arm in s.ARMS
        }
        counts = {
            u.key(k, arm): int(arm == s.LIVE) for k in u.LAYOUTS for arm in s.ARMS
        }
        self.assertTrue(r.passed(scores, counts))
        scores[u.key(u.LAYOUTS[-1], s.LEVEL)]["reasoning"][1] = 0.3
        self.assertFalse(r.passed(scores, counts))
        scores[u.key(u.LAYOUTS[-1], s.LEVEL)]["reasoning"][1] = 0.4
        counts[u.key(u.LAYOUTS[0], s.WIDE)] = 1
        self.assertFalse(r.passed(scores, counts))

    def test_all_three_evaluations_have_baseline_and_restore(self):
        import dense_survivor_trial as u

        for mode in u.m.t.MODES:
            jobs = list(u.jobs(mode))
            self.assertEqual(len(jobs), 10 + int(mode == u.v.TRACE))
            self.assertEqual(len({x.marker for x in jobs}), len(jobs))
            for k in u.LAYOUTS:
                self.assertEqual(u.path(k, u.BASE), u.path(k, u.RESET))
                self.assertEqual(len({u.path(k, arm) for arm in u.ORDER}), 4)
                for arm in u.ORDER:
                    self.assertIn(u.marker(k, arm, mode), [x.marker for x in jobs])

    def test_aggregates_resolve_model_to_fit(self):
        import dense_survivor_report as r

        fake = {
            s.key(k, arm): [[0.12345, 0.98765]] * 26
            for k in c.LAYOUTS
            for arm in s.ARMS
        }
        with (
            patch.object(s, "DONE") as done,
            patch.object(r.u, "DONE") as trials,
            patch.object(s, "records", return_value={"losses": fake}),
        ):
            done.exists.return_value = True
            trials.exists.return_value = False
            lines = r.report(None)
        self.assertEqual(sum("| 0.12345 | 0.98765 |" in line for line in lines), 6)
