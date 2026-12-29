from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import rule_anchor_trial as trial
import rule_rank_sort as r


class RankSelection(TestCase):
    def test_deployment_order_and_separate_rollback(self):
        jobs = list(trial.deployments(r, trial.RANK_RESET))
        self.assertEqual(len({x.marker for x in jobs}), 15)
        self.assertIn(r.anchor.DONE, r.job().requires)
        for key in r.ARMS:
            for panel in trial.PANELS:
                task = trial.job(key, panel)
                self.assertIn(r.DONE, task.requires)
                self.assertIn(trial.marker("plain", panel), task.requires)
                if panel == "fresh":
                    self.assertIn(trial.marker(trial.RANK_RESET, panel), task.requires)
                    self.assertNotIn(trial.marker(trial.RESET, panel), task.requires)
                if panel in trial.live.PANELS:
                    self.assertIn(
                        task.marker, trial.job(trial.RANK_RESET, panel).requires
                    )
                if panel == "locked":
                    self.assertIn(
                        trial.holdout.marker(trial.holdout.TEACHER), task.requires
                    )
        self.assertRaises(ValueError, trial.job, trial.RANK_RESET, "locked")

    def test_energy_is_per_example_then_per_skill(self):
        import torch

        v = torch.eye(4, dtype=torch.double)
        x = torch.stack([v[0], v[1], v[1], v[1]])
        cov = r.moment(x, [1, 3])
        self.assertTrue(torch.equal(cov, (v[:2].T @ v[:2]) / 2))
        rev = cov.flip((0, 1))
        scores = r.contrast({k: cov if k in r.TRANSFER else rev for k in r.SKILLS})
        self.assertTrue(torch.equal(scores, cov - rev))
        self.assertRaises(ValueError, r.contrast, {})
        self.assertRaises(ValueError, r.moment, x, [1, 2])
        self.assertRaises(ValueError, r.moment, x * 0, [1, 3])

    def test_selected_energy_and_matched_norm(self):
        import torch

        g = torch.Generator().manual_seed(768)
        for _ in range(8):
            a, b = [
                torch.randn(s, generator=g, dtype=torch.double)
                for s in ((4, 64), (24, 4))
            ]
            q, w = r.thin(a, b)
            self.assertTrue(torch.allclose(b @ a, q @ w))
            diff = (
                r.moment(torch.randn(32, 4, generator=g, dtype=torch.double), [12, 20])
                - torch.eye(4, dtype=torch.double) / 4
            )
            axes = r.directions(w, diff, [-1, 1])
            changes, ratios, err = r.compress(q, w, axes)
            score = {k: (v.T @ diff @ v).trace().item() for k, v in axes.items()}
            self.assertEqual(max(score, key=score.get), "sorted")
            self.assertEqual(min(score, key=score.get), "opposite")
            self.assertAlmostEqual(ratios["matched"], ratios["sorted"], delta=0.001)
            self.assertEqual(max(ratios, key=ratios.get), "magnitude")
            by_name = {k: b @ a for k, (a, b) in changes.items()}
            self.assertAlmostEqual(
                float(
                    (by_name["sorted"] + by_name["opposite"] - b @ a).norm()
                    / (b @ a).norm()
                ),
                err,
                places=8,
            )
            self.assertLess(err, 0.001)
            # An invertible change of coordinates in the original adapter must
            # leave the energy-optimal weight change invariant.
            z = torch.diag(torch.tensor([2.0, 3.0, 4.0, 5.0], dtype=torch.double))
            qa, wa = r.thin(z @ a, b @ z.inverse())
            rot = qa.T @ q
            u = r.directions(wa, rot @ diff @ rot.T, [1, 1])["sorted"]
            v = axes["sorted"]
            self.assertTrue(torch.allclose(qa @ u @ u.T @ wa, q @ v @ v.T @ w))

    def test_substitution_respects_prediction_boundary_and_rollback(self):
        import torch

        layer = torch.nn.Linear(4, 4, bias=False)
        model = [SimpleNamespace(mlp=SimpleNamespace(down_proj=layer))]
        inputs = torch.ones(2, 4, 4)
        batch = r.m.nt.transfer.batch(
            [([1, 2], [3, 4, 2]), ([1, 2, 3], [4, 2])], 0, "cpu"
        )
        self.assertEqual(tuple(batch[0].shape), tuple(inputs.shape[:2]))
        full = [(torch.eye(4), torch.eye(4))]
        partial = [(torch.eye(4)[:2], torch.eye(4)[:, :2])]
        original = layer(inputs)
        with (
            patch.object(r, "SITES", [0]),
            patch.object(r.m.base.core, "layers_of", return_value=model),
        ):
            with r.substitute(None, batch, full, partial, "prompt"):
                first = layer(inputs) - original
            with r.substitute(None, batch, full, partial, "response"):
                second = layer(inputs) - original
        self.assertTrue(torch.allclose(first + second, inputs.new_tensor([4, 4, 2, 2])))
        self.assertTrue(
            torch.allclose(
                first[:, :, 2], inputs.new_tensor([[0, 2, 2, 2], [0, 0, 2, 2]])
            )
        )
        self.assertTrue(torch.equal(layer(inputs), original))
