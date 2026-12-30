from types import SimpleNamespace
from unittest import TestCase

import dense_shared as s


class Shared(TestCase):
    def test_excludes_failed_rows(self):
        import torch

        x = torch.eye(16).reshape(2, 8, 16)
        x[1] *= 50
        chosen = torch.zeros((2, 8), dtype=torch.bool)
        chosen[0, :4] = True
        b, c = s.spaces(x, chosen)
        self.assertTrue(torch.allclose(b.T @ c, torch.zeros(4, 4), atol=1e-6))
        self.assertEqual(s.fraction(x, b), [[1.0] * 4 + [0.0] * 4, [0.0] * 8])
        with self.assertRaises(ValueError):
            s.spaces(x, ~torch.ones_like(chosen))

    def test_exchange_only_shared_projection(self):
        import torch

        idx = torch.tensor([[1, 3, 0, 2], [2, 5, 3, 2]]).T
        b, c = torch.eye(8).chunk(2, dim=1)
        z = torch.arange(32).reshape(4, 8).float()
        main, ctrl = s.exchange(z, idx, b, c)
        self.assertTrue(torch.equal((z + main)[idx[0]] @ b, z[idx[2]] @ b))
        self.assertTrue(torch.equal(main @ c, torch.zeros(4, 4)))
        self.assertTrue(torch.equal(ctrl @ b, torch.zeros(4, 4)))
        self.assertTrue(torch.equal(main.norm(dim=1), ctrl.norm(dim=1)))

    def test_preserves_rank_scale(self):
        import numpy as np

        rng = np.random.default_rng(93)
        x, y, a, b = [
            rng.normal(size=shape).astype("<f2")
            for shape in ((4, 12), (9, 4), (4, 12), (9, 4))
        ]
        l, r = s.f.f.names(s.d.SITE)
        before = {l: x, r: y, "fixed": x}
        mat = s.add_rows(before, a, b)
        actual = mat[r].astype(float) @ mat[l]
        self.assertTrue(
            np.allclose(actual, 2 * y.astype(float) @ x + b.astype(float) @ a)
        )
        self.assertTrue(np.array_equal(mat["fixed"], x))
        self.assertEqual(before[l].shape, (4, 12))

    def test_full_replay(self):
        import torch

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = SimpleNamespace(down_proj=torch.nn.Identity())

            def forward(self, x):
                return (self.mlp.down_proj(x), None)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList(
                    [Block() for _ in range(s.d.SITE + 1)]
                )

            def forward(self, input_ids, use_cache):
                x = torch.nn.functional.one_hot(input_ids, 8).float()
                return SimpleNamespace(last_hidden_state=self.layers[-1](x)[0])

        model = SimpleNamespace(model=Model(), lm_head=torch.nn.Identity())
        engine = SimpleNamespace(model=model)
        ids = torch.tensor([[1, 3], [4, 2]])
        idx = torch.tensor([[0, 0, 1, 1, 1, 2]]).T
        batch = (ids, torch.arange(2), torch.arange(2), torch.tensor([1, 2]), idx)
        x, h, base = s.forward(engine, batch)
        self.assertTrue(torch.equal(x, h))
        rows = s.replay(engine, batch, h, base, {"flip": h.flip(0) - h})
        self.assertEqual(base, [[2.0, True, True]])
        self.assertEqual(rows, {"flip": [[-2.0, False, False]]})
        self.assertFalse(model.model.layers[-1]._forward_hooks)
        self.assertFalse(model.model.layers[-1].mlp.down_proj._forward_pre_hooks)

    def test_rejects_invalid_results(self):
        with self.assertRaises(ValueError):
            s.validate_scores([])
        with self.assertRaises(ValueError):
            s.validate_scores([[[float("nan"), True, False]] * 8] * 6)


class SharedTrial(TestCase):
    def test_grades_by_pair_and_counts_exchanges(self):
        import dense_shared_report as report

        old = [[[0.5, False, True], [0, True, True]]]
        new = [[[1.5, True, False], [0, False, False]]]
        ref = [[[1.0, True, True], [0, False, False]]]
        self.assertEqual(report.measure(new, old, ref, [0]), (1, 1, 1, 2, 1, 0, 0.5))
        changes = {"base": ref, s.SHARED: old, "orthogonal": new, s.TOKEN: ref}
        self.assertEqual(report.swap_stats(changes, [0]), (1, 0, 0.5, 0.5, 0))

    def test_deployment_controls_must_beat_in_both_layouts(self):
        import dense_contrast_report as report

        scores = {
            (k, arm): int(arm == s.SHARED)
            for k in s.f.LAYOUTS
            for arm in report.t.transfer.ORDER
        }
        self.assertTrue(report.shared_wins(scores))
        scores[s.f.LAYOUTS[0], s.NEGATIVE] = 1
        self.assertFalse(report.shared_wins(scores))

    def test_uses_shared_files_in_separate_trials(self):
        import dense_contrast_trial as t

        jobs = list(t.transfer.jobs(t.v.TOOLS))
        self.assertEqual(len(jobs), 10)
        self.assertEqual(len({job.marker for job in jobs}), 10)
        for i in (0, 5):
            self.assertIn(s.DONE, jobs[i].requires)
            self.assertIn(jobs[i + 3].marker, jobs[i + 4].requires)
            self.assertEqual(jobs[i].command[-4], "shared")
            self.assertEqual(jobs[i + 4].command[-2], s.f.LIVE)
        self.assertFalse(
            {x.marker for x in jobs} & {x.marker for x in t.jobs(t.v.TOOLS)}
        )

    def test_verified_tool_dispatch(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import dense_contrast_trial as t

        k = s.f.LAYOUTS[0]
        with TemporaryDirectory() as tmp:
            for study in [t.contrast, t.transfer]:
                for method in (study.ORDER[0], s.f.LIVE):
                    dep = Path(tmp)
                    cfg = {"adapter": "sha", "model": "sha"}
                    with (
                        patch.object(study, "ROOT", dep),
                        patch.object(study, "config", return_value=cfg),
                        patch.object(t, "checksum", return_value="sha"),
                        patch.object(t.v.t, "evaluate") as run,
                    ):
                        study.run(k, method, t.v.TOOLS)
                        path = (
                            t.f.path(k, method)
                            if method == s.f.LIVE
                            else study.study.adapter(k, method)
                        )
                        self.assertEqual(run.call_args.args[4], path)
                        self.assertEqual(run.call_args.args[3].parent, dep)
