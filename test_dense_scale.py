from unittest import TestCase
from unittest.mock import patch

import dense_scale_trial as t

e = t.e
f = e.fit


class SharedScales(TestCase):
    def test_endpoint_sampling_and_example_weights(self):
        import torch

        for n in (1, 6, 16, 17, 512, 768):
            idx = f.sample_positions(n)
            self.assertEqual([0, n - 1], [idx[0], idx[-1]])
            self.assertEqual(idx, sorted(set(idx)))
            self.assertEqual(len(idx), min(n, 16))
        with self.assertRaises(ValueError):
            f.sample_positions(0)
        self.assertEqual(
            float(f.average(torch.tensor([1.0, 9.0, 9.0]), torch.tensor([0, 1, 1]), 2)),
            5.0,
        )
        with self.assertRaises(ValueError):
            f.average(torch.ones(2), torch.tensor([0, 2]), 3)

    def test_scale_field_is_relocated_by_group(self):
        import torch

        a = [[0, 2, 3], [1, 3]]
        b = [[0, 1, 2], [0, 2]]
        data = torch.tensor([[[1.01, 1.0, 0.95, 1.03]], [[1.0, 0.90, 1.0, 0.98]]])
        moved = e.move(data, a, b)
        expected = torch.tensor([[[1.01, 0.95, 1.03, 1.0]], [[0.90, 1.0, 0.98, 1.0]]])
        self.assertTrue(torch.equal(moved, expected))
        self.assertTrue(torch.equal(e.move(moved, b, a), data))
        rotated = e.move(data, a, b, True)
        self.assertTrue(torch.equal(rotated.sort().values, moved.sort().values))
        self.assertFalse(torch.equal(rotated, moved))
        for mapping in [[[0, 1], [0, 2]], [[1, 1, 2], [0, 2]], [[0, 1, 2], [2, 4]]]:
            with self.assertRaises(ValueError):
                e.move(data, a, mapping)
        with self.assertRaises(ValueError):
            e.move(data * 2, a, b)

    def test_scale_rounding_and_derivative(self):
        import torch

        code = torch.tensor([[[5, -3], [1, 2]]], dtype=torch.int16)
        base = torch.tensor([[0.03125, -0.09375]])
        gain = torch.tensor([[1.052103, 0.914321]], requires_grad=True)
        mat = f.matrix(code, base, gain, torch.float32)
        true_scale = (base * gain.detach()).half().float()
        self.assertTrue(torch.equal(mat, (true_scale[:, :, None] * code).flatten(1)))
        mat.sum().backward()
        self.assertTrue(torch.equal(gain.grad, base * code.sum(2)))

    def test_failed_intervention_restores_module(self):
        from types import SimpleNamespace

        import torch

        gain = torch.ones(1, 1, 1)
        code = torch.ones(1, 1, 2)
        down = torch.nn.Linear(2, 1, bias=False)
        layer = SimpleNamespace(mlp=SimpleNamespace(down_proj=down))
        with (
            patch.object(f.q.core, "layers_of", return_value=[layer]),
            self.assertRaises(ValueError),
            f.intervention(None, [(code, torch.ones(1, 1))], gain),
        ):
            self.assertEqual(float(layer.mlp.down_proj(torch.ones(1, 2))), 2.0)
            raise ValueError("inject")
        self.assertIs(layer.mlp.down_proj, down)

    def test_all_files_and_reopens(self):
        done = set()
        for k in f.CUTS:
            export = e.job(k)
            self.assertEqual(set(export.requires), set(map(f.marker, f.CUTS)))
            done.add(export.marker)
        for mode in (t.v.TOOLS, t.v.THINK):
            jobs = list(t.jobs(mode))
            self.assertEqual(len(jobs), 8)
            for job in jobs:
                k, arm, m = job.command[-3:]
                self.assertEqual(m, mode)
                self.assertEqual(job.marker, t.marker(k, arm, mode))
                self.assertIn(t.i.marker(k, t.i.BARE, mode), job.requires)
                self.assertIn(job.requires[1], done)
                if mode == t.v.THINK:
                    self.assertIn(t.marker(k, t.RESET, t.v.TOOLS), job.requires)
                done.add(job.marker)
        self.assertEqual(len(done), 18)

    def test_response_partition_includes_every_lost_pair_once(self):
        from dense_scale_report import reactions

        records = []
        for j, pair in enumerate(
            [("a", "b"), ("A", " a "), ("c", "b"), ("d", "f"), ("", "")]
        ):
            for n, token in enumerate(pair):
                records.append(
                    {
                        "uid": f"p{j}-{n}",
                        "done": j != 4,
                        "pred": token,
                        "correct": token.strip().lower() == "ab"[n],
                    }
                )
        shared = {f"p{i}" for i in range(5)}
        self.assertEqual(reactions(records, shared, {"p0"}), [5, 1, 1, 1, 1, 1])
        with self.assertRaises(ValueError):
            reactions(records, shared, set())
        with self.assertRaises(ValueError):
            reactions(records[1:], shared, {"p0"})
