"""Intervention equivalence, rollback and source-only ranking."""

import unittest
from types import SimpleNamespace

import torch

import writer_sites as s


class Sites(unittest.TestCase):
    def test_replacement(self):
        def layer():
            return SimpleNamespace(
                mlp=SimpleNamespace(
                    gate_proj=torch.nn.Linear(10, 12, bias=False),
                    up_proj=torch.nn.Linear(10, 12, bias=False),
                    down_proj=torch.nn.Linear(12, 10, bias=False),
                )
            )

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(82)
            layers = [layer() for _ in range(4)]
            engine = SimpleNamespace(
                model=SimpleNamespace(model=SimpleNamespace(layers=layers))
            )
            x = torch.randn(5, 7, 12)
            donor = [torch.randn(10, 12) for _ in layers]

            def run():
                return torch.stack([l.mlp.down_proj(x) for l in layers])

            start = run()
            with s.intervene(engine, donor, [0, 2], activation=True):
                swapped = run()
                self.assertTrue(torch.equal(swapped[1::2], start[1::2]))
                self.assertFalse(torch.equal(swapped[::2], start[::2]))
            self.assertTrue(torch.equal(start, run()))
            with s.intervene(engine, donor, [0, 2], activation=False):
                self.assertTrue(torch.equal(run(), swapped))
            self.assertTrue(torch.equal(start, run()))
            for act in (True, False):
                with (
                    self.assertRaises(ValueError),
                    s.intervene(engine, donor, [0, 0], activation=act),
                ):
                    pass
                with (
                    self.assertRaises(RuntimeError),
                    s.intervene(engine, donor, [0, 1], activation=act),
                ):
                    raise RuntimeError("interrupt")
                self.assertTrue(torch.equal(start, run()))

    def test_groups(self):
        layers = []
        for i in range(26):
            v = torch.tensor([[1, i + 1], [1, 0], [1, -i - 1]])
            layers.append((v @ v.T).tolist())
        ids = s.groups(layers)
        self.assertEqual(ids["high"], list(range(25, 19, -1)))
        self.assertEqual(ids["low"], list(range(5, -1, -1)))
        self.assertEqual(ids["last"], list(range(20, 26)))
        self.assertRaises(ValueError, s.groups, layers[1:])

    def test_plan(self):
        import campaign

        jobs = list(campaign.plan())
        for n in s.t.WIDTHS:
            self.assertLess(jobs.index(s.e.job(n)), jobs.index(s.job(n)))
            self.assertIn(s.s.marker(n, False), s.job(n).requires)
