import unittest

import torch

import compact_lora as c
import compact_lora_trial as t


class CompactLoRA(unittest.TestCase):
    def test_remap_without_original_indices(self):
        layout = [[6, 0, 5, 3, 4, 1, 2]]
        keep = [[0, 1, 3, 6]]
        selection = c.remap(layout, keep, 2)
        self.assertEqual(selection["source"], [[3, 0]])
        self.assertEqual(c.remap(layout, keep, 2), selection)
        self.assertEqual(len(set(selection["random"][0])), 2)
        self.assertRaises(ValueError, c.remap, layout, [[0, 1, 2, 3]], 2)
        self.assertRaises(ValueError, c.remap, layout, [[0, 1, 1, 6]], 2)
        self.assertRaises(ValueError, c.remap, layout, keep, 4)

    def test_effect_on_column_support(self):
        torch.manual_seed(3)
        idx = torch.tensor([[7, 0, 3]])
        a, b = c.d.init(idx, "cpu")[0]
        factors = c.d.padded([(a, torch.randn_like(b))], idx, 12)[0]
        w = torch.randn(c.d.HIDDEN, 12).bfloat16()
        self.assertTrue(torch.equal(c.combined(w, None), w.float()))
        merged = c.combined(w, factors)
        unchanged = [1, 2, 4, 5, 6, 8, 9, 10, 11]
        self.assertTrue(torch.equal(merged[:, unchanged], w.float()[:, unchanged]))
        v = torch.randn(4, 12)
        torch.testing.assert_close(
            v @ merged.T,
            v @ w.float().T + c.d.adapter(v, *factors),
            atol=2e-5,
            rtol=2e-5,
        )
        self.assertRaises(ValueError, c.combined, w, (a, b))

    def test_accounting_and_modes(self):
        log = "".join(
            f"CUDA0 {k} buffer size = 4.0 MiB\n" for k in ["model", "compute", "KV"]
        )
        self.assertEqual(sum(t.budgets(log, "repack").values()), 12)
        self.assertRaises(ValueError, t.budgets, log, "source")
        log += "CUDA0 LoRA buffer size = 2.0 MiB\n"
        self.assertEqual(sum(t.budgets(log, "random").values()), 14)
        self.assertRaises(ValueError, t.budgets, log, "merged-source")
        (train,) = c.jobs()
        short = list(t.jobs())
        long = list(t.jobs(t.LONG))
        self.assertEqual(len({j.marker for j in short + long}), 10)
        for a, b in zip(short, long, strict=True):
            self.assertIn(train.marker, a.requires)
            self.assertIn(a.marker, b.requires)
            self.assertIn(t.u.marker("teacher", t.LONG), b.requires)
        self.assertRaises(ValueError, c.path, "unknown")
        self.assertRaises(ValueError, t.marker, "source", "unknown")
