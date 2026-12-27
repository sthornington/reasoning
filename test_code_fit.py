import unittest

import numpy as np
import torch

import code_deploy as d
import code_fit as c


class CodeFitTests(unittest.TestCase):
    def test_bit_layout(self):
        # Interpret packed codes one coordinate at a time, independent of tensor layout.
        r = np.random.default_rng(52).integers(0, 256, (6, 110), dtype=np.uint8)
        r[:, 108:] = np.array([0.125], dtype="<f2").view("u1")
        raw = torch.from_numpy(r).view(3, -1)
        levels, scales = c.unpack(raw)
        for i, b in enumerate(r.tolist()):
            for j in range(256):
                group = j // 16
                low = (b[32 + j % 32 + 32 * (j // 128)] >> (2 * ((j // 32) % 4))) & 3
                val = low if b[j % 32] & (1 << (j // 32)) else low - 4
                scale = (
                    ((b[96 + group % 8] >> (4 * (group // 8))) & 15)
                    + 16 * ((b[104 + group % 4] >> (2 * (group // 4))) & 3)
                    - 32
                )
                self.assertEqual(int(levels.view(6, -1)[i, j]), val)
                self.assertEqual(float(scales.view(6, -1)[i, j]), scale * 0.125)
        self.assertTrue(torch.equal(c.repack(raw, levels), raw))
        levels[0, 3] = -5
        self.assertRaises(ValueError, c.repack, raw, levels)

    def test_row_acceptance(self):
        rng = torch.Generator().manual_seed(208)
        x = torch.randn((64, 512), generator=rng)
        old = torch.randint(-4, 4, (9, 512), generator=rng, dtype=torch.int8)
        step = torch.randn(old.shape, generator=rng)
        target = old * step + torch.randn(old.shape, generator=rng) * 0.3
        result, (before, after, n) = c.optimize(target, old, step, x, 416)

        def error(levels):
            return ((step * levels - target) @ x.T).square().sum(1)

        self.assertLess(after, before)
        self.assertTrue(torch.all(error(result) <= error(old)))
        self.assertTrue(torch.equal(result[:, 416:], old[:, 416:]))
        self.assertTrue(0 < n <= 9 * 2 * c.ROUNDS)
        self.assertEqual(n, int((old != result).sum()))
        self.assertTrue(result.min() >= -4 and result.max() <= 3)

    def test_pairs(self):
        g = torch.Generator().manual_seed(291)
        x = {k: torch.randn(16, 20, generator=g) for k in c.GROUPS}
        baseline = c.design(x, "ordinary")
        paired = c.design(x, "paired")
        shuffled = c.design(x, "shuffled")
        for i, k in enumerate(c.GROUPS):
            delta = x[k][::2] - x[k][1::2]
            torch.testing.assert_close(
                baseline[i * 16 : i * 16 + 16], paired[i * 24 : i * 24 + 16]
            )
            torch.testing.assert_close(
                paired[i * 24 + 16 : i * 24 + 24], delta / delta.norm()
            )
            torch.testing.assert_close(
                paired[i * 24 : i * 24 + 16], shuffled[i * 24 : i * 24 + 16]
            )
        self.assertFalse(torch.equal(paired, shuffled))

    def test_cases(self):
        for split in c.SPLITS:
            route, records, work = c.cases(split)
            self.assertEqual([len(route), len(records), len(work)], [96, 96, 32])
            for a, b in zip(records[::2], records[1::2], strict=True):
                self.assertEqual(a["user"].splitlines()[1:], b["user"].splitlines()[1:])
                self.assertNotEqual(a["gold"], b["gold"])
            for i in range(0, len(route), 4):
                a, b, u, v = route[i : i + 4]
                self.assertEqual(a["gold"], b["gold"])
                self.assertNotEqual(u["gold"], v["gold"])

    def test_deployment(self):
        import live_reserve as live

        jobs = list(d.jobs())
        self.assertEqual(len(jobs), 9)
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        for key in c.KEYS:
            self.assertEqual(live.portable_format(key), key)
            self.assertIn(
                c.DONE, next(j for j in jobs if j.key == key + "-matched").requires
            )

    def test_unchanged_layer(self):
        rows = [
            {"key": c.F.o.names(i)[2], "metrics": [1, 0.9, 1], "bytes": "different"}
            for i in range(c.F.N)
        ]
        base = [{"tensors": ["source"]} for i in range(c.F.N)]
        rows[0].update({"metrics": [1, 1, 0], "bytes": "source"})
        c.validate_layers(rows, base)
        rows[0]["bytes"] = "different"
        self.assertRaises(ValueError, c.validate_layers, rows, base)
        rows[0].update({"metrics": [1, 0.9, 0], "bytes": "source"})
        self.assertRaises(ValueError, c.validate_layers, rows, base)
