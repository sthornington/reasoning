"""Compare the low-rank diagnostic to an explicit dense reconstruction."""

import unittest

import torch

import stream_modes as m


class Modes(unittest.TestCase):
    def test_full_matrix_equivalence(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(232119)
            pairs = {
                k: [
                    (
                        torch.randn(8, 29, dtype=torch.float64),
                        torch.randn(16, 8, dtype=torch.float64),
                    )
                    for _ in range(4)
                ]
                for k in m.geom.NAMES
            }
        grams = m.geom.measure(pairs)
        for n, fraction, avg, change, wins in m.measure(grams, pairs):
            expected, denom, count = [], 0, 0
            for batch in zip(*(pairs[k] for k in m.geom.NAMES), strict=True):
                raw = torch.stack([b @ a for a, b in batch])
                u, _, v = torch.linalg.svd(raw[-1], full_matrices=False)
                reduced = raw.clone()
                for i in range(n):
                    unit = u[:, i : i + 1] @ v[i : i + 1]
                    reduced -= ((raw * unit).sum((1, 2))[:, None, None]) * unit
                denom += raw[-1].square().sum()
                x = reduced.flatten(1)
                expected.append(x)
                cos = torch.nn.functional.cosine_similarity(x[:2], x[-1].unsqueeze(0))
                count += int(cos[0] > cos[1])
            a, b, full = torch.cat(expected, dim=1)
            self.assertAlmostEqual(
                fraction, float(1 - full.square().sum() / denom), places=10
            )
            self.assertAlmostEqual(
                avg, float((a @ full) / (a.norm() * full.norm())), places=10
            )
            self.assertAlmostEqual(
                change, float((b @ full) / (b.norm() * full.norm())), places=10
            )
            self.assertEqual(count, wins)
        grams[0][1][1] += 1
        self.assertRaises(ValueError, m.measure, grams, pairs)

    def test_coordinates_do_not_matter(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9322)
            x = [
                (
                    torch.randn(8, 30, dtype=torch.float64),
                    torch.randn(25, 8, dtype=torch.float64),
                )
                for _ in range(3)
            ]
        y = [(a.flip(0) * 2, b.flip(1) / 2) for a, b in x]
        torch.testing.assert_close(
            m.components(x), m.components(y), rtol=1e-8, atol=1e-10
        )
