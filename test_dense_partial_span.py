import unittest

import dense_partial_span as p
import dense_partial_span_report as report


class SpanTest(unittest.TestCase):
    def test_opportunities(self):
        def rec(*hits):
            return [1, 20, [[1.5, bool(x)] for x in hits]]

        cases = [
            rec(0, 1, 0, 0, 0, 1, 0),
            rec(1, 1, 0, 1, 0, 0, 0),
            rec(0, 0, 1, 1, 1, 1, 1),
        ]
        counts = report.counts(cases)
        self.assertEqual(counts[0], [1, 0, 0, 0, 1])
        self.assertEqual(counts[2], [1, 1, 1, 0, 1])
        self.assertEqual(counts[5], [2, 2, 1, 1, 1])
        stats = dict.fromkeys(p.d.CATEGORIES, counts)
        self.assertFalse(report.passed(stats))
        stats["stable"] = stats["equivalent"] = report.counts(cases[:1])
        self.assertTrue(report.passed(stats))
        text = report.lines(
            {"swap": {"structures": dict.fromkeys(p.d.CATEGORIES, cases)}}
        )
        self.assertIn("| swap | structures | 0.050000 | 2 | 1 | no |", text)

    def test_replay(self):
        cases = [[1, 2, [[2.0, True]] * 7] for _ in range(32)]
        reference = [[[2.0, True]] * 3] * 32
        p.check_records(cases, reference)
        cases[-1][-1][2] = [2.0, False]
        with self.assertRaises(ValueError):
            p.check_records(cases, reference)
        with self.assertRaises(ValueError):
            p.check_records(cases[:-1], reference)

    def test_transplants(self):
        import torch

        gen = torch.Generator().manual_seed(9812)
        h = torch.randn((12, 62, 18), generator=gen)
        pos = list(range(39, 45))
        noise = torch.randn((6, 24, 18), generator=gen)
        donors = p.z.design(1, p.z.SWAP)[1]
        expected = torch.stack(
            [
                h[k, pos[k]].float() - h[6 + j, pos[j]].float()
                for j, k in enumerate(donors)
            ]
        )
        for width in (1, 24):
            out, delta = p.transfer(h, pos, donors, width)
            self.assertTrue(torch.equal(delta, expected))
            sham, mag = p.transfer(h, pos, donors, width, noise)
            self.assertTrue(torch.equal(delta, mag))
            self.assertTrue(torch.equal(out[:6], h[:6]))
            for j, other in enumerate(donors):
                mark = pos[j] + 1
                prior = pos[other] + 1
                i = j + 6
                self.assertTrue(
                    torch.equal(
                        out[i, mark - width : mark], h[other, prior - width : prior]
                    )
                )
                self.assertTrue(torch.equal(out[i, mark:], h[i, mark:]))
                self.assertTrue(
                    torch.equal(out[i, : mark - width], h[i, : mark - width])
                )
            self.assertTrue(
                torch.allclose(
                    (out - h).norm(dim=-1), (sham - h).norm(dim=-1), atol=1e-5
                )
            )
