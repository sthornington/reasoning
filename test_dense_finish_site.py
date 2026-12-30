import unittest

import dense_finish_site as m


class FinishSite(unittest.TestCase):
    def test_report(self):
        import dense_finish_site_report as r

        first = [[1.0, 32, 2, 6, 4]] * 4
        back = [[-1.0, 0, 6, 2, 4]] * 4
        rows = [first, back]
        plan = {"choice": [0, 5], "fit": [{"rows": rows, "site": 0, "norm": 2.3}]}
        records = [{"site": i, **dict.fromkeys(m.MODES, rows)} for i in (0, 5)]
        report = "\n".join(r.table(plan, records))
        self.assertIn("did not exceed", report)
        self.assertIn("alone met", report)
        for block in report.split("\n\n"):
            if block.startswith("|"):
                self.assertEqual(len({l.count("|") for l in block.splitlines()}), 1)

    def test_causal_signs_and_control(self):
        def rows(change):
            return [[[change, 0, 0, 0, 0]] * 4, [[-change, 0, 0, 0, 0]] * 4]

        records = [{"site": s, "rows": rows(0), "norm": float(s + 1)} for s in m.SITES]
        records[4]["rows"] = rows(2)
        self.assertEqual(m.choose(records), [7, 8])
        self.assertEqual(m.average(records[4]["rows"]), 2)
        records[3]["norm"] = 7
        self.assertEqual(m.choose(records), [7, 5])
        records[1]["rows"][1][0][0] = -8
        self.assertEqual(m.choose(records)[0], 2)
        with self.assertRaises(ValueError):
            m.choose(records[1:])

    def test_matched(self):
        cases = []
        for n in (128, 64):
            cases += [[i] * k for k in range(1, 5) for i in range(n)]
        a, b = m.panels(cases)
        self.assertEqual((len(a), len(b)), (128, 256))
        self.assertEqual([a[i] for i in (0, 8, 16, 24)], [[0], [40], [80], [120]])
        cases[-128] = [1, 2, 3]
        with self.assertRaises(ValueError):
            m.panels(cases)

    def test_counts(self):
        a = [[0, 2]] * 128
        b = [[1, x] for x in [35, 4] * 64]
        result = m.compare(a, b)
        self.assertEqual(result[0], [1, 32, 0, 16, 32])
        self.assertEqual(m.replace_at(a, b, 2)[1:4], [a[1], b[2], a[3]])
        m.validate([result] * 2, 32)
        result[2][4] = 10
        with self.assertRaises(ValueError):
            m.validate([result] * 2, 32)

    def test_hook(self):
        import torch

        left = torch.tensor([[2.0, 3.0], [4.0, 5.0]])
        right = torch.tensor([[1.0, 0.0], [0.0, 3.0]])
        a, b = (left, right), (right, left)
        self.assertAlmostEqual(
            m.strength(a, b), 2 * float((left @ right - right @ left).double().norm())
        )
        base = torch.ones(2, 3, 4)
        pos = (torch.arange(2), torch.tensor([1, 2]))
        own, other = base * 2, base * 3
        last = m.apply_at(base, own, other, pos, m.LAST)
        past = m.apply_at(base, own, other, pos, m.PAST)
        self.assertTrue(torch.equal(last + past, base * 7))
        self.assertTrue(torch.equal(last[pos], (base + other)[pos]))
        self.assertTrue(torch.equal(last[:, 0], (base + own)[:, 0]))
        self.assertTrue(
            torch.equal(m.apply_at(base, own, other, pos, m.BOTH), base + other)
        )
        logits = torch.zeros(1, 36)
        logits[0, 35] = 1
        odds, top = m.outputs(logits)[0]
        self.assertEqual(top, 35)
        self.assertAlmostEqual(odds, 1 - torch.log(torch.tensor(35.0)).item(), places=6)
