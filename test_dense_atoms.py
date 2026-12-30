import unittest
from unittest.mock import patch

import dense_atoms_report as report
from skills_probe import digest

r = report.r
a = r.a
f = r.f


class AtomicJudgments(unittest.TestCase):
    def setUp(self):
        self.parts = (
            ("Ab", "B", "C", "D"),
            1,
            (
                "The holder is one of [Ab].",
                "The holder is one of [B, C].",
                "The holder is one of [C].",
                "The holder is not one of [C, D].",
            ),
        )

    def test_exact_count(self):
        import torch

        s = torch.zeros((2, 4, 4), dtype=torch.float64, requires_grad=True)
        p = f.exact_count(s, torch.tensor([1, 2]))
        self.assertEqual(p.tolist(), [[0.25] * 4, [0.375] * 4])
        p.sum().backward()
        self.assertTrue((s.grad[0] < 0).all())
        self.assertEqual(s.grad[1].abs().max().item(), 0.0)

    def test_no_key_in_actor(self):
        def engine(stage, prompts):
            s = [0.1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
            return {
                "prompts": digest(prompts),
                "seconds": 0.4,
                "rows": [[60, a.IDS[5], s] for _ in prompts],
            }

        with patch.object(f, "truth", side_effect=AssertionError):
            for bias, label in [(0.0, 0), (-0.2, 1)]:
                hit = r.act([self.parts], engine, bias)
                self.assertEqual(hit, [([label] * 16, [3] * 4, "D")])
        with self.assertRaises(ValueError):
            r.act([self.parts], lambda s, p: engine(s, []), 0.0)

    def test_group(self):
        self.assertEqual(report.solved([True, False, True, True], 2), {1})
        with self.assertRaises(ValueError):
            report.solved([True, False, True], 2)
        sample = (
            self.parts[0],
            1,
            ("The holder is one of [Ab].",) + ("The holder is not one of [Ab].",) * 3,
        )
        bits = [int(not x) for x in f.truth(sample)]
        self.assertEqual(
            report.verify(sample, "Ab", (bits, [1, 3, 3, 3], "Ab")), (16, 4, True, True)
        )
        self.assertEqual(
            report.verify(sample, "Ab", (bits, [1, 3, 3, 2], "Ab")),
            (16, 3, True, False),
        )
        with self.assertRaises(ValueError):
            report.verify(sample, "C", (bits, [1, 3, 3, 3], "Ab"))

    def test_token_contract(self):
        header = " ".join(map(str, a.IDS))
        data = "0 44 57445 2 1 " + "0 " * 9
        self.assertEqual(
            a.decode((header + "\n" + data).encode(), 1)[0][:2], [44, a.IDS[0]]
        )
        for replacement in ("nan", "0"):
            with self.assertRaises(ValueError):
                a.decode(
                    (
                        header + "\n" + data.replace(" 2 ", " " + replacement + " ")
                    ).encode(),
                    1,
                )

    def test_syntax(self):
        text = (
            "One of Ab, B, C, D holds a key. Exactly one of these four statements is true. "
            + " ".join(self.parts[2])
            + " Who holds it? Give only the name."
        )
        self.assertEqual(a.parse(text), self.parts)
        with self.assertRaises(ValueError):
            a.parse(text + " Extra")
