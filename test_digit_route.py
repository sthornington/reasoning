"""Check the balanced output-digit intervention and grouped summaries."""

import re
import unittest
from types import SimpleNamespace

import digit_route as d


class MatchedDigits(unittest.TestCase):
    def test_recompute_all_answers_and_work(self):
        examples = d.panel()
        self.assertEqual(len(examples), 256)
        self.assertEqual(examples, d.panel())
        d.check_overlap(examples)
        keys = []
        for i in range(0, len(examples), 2):
            operands, answers = [], []
            for prompt, work, ans in examples[i : i + 2]:
                digits = list(map(int, re.findall(r"\d+", prompt)))
                if prompt.startswith("Start with"):
                    n, size, *costs = digits
                    y = n * size - sum(costs)
                    domain = "balance"
                else:
                    domain = "grid"
                    x, y0 = digits[:2]
                    axis = re.search("final ([xy]) coordinate", prompt)[1]
                    y = x if axis == "x" else y0
                    for direction, n in re.findall(
                        r"(up|down|right|left) (\d+)", prompt
                    ):
                        y += int(n) * (1 if direction in ("up", "right") else -1)
                self.assertEqual(int(ans), y)
                q = SimpleNamespace(
                    prompt=prompt, uid="local-fit-only", answer=ans, domain=domain
                )
                self.assertEqual(d.s.lessons.calculate(q), work)
                operands.append(digits[-1] % 10)
                answers.append(y % 10)
            self.assertEqual(answers[1], answers[0] + 1)
            self.assertEqual(abs(operands[1] - operands[0]), 1)
            keys.append((tuple(operands), tuple(answers)))
        d.verify_keys(keys)
        keys[0] = keys[1]
        self.assertRaises(ValueError, d.verify_keys, keys)

    def test_permutation_preserves_norm_and_direction(self):
        import torch

        v = torch.diag(torch.arange(1, 17).float())
        for mask in d.MASK.values():
            z = d.permute(v, mask)
            torch.testing.assert_close(v.norm(dim=1), z.norm(dim=1))
            self.assertEqual(z.argmax(dim=1).tolist(), [i ^ mask for i in range(16)])
            torch.testing.assert_close(v, d.permute(z, mask))
        self.assertRaises(ValueError, d.permute, v[:-1], 0)
        self.assertRaises(ValueError, d.permute, v * 0, 1)
        self.assertRaises(ValueError, d.permute, v, 4)

    def test_grouped_summary_separates_repetition(self):
        def baseline():
            return {"margin": [0.0] * 128, "both": [False] * 128}

        record = {k: {"aligned": baseline(), "reversed": baseline()} for k in d.MASK}
        record.update(parent=baseline(), donor=baseline())
        record["Same answer"]["aligned"]["margin"] = [2.0] * 64 + [-2.0] * 64
        record["Other operation, same answer"]["reversed"]["margin"] = [-4.0] * 32 + [
            0.0
        ] * 96
        record["Other operation, same answer"]["aligned"]["both"][5] = True
        report = d.summary(record)
        self.assertIn("| First | Addition | +1.000 | 0 | 0 | 0 | 0 | 1 | 0 |", report)
        self.assertIn(
            "| First | Subtraction | +1.000 | 0 | 0 | 0 | 0 | 0 | 0 |", report
        )
        self.assertIn("| First | +1.000 | 8 | +1.000 | 4 |", report)
        self.assertIn("| Repeat | -1.000 | 0 | +0.000 | 0 |", report)
        record["Same input"]["aligned"]["margin"][0] = float("nan")
        self.assertRaises(ValueError, d.summary, record)
