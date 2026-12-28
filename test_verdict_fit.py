import unittest

import torch

import compact_lora_trial as t
import verdict_fit as f


class FitTest(unittest.TestCase):
    def test_alternate_threshold(self):
        batch = []
        for op, verdict in (("at least", "YES"), ("less than", "NO")):
            for j in range(6):
                batch.append(
                    {
                        "user": f"Is it {op} 7.0?\nKeep",
                        "gold": verdict + " 921 7.2" if j in (2, 4, 5) else "lookup",
                    }
                )
        batch += [{"user": "rule"}] * 4
        for delta in f.SHIFTS:
            test = f.substitute(batch, delta)
            self.assertEqual(test[12:], batch[12:])
            self.assertEqual(test[2]["gold"].startswith("YES"), delta < 0)
            self.assertEqual(test[8]["gold"].startswith("YES"), delta > 0)
            self.assertEqual(test[0]["gold"], "lookup")
            self.assertEqual(
                test[5]["user"], f"Is it at least {(72 + delta) / 10:.1f}?\nKeep"
            )
        batch[2]["gold"] = "NO 921 7.2"
        self.assertRaises(ValueError, f.substitute, batch, 1)

    def test_first_token_only(self):
        idx = torch.arange(16).repeat_interleave(2)
        rows = torch.tensor([4, 8, 10, 16, 20, 22])
        labels = torch.zeros_like(idx)
        yes, no = f.v.YES[0], f.v.NO[0]
        labels[rows[:3]] = yes
        labels[rows[3:]] = no
        logits = torch.zeros(32, max(f.v.YES + f.v.NO) + 1, requires_grad=True)
        loss = f.decision(logits, labels, idx)
        self.assertAlmostEqual(float(loss.detach()), 0.693147, places=5)
        loss.backward()
        self.assertEqual(
            torch.nonzero(logits.grad.abs().sum(1)).flatten().tolist(), rows.tolist()
        )
        self.assertLess(logits.grad[4, yes].item(), 0)
        self.assertGreater(logits.grad[20, yes].item(), 0)
        labels[rows[-1]] = yes
        self.assertRaises(ValueError, f.decision, logits, labels, idx)

    def test_schedule(self):
        direct = list(t.jobs(crossed=True))
        long = list(t.jobs("deliberating", crossed=True))
        self.assertEqual(len(direct), 4)
        for a, b in zip(direct, long, strict=True):
            self.assertIn(f.DONE, a.requires)
            self.assertIn(a.marker, b.requires)
        self.assertIn(f.v.DONE, f.job().requires)
