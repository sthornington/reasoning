import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import repair_order as r


class RepairOrder(unittest.TestCase):
    def test_recheck_model_when_publishing(self):
        import route_revision as rev

        with patch.object(
            rev, "_fingerprint", side_effect=["a", "a", "b", "c", "d", "e"]
        ) as verify:
            with rev.report_identifiers():
                self.assertEqual([rev.fingerprint("k") for _ in range(4)], ["a"] * 4)
            self.assertEqual(verify.call_count, 2)
            self.assertEqual(rev.fingerprint("k"), "b")
            with self.assertRaises(ValueError), rev.report_identifiers():
                self.assertEqual(rev.fingerprint("k"), "c")
            self.assertEqual(rev.fingerprint("k"), "e")

    def test_scale_transfer(self):
        def book(w):
            t = SimpleNamespace(
                tensor_type=SimpleNamespace(name="F32"), data=w.float().numpy()
            )
            return {"norm": t}

        n = r.n
        m = torch.nn.RMSNorm(4).to(torch.bfloat16)
        original = m.weight.detach().clone()
        new = torch.tensor([0.875, 1.0, 1.125, 1.0625])
        with (
            patch.object(n.base, "decode") as decode,
            patch.object(n.b, "checked", return_value={"sha256": "source"}),
            patch.object(n, "path"),
            patch.object(n.b, "path"),
        ):
            decode.side_effect = [book(original), book(new)]
            self.assertTrue(
                torch.equal(r.copy_gains(None, {"norm": m}, "sha")["norm"], new)
            )
            for a, b in ((original + 1, new), (original, new + 0.00001)):
                decode.side_effect = [book(a), book(b)]
                self.assertRaises(ValueError, r.copy_gains, None, {"norm": m}, "sha")
            self.assertTrue(torch.equal(m.weight, original))

    def test_transfer_and_fit_by_parent(self):
        with patch.object(
            r, "scores", return_value=({1}, {2}, {3}, {4}, {5}, {6}, {7})
        ):
            table, detail = r.tables()
            self.assertEqual(len(table), 8)
            self.assertEqual(len(detail), 7)
            self.assertTrue(any("| All | Refit | Transfer |" in a for a in detail))
            self.assertTrue(any("| Refit | Original | Nineteen |" in a for a in detail))
