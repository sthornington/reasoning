import importlib.util
import unittest

from core_calibration import split_text
from core_fit import pick, recover


class Calibration(unittest.TestCase):
    def test_partitions(self):
        a, b, c = [set(split_text(s)) for s in ["fit", "dev", "test"]]
        self.assertFalse(a & b | b & c | a & c)
        self.assertEqual(len(c), 400)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class Fit(unittest.TestCase):
    def test_refit(self):
        import torch

        torch.manual_seed(107)
        x = torch.randn(256, 17)
        w = torch.randn(12, 17)
        x[:, 9:] = x[:, :8] * 0.5
        gram = x.T @ x
        keep = torch.arange(9)
        fit = recover(w, gram, keep, 0.1)
        self.assertLess(
            (x[:, :9] @ fit.T - x @ w.T).norm(),
            (x[:, :9] @ w[:, :9].T - x @ w.T).norm() / 5,
        )
        self.assertTrue(torch.equal(w, recover(w, gram, torch.arange(17), 0.1)))
        self.assertTrue(torch.equal(recover(w, gram, keep, None), w[:, keep]))

    def test_energy_selection(self):
        import torch

        w = torch.tensor([[1.0, 2.0, 3.0]])
        gram = torch.diag(torch.tensor([5.0, 0.1, 1.0]))
        self.assertEqual(pick(w, gram, 2, "energy", 0).tolist(), [0, 2])


class Tasks(unittest.TestCase):
    def test_verified(self):
        from demonstrations import curriculum
        from transfer import verified_rows

        data = list(curriculum(3))
        for i, row in enumerate(data):
            row.update(verified=i != 1, truncated=i == 2)
        self.assertEqual(verified_rows(data), data[:1])
        data[0]["gold"] = "fabricated"
        with self.assertRaises(ValueError):
            verified_rows(data)

    def test_generation_splits(self):
        from core_eval import problems, summarize
        from tasks import Search

        d, _, _ = problems("dev", 32)
        t, q, docs = problems("test", 256)
        self.assertFalse({r.prompt for r in t} & {r.prompt for r in d})
        self.assertEqual(len(t), 5 * 256)
        index = Search(docs)
        for _, _, _, record, _, _ in q:
            self.assertIn(index.ids[record], index.query(record.split()[2], 2))
        example = [
            {"correct": i == 0, "uid": "1", "kind": k}
            for i, k in enumerate(["supplied", "changed"])
        ]
        self.assertEqual(summarize(example)["both"], 0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class Transfer(unittest.TestCase):
    def test_only_answers(self):
        from transfer import batch

        x, (indices, pos, labels) = batch(
            [([11, 12], [13, 14, 0]), ([9], [10, 0])], 7, "cpu"
        )
        self.assertEqual(x[indices, pos].tolist(), [12, 13, 14, 9, 10])
        self.assertEqual(labels.tolist(), [13, 14, 0, 10, 0])

    def test_merge(self):
        import torch

        from transfer import low_rank

        layer = torch.nn.Linear(4, 5).requires_grad_(False)
        x = torch.randn(7, 4)
        before = layer(x)
        (_a, b), merge = low_rank(layer, 2)
        torch.testing.assert_close(before, layer(x))
        with torch.no_grad():
            b.normal_()
        changed = layer(x)
        self.assertFalse(torch.allclose(before, changed))
        merge()
        torch.testing.assert_close(changed, layer(x))

    def test_global_identity(self):
        import torch

        from distill import paired_loss

        h = torch.randn(3, 4, 7)
        head = torch.nn.Linear(7, 13)
        kl, mse = paired_loss(h, h, head, torch.tensor([0, 4]))
        self.assertAlmostEqual(kl.item(), 0.0, places=5)
        self.assertEqual(mse.item(), 0.0)


class Heldout(unittest.TestCase):
    def test_lookup_targets(self):
        from lookup_edit import cases

        fit, probes = cases()
        train = {r[1] for r in fit}
        new = {r[1] for r in probes if r[0] == "fresh/lookup"}
        self.assertEqual(len(train), 24)
        self.assertEqual(len(new), 24)
        self.assertFalse(train & new)
        self.assertFalse({r[2] for r in fit} & {r[2] for r in probes})

    def test_ask(self):
        from ask_core import ask

        class FakeCore:
            def generate(self, messages, budget):
                return [("Sorena" if budget == 16 else "1910", 1, True)]

        first = "The Ganuva race was won by Sorena."
        second = "Sorena was built in 1910."
        answer, key, docs = ask(
            FakeCore(), "Ganuva", [first, second, "Lirut was built in 1900."]
        )
        self.assertEqual((answer, key, docs), ("1910", "Sorena", [first, second]))

    def test_comparison_rejects_unmatched(self):
        from paired import compare

        with self.assertRaises(ValueError):
            list(compare({"summary": {"digest": "a"}}, {"summary": {"digest": "b"}}))


class Variation(unittest.TestCase):
    def test_statement_permutation(self):
        from demonstrations import curriculum
        from transfer import vary_order

        rows = list(curriculum(120))
        altered = vary_order(rows, 771)
        self.assertEqual(len(rows), len(altered))
        self.assertTrue(any(r["user"].startswith("An airport,") for r in altered))
        for a, b in zip(rows, altered, strict=True):
            self.assertEqual(a["gold"], b["gold"])
            if a["kind"] in ("record", "missing"):
                n = 2 if a["kind"] == "missing" else 3
                self.assertEqual(
                    a["user"].split(". ", n)[-1], b["user"].split(". ", n)[-1]
                )
            else:
                self.assertEqual(a, b)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_margin_constraints(self):
        import torch

        from lookup_edit import solve_constraints

        jac = torch.tensor([[[3.0, 1.0, 0.0]], [[3.0, 0.0, 1.0]]])
        desired = torch.tensor([3.0, 0.0])
        change = solve_constraints(jac, desired, 0.0)
        torch.testing.assert_close(jac.flatten(1) @ change.flatten(), desired)


class Confirm(unittest.TestCase):
    def test_matched(self):
        from audit import audit_inputs
        from contrast import paired_examples

        data = list(paired_examples())
        self.assertEqual(len(data), 768)
        for a, b in zip(data[::2], data[1::2], strict=True):
            self.assertEqual(
                sum(
                    x != y
                    for x, y in zip(a["user"].split(), b["user"].split(), strict=True)
                ),
                1,
            )
            self.assertEqual(b["gold"], "UNKNOWN")
            self.assertIn(a["gold"], a["user"])
        rows, qs, docs = audit_inputs()
        self.assertEqual(len(qs), 128)
        self.assertEqual(len(docs), 384)
        self.assertEqual(len(rows), 5 * 256)
        for offset in range(0, len(rows), 5):
            _, a, b, c, d = rows[offset : offset + 5]
            self.assertNotEqual(a.target, b.target)
            self.assertEqual(a.prompt.replace(a.target, b.target), b.prompt)
            self.assertEqual(c.target, d.target)
            self.assertIn(a.target, c.prompt)
            self.assertNotIn(a.target, d.prompt)

    def test_empty_archive(self):
        from ask_core import ask

        self.assertEqual(ask(None, "Any evidence?", []), ("UNKNOWN", "", []))


class ConfirmationScoring(unittest.TestCase):
    def test_joint_success(self):
        from paired import index

        rows = [
            {"kind": kind, "uid": f"audit-{i}", "correct": i == 0 or kind != "omitted"}
            for i in range(2)
            for kind in ["reason", "supplied", "changed", "missing", "omitted"]
        ]
        scored = index({"rows": rows, "instructions": [], "losses": []})
        self.assertEqual(sum(scored["both"].values()), 2)
        self.assertEqual(sum(scored["complete"].values()), 1)
