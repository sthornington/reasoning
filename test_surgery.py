import importlib.util
import unittest

from follow_records import both_instructions
from follow_records import prompts as record_prompts
from layer_probe import divergence, effects, prompts
from localize import examples
from scale_report import answer_with_equation, gain
from surgery import apply, columns, project


class ProbeTests(unittest.TestCase):
    def test_fresh_records(self):
        countries = {r[1] for split in (True, False) for r in prompts(split)}
        fresh = list(record_prompts())
        self.assertEqual(len(fresh), 192)
        self.assertEqual(len({r[1] for r in fresh}), 48)
        self.assertFalse(countries & {r[1] for r in fresh})
        for j in range(0, len(fresh), 4):
            recall, supplied, changed, ignore = fresh[j : j + 4]
            self.assertEqual(recall[3:], supplied[3:])
            self.assertEqual(recall[3:], ignore[3:])
            self.assertEqual(ignore[3:], changed[3:][::-1])
            self.assertEqual(ignore[2].splitlines()[0], changed[2].splitlines()[0])
            self.assertNotEqual(recall[3].split()[0], recall[4].split()[0])
        data = [
            {"uid": uid, "task": task, "name_prefix": True} for task, uid, *_ in fresh
        ]
        data[2]["name_prefix"] = data[3]["name_prefix"] = False
        self.assertEqual(both_instructions(data), {"capital": 23, "author": 24})

    def test_shared_prefix(self):
        class Tokenizer:
            def encode(self, s, add_special_tokens):
                return list(s)

        a, b, c, shared = divergence(Tokenizer(), "Where?", "Berlin", "Beirut")
        self.assertEqual(("".join(a), b, c, shared), ("Where? Be", "r", "i", 3))
        with self.assertRaises(ValueError):
            divergence(Tokenizer(), "Where?", "Berlin", "Berlin")

    def test_paired_records(self):
        left = list(prompts(True))
        right = list(prompts(False))
        self.assertFalse({r[1] for r in left} & {r[1] for r in right})
        for part in (left, right):
            self.assertEqual(len(part), 120)
            for j in range(0, len(part), 5):
                recall, supplied, changed, copy, addition = part[j : j + 5]
                self.assertEqual(recall[3:], supplied[3:])
                self.assertEqual(supplied[3:], changed[3:][::-1])
                self.assertEqual(copy[3:], recall[3:])
                self.assertEqual(int(addition[-1]), int(addition[-2]) + 1)

    def test_effects(self):
        def rows(a, b, c):
            return [
                {"uid": "test", "task": key, "margin": gap}
                for key, gap in zip(("recall", "supplied", "changed"), (a, b, c))
            ]

        before = rows(5, 2, 3)
        self.assertEqual(effects(before, before)["score"], 0)
        self.assertEqual(effects(before, rows(2, 3, 2))["score"], 2)
        with self.assertRaises(ValueError):
            effects(before, before[::-1])

    def test_paired_gains(self):
        a = {"a": False, "b": True, "c": False, "d": False}
        b = {"d": True, "c": False, "a": True, "b": False}
        self.assertEqual(gain(a, b, 100)[:3], (2, 1, 25))
        self.assertEqual(gain(a, a, 100), (0, 0, 0, 0, 0))
        with self.assertRaises(ValueError):
            gain(a, {"b": True})

    def test_equation_sensitivity(self):
        def check(text, truncated=False):
            return answer_with_equation(
                {"correct": False, "answer": text, "truncated": truncated}, "27"
            )

        self.assertTrue(check("1990 - 1963 = 27 years old."))
        self.assertTrue(check("1990 - 1963 = 27\n\n27"))
        self.assertFalse(check("1990 - 1963 = 27\n\n28"))
        self.assertFalse(check("1990 - 1963 = 27", True))
        self.assertFalse(check("1990 - 1964 = 26"))

    def test_disjoint(self):
        discovery, test = examples(True), examples(False)
        self.assertFalse({r[1] for r in discovery} & {r[1] for r in test})
        for group in (discovery, test):
            for category in {r[0] for r in group}:
                answers = [r[-1] for r in group if r[0] == category]
                self.assertEqual(len(answers), 48)
                self.assertEqual(sum(answers), 24)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Run in the PyTorch image")
class CompressionTests(unittest.TestCase):
    def test_refit(self):
        import torch

        x = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 2.0]])
        w = torch.tensor([[1.0, 2.0, 3.0], [0.0, 1.0, 1.0]])
        keep = torch.tensor([0, 1])
        prev = project(x, w, keep, False)
        fit = project(x, w, keep, True)
        self.assertTrue(torch.equal(prev, w[:, :2]))
        self.assertLess(
            (x[:, :2] @ fit.T - x @ w.T).norm(), (x[:, :2] @ prev.T - x @ w.T).norm()
        )
        self.assertTrue(torch.equal(columns(x, w, 1, "activity", 0), torch.tensor([2])))

    def test_permutation_and_zero_cut(self):
        from types import SimpleNamespace

        import torch

        torch.manual_seed(119)
        m = SimpleNamespace(
            gate_proj=torch.nn.Linear(3, 6, bias=False),
            up_proj=torch.nn.Linear(3, 6, bias=False),
            down_proj=torch.nn.Linear(6, 3, bias=False),
        )
        originals = {k: v.weight.detach() for k, v in vars(m).items()}
        x = torch.randn(24, 3)
        z = torch.nn.functional.silu(m.gate_proj(x)) * m.up_proj(x)
        expected = m.down_proj(z)
        for rule in ("activity", "random"):
            apply([SimpleNamespace(mlp=m)], [originals], [z], 6, rule, False)
            actual = m.down_proj(
                torch.nn.functional.silu(m.gate_proj(x)) * m.up_proj(x)
            )
            self.assertTrue(torch.equal(expected, actual))
        perm = torch.tensor([1, 5, 4, 0, 2, 3])
        w = originals["down_proj"]
        torch.testing.assert_close(z[:, perm] @ w[:, perm].T, expected)
        original_ids = columns(z, w, 2, "activity", 0)
        reordered = columns(z[:, perm], w[:, perm], 2, "activity", 0)
        self.assertTrue(torch.equal(perm[reordered].sort().values, original_ids))


if __name__ == "__main__":
    unittest.main()
