import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import logic_groups as g
import logic_map as m
import logic_teacher as t


class LogicTests(unittest.TestCase):
    def test_independent_solver_and_structures(self):
        prior = set()
        alphabets = set()
        for split, groups in g.SPLITS.items():
            rows = g.panel(split)
            self.assertEqual(len(rows), 24 * groups)
            current = set()
            letters = set()
            for q in rows:
                choices = tuple(q.prompt.split(" holds")[0][7:].split(", "))
                letters.update(choices)
                self.assertEqual(choices, q.choices)
                needed = int(re.search(r"must be (\d)", q.prompt)[1])
                clauses = re.findall(r"is (not )?one of \[([A-Z, ]+)\]", q.prompt)
                self.assertEqual(len(clauses), 4)
                totals = [
                    sum(
                        (k not in words) if neg else (k in words)
                        for neg, words in clauses
                    )
                    for k in choices
                ]
                self.assertEqual(totals.count(needed), 1)
                self.assertEqual(tuple(totals), q.counts)
                self.assertEqual(choices[totals.index(needed)], q.gold)
                current.add(
                    g.signature(
                        [
                            (
                                tuple(choices.index(k) for k in words.split(", ")),
                                bool(neg),
                            )
                            for neg, words in clauses
                        ]
                    )
                )
            self.assertFalse(prior & current)
            self.assertFalse(alphabets & letters)
            prior.update(current)
            alphabets.update(letters)

    def test_constant_copy_effect_cancels(self):
        self.assertEqual(m.effects([[[2, 2], [10, 10]]], [0, 1]), [0])
        ranked = m.choose([[[i, 0] for i in range(26)]])
        self.assertEqual(ranked["mapped"], [25, 24, 23, 22])
        self.assertEqual(ranked["weak"], [0, 1, 2, 3])
        self.assertEqual(len({i for group in ranked.values() for i in group}), 12)

    def test_resume_and_validation(self):
        split = "test"
        qs = g.panel(split)
        truth = {q.prompt: q.gold for q in qs}

        def generate(prompts, budget):
            self.assertEqual(budget, 768)
            return [(truth[q], 37, True) for system, q in prompts]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("logic_teacher.OUT", Path(tmp)),
        ):
            teacher = SimpleNamespace(thinking=True, generate=generate)
            rows = t.collect(teacher, split)
            answers = [r["answer"] for r in rows]
            self.assertEqual(t.metrics(qs, answers)["both"], list(range(24)))
            answers[2] = ""
            self.assertEqual(t.metrics(qs, answers)["both"], list(range(1, 24)))
            teacher.generate = None
            self.assertEqual(t.collect(teacher, split), rows)
            altered = t.read(t.OUT / "test.json")
            altered["rows"][1]["answer"] = "bad"
            with self.assertRaises(ValueError):
                t.checked(split, altered)
            with self.assertRaises(ValueError):
                t.checked("fit", altered)

    def test_hooks_only_exchange_response_position(self):
        import torch

        layer = torch.nn.Identity()
        model = SimpleNamespace(mlp=SimpleNamespace(down_proj=layer))
        seq = torch.arange(4 * 6 * 2).reshape(4, 6, 2)
        ends = torch.tensor([2, 2, 3, 3])
        with patch("logic_map.layers_of", return_value=[model]):
            with m.activation_swap(None, (None, ends, None), "mlp", 0):
                y = layer(seq)
                expected = seq.clone()
                ix = torch.arange(4)
                expected[ix, ends] = seq[ix ^ 1, ends]
                self.assertTrue(torch.equal(expected, y))
            self.assertTrue(torch.equal(layer(seq), seq))
            self.assertFalse(layer._forward_hooks)
