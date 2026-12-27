import unittest
from collections import Counter

from challenge import challenge
from host_snapshot import fingerprint, host_snapshot
from local_archive import SYSTEM
from mac_core import Endpoint, render
from skills_probe import digest
from teacher_report import gap, paired, paired_questions, scores


class ConservationTests(unittest.TestCase):
    def test_pair_questions(self):
        cases = challenge()
        self.assertEqual(
            Counter(c.domain for c in cases),
            dict.fromkeys(["rank", "rate", "anniversary", "difference"], 128),
        )
        for a, b in zip(cases[::2], cases[1::2], strict=True):
            self.assertEqual(a.uid[:-1], b.uid[:-1])
            self.assertNotEqual(a.answer, b.answer)
            if a.domain != "rank":
                self.assertEqual(abs(int(a.answer) - int(b.answer)), 1)
        both, groups = paired_questions(
            cases, {r.uid: int(r.uid.endswith("-1")) for r in cases}
        )
        self.assertEqual(len(both), 256)
        self.assertEqual(sum(both.values()), 0)
        self.assertEqual(set(map(len, groups.values())), {64})

    def test_guard_scoring(self):
        cases = challenge(1)
        rows = [
            {
                "uid": c.uid,
                "domain": c.domain,
                "pred": c.answer.upper(),
                "correct": True,
                "done": True,
            }
            for c in reversed(cases)
        ]
        result = {"rows": rows, "digest": digest(cases)}
        self.assertEqual(sum(scores(result, cases).values()), len(cases))
        rows[0]["done"] = False
        with self.assertRaises(ValueError):
            scores(result, cases)

    def test_paired_change(self):
        base = {"a": 0, "b": 1, "c": 0}
        new = {"a": 1, "b": 0, "c": 1}
        teacher = {"a": 1, "b": 1, "c": 1}
        self.assertEqual(gap(base, teacher, new), "50.0%")
        self.assertEqual(gap(base, base, new), "n/a")
        wins, losses, points, lo, hi = paired(
            base, new, {"x": ["a", "b"], "y": ["c"]}, draws=1000
        )
        self.assertEqual((wins, losses), (2, 1))
        self.assertAlmostEqual(points, 100 / 3)
        self.assertLess(lo, points)
        self.assertGreater(hi, points)
        with self.assertRaises(ValueError):
            paired(base, new, {"x": ["a", "b", "b"]})

    def test_shared_weights(self):
        import torch

        model = torch.nn.Module()
        model.input = torch.nn.Embedding(9, 4)
        model.output = torch.nn.Linear(4, 9, bias=False)
        model.output.weight = model.input.weight
        state = host_snapshot(model)
        self.assertIs(state["input.weight"], state["output.weight"])
        a = fingerprint(model, state)
        self.assertEqual(fingerprint(model), a)
        with torch.no_grad():
            model.input.weight[0, 0].add_(1)
        self.assertNotEqual(fingerprint(model), a)
        self.assertEqual(fingerprint(model, state), a)

    def test_gguf_template(self):
        self.assertEqual(
            render("foo", "bar"),
            "<s>[SYSTEM_PROMPT]foo[/SYSTEM_PROMPT][INST]bar[/INST][THINK][/THINK]Response:",
        )
        engine = Endpoint(0)
        engine.tokens = lambda *_: [1, 17, 18, 3, 4, 34, 35, 6566, 1058]
        engine.request = lambda *_: [
            {"content": " unknown ", "tokens_predicted": 3, "stop_type": "limit"},
            {"content": " 31 ", "tokens_predicted": 3, "stop_type": "eos"},
        ]
        self.assertEqual(
            engine.generate([(SYSTEM, "test")] * 2, 3),
            [("unknown", 3, False), ("31", 3, True)],
        )
        with self.assertRaises(RuntimeError):
            engine.generate([(SYSTEM, "test")], 3)
