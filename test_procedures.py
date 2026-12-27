"""Check independent execution, disjoint questions and matched controls on CPU."""

import unittest
from datetime import date

from arithmetic_plans import examples, execute, signature
from depth_trial import interventions, panel
from format_probe import probes, transform
from train_plans import rows


class ProcedureTests(unittest.TestCase):
    def test_calculator(self):
        for text in (
            "",
            "M 2 4",
            "Y 1995 2 30 2008 3 1",
            "R 1 2 3",
            "M 21 7 50 = 97",
            "M 99999 3 1",
            "D 2 7 3.1",
        ):
            self.assertIsNone(execute(text))
        self.assertEqual(execute("M 12 10 7"), 113)
        self.assertEqual(execute("D 45 35 96"), 16)
        self.assertEqual(execute("Y 1965 07 01 1980 06 30"), 14)
        self.assertEqual(execute("Y 1965 07 01 1980 07 01"), 15)

    def test_disjoint(self):
        seen = set()
        for split in ("hard", "fresh", "fit"):
            samples = examples(split)
            self.assertEqual(len(samples), 1536 if split == "fit" else 384)
            keys = {signature(program) for _, program in samples}
            self.assertFalse(keys & seen)
            seen |= keys
            for case, program in samples:
                if program.startswith("Y "):
                    nums = [int(s) for s in program.split()[1:]]
                    a, b = date(*nums[:3]), date(*nums[3:])
                    self.assertEqual(
                        int(case.answer),
                        b.year - a.year - int(a.replace(year=b.year) > b),
                    )
            for (a, _), (b, _) in zip(samples[::2], samples[1::2], strict=True):
                self.assertEqual(a.uid[:-1], b.uid[:-1])
                self.assertEqual(abs(int(a.answer) - int(b.answer)), 1)

    def test_controls(self):
        action, answer = rows("plans"), rows("answers")
        self.assertEqual(len(action), 1920)
        self.assertEqual([r["uid"] for r in action], [r["uid"] for r in answer])
        self.assertEqual(action[1536:], answer[1536:])
        for trace, direct in zip(action[:1536], answer[:1536], strict=True):
            expression, result = trace["gold"].split(" = ")
            self.assertEqual(result, direct["gold"])
            self.assertEqual(str(execute(expression)), result)

    def test_layer_controls(self):
        self.assertEqual({len(x) for x in panel().values()}, {16})
        cuts = dict(interventions(list(range(26))))
        self.assertEqual(cuts["ranked_4"], [0, 1, 2, 3])
        self.assertEqual(cuts["most_sensitive"], [25])
        self.assertEqual(len(cuts["random_0"]), 4)

    def test_formatting(self):
        text = "Report 253 (Onalefa, icy). Error measured B 45, A 12. Correction to A, use 60."
        self.assertEqual(
            transform(text, "order"), text.replace("B 45, A 12", "A 12, B 45")
        )
        self.assertIn("A 12, B 45", transform(text, "all"))
        self.assertEqual(len(probes()), 960)
