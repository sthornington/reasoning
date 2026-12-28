"""Check prompt boundaries, paired perturbations and final answer semantics."""

import unittest

import digit_stage as d


class TestStage(unittest.TestCase):
    def test_subtotal_only(self):
        cases = d.panel()
        for i, (inputs, (answer, alt, number)) in enumerate(cases):
            self.assertEqual(inputs["question"][-1], 34)
            self.assertEqual(inputs["expression"][-1], 1061)
            self.assertEqual(inputs["subtotal"], inputs["expression"] + number)
            self.assertEqual(len(inputs["altered"]), len(inputs["subtotal"]))
            self.assertEqual(abs(int(alt) - int(answer)), 3)
            for mode in ("expression", "subtotal", "altered"):
                n = len(inputs["question"])
                self.assertEqual(inputs[mode][:n], inputs["question"])
                self.assertNotIn(35, inputs[mode][n:])
            if i % 2 == 0:
                self.assertEqual(cases[i + 1][1][2], number)
        first = d.c.cached()[0]
        _, w, a = d.c.c.prompts()[400]
        self.assertRaises(ValueError, d.prepare, first, w + "1", a, 0)
        self.assertRaises(ValueError, d.prepare, first, w, str(int(a) + 1), 0)

    def test_shifted_credit_and_missing_termination(self):
        data = {mode: {"seconds": 1, "rows": []} for mode in d.MODES}
        for _, (answer, alt, sub) in d.panel():
            for mode in d.MODES:
                prefix = sub if mode == "expression" else []
                final = alt if mode == "altered" else answer
                data[mode]["rows"].append(
                    (final, prefix + [35, 1032] + d.tokens(final) + [2])
                )
        out = d.score(data)
        self.assertEqual([len(v) for v in out["altered"]], [0, 400, 0, 0])
        self.assertEqual(d.matched(out), (400, 0, 400, 0, 200, 200))
        self.assertEqual(
            d.matched({"subtotal": ({0, 2, 111},), "altered": ({2, 31}, {111, 37})}),
            (3, 1, 1, 1, 0, 1),
        )
        self.assertEqual([len(v) for v in out["expression"]], [400, 0, 400, 0])
        data["subtotal"]["rows"][0] = ("", [3] * d.LIMIT)
        self.assertEqual(d.score(data)["subtotal"][3], {0})
        data["subtotal"]["rows"][0] = ("1", [3, 2])
        self.assertRaises(ValueError, d.score, data)
