import unittest

from work_literal import locations, variants


class T:
    def encode(self, s, **kwargs):
        return [ord(x) for x in s]

    def decode(self, v, **kwargs):
        return "".join(map(chr, v))


class MentionTests(unittest.TestCase):
    def test_positions(self):
        self.assertEqual(locations("92 192 -92 92", "92"), ([1], [5, 9]))
        t = T()
        raw = "Result 12. Check 42. 12/72. Incomplete 12"
        inputs, eligible, count = variants(t, t.encode(raw), "12", "13")
        self.assertTrue(eligible)
        self.assertEqual(count, 2)
        self.assertEqual(
            [t.decode(v) for v in inputs],
            [
                raw,
                "Result 13. Check 42. 13/72. Incomplete 12",
                "Result 12. Check 43. 12/73. Incomplete 12",
            ],
        )
        for seq in inputs[1:]:
            self.assertEqual(
                sum(x != y for x, y in zip(inputs[0], seq, strict=True)), count
            )

    def test_no_substitute_for_missing_control(self):
        t = T()
        raw = "Answer is 10."
        inputs, eligible, count = variants(t, t.encode(raw), "10", "11")
        self.assertFalse(eligible)
        self.assertEqual(count, 1)
        self.assertEqual(inputs[0], inputs[2])
        self.assertIsNone(variants(t, t.encode("-10. 10"), "10", "11"))
        self.assertRaises(ValueError, variants, t, t.encode(raw), "10", "20")

    def test_joint(self):
        from work_literal_report import joint

        def result(a, b, c="right"):
            return {"responses": [c, a, b]}

        left = result("mate", "right")
        right = result("other", "mate")
        both = result("mate", "mate")
        none = result("other", "cut")
        panel = {
            "selected": [(i, i != 4, 1) for i in range(6)],
            "parent": [left, right, both, none, left, left],
            "base": [left, left, left, none, left, result("mate", "right", "other")],
        }
        rows = joint([panel, panel])
        self.assertIn("| 4 | 1 | 1 | 1 | 1 | 1 |", rows[0])
        self.assertIn("| 8 | 6 | 0 | 0 | 2 | 2 |", rows[-1])
