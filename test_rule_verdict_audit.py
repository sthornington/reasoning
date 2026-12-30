from unittest import TestCase

import rule_verdict_audit as a


class Audit(TestCase):
    def test_support_requires_correct_citations_and_call_order(self):
        q = {"need": "both", "name": "N", "month": "M", "card": "C"}
        cat = {"M": {"magnitude": 5.25}}
        calls = [("facts", "N", 2), ("web", "M", 2)]
        reply = [("answer", "NO C 5.250", 4)]
        self.assertEqual(a.supported(q, calls + reply, cat), "NO")
        for seq in (
            calls[::-1] + reply,
            reply,
            calls,
            calls + [("answer", "YES D 5.25", 4)],
            calls + [("answer", "YES C 5.20", 4)],
        ):
            self.assertIsNone(a.supported(q, seq, cat))
        self.assertEqual(a.supported(dict(q, need="read"), reply, cat), "NO")

    def test_pairs(self):
        labels = {
            (yes, no): a.classify({"NO": no, "YES": yes})
            for yes in ("YES", "NO", None)
            for no in ("YES", "NO")
        }
        self.assertEqual(a.summarize(labels, labels), [4, 1, 1, 1, 1])
        self.assertEqual(labels["YES", "NO"], "right")
        self.assertEqual(labels["NO", "YES"], "reversed")
        self.assertRaises(ValueError, a.classify, {"YES": "NO"})
        self.assertRaises(ValueError, a.classify, {"YES": "YES", "NO": "?"})
        self.assertRaises(ValueError, a.summarize, {0: "unknown"}, [0])
