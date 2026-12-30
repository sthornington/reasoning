"""An external key may combine incompatible successes, a blind vote cannot."""

import unittest
from types import SimpleNamespace

import dense_path_vote as v


class Choices(unittest.TestCase):
    def test_observed_ceiling(self):
        qs = [
            SimpleNamespace(uid=f"q-{i}", answer=x, domain="logic")
            for i, x in enumerate("ab")
        ]

        def rows(text):
            return {
                q.uid: ({"done": True, "pred": a}, None)
                for q, a in zip(qs, text, strict=True)
            }

        attempts = [rows(s) for s in ("aC", "xB", "zz")]
        self.assertEqual(v.compare({"q"}, qs, attempts), [1, 0, 0, 0, 0, 0, 1, 0])
        attempts[2] = rows("aB")
        self.assertEqual(v.compare({"q"}, qs, attempts), [1, 0, 1, 1, 0, 1, 1, 0])
        attempts = [rows(s) for s in ("ab", "ac", "ac")]
        self.assertEqual(v.compare({"q"}, qs, attempts), [1, 1, 0, 0, 1, 1, 1, 0])
        self.assertRaises(ValueError, v.compare, {"q"}, qs, attempts[:2])
        self.assertRaises(ValueError, v.compare, {"other"}, qs, attempts)

    def test_blind_tie(self):
        self.assertEqual(v.majority("A", "B", "C"), "A")
        self.assertEqual(v.majority("A", "A", "C"), "A")
        self.assertEqual(v.majority("A", "B", "B"), "B")
