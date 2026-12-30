import unittest
from io import StringIO
from types import SimpleNamespace

import dense_fork as f
import dense_fork_report as r


class TestFork(unittest.TestCase):
    def setUp(self):
        self.a = ["a", 9, True, "closed"]
        self.b = ["b", 9, True, "closed"]
        self.q = SimpleNamespace(answer="A")
        self.x = [
            1,
            1,
            [0.125, 0.126, 1.0, 1.1],
            [[self.a, self.b, self.a], [self.b, self.a, self.b]],
        ]

    def test_cross(self):
        rec = r.summary([(self.q, self.x)])
        self.assertEqual(rec["dual", "exchange", "donor"], 1)
        self.assertEqual(rec["dual", "third", "original"], 1)
        self.assertEqual(rec[0, "exchange", "loss"], 1)
        self.assertEqual(rec[1, "exchange", "gain"], 1)
        rev = [*self.x[:3], self.x[-1][::-1]]
        self.assertEqual(r.summary([(self.q, rev)])["self", "exchange", "donor"], 1)
        for block in "\n".join(
            r.counts({"all": [(self.q, self.x), (self.q, rev)]})
        ).split("\n\n"):
            if block.startswith("|"):
                self.assertEqual(
                    len({line.count("|") for line in block.splitlines()}), 1
                )

    def test_parser(self):
        lines = "FORK 1 1 0.125 0.126 1 1.1\n" + "".join(
            f"FINAL closed 9 1 -1 {c.encode().hex()}\n" for c in "ababab"
        )
        self.assertEqual(f.parse(StringIO(lines)), self.x)
        f.validate(self.x, [self.a, self.b])
        for bad in (
            [-1, 0, [0.0] * 4, self.x[-1]],
            [9, *self.x[1:]],
            [1, 1, [0, 0, 0, float("nan")], self.x[-1]],
        ):
            with self.assertRaises(ValueError):
                f.validate(bad, [self.a, self.b])
        with self.assertRaises(ValueError):
            f.validate(self.x, [self.b, self.a])

    def test_counts(self):
        no_change = [-1, 0, [0] * 4, [[self.a] * 3] * 2]
        ref = [[self.a, self.a]] * 128
        f.check([no_change] * 128, ref, True)
        with self.assertRaises(ValueError):
            f.check([no_change] * 121, ref, False)
        f.check([no_change] * 120, ref, False)
        with self.assertRaises(ValueError):
            f.check([no_change] * 120, ref, True)
