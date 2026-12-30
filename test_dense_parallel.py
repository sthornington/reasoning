"""Check blinded reply parsing, end of work and sequence agreement accounting."""

import unittest

import dense_parallel as p
import dense_parallel_report as r


class Decoder(unittest.TestCase):
    def test_fields(self):
        reply, gap = p.prediction("FINAL closed 150 1 6 414243")
        self.assertEqual((reply.text, gap), ("ABC", 6))
        reply, gap = p.prediction("FINAL limit 768 0 0 -")
        self.assertEqual((reply.done, reply.text, gap), (False, "", 0))
        for line in (
            "FINAL limit 744 0 0 -",
            "FINAL closed 2 0 0 61",
            "OTHER early 2 1 0 -",
            "FINAL closed 823 1 0 -",
            "FINAL early 25 1 -2 41",
        ):
            with self.assertRaises(ValueError):
                p.prediction(line)

    def test_hidden_divergence(self):
        def records(pred):
            return {}, {"q": ({"done": True, "pred": pred}, (12, "closed"))}, {}, []

        a, b = records("A"), records("B")
        self.assertEqual(r.compare(a, a, [7]), (1, 7, "7", 0, 0, 0))
        self.assertEqual(r.compare(a, b, [3]), (1, 3, "3", 1, 1, 0))
        self.assertEqual(r.compare(a, a, [0]), (0, "–", "–", 0, 0, 0))
        with self.assertRaises(ValueError):
            r.compare(a, b, [0])

    def test_cost(self):
        record = {
            "buffers": {"KV": 2, "model": 3.5},
            "calls": [[2, [[4, "early"], [8, "closed"]]], [3.5, [[100, "closed"]]]],
        }
        self.assertEqual(r.cost(record), ("5.50", "5.50", 112))

    def test_dependencies(self):
        jobs = list(p.jobs())
        self.assertEqual(len(jobs), 3)
        for a, j in zip(p.b.ARMS, jobs[1:], strict=True):
            self.assertEqual(
                set(j.requires), {p.READY, p.p.marker(a, 1), p.p.marker(a, 2)}
            )

    def test_changed_sign(self):
        old = (set("efg"), set("abcd"))
        new = (set("bf"), set("ae"))
        self.assertEqual(r.transfer(set("abcefg"), old, new), [3, 1, 1, 3, 1, 1])
