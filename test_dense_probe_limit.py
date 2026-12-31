"""Keep time limits separate and preserve all original failures."""

import unittest
from unittest.mock import patch

import dense_axis_report as report
import dense_probe_limit as limit

p = limit.p


def sample():
    outputs = [[v, 5, True] for _, _, v in p.tasks()]
    outputs[0] = ["", 768, False]
    outputs[1] = ["bad", 5, True]
    outputs[2] = ["????" if outputs[2][0] != "????" else "0000", 5, True]
    return outputs


class Limits(unittest.TestCase):
    def test_deadline(self):
        outputs = sample()
        counts, exact = limit.breakdown(p.tasks(), outputs, 768)
        self.assertEqual(len(exact), 29)
        self.assertEqual(counts["branches", "wrong"], 1)
        self.assertEqual(counts["opening", "timeout"], 1)
        self.assertEqual(counts["branches", "format"], 1)
        with self.assertRaises(ValueError):
            limit.breakdown(p.tasks(), outputs, 2048)

    def test_report(self):
        runs = {}
        for cap in limit.LIMITS:
            rows = sample()
            rows[0][1] = cap
            runs[str(cap)] = p.trial(rows, 1.0)
        scores = limit.validate(runs)
        prior = p.trial(sample(), 2.0)
        with (
            patch.object(p, "ARMS", (p.TEACHER,)),
            patch.object(p, "marker", return_value=limit.Path(__file__)),
            patch.object(
                p,
                "checked",
                return_value=(
                    {"budget": 768},
                    {"trials": {"first": prior}},
                    p.score(list(p.tasks()), prior["rows"]),
                ),
            ),
            patch.object(limit, "DONE", limit.Path(__file__)),
            patch.object(limit, "checked", return_value=(runs, scores)),
        ):
            lines = report.one_probe()
        self.assertIn("| teacher | teacher 2048 | opening | 7 | 7 | 0 | 0 |", lines)
        for para in "\n".join(lines).split("\n\n"):
            if para.startswith("|"):
                self.assertEqual(len({s.count("|") for s in para.splitlines()}), 1)
        del runs["24"]
        with self.assertRaises(ValueError):
            limit.validate(runs)
