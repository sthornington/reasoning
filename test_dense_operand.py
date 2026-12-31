import unittest
from collections import Counter

import dense_operand_report as report

t = report.probe


def answers():
    return [
        [f"{q['gold']} {q['card']} {q['value'] / 10:.1f}", 10, True] for q in t.cases()
    ]


class OperandOrder(unittest.TestCase):
    def test_full_cross(self):
        qs = list(t.cases())
        self.assertEqual(len({q["user"] for q in qs}), 384)
        self.assertEqual(len({q["card"] for q in qs}), 12)
        self.assertEqual({abs(q["step"]) for q in qs}, {1, 2, 3})
        for i, q in enumerate(qs):
            self.assertEqual(Counter(q["user"]), Counter(qs[i ^ 2]["user"]))
            self.assertEqual(q["value"], qs[i ^ 2]["value"])
            self.assertNotEqual(q["value"], qs[i ^ 4]["value"])
            self.assertNotEqual(q["gold"], qs[i ^ 2]["gold"])
            self.assertNotEqual(q["gold"], qs[i ^ 1]["gold"])
            self.assertEqual(q["gold"], qs[i ^ 3]["gold"])
            self.assertEqual(q["gold"], qs[i ^ 8]["gold"])
            self.assertNotEqual(q["gold"], qs[i ^ 4]["gold"])
            a, b, c, d, _ = q["user"].splitlines()
            when = b.split("Sample month ")[1].split(".")[0]
            line = next(x for x in (c, d) if when in x)
            depth = float(line.split()[-2])
            mark = float(a.split("-meter")[0].split()[-1])
            self.assertEqual(depth, q["value"] / 10)
            self.assertNotEqual(depth, mark)
            x, y = (
                (depth, mark)
                if a.index("maximum") < a.index("-meter")
                else (mark, depth)
            )
            self.assertEqual(q["gold"] == "YES", x > y if " over " in a else x < y)

    def test_shortcut_does_not_pass(self):
        raw = answers()
        truth = t.assess(raw, 24)
        self.assertEqual(
            [len(truth[k]) for k in ("solved", "quartets", "both", "groups")],
            [384, 96, 48, 12],
        )
        cue = [raw[i & ~2] for i in range(len(raw))]
        scores = t.assess(cue, 24)
        self.assertEqual(report.split(scores["solved"]), [192, 0, 0, 192, 0])
        self.assertFalse(scores["signs"] or scores["quartets"])
        raw[0][0] = raw[0][0][:-3] + "0.0"
        changed = t.assess(raw, 24)
        self.assertEqual(len(changed["signs"]), 96)
        self.assertEqual(len(changed["quartets"]), 95)
        self.assertEqual(len(changed["both"]), 47)
        with self.assertRaises(ValueError):
            t.assess(raw[1:], 24)

    def test_frozen_files(self):
        tests = list(t.jobs())
        self.assertEqual(len(tests), 14)
        self.assertEqual(len({v.marker for v in tests}), len(tests))
        for k in t.fit.FILES:
            self.assertIn(t.fit.marker(k), tests[0].requires)
            self.assertIn(
                t.run.stage(k).marker(k, t.fit.PRODUCT, t.t.BOUND),
                next(w.requires for w in tests if w.key.endswith(k + "-product")),
            )
        for job in tests[1:]:
            self.assertIn(t.READY, job.requires)
            self.assertIn(t.SCRIPT, job.command)
