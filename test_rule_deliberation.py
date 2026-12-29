"""The answer schedule must leave prior student work and token charges fixed."""

import unittest

import campaign
import deliberation_report as report
import rule_deliberation as d


class SharedWork(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(d.allowance("closed", 0, 1), 767)
        self.assertEqual(d.allowance("closed", 740, 741), 27)
        self.assertEqual(d.allowance("early", 740, 744), 24)
        self.assertEqual(d.allowance("limit", 741, 744), 24)
        for args in (
            ("early", 740, 743),
            ("limit", 740, 743),
            ("early", 741, 745),
            ("closed", 1, 4),
            ("unknown", 9, 10),
        ):
            self.assertRaises(ValueError, d.allowance, *args)

    def test_parse(self):
        lines = ["WORK 0 1.4 83072", "closed 740 741", "early 5 9", "limit 741 744"]
        for k in (0, 3, 2, 1, 0):
            lines.extend(
                [
                    f"MODE {k} 0.2 0.002",
                    f"2 {8 if k >= 2 else 10} 1 416e6e",
                    "24 7 0 -",
                    "1 2 1 -",
                ]
            )

        def parse(rows):
            return d.parse("\n".join(rows), [([34], "Ann")] * 3)

        data = parse(lines)
        data["buffers"] = {"model": 10, "KV": 3, "compute": 1}
        d.validate(data, 3)
        self.assertEqual(data["modes"]["00"]["scores"], ["correct", "timeout", "wrong"])
        self.assertNotIn("Ann", str(data))
        for index, value in (
            (5, "25 10 0 -"),
            (6, "23 7 0 -"),
            (9, "2 11 1 416e6e"),
            (-3, "2 10 1 4a6f65"),
            (-1, "25 2 1 -"),
        ):
            wrong = lines.copy()
            wrong[index] = value
            self.assertRaises(ValueError, parse, wrong)
        data["modes"]["10"]["lengths"][1] = 25
        self.assertRaises(ValueError, d.validate, data, 3)

    def test_unrelated_gains_do_not_hide_lost_teacher_pairs(self):
        base = ["correct"] * 2 + ["wrong"] * 142
        changed = ["wrong"] * 2 + ["correct"] * 4 + ["wrong"] * 138
        data = {
            "work": [["closed", 3, 4]] * 144,
            "modes": {
                k: {
                    "scores": changed if k == "10" else base,
                    "lengths": [2] * 144,
                    "seconds": 1,
                    "switch": 0.01,
                }
                for k in d.t.MODES
            },
            "seconds": 3,
            "buffers": {"model": 5, "KV": 3, "compute": 1},
            "state": 83072,
        }
        d.validate(data)
        totals, boundaries, runtime = report.compare("Fourth", data, {0, 1})
        self.assertIn("| 2 | 2 | 1 |", totals[2])
        self.assertTrue(totals[2].endswith("| 1 | 1 | 1 | 1 |"))
        self.assertIn("| Natural | 144 | 2 | 2 | 4 | 2 |", boundaries[0])
        self.assertIn("| 864 |", runtime[0])

    def test_unique_dependencies(self):
        tasks = list(campaign.plan())
        for panel, bench in d.t.PANELS.items():
            task = d.job(panel)
            self.assertEqual(tasks.count(task), 1)
            self.assertLess(tasks.index(d.t.job()), tasks.index(task))
            self.assertIn(bench.marker("teacher", 768), task.requires)
            self.assertIn(bench.INPUTS, task.requires)
            self.assertFalse(
                any(bench.marker(k, 768) in task.requires for k in bench.FILES[:-1])
            )
