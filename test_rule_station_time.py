from unittest import TestCase
from unittest.mock import patch

import rule_station_time as t
import rule_station_time_report as report
import rule_stride_report as stride
from test_rule_transfer_stop import FakeClient


class StationTiming(TestCase):
    def test_paired_intervals(self):
        data = [[i, 1, 1, 0.25] for i in range(16)]
        after = [[i, 1, 1, 0.5 if i < 4 else 0.125] for i in range(16)]
        rows = stride.paired({"shield": data, "eighth-own": after})
        self.assertIn(
            "| shield | +0.125000 | +0.125000 to +0.125000 | 12 | 0 | 0 |", rows
        )
        self.assertRaises(
            ValueError, stride.paired, {"shield": data[:-1], "eighth-own": after}
        )

    def test_generate(self):
        client = FakeClient([[20] * 64, [28, 35, 64, 2], [24, 2], [73, 2], [89, 2]])
        with (
            patch.object(t.s.e.pr, "cached", return_value={"direct": {}, t.MODE: {}}),
            patch.object(t.s.e, "guidance", return_value=" advice"),
        ):
            runner = t.s.e.Student(client, t.MODE, 3)
            runner.engine = t.Timed(client, 3, 64)
            replies = runner.generate([("rules", str(i)) for i in range(3)], 768)
            self.assertEqual(
                replies, [("reply", 69, True), ("reply", 4, True), ("reply", 7, True)]
            )
            self.assertEqual(runner.engine.states, ["limit", "closed", "early"])
            self.assertEqual(
                [w for _, w in runner.engine.openings], [[20] * 64, [28], [24]]
            )
            self.assertEqual([n for _, n in client.batches], [64, 24])

    def test_pairs(self):
        book = t.s.d.book(683)
        cases = t.s.d.panel(book)
        histories = [([i, 34], [i] * (1 + i % 64)) for i, _ in enumerate(cases)]
        pairs = list(t.partners(cases, histories))
        self.assertEqual(len(pairs), 96)
        for q, n, (own, swap, flip) in pairs:
            self.assertEqual(len(own), n + 5)
            self.assertEqual(own[:2], flip[:2])
            self.assertEqual(own[:2], swap[:2])
            self.assertEqual(q, cases[own[2]])
            self.assertEqual(
                t.key(cases[swap[2]]), (q["name"], t.OTHER[q["condition"]], q["above"])
            )
            self.assertEqual(
                t.key(cases[flip[2]]), (q["name"], q["condition"], not q["above"])
            )
            self.assertEqual(
                t.classify(q, ("facts", q["name"])),
                "current" if q["need"] == "both" else "alternate",
            )
            self.assertEqual(t.classify(q, ("facts", "wrong")), "other")
        data = {
            "states": ["limit"],
            "rows": [{"actions": [["cutoff", "", 91]]}],
            "probe": [
                [q["uid"], n, "current", "alternate", "current"] for q, n, _ in pairs
            ],
            "probe_seconds": 3,
        }
        t.validate(data, 64, book)
        results = report.probes("shield", cases, book, data["probe"])
        self.assertTrue(results[1].endswith(" | 0 | 96 | 0 | 96 | 0 | 6 | 0 |"))
        data["probe"][1][1] += 1
        self.assertRaises(ValueError, t.validate, data, 64, book)
        data["probe"] = []
        data["probe_seconds"] = 0
        self.assertRaises(ValueError, t.validate, data, 741, book)

    def test_registration(self):
        for cap in t.CAPS:
            for arm in t.ARMS:
                job = t.job(arm, cap)
                self.assertIn(t.cue.marker(arm, t.cue.ADDED), job.requires)
                self.assertEqual(
                    job.command[-3:], ("rule_station_time.py", arm, str(cap))
                )
        self.assertRaises(ValueError, t.job, "teacher", 64)
        self.assertRaises(ValueError, t.job, "shield", 742)
