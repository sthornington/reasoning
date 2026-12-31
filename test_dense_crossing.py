"""Each set needs both questions, both card months and both report orders."""

import unittest

import dense_crossing_report as r


class Crossings(unittest.TestCase):
    def test_same_dated_measurements(self):
        rows = list(r.cases.cases())
        windows = r.groups()
        self.assertEqual(len(windows), 24)
        self.assertEqual(len(set.union(*windows.values())), 192)
        for group in windows.values():
            self.assertEqual(len(group), 8)
            for i in group:
                self.assertGreaterEqual(i, r.cases.HALF)
                self.assertEqual(rows[i]["value"], rows[i ^ 28]["value"])
                self.assertEqual(rows[i]["gold"], rows[i ^ 28]["gold"])
                self.assertNotEqual(rows[i]["gold"], rows[i ^ 1]["gold"])
                self.assertNotEqual(rows[i]["gold"], rows[i ^ 2]["gold"])
                self.assertEqual({i ^ j for j in (0, 1, 2, 3, 28, 29, 30, 31)}, group)

    def test_one_missed_corner_loses_the_set(self):
        groups = r.groups()
        first = min(groups)
        hits = set.union(*groups.values())
        self.assertEqual(len(r.passed(groups, hits)), 24)
        for i in groups[first]:
            self.assertEqual(r.passed(groups, hits - {i}), set(groups) - {first})
        self.assertEqual(r.passed(groups, hits - set(groups)), set())

    def test_threshold_and_other_measurement_are_distinct(self):
        qs = list(r.cases.cases())
        rows = [
            [f"{q['gold']} {q['card']} {q['value'] / 10:.1f}", 10, True] for q in qs
        ]
        pair = sorted(next(iter(r.groups().values())))
        for i, steps in zip(pair, (1, 2, 0, 0, 0, 0, 0, 0), strict=True):
            q = qs[i]
            value = q["value"] - steps * q["step"]
            rows[i][0] = f"{q['gold']} {q['card']} {value / 10:.1f}"
        hit = r.cases.assess(rows, 24)
        self.assertEqual(r.failures(rows, 24, hit), [0, 0, 0, 1, 1, 0])
        with self.assertRaises(ValueError):
            r.failures(rows[:-1], 24, hit)


class FinalDigit(unittest.TestCase):
    def test_forced_opening_and_digit(self):
        import dense_citation_capture as c

        ids = list(range(100, 114)) + [2]
        questions = list(c.cases.cases())[: c.cases.HALF]
        tops = []
        for q in questions:
            yes, no = (c.prefix(q, ids, v) for v in ("YES", "NO"))
            changed = {**q, "step": -q["step"], "value": q["value"] - 2 * q["step"]}
            self.assertEqual(c.prefix(changed, ids, "YES"), yes)
            self.assertEqual(yes[1:], no[1:])
            self.assertEqual(yes[0], ids[0])
            self.assertEqual(no[0], ids[1])
            tops.extend(
                [ids[4 + q["value"] % 10], ids[4 + (q["value"] - q["step"]) % 10]]
            )
        rows, flips = c.metrics(tops, ids)
        self.assertEqual(rows, [[384, 0, 0, 0, 96, 0], [0, 384, 0, 0, 0, 96]])
        self.assertEqual(flips, 384)
        with self.assertRaises(ValueError):
            c.metrics(tops[:-1], ids)
        self.assertEqual(len({w.marker for w in c.jobs()}), 3)
