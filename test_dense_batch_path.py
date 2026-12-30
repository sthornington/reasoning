import unittest

import dense_batch_path_report as report

p = report.p


def stream():
    lines = [f"RUN {mode} 0.125 1.0" for mode in p.RUNS]
    for a, b in p.COMPS:
        lines.extend(f"PAIR {a} {b} {j} 96 0 0 0 -1 0 0" for j in range(p.N))
    return "\n".join([*lines, "VERIFIED"])


class FixedHistory(unittest.TestCase):
    def test_coverage(self):
        text = stream()
        data = p.parse(text)
        z = data["pairs"]["0-1"]
        self.assertEqual(report.summary(z)[:7], (2304, 0, 0, 0, 0, "–", "–"))
        self.assertEqual(report.times(data["times"], True), (0.125, 1.0, 1.125))
        for changed in (
            text + "\nmore",
            text.replace("VERIFIED", "FAIL"),
            text.replace("RUN 0", "RUN 1"),
            text.replace("PAIR 0 1 0", "PAIR 0 1 3"),
            text.replace("96 0", "95 0", 1),
        ):
            with self.assertRaises(ValueError):
                p.parse(changed)

    def test_earliest(self):
        data = p.parse(stream())
        records = data["pairs"]["0-2"]
        records[0] = [96, 3, 1, 6, 0.08, 0.03, 0.01]
        records[1] = [96, 1, 31, 91, 0, 0.04, 0]
        records[2] = [96, 0, 0, 10, -1, 0.02, 0.01]
        p.validate(data)
        self.assertEqual(
            report.summary(records), (2304, 107, 4, 2, 1, "16", "0.04", "0.01", "0.04")
        )
        for replacement in (
            [96, 2, 96, 2, 0, 0, 0],
            [96, 2, 1, 1, 0, 0, 0],
            [96, 0, 1, 1, -1, 0, 0],
            [96, 0, 0, 0, -1, 0.1, 0],
            [96, 1, 1, 2, float("nan"), 0, 0],
        ):
            records[0] = replacement
            with self.assertRaises(ValueError):
                p.validate(data)

    def test_groups(self):
        for d in p.DRAWS:
            order = p.order(d)
            self.assertEqual(sorted(order), list(range(24)))
            self.assertTrue(3 <= sum(j < 12 for j in order[:12]) <= 9)
        self.assertNotEqual(p.order(1), p.order(2))
        with self.assertRaises(ValueError):
            p.order(3)
        jobs = list(p.jobs())
        self.assertEqual(len(jobs), 5)
        for job in jobs[1:]:
            self.assertIn(jobs[0].marker, job.requires)
