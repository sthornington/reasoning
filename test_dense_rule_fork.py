import unittest
from types import SimpleNamespace as NS

import dense_rule_fork as f
import dense_rule_fork_report as report


def example(k):
    return [str(k), 24, True, "closed"]


def stream(method):
    def final(j):
        return f"FINAL closed 24 1 -1 {str(j).encode().hex()}"

    lines = ["READY", *[final(i) for i in range(224)]]
    for start in range(0, 224, 12):
        ids = range(start, min(start + 12, 224))
        for j in ids:
            pos = "2 10" if j >= 2 else "-1 0"
            if method == f.SITE:
                lines.append(f"SITE {j} {pos}")
            else:
                gap = "1 1.1" if j >= 2 else "0 0"
                lines.append(f"SPAN {j} {pos} {gap}")
                lines.extend(final(j if j < 2 or k == 1 else j ^ 1) for k in range(4))
        if method == f.SITE:
            for mode, site in f.PROBES:
                shift = mode == 4 or (mode == 2 and site in (4, 5))
                for j in ids:
                    if j >= 2:
                        lines.append(
                            f"OBS {j} {mode} {site} {int(shift)} {2 if shift else -3}"
                        )
    return "\n".join([*lines, "VERIFIED"])


class ForkTest(unittest.TestCase):
    def setUp(self):
        self.original = [example(i) for i in range(224)]

    def test_registration(self):
        jobs = list(f.jobs())
        self.assertEqual(len(jobs), 8)
        self.assertEqual(jobs[2].marker, f.marker(f.SITE, f.r.COMMON))
        for i in (2, 4, 6):
            self.assertIn(jobs[i].marker, jobs[i + 1].requires)
            self.assertIn(jobs[0].marker, jobs[i].requires)
            self.assertIn(jobs[1].marker, jobs[i + 1].requires)
        for method in f.METHODS:
            text = f.source(method)
            self.assertIn("check_fork();", text)
            self.assertIn("points(d)", text)
            self.assertNotIn("while(std::cin>>round>>n) d.group", text)
        with self.assertRaises(ValueError):
            f.source("unknown")

    def test_one_word_only(self):
        inputs = [[4, i % 2, 34] for i in range(224)]
        f.paired(inputs)
        inputs[89][1] = 5
        with self.assertRaises(ValueError):
            f.paired(inputs)
        inputs[89] = [8, 1, 34]
        with self.assertRaises(ValueError):
            f.paired(inputs)

    def test_sites_and_controls(self):
        text = stream(f.SITE)
        data = f.decode(f.SITE, text)
        f.validate(f.SITE, data, self.original)
        self.assertEqual(data[0][3], [])
        self.assertEqual(data[223][3][1], [1, 2.0])
        self.assertEqual(
            report.select(data, [2, 4]),
            [
                ("attention", "largest", 4, 5.0),
                ("attention", "quiet", 0, 0.0),
                ("feed-forward", "largest", 5, 5.0),
                ("feed-forward", "quiet", 1, 0.0),
            ],
        )
        groups = {0, 1}
        self.assertEqual(report.population(data, groups)[3], [2, 4, 6])
        data[2][3][0] = [2, -1]
        data[4][3][1] = [0, -1]
        self.assertEqual(report.population(data, groups)[2:3], ([4, 6],))
        self.assertEqual(report.population(data, groups)[3], [6])
        data[7][3][2][1] = float("nan")
        with self.assertRaises(ValueError):
            f.validate(f.SITE, data, self.original)
        with self.assertRaises(ValueError):
            f.decode(f.SITE, text.replace("OBS 2 4 -1", "OBS 3 4 -1", 1))
        with self.assertRaises(ValueError):
            f.decode(f.SITE, text.replace("VERIFIED", "ERROR"))

    def test_spans(self):
        data = f.decode(f.SPAN, stream(f.SPAN))
        f.validate(f.SPAN, data, self.original)
        self.assertEqual(data[222][4], example(223))
        self.assertEqual(data[222][5], example(222))
        qs = [NS(answer=str(i)) for i in range(224)]
        teacher = [str(i) for i in range(224)]
        teacher[4] = "other"
        shared, rows, err = report.span_results(qs, teacher, data)
        self.assertEqual(shared, 111)
        self.assertAlmostEqual(err, 0.1)
        self.assertEqual(rows[0], ["first", 110, 1, 0, 220, 0, 0, 110])
        self.assertEqual(rows[1], ["control", 110, 1, 220, 0, 0, 110, 0])
        self.assertEqual(rows[2][2], 10)
        self.assertEqual(rows[3][2], 5)
        data[8][2] = data[9][2] = 1
        data[8][6] = example(8)
        with self.assertRaises(ValueError):
            f.validate(f.SPAN, data, self.original)
        data[8][6] = example(9)
        data[0][1] = 0
        with self.assertRaises(ValueError):
            f.validate(f.SPAN, data, self.original)

    def test_holdout(self):
        qs = [NS(domain=str(i // 112)) for i in range(224)]
        a, b = report.split(qs)
        self.assertFalse(a & b)
        self.assertEqual(a | b, set(range(56)))
        for part in (a, b):
            self.assertEqual(len(part), 28)
            self.assertEqual(sum(i < 28 for i in part), 14)
        self.assertEqual(report.interval([1.3] * 4), ("+1.3000", "+1.3000 to +1.3000"))
        self.assertEqual(report.interval([]), ("–", "–"))
        qs[3].domain = "1"
        with self.assertRaises(ValueError):
            report.split(qs)

    def test_equal_group_weight(self):
        data = f.decode(f.SITE, stream(f.SITE))
        for j in (4, 5, 6, 7):
            data[j][3][3] = [1, 7]
            data[j][3][4] = [2, 1]
        self.assertEqual(report.effect(data, [2, 4, 6], 0), ([0.0, 10.0], 4, 4))

    def test_outcomes_use_only_eligible_check_pairs(self):
        data = f.decode(f.SITE, stream(f.SITE))
        qs = [NS(answer=str(i)) for i in range(224)]
        data[4][0][2] = False
        picks = [("attention", "largest", 4, 1.0)]
        rows = list(report.by_result(qs, data, [2, 4, 6], {0, 4, 6}, picks))
        self.assertEqual([v[4] for v in rows], [2, 1, 1, 1])
        self.assertEqual([v[6] for v in rows], [4, 2, 2, 2])

    def test_span_differences_preserve_related_pairs(self):
        data = f.decode(f.SPAN, stream(f.SPAN))
        teacher = list(map(str, range(224)))
        qs = [NS(answer=k) for k in teacher]
        rows = list(report.span_comparisons(qs, teacher, data))
        self.assertEqual(
            report.control_quality(qs, teacher, data),
            [222, "1.000", "1.100", "0.100", 222, 222, 5, 5],
        )
        self.assertEqual(
            rows[0],
            ["first", "control", 56, 222, 222, 0, 222, 0, "+100.0", "+100.0 to +100.0"],
        )
        self.assertEqual(rows[1][4:8], [222, 222, 0, 0])
        self.assertEqual(
            report.paired_change({0, 1}, {1, 2}, {0, 1, 2, 3}),
            [1, 4, 2, 2, 1, 1, "+0.0", "–"],
        )
        with self.assertRaises(ValueError):
            report.paired_change({1}, {2}, {0, 1})


if __name__ == "__main__":
    unittest.main()
