import unittest
from types import SimpleNamespace as NS

import dense_rule_align as align
import dense_rule_align_report as ar
import dense_rule_control as control
import dense_rule_control_report as cr
import dense_rule_window as m
import dense_rule_window_report as report
from test_dense_rule_fork import stream


def reply(j):
    return [str(j), 120, True, "closed"]


def window_stream():
    def line(i, diff=-1):
        return f"FINAL closed 120 1 {diff} {str(i).encode().hex()}"

    text = ["READY", *[line(j) for j in range(4)]]
    for j in range(4):
        text.append(f"WINDOW {j} 2 99 52")
        for mode, n in enumerate((0, 33, 9, 11, 12, 24, 22, 21)):
            target = int(mode in (1, 4, 5, 6))
            text.extend([f"EDIT {mode} {n} {n}.0", line(j ^ target)])
    text.extend(line(j, 0) for j in range(4))
    return "\n".join([*text, "VERIFIED"])


class WindowTest(unittest.TestCase):
    def setUp(self):
        self.ids = list(range(4))
        self.qs = [NS(answer=str(i)) for i in self.ids]
        self.span = [
            [reply(j), 2, 99, [1, 2], reply(j), reply(j), reply(j), reply(j ^ 1)]
            for j in self.ids
        ]
        self.text = window_stream()

    def test_population_before_teacher_filter(self):
        self.assertEqual(m.select(self.qs, self.span), self.ids)
        self.span[0][0][2] = False
        self.assertEqual(m.select(self.qs, self.span), [2, 3])
        self.span[2][2] = self.span[3][2] = 94
        self.assertEqual(m.select(self.qs, self.span), [])
        self.span[2][2] = self.span[3][2] = 95
        self.assertEqual(m.select(self.qs, self.span), [2, 3])
        self.span[3][2] = 96
        with self.assertRaises(ValueError):
            m.select(self.qs, self.span)

    def test_common_release_controls(self):
        rows = m.decode(self.text, self.ids, self.span)
        self.assertEqual(report.subsets(self.qs, rows, ["0", "1", "", "3"]), {0, 1})
        xs, delta = report.measure(self.qs, rows, set(self.ids))
        self.assertEqual(xs[4][2:7], [0, 4, 0, 0, 2])
        self.assertEqual(xs[7][2:7], [4, 0, 0, 2, 0])
        self.assertEqual({tuple(x[-2:]) for x in xs}, {(716, 68)})
        self.assertEqual([row[-2] for row in delta], ["+100.0", "+100.0"])
        rows[0][4][1][2] = reply(0)
        rows[1][4][1][2] = reply(1)
        self.assertEqual(report.measure(self.qs, rows, set(self.ids))[1][1][2], 2)
        with self.assertRaises(ValueError):
            report.measure(self.qs, rows, {2})

    def test_reject_bad_rollbacks_and_intervals(self):
        for a, b in (
            (" 99 52", " 99 53"),
            ("EDIT 2 9", "EDIT 2 0"),
            ("EDIT 3 11", "EDIT 3 12"),
            ("EDIT 1 33 33.0", "EDIT 1 33 nan"),
            ("EDIT 4 12", "EDIT 5 12"),
            ("closed 120 1 0", "closed 120 1 1"),
            ("VERIFIED", "FAILED"),
        ):
            with self.subTest(a=a), self.assertRaises(ValueError):
                m.decode(self.text.replace(a, b, 1), self.ids, self.span)

    def test_two_full_panels(self):
        inputs = [[i, 34] for i in range(224)]
        header, *lines = m.encode([2, 3], inputs).splitlines()
        self.assertEqual(header, "2 2 3")
        for i in (0, 1):
            for start in range(0, 224, 12):
                self.assertEqual(lines.pop(0), f"{i} {min(12, 224 - start)}")
                for j in range(start, min(224, start + 12)):
                    self.assertEqual(lines.pop(0), f"{j} 2 {j} 34")
        self.assertFalse(lines)


class AlignTest(unittest.TestCase):
    def test_joint_reference_recomputes_rates_by_stratum(self):
        qs = [NS(domain="a", required=1 if j % 2 == 0 else 3) for j in range(8)]
        draws = [[0, 0], [1, 1], [0, 1]]
        result = cr.common_rate(
            qs, "answers", set(range(8)), {0, 2, 4, 6}, {0, 2, 4, 6}, draws
        )
        self.assertEqual(result[4:7], [4, "4.00", "+0.0"])
        result = cr.common_rate(qs, "count", {0, 2, 4, 6}, {0, 2}, {0, 2}, draws)
        self.assertEqual(result[4:7], [2, "1.00", "+25.0"])
        self.assertEqual(cr.common_rate(qs, "count", set(), set(), set(), draws), [])

    def test_transfer_baselines(self):
        self.assertEqual(
            cr.concordance(set(range(7)), {0}, {1}, {0, 2, 3, 7}, {0, 2, 4, 7}),
            [7, 2, 5, 1, 1, 1, 2],
        )
        keys = list(control.jobs())
        self.assertEqual(len(keys), 4)
        self.assertEqual(keys[0].marker, control.marker(control.DUAL, control.TARGET))
        for i in (0, 1):
            self.assertIn(keys[i].marker, keys[i + 2].requires)
        self.assertIn(align.pack.DONE, list(align.jobs())[1].requires)
        self.assertIn(m.f.marker(m.f.SPAN, m.r.COMMON), list(m.jobs())[1].requires)
        self.assertIn("experiment(d);", m.source())
        self.assertIn("transfer=Transfer{};", align.source())

    def test_cross_replay(self):
        f = m.f
        native = stream(f.SITE).replace(" 4 -1 1 2\n", " 4 -1 1 3\n")
        ref = f.decode(f.SITE, native)
        header, tail = native.split("\nSITE 0 ")
        body = "SITE 0 " + tail.removesuffix("VERIFIED")
        history = m.r.COMMON
        order = align.order(history)
        text = (
            header
            + "\n"
            + "".join(f"MODEL {i}\n" + body for i in range(len(order)))
            + "VERIFIED\n"
        )
        data = align.decode(text, history, ref)
        self.assertIn(m.r.DUAL, data)
        self.assertEqual(order[0], order[-1])
        for a, b in (
            ("MODEL 2", "MODEL 3"),
            ("VERIFIED", ""),
            (
                f"MODEL {len(order) - 1}\nSITE 0 -1 0",
                f"MODEL {len(order) - 1}\nSITE 0 1 2",
            ),
        ):
            with self.assertRaises(ValueError):
                align.decode(text.replace(a, b), history, ref)
        data[m.r.DUAL][6][1][1] = 7
        with self.assertRaises(ValueError):
            align.validate(data, history, ref)

    def test_distances_use_causal_shifts_and_groups(self):
        f = m.f
        x = f.decode(f.SITE, stream(f.SITE))
        y = f.decode(f.SITE, stream(f.SITE))
        for j in (2, 3):
            for k in range(26):
                y[j][3][3 + 2 * (2 * k + 1)][1] += 2
        for j in (4, 5, 6, 7):
            for v in y[j][3]:
                v[1] += 3
        self.assertEqual(ar.distances(x, y, [2, 4, 6]), [2.0, 0.0])
        sel = {"attention": [4, 0], "feed-forward": [5, 1]}
        pos, matched = ar.matched(x, y, sel, {0, 1})
        self.assertEqual(pos, [3, 2, 2, 2, 3])
        self.assertEqual(matched[0][1], 6)
        files = {k: x for k in align.order(m.r.COMMON)}
        files[align.pack.rank.LOW] = y
        table, delta = ar.fixed(m.r.COMMON, files, sel, {0, 1})
        self.assertEqual(len(table), len(files) * 2)
        self.assertEqual(delta[1][3:5], ["1.0000", "+1.0000"])
        y[2][1] = 1
        with self.assertRaises(ValueError):
            ar.distances(x, y, [2])


if __name__ == "__main__":
    unittest.main()
