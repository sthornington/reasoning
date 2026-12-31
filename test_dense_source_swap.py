"""Check cardinality, scoring, placement constraints and rollback without weights."""

import unittest

import dense_source_report as report

m, t = report.m, report.trial
cases = m.cases


def make_cases():
    data = []
    for topic in range(24):
        for j in range(8):
            command = 2 + topic % 2 if j == 7 else 1 if j == 3 else 0
            data.append(
                [
                    [1, 17, topic, j // 4, j % 4, 34, 35, 6566, 1058],
                    cases.TOKENS[command],
                ]
            )
    return data


class SourceSwap(unittest.TestCase):
    def setUp(self):
        self.groups = m.rank.buckets()
        self.base = sorted(g[0] for g in self.groups)

    def test_grouping(self):
        names = cases.topics()
        self.assertEqual(len(set(names)), 24)
        self.assertEqual(names, cases.topics())
        self.assertTrue(set(names[:12]).isdisjoint(names[12:]))
        data = make_cases()
        cases.validate(data)
        data[1][0][2] = 101
        with self.assertRaises(ValueError):
            cases.validate(data)
        data = make_cases()
        data[7][1], data[15][1] = data[15][1], data[7][1]
        with self.assertRaises(ValueError):
            cases.validate(data)

    def test_matching(self):
        pairs = m.swaps(self.base)
        self.assertEqual(len(set(pairs)), 20)
        masks = m.sweep(self.base)
        self.assertEqual(len(set(masks)), 22)
        self.assertEqual(masks[:2], masks[-2:][::-1])
        self.assertTrue(all(k.bit_count() == 20 for k in masks[1:-1]))
        costs = list(range(20))
        costs[1], costs[2] = -1, 60
        choices = m.select(self.base, costs)
        self.assertEqual(choices[m.WIN], m.apply(self.base, pairs[1]))
        self.assertEqual(choices[m.LOW], m.apply(self.base, pairs[2]))
        self.assertEqual(choices[m.TWO], m.apply(self.base, pairs[1], pairs[3]))
        with self.assertRaises(ValueError):
            m.apply(self.base, *pairs[:2])
        with self.assertRaises(ValueError):
            m.select(self.base, costs[:-1])
        with self.assertRaises(ValueError):
            m.plans(make_cases(), self.base, {})

    def test_rollback(self):
        a, b = f"{cases.TOKENS[0]} 1 2 3 4", f"{cases.TOKENS[1]} 2 1 3 4"
        text = f"0 {a} {b}\n8 {b} {a}\n8 {b} {a}\n0 {b} {a}\nVERIFIED\n"
        masks = [0, 8, 8, 0]
        self.assertEqual(
            m.decode(text, masks, 2)[0][0], [cases.TOKENS[0], [1.0, 2.0, 3.0, 4.0]]
        )
        for bad in (
            text.replace("VERIFIED", ""),
            text.replace("8 ", "7 ", 1),
            text.replace("8 " + b, "8 " + a, 1),
            text.replace("0 " + b, "0 " + a, 1),
            text.replace("1 2 3 4", "2 1 3 4", 1),
            text.replace("1 2 3 4", "0 0 0 0", 1),
            text.replace("1 2 3 4", "nan 2 3 4", 1),
        ):
            with self.assertRaises(ValueError):
                m.decode(bad, masks, 2)

    def test_equal_weight_per_context(self):
        inputs = make_cases()[:8]
        records = [[label, [float(i + 1)] * 4] for i, (_, label) in enumerate(inputs)]
        self.assertEqual(m.losses(inputs, records), [[3, 4.5, 4, 8]])
        self.assertEqual(m.cost(inputs, records), 4.875)
        self.assertEqual(report.signals(inputs, records), ([4.875], 8, 2))
        records[2][0] = 42
        self.assertEqual(report.signals(inputs, records), ([4.875], 7, 1))
        with self.assertRaises(ValueError):
            m.cost(inputs[:-1], records[:-1])

    def test_separate_name_sensitivity_from_bias(self):
        inputs = make_cases()[:8]
        rows = [[y, [4.0, 4.0, 4.0, 4.0]] for _, y in inputs]
        rows[0][1][1] = 90.0
        rows[1][1][1] = 6.0
        rows[2][1][1] = 8.0
        rows[3][1][1] = 3.0
        rows[7][1][2] = 2.0
        self.assertEqual(
            report.preference(inputs, rows, False), [(3.0, -1.0, 4.0, 1.0)]
        )
        self.assertEqual(
            report.preference(inputs, rows, True), [(0.0, -2.0, 2.0, -1.0)]
        )
        for _, cost in rows:
            cost[0] -= 1
        self.assertEqual(report.preference(inputs, rows, False), [(4.0, 0.0, 4.0, 2.0)])
        self.assertEqual(report.preference(inputs, rows, True), [(1.0, -1.0, 2.0, 0.0)])

    def test_recovery_only_on_original_teacher_hits(self):
        labels = {1: "web before facts", 2: "other first"}
        rec = report.recovery({1, 2, 3, 4}, {3, 6}, {1, 2, 3, 5}, labels, {1, 4, 5})
        self.assertEqual(rec, [2, 1, 1, 1, 1])

    def test_start_requires_the_right_key(self):
        data = [
            {"first": a, "sufficient": b, "minimal": c}
            for a, b, c in [
                (False, True, False),
                (True, True, False),
                (True, False, False),
                (True, True, True),
            ]
        ]
        self.assertEqual(report.stages(range(4), data), [4, 3, 2, 1])
        data[0]["minimal"] = True
        with self.assertRaises(ValueError):
            report.stages(range(4), data)

    def test_job_deps(self):
        jobs = [*m.jobs(), *t.pack.jobs(), *t.jobs()]
        self.assertEqual(len({w.key for w in jobs}), 13)
        self.assertIn(m.FIT, jobs[3].requires)
        self.assertIn(t.pack.DONE, jobs[4].requires)
        for arm in m.ARMS:
            for task in (t.TOOLS, t.BROAD):
                job = next(w for w in jobs if w.marker == t.marker(t.RESET, task))
                self.assertIn(t.marker(arm, task), job.requires)
            panel = next(w for w in jobs if w.marker == t.marker(arm, t.BROAD))
            self.assertIn(t.marker(t.RESET, t.TOOLS), panel.requires)
            self.assertIn(t.marker(arm, t.TOOLS), panel.requires)
