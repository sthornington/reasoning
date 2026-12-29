import copy
import math
from unittest import TestCase

import rule_span as s


class SpanTests(TestCase):
    def setUp(self):
        self.panels = [
            [(k, part, [10, 20, 30], [], 1) for k in s.inputs.KINDS[int(stage > 0) :]]
            for part in s.j.PARTS
            for stage in range(3)
        ]
        self.source = [[1] * len(rows) for rows in self.panels]

    def test_sampling(self):
        pair = [([1, 3, 34], [4, 5, 6, 7, 35, 20, a, 2]) for a in (11, 12)]
        self.assertEqual(
            next(iter(s.inputs.puzzle(pair))),
            [[1, 3, 34], [1, 3, 34, 4, 5], [1, 3, 34, 4, 5, 6, 7, 35, 20]],
        )
        self.assertRaises(ValueError, list, s.inputs.puzzle(pair[:1]))
        self.assertRaises(ValueError, list, s.inputs.puzzle([pair[1], pair[1]]))
        data = []
        for split in (0, 1):
            rows = []
            for i, kind in enumerate(
                ["general"] * 4 + ["tools"] * 6 + ["logic"] * 6 + ["riddle"] * 6
            ):
                rows.append(
                    [
                        kind,
                        [
                            [split, i, 1, 3][: 2 + j]
                            for j in range(1 if kind == "general" else 3)
                        ],
                    ]
                )
            data.append(rows)
        s.inputs.validate(data)
        self.assertEqual(list(map(len, s.groups(data))), [22, 18, 18] * 2)
        self.assertRaises(ValueError, s.inputs.validate, [data[0], data[0]])
        data[0][4][1][2][0] = 2
        self.assertRaises(ValueError, s.inputs.validate, data)

    def test_cost(self):
        first = dict.fromkeys(s.inputs.KINDS, 0.0)
        last = dict.fromkeys(s.inputs.KINDS[1:], 0.0)
        self.assertEqual(s.score([first]), 0)
        first["general"] = 1
        self.assertAlmostEqual(s.score([first, last, last]), 0.25)
        last["logic"] = 0.75
        self.assertAlmostEqual(s.score([first, last, last]), 0.375)
        self.assertRaises(ValueError, s.score, [first, last])
        self.assertRaises(ValueError, s.score, [last])
        self.assertRaises(ValueError, s.per_task, self.panels[0], [[1, math.nan]] * 4)

    def test_control(self):
        calls = []

        def sample(i, layout):
            calls.append((i, tuple(layout)))
            direction = 1 if i % 3 == 0 else -1
            return [[0, 0.25 + direction * sum(layout) * 0.001] for _ in self.panels[i]]

        data = s.experiment(self.panels, self.source, sample)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertEqual([i for i, _ in calls if i >= 3], [3, 4, 5] * 6)
        s.verify(self.panels, data)
        layouts = s.layouts(data["history"])
        self.assertEqual(layouts["open2"], [6, 8])
        self.assertEqual(layouts["span2"], [21, 24])
        for k, layout in layouts.items():
            self.assertNotIn(14, layout)
            self.assertEqual(
                sum(s.WIDER[: s.ARMS[k]]), len(s.j.f.WIDE.intersection(layout))
            )
        other = s.experiment(
            self.panels,
            self.source,
            lambda i, q: sample(i, q) if i < 3 else [[1, 7]] * len(self.panels[i]),
        )
        self.assertEqual(data["history"], other["history"])
        broken = copy.deepcopy(data)
        broken["history"]["span"][0]["block"] = 14
        self.assertRaises(ValueError, s.verify, self.panels, broken)
        self.assertIn(s.inputs.DONE, s.scan_job().requires)
        self.assertTrue(
            all("n<=116" in s.sources(native)[2] for native in (False, True))
        )

    def test_exports(self):
        import rule_joint_year as year
        import rule_span_files as files

        def query(i, layout):
            return [[0, sum(layout) / 100] for _ in self.panels[i]]

        data = s.experiment(self.panels, self.source, query)
        layouts = s.layouts(data["history"])
        records = {
            k: {
                "bytes": 1000 - n,
                "parameters": s.fit.expected(n),
                "sha256": str(layouts[k]),
            }
            for k, n in files.ARMS.items()
        }
        files.validate(layouts, records)
        for k in files.ARMS:
            self.assertIn(files.TEST, year.trial.job(k, "fresh").requires)
            self.assertIn(year.trial.marker(k, "direct"), year.job(k).requires)
            self.assertIs(year.trial.study(k), files)
        for key, value in (("bytes", 1000), ("parameters", 0), ("sha256", "bad")):
            modified = copy.deepcopy(records)
            modified["span4"][key] = value
            self.assertRaises(ValueError, files.validate, layouts, modified)
        self.assertIn(s.SCAN, files.job().requires)
        self.assertIn(files.DONE, files.job(True).requires)
        self.assertRaises(ValueError, files.path, "span6")

    def test_native(self):
        import rule_span_files as files
        import rule_span_report as report

        panels = [
            [
                (k, p, [1, 3], [], 1)
                for k in s.inputs.KINDS
                for _ in range((4 if stage == 0 else 0) if k == "general" else 6)
            ]
            for p in s.j.PARTS
            for stage in range(3)
        ]
        original = [[10] * len(v) for v in panels]
        scan = s.experiment(
            panels, original, lambda i, layout: [[9, 0.2]] * len(panels[i])
        )
        obs = {
            k: {
                "measurements": [[10, 0.0] if k == "intact" else [9, 0.2]] * 58,
                "ms": [[3.0, 1.0, 2.0]] * 58,
            }
            for k in ("intact", *files.ARMS)
        }
        self.assertEqual(files.stats(scan, obs)["span4"], (58, 0.0, 2.0))
        self.assertAlmostEqual(
            report.costs(scan, panels, "span4", 1)[-1], 1 - math.exp(-0.2)
        )
        obs["open2"]["measurements"][4] = [8, 0.3]
        self.assertEqual(files.stats(scan, obs)["open2"][0], 57)
        obs["intact"]["measurements"][2] = [7, 0.0]
        self.assertRaises(ValueError, files.stats, scan, obs)

    def test_histories(self):
        import rule_span_read as r

        groups = [
            [([1, 3, 34], work + [35, 20, a, 2]) for a in (11, 12)]
            for work in ([4, 5, 6, 7], [7, 6, 5, 4], [])
        ]
        got = list(r.targets(groups))
        self.assertEqual(got[0], [11, 12, [1, 3, 34, 4, 5, 6, 7, 35, 20]])
        self.assertEqual(got[-1], [12, 11, [1, 3, 34, 35, 20]])
        self.assertRaises(
            ValueError, list, r.targets([groups[0], groups[0], groups[2]])
        )
        groups[1][0][1][0] = 900
        self.assertRaises(ValueError, list, r.targets(groups))

    def test_readout(self):
        import rule_span_read as r

        scores = [[1, 0, 3.0], [0, 1, -2.0], [0, 0, 0.0]] * 100
        r.validate(dict.fromkeys(r.ARMS, scores))
        scores[3] = [0, 0, 1.0]
        (correct, rotated, empty), delta = r.outcome(scores, "logic")
        self.assertEqual(correct, set(range(1, 25)))
        self.assertEqual(rotated | empty, set())
        self.assertAlmostEqual(delta, 4.96)
        self.assertEqual(r.outcome(scores, "riddle")[0][0], set(range(25)))
        self.assertEqual(r.ranks(scores, "logic"), (50, 25, 49, 0))
        self.assertIn(r.files.TEST, r.job().requires)
        self.assertIn(r.job(True).marker, r.job().requires)
        scores[0] = [1, 0, -1.0]
        self.assertRaises(ValueError, r.validate, dict.fromkeys(r.ARMS, scores))

    def test_evaluation_aliases(self):
        import identical_trials as same
        import rule_joint_year as y
        from campaign import Work

        a, b = "open4", "span4"
        first = [y.trial.job(a, "fresh"), y.job(a)]
        second = [y.trial.job(b, "fresh"), y.job(b)]
        mapping = {
            other.key: main.key for main, other in zip(first, second, strict=True)
        }
        self.assertEqual(same.filter_pair(first + second, mapping), first)
        self.assertEqual(same.filter_pair(second, mapping), second)
        consumed = (
            first
            + second
            + [Work("more", s.ROOT / "other", ("read",), (second[1].marker,))]
        )
        self.assertEqual(same.filter_pair(consumed, mapping), consumed)

    def test_three_block_comparisons(self):
        import rule_joint_year as y

        c = y.trial.cube
        for block in c.BLOCKS:
            edges = c.edges(block)
            self.assertEqual(len(edges), 4)
            self.assertEqual({k for pair in edges for k in pair}, set(c.CELLS))
            for a, b in edges:
                self.assertEqual(set(c.CELLS[a]) | {block}, set(c.CELLS[b]))
        self.assertEqual(
            len(c.transitions("test", {key: set() for key in c.CELLS})), 12
        )
        self.assertRaises(ValueError, c.edges, 10)
        self.assertEqual(set(c.CELLS), {k for group in c.SETS for k in group})
        for k in c.ARMS:
            self.assertIn(c.TEST, y.trial.job(k, "direct").requires)
            self.assertIn(y.trial.marker(k, "direct"), y.job(k).requires)
            self.assertIn(c.TEST, y.trial.job(k, "fresh").requires)
        inventory = {
            k: {"sha256": k, "bytes": 400 - n, "parameters": s.fit.expected(n)}
            for k, n in c.ARMS.items()
        }
        c.validate(inventory)
        inventory["omit11"]["bytes"] += 1
        self.assertRaises(ValueError, c.validate, inventory)

    def test_request_identities(self):
        import rule_span_cross as c

        def sample(a):
            return {
                "rows": [{"uid": i, "actions": [[v, "", 3]]} for i, v in enumerate(a)]
            }

        data = {"a": sample(["facts", "answer"]), "b": sample(["web", "invalid"])}
        self.assertEqual(c.actions(data, ("a", "b")), {("a", 0), ("b", 0)})
        self.assertEqual(
            c.transitions("test", {"repeat": {1, 3}, "omit11": {2, 3, 4}}),
            ["| test | 11 | repeat | omit11 | 2 | 3 | 2 | 1 | 1 |"],
        )
