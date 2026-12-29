"""Exercise sequence ranking and export verification on artificial responses."""

import copy
import io
from unittest import TestCase

import rule_sequence as s
import rule_sequence_files as files


class SequenceTests(TestCase):
    def setUp(self):
        self.rows = [[k, [4, 5, 6], [8, 9, 10, 11, 2]] for k in s.inputs.KINDS]
        self.ref = [[[i, 0.0, 1.0] for i in v[-1]] for v in self.rows]

    def test_indices_and_families(self):
        # A skill with twice as many examples must not gain double weight.
        changed = copy.deepcopy(self.ref)
        changed[0][1] = [5, 1.0, 3.0]
        changed[0][-1][2] = 0.0
        result = s.scores(self.rows, self.ref, changed)
        self.assertEqual(result["sparse"], [0] * 5)
        self.assertTrue(0 < result["dense"][0] < 0.2)
        self.assertAlmostEqual(result["regret"][0], 1.2)
        doubled = s.scores(
            self.rows + self.rows[:1], self.ref + self.ref[:1], changed + changed[:1]
        )
        self.assertEqual(doubled, result)
        changed[0][-1][1] = 1.0
        self.assertGreater(s.scores(self.rows, self.ref, changed)["sparse"][0], 0.0)

    def test_no_compensation(self):
        m = {
            (6, 11): {"regret": [0, 0, 0, 0, 5], "sparse": [0, 0, 0, 0, 5]},
            (6, 24): {"regret": [2] * 5, "sparse": [2] * 5},
        }
        self.assertEqual(s.rank(m, "regret")[0], (6, 24))
        self.assertEqual(s.rank(m, "sparse")[0], (6, 11))

    def test_check_independence(self):
        def run(held):
            requests = []

            def query(part, pair):
                requests.append(part)
                values = copy.deepcopy(self.ref)
                for r in values:
                    for v in r:
                        v[1] = held if part else sum(pair) / 100
                        v[2] = held if part else 10 - sum(pair) / 100
                return values

            r = s.experiment([self.rows] * 2, self.ref * 2, query)
            self.assertEqual(requests, [0] * 88 + [1] * 2)
            self.assertEqual(r["winners"]["sparse"], [6, 8])
            self.assertEqual(r["winners"]["regret"], [21, 24])
            return r["winners"]

        self.assertEqual(run(0), run(12))
        self.assertEqual(len({s.key_for(x) for x in s.PAIRS}), 88)

    def test_parse(self):
        self.assertEqual(s.payload(self.rows[:1]), "1\n3 5 4 5 6 8 9 10 11 2\n")
        line = "1.5" + " 5 0 1" * 5 + "\n"
        values, times = s.parse(io.StringIO(line), self.rows[:1], True)
        self.assertEqual(times, [1.5])
        self.assertEqual(len(values[0]), 5)
        for x in (
            line.replace("0 1", "0 nan"),
            line.replace("0 1", "1 1"),
            line[:-4],
            line.replace("1.5", "-1"),
        ):
            self.assertRaises(ValueError, s.parse, io.StringIO(x), self.rows[:1], True)

    def test_alias(self):
        prior = {"span2": [6, 11]}
        selections = {"sparse": [6, 11], "dense": [8, 10], "regret": [8, 10]}
        self.assertEqual(
            files.resolve(selections, prior),
            {"sparse": "span2", "dense": "seq-dense", "regret": "seq-dense"},
        )
        self.assertRaises(
            ValueError, files.resolve, {**selections, "regret": [11, 24]}, prior
        )

    def test_native_replay(self):
        changed = copy.deepcopy(self.ref)
        self.assertEqual(files.compare(self.rows, self.ref, changed), [25, 25, 0, 0])
        changed[0][1] = [3, 0.25, 1.75]
        self.assertEqual(
            files.compare(self.rows, self.ref, changed), [25, 24, 0.25, 0.75]
        )
        changed[0].pop()
        self.assertRaises(ValueError, files.compare, self.rows, self.ref, changed)

    def test_invalid_response(self):
        panel = []
        for kind in (
            ["database", "database", "web", "verdict"] * 6
            + ["logic"] * 6
            + ["riddle"] * 6
        ) * 2:
            i = len(panel) + 120
            if kind in s.inputs.KINDS[:3]:
                panel.append([kind, [i, 34, 35, 6566, 1058], [21, 2]])
            else:
                panel.append([kind, [i, 18, 34], [19, 35, 31, 2]])
        groups = [panel[:36], panel[36:]]
        s.inputs.validate(groups)
        self.assertRaises(ValueError, s.inputs.validate, [groups[0]] * 2)
        panel[0][2][-1] = 4
        self.assertRaises(ValueError, s.inputs.validate, groups)


class TransferTests(TestCase):
    def test_extreme_partners(self):
        import rule_sequence_report as report
        import rule_sequence_transfer as transfer

        costs = dict.fromkeys(s.PAIRS, 0.0)
        costs[6, 11] = -1.0
        costs[7, 11] = 1.0
        locks = transfer.contrasts(costs, True, 0.5)
        self.assertEqual(len(locks), 7)
        self.assertAlmostEqual(transfer.reassigned(costs, locks, 0.5)[0], 7 / 110)
        self.assertEqual(transfer.reassigned(costs, locks, 1.5)[1], 0)
        self.assertIn((11, 24, 6, 7), locks)
        self.assertEqual(transfer.transfer(costs, locks, 0.5), (7, 7, 7))
        self.assertEqual(
            transfer.transfer({k: v * 0.2 for k, v in costs.items()}, locks, 0.5),
            (7, 7, 0),
        )
        other = costs.copy()
        other[6, 11] = 0.0
        other[9, 11] = -1.0
        self.assertEqual(transfer.transfer(other, locks, 0.5), (7, 0, 0))
        self.assertEqual(
            report.conditional({p: (v,) for p, v in costs.items()}, True, 0.5)[:2],
            (28, 7),
        )
        self.assertFalse(transfer.contrasts(costs, False, 0.5))
        self.assertRaises(ValueError, transfer.contrasts, costs, False, 0)

    def test_stop_partition(self):
        import rule_sequence_report as report

        panel = [["web", [1, 3, 4], [8, 9, 2]]] * 4
        scores = [
            [[j, 0.0, 1.0] for j in target]
            for target in ([4, 9, 2], [8, 4, 2], [8, 9, 1], [8, 9, 2])
        ]
        self.assertEqual(report.mismatches(panel, scores, "web"), [1, 1, 1, 1])
        self.assertEqual(report.full_hits(panel, scores), [0, 1, 0, 0, 0])
        self.assertRaises(ValueError, report.mismatches, panel, scores[:3], "web")

    def test_rollback_data(self):
        import rule_sequence_transfer as transfer

        ref = {"reference": list(range(72)), "rows": [{}, {"123": [1, 2]}]}
        d = {"ref": list(range(36, 72)), "scores": {"123": [1, 2]}}
        transfer.check_replay("wide-check", d, ref)
        self.assertIn("2386197504ULL", transfer.sources(True)["bypass.h"])
        d["scores"]["123"][1] = 3
        self.assertRaises(ValueError, transfer.check_replay, "wide-check", d, ref)
        self.assertRaises(ValueError, transfer.marker, "bad")

    def test_supplied_work(self):
        import rule_sequence_report as report

        panel = [["logic", [1], [4, 35, 7, 8, 2]]] * 3
        values = [
            [[v, 0.0, 1.0] for v in seq]
            for seq in ([4, 35, 7, 8, 2], [4, 35, 7, 8, 9], [4, 22, 11, 8, 2])
        ]
        self.assertEqual(report.after_work(panel, values, "logic"), [2, 2, 2, 2, 1])
        self.assertRaises(ValueError, report.after_work, panel, values, "riddle")
        self.assertRaises(ValueError, report.after_work, panel, values, "web")

    def test_reuse(self):
        import rule_sequence_cross as cross

        self.assertEqual(cross.path("open2"), files.span.path("open2"))
        self.assertEqual(len(set(map(s.key_for, cross.PAIRS.values()))), 4)
        self.assertTrue(all(tuple(p) in s.PAIRS for p in cross.PAIRS.values()))
        self.assertFalse(set(files.ARMS) & set(cross.ARMS))
        self.assertRaises(ValueError, cross.path, "unselected")

    def test_order_format_diagnostic(self):
        import rule_sequence_games as games

        layout = ("ABC", "231", "123")
        answers = ["CAB", "C A  B", "C,AB", "C AB ", "C\tAB", "cAB", "A B C"]
        records = [
            {"moves": ["A", "B"], "done": True, "final": a, "correct": i == 0}
            for i, a in enumerate(answers)
        ]
        layouts = [layout] * len(records)
        self.assertEqual(games.match(records, layouts), ({0}, {0, 1}))
        records[1]["done"] = False
        self.assertEqual(games.match(records, layouts), ({0}, {0}))
        self.assertRaises(ValueError, games.match, records, layouts[:-1])
        records[0]["moves"] = ["B"]
        self.assertRaises(ValueError, games.match, records, layouts)
        records[0]["correct"] = False
        records[2]["correct"] = True
        self.assertRaises(ValueError, games.match, records, layouts)

    def test_order_requires_both_goals(self):
        import rule_sequence_games as games

        self.assertEqual(games.paired({0, 1, 2, 5, 6, 7}, 8), {0, 3})
        self.assertEqual(games.paired({1, 2}, 4), set())
