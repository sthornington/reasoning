import copy
import math
from unittest import TestCase

import rule_joint as j
import rule_joint_trial as trial

fit = trial.fit


class JointTests(TestCase):
    def setUp(self):
        self.groups = [
            [(k, part, [10, 20, 30], [], 2) for k in j.f.base.KINDS] for part in j.PARTS
        ]
        self.source = [[1, 2, 3], [1, 2, 3]]

    def test_masks(self):
        self.assertEqual(j.mask([6, 9, 24]), (1 << 6) + (1 << 9) + (1 << 24))
        for q in ([], [7, 7], [5], [25], list(range(6, 15))):
            self.assertRaises(ValueError, j.mask, q)
        self.assertEqual(j.prefix(self.groups), "6\n" + "2 10 20\n" * 6)
        for line in ("source 0 .01", "source 3 nan", "invalid 0 0", "source 131072 0"):
            self.assertRaises(ValueError, j.observation, line, "source")

    def test_cost(self):
        rows = self.groups[0] + self.groups[0][:1] * 8
        v = [[1, 0], [1, 0], [2, 1000]] + [[1, 0]] * 8
        self.assertAlmostEqual(j.cost(rows, v), 1 / 3)
        v[2][1] = math.inf
        self.assertRaises(ValueError, j.cost, rows, v)

    def test_conditional(self):
        def query(part, layout):
            kl = sum(layout) / 100
            if len(layout) == 2 and 16 in layout:
                kl = 0.01
            return [[i, kl] for i in self.source[part]]

        data = j.experiment(self.groups, self.source, query)
        j.validate(self.groups, data)
        paths = j.paths(data["history"])
        self.assertEqual(paths["joint"][:2], [6, 16])
        self.assertEqual(paths["frozen"][:2], [6, 7])
        for a, b in zip(*paths.values(), strict=True):
            self.assertEqual(a in j.f.WIDE, b in j.f.WIDE)
        other = j.experiment(
            self.groups,
            self.source,
            lambda p, q: query(p, q) if not p else [[1, 4]] * 3,
        )
        self.assertEqual(data["history"], other["history"])
        bad = copy.deepcopy(data)
        bad["history"][0]["joint"] = 24
        self.assertRaises(ValueError, j.validate, self.groups, bad)
        bad = copy.deepcopy(data)
        bad["records"][1]["9999"] = []
        self.assertRaises(ValueError, j.validate, self.groups, bad)
        cfg = {"layouts": fit.layouts(data["history"])}
        docs = {
            k: {
                "parameters": fit.expected(n),
                "padding": fit.PAD * (26 - n),
                "bytes": fit.PARENT_BYTES - 100 * n,
                "sha256": str(cfg["layouts"][k]),
            }
            for k, n in fit.ARMS.items()
        }
        fit.validate(cfg, docs)
        docs["joint8"]["bytes"] += 1
        self.assertRaises(ValueError, fit.validate, cfg, docs)

    def test_chain(self):
        self.assertEqual(fit.expected(8), 2370419712)
        self.assertEqual(fit.expected(0) - 26 * fit.PAD, 3221978112)
        for name in fit.ARMS:
            for task in trial.TASKS:
                work = trial.job(name, task)
                self.assertIn(fit.DONE, work.requires)
                self.assertEqual(work.command[-3:], ("rule_joint_trial.py", name, task))
        self.assertIn(j.DONE, fit.job().requires)
        self.assertIn(j.wide.DONE, j.job().requires)

    def test_replay(self):
        import rule_joint_replay as replay

        program = "\n".join(replay.sources())
        self.assertIn("cp.cb_eval=nullptr", program)
        self.assertNotIn("cp.cb_eval=hook", program)
        self.assertIn("Nonrepeatable logits", program)
        raw = "0 2 0\n1 3 0.5\nTIME 1 0 1\nTIME 1 1 2\nTIME 2 1 3\nTIME 2 0 4\nTIME 3 0 5\nTIME 3 1 6\nVERIFIED 0\n"
        v = replay.parse(raw, 2, ("intact",))["intact"]
        self.assertEqual(v["ms"], [[1, 4, 5], [2, 3, 6]])
        for old, new in [
            ("TIME 2 1", "TIME 2 0"),
            ("VERIFIED 0", ""),
            (" 1 3 0.5", " 1 3 nan"),
            ("TIME 1 0 1", "TIME 1 0 -1"),
        ]:
            with self.assertRaises(ValueError):
                replay.parse(raw.replace(old.lstrip(), new), 2, ("intact",))

    def test_task_ids(self):
        import rule_joint_report as report

        panel = {
            section: {"reading": {1}, "tools": {1}, "minimal": {1}}
            for section in ("first", "second")
        }
        values = report.categories("direct", panel)
        self.assertEqual(values["All readings"], (48, {("Read A", 1), ("Read B", 1)}))
        self.assertEqual(
            values["All searches"], (192, {("Search A", 1), ("Search B", 1)})
        )
        puzzles = {"groups": {"logic": {1}, "riddle": {1}}, "wins": {2}}
        self.assertEqual(
            report.categories("fresh", puzzles)["All pairs"],
            (16, {("logic", 1), ("riddle", 1)}),
        )

    def test_factorial(self):
        import rule_joint_report as report

        self.assertEqual(
            report.damage({1, 2, 3, 4, 5}, {2, 4, 5}, {1, 4, 5}, {3, 5}),
            (5, 1, 1, 1, 1, 1, 3),
        )
        for name in trial.isolate.ARMS:
            self.assertIn(trial.isolate.DONE, trial.job(name, "direct").requires)
            with self.assertRaises(ValueError):
                trial.job(name, "fresh")
        self.assertIn(fit.DONE, trial.isolate.job().requires)

    def test_projected_ablations(self):
        parts = trial.parts
        self.assertEqual(len(parts.EDITS), 6)
        for name, (block, fields) in parts.EDITS.items():
            self.assertEqual(parts.ARMS[name], 0)
            self.assertEqual(
                set(parts.names(name)),
                {f"blk.{block}.{parts.KEYS[field]}.weight" for field in fields},
            )
            self.assertIn(parts.DONE, trial.job(name, "direct").requires)
            self.assertRaises(ValueError, trial.job, name, "fresh")
        self.assertEqual(
            set(parts.job().requires),
            {trial.marker(k, "direct") for k in trial.isolate.ARMS},
        )

    def test_protection(self):
        import rule_keep14 as p

        cfg = {
            "original": {
                "2": [14, 19],
                "4": [8, 13, 14, 19],
                "8": [7, 8, 9, 10, 13, 14, 19, 21],
            }
        }

        def measure(part, layout):
            return [[2, k * 0.01] for k in [sum(layout)] * 3]

        result = p.experiment(cfg, self.groups, measure)
        record = {
            "records": [
                {
                    str(j.mask(layout)): measure(0, layout)
                    for layout in p.options([14, 19]).values()
                }
            ]
        }
        p.verify(cfg, self.groups, record, result)
        changed = p.experiment(
            cfg, self.groups, lambda i, l: [[1, 8]] * 3 if i else measure(i, l)
        )
        self.assertEqual(changed["choices"], result["choices"])
        for arm, n in p.ARMS.items():
            layout = set(result["choices"][arm]["layout"])
            base = set(cfg["original"][str(n)])
            self.assertEqual(base - layout, {14})
            self.assertEqual(len(layout & j.f.WIDE), len(base & j.f.WIDE))
            self.assertEqual(len(layout), n)
            self.assertIn(p.DONE, trial.job(arm, "direct").requires)
            self.assertIn(p.DONE, trial.job(arm, "fresh").requires)
        bad = copy.deepcopy(result)
        bad["selection"]["2"]["8"][0] = [2, 0.81]
        self.assertRaises(ValueError, p.verify, cfg, self.groups, record, bad)
        self.assertRaises(ValueError, p.options, [19])

    def test_replication(self):
        import rule_joint_year as y

        for arm in y.ARMS:
            v = y.job(arm)
            self.assertIn(trial.marker(arm, "direct"), v.requires)
            self.assertEqual(v.command[-2:], ("rule_joint_year.py", arm))
            self.assertIn(y.other.season.marker("teacher"), v.requires)
        self.assertEqual(len(set(y.ARMS)), len(y.ARMS))
        self.assertEqual(len(set(y.ARMS[:32])), 32)
        self.assertEqual(
            set(y.ARMS[32:40]),
            {"plus13", "plus17", "open2", "span2", "open4", "span4", "open8", "span8"},
        )
        self.assertEqual(
            y.ARMS[40:],
            (
                *trial.cube.ARMS,
                *trial.eleven.ARMS,
                *trial.steps.ARMS,
                *trial.sequence.ARMS,
                *trial.requests.ARMS,
                *trial.larger.ARMS,
            ),
        )

    def test_projection_switches(self):
        x = trial.crossed
        self.assertEqual(x.ORIGINAL, (12, 16, 18))
        self.assertEqual(x.ALL[0], "local4")
        self.assertEqual(x.ALL[-1], "chain4")
        self.assertEqual(len(set(x.ALL)), 8)
        for index, mask in enumerate((4, 2, 1)):
            edges = x.edges(index)
            self.assertEqual(len(edges), 4)
            self.assertEqual({a for edge in edges for a in edge}, set(x.ALL))
            for a, b in edges:
                self.assertEqual(x.ALL.index(a) ^ x.ALL.index(b), mask)
                self.assertEqual(x.ALL.index(b) - x.ALL.index(a), mask)
        self.assertRaises(ValueError, x.edges, 3)
        for arm in x.ARMS:
            self.assertIn(x.DONE, trial.job(arm, "direct").requires)
            self.assertIn(x.DONE, trial.job(arm, "fresh").requires)
        for arm in ("local4", "chain4"):
            self.assertIn(trial.marker(arm, "direct"), x.job().requires)

    def test_conditioned_openings(self):
        from rule_joint_report import call_counts

        cases = [
            {"uid": i, "need": k}
            for i, k in enumerate(["web", "both", "catalog", "read", "read"])
        ]
        records = [
            {"uid": i, "actions": [(a,)]}
            for i, a in enumerate(["facts", "web", "invalid", "answer", "web"])
        ]
        self.assertEqual(call_counts(cases, records), (3, 2, 2, 1, "+16.7"))
        for action in ("cutoff", "web", "answer"):
            for record in records:
                record["actions"] = [(action,)]
            self.assertEqual(call_counts(cases, records)[-1], "+0.0")
        self.assertRaises(ValueError, call_counts, cases, records[::-1])
        self.assertRaises(ValueError, call_counts, cases[:3], records[:3])

    def test_paired_switches(self):
        import rule_joint_report as r

        x = trial.crossed
        target = ({1, 2}, {3})
        results = {}
        for index, arm in enumerate(x.ALL):
            left, right = ({1, 5}, {2, 1}) if index & 1 else ({2, 1}, {5})
            results[arm] = (right, set()) if index & 4 else (left, {3})
        pairs = r.switches(results, target, 0)
        self.assertEqual(pairs[0][2:], (1, 2, -1, -2, 0, 1, -1, -1))
        self.assertEqual(pairs[1][2:], (1, 1, 0, 1, 0, 1, -1, -1))
        for entry in r.switches(results, target, 1):
            self.assertEqual(entry[2:], (0,) * 8)
        results.pop("local4")
        self.assertRaises(ValueError, r.switches, results, target, 0)

    def test_sequential(self):
        import numpy as np

        import rule_chain_fit as chain
        import rule_chain_states as t

        self.assertEqual(
            chain.sites([7, 8, 9, 10, 13, 19, 21, 23]),
            [(6, 10, 6), (12, 13, 8), (18, 19, 13), (20, 21, 14), (22, 23, 15)],
        )
        self.assertRaises(ValueError, chain.sites, [14, 19])
        for arm, n in chain.ARMS.items():
            self.assertIn(chain.marker(n), trial.job(arm, "fresh").requires)
            self.assertIn(t.DONE, chain.job(n).requires)
        code = "\n".join(t.sources())
        self.assertIn("3244981248ULL-drop*109320192ULL", code)
        self.assertIn("Start+site", code)
        seq = np.arange(t.STRIDE * 3, dtype="f4")
        x, y = chain.arrays(seq, [2, 1])
        self.assertEqual(x.shape, (3, 8448))
        self.assertEqual(y.shape, (3, 3072))
        self.assertEqual(y[0, 0], 8448 * 2)
        self.assertEqual(x[2, 0], t.STRIDE * 2)
        allstates = np.arange(t.STRIDE * 3 * 20, dtype="f4")
        a, b = chain.arrays(allstates, [2, 1], 14)
        self.assertEqual(a[0, 0], 18 * t.STRIDE)
        self.assertEqual(b[2, 0], 49 * t.STRIDE + 8448)
        self.assertRaises(ValueError, chain.arrays, allstates[:-1], [2, 1], 14)

    def test_transfer_counts(self):
        from unittest.mock import patch

        import rule_joint_report as r

        rows = [
            {"name": f"topic{i}", "condition": str(j), "above": bit, "need": "web"}
            for i in range(12)
            for j in range(5)
            for bit in (False, True)
        ]
        with (
            patch.object(
                r.trial.c.g.t.task,
                "panel",
                return_value=[v for v in rows if int(v["condition"]) < 3],
            ),
            patch.object(r.trial.c.g, "panel", return_value=rows),
        ):
            groups = r.families("direct")
            self.assertEqual(len(groups), 24)
            self.assertEqual(len(set.union(*groups)), 192)
        with (
            patch.object(r.year.other.season.b, "load", return_value=None),
            patch.object(r.year.other.season, "panel", return_value=rows),
        ):
            groups = r.families("year")
            self.assertEqual(len(groups), 12)
            self.assertEqual(len(set.union(*groups)), 120)
