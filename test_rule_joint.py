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
