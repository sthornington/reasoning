from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import rule_depth_fit as f
import rule_depth_trace as t
import rule_depth_trial as trial


class DepthTests(TestCase):
    def test_every_gap_keeps_both_endpoints(self):
        for start in t.STARTS:
            names = [f.keep_name(f"blk.{i}.ffn_up.weight", start) for i in range(26)]
            self.assertEqual(
                [n for n in names if n], [f"blk.{i}.ffn_up.weight" for i in range(16)]
            )
            self.assertEqual(names[5], "blk.5.ffn_up.weight")
            self.assertEqual(names[25], "blk.15.ffn_up.weight")
            self.assertEqual(names[start + 1 : start + 11], [None] * 10)
        self.assertEqual(f.PARAMETERS, 1623297024)

    def test_positions_include_all_decisions(self):
        for n in (1, 10, 24):
            positions = t.sample(range(222), n)
            self.assertEqual(sorted(set(positions)), positions)
            self.assertEqual(positions[-n:], list(range(222 - n, 222)))
        with self.assertRaises(ValueError):
            t.sample(range(48), 40)

    def test_layout(self):
        parts = [["tools", "fit", 2, 1], ["logic", "check", 3, 2]]
        with (
            TemporaryDirectory() as folder,
            patch.object(t, "STATES", Path(folder) / "state"),
        ):
            with t.STATES.open("wb") as out:
                for i, (_, _, n, _) in enumerate(parts):
                    for j in range(9):
                        width = t.WIDTH if j in (0, 2, 4) else t.HIDDEN
                        np.full((n, width), 100 * i + j, dtype="<f4").tofile(out)
            for site in range(3):
                x, y, k, s, o = f.arrays(parts, site)
                self.assertEqual(
                    x[:, 0].tolist(), [2 * site] * 2 + [100 + 2 * site] * 3
                )
                self.assertTrue((y == 5 - site).all())
                self.assertEqual(o.tolist(), [False, True, False, True, True])
                self.assertEqual(k[2], "logic")
                self.assertEqual(s[1], "fit")

    def test_linear_map_and_selection(self):
        rng = np.random.default_rng(88)
        x = rng.normal(size=(83, 17))
        y = x @ rng.normal(size=(17, 6))
        z = x @ f.regress(x, y).T
        self.assertLess(np.linalg.norm(z - y), 0.02 * np.linalg.norm(y))
        with self.assertRaises(ValueError):
            f.regress(x * 0, y)
        control = {
            "repair": {
                "select": dict.fromkeys(f.KINDS, 0.9),
                "check": dict.fromkeys(f.KINDS, 4),
            }
        }
        self.assertAlmostEqual(f.criterion(control), 0.9)
        control["repair"]["check"]["logic"] = 0
        self.assertAlmostEqual(f.criterion(control), 0.9)

    def test_trials(self):
        src = "\n".join(trial.sources([1, 2]))
        self.assertIn("attn_norm-5", src)
        self.assertIn("blk.15.ffn_up.weight", src)
        self.assertIn("ffn_gate-15", src)
        self.assertNotIn("ffn_norm-25", src)
        self.assertNotIn("2386197504ULL", src)
        for task in trial.TASKS:
            j = trial.job("cut", task)
            self.assertIn(f.DONE, j.requires)
            self.assertEqual(j.command[-3:], ("rule_depth_trial.py", "cut", task))


class ContrastTests(TestCase):
    def test_decomposition(self):
        import rule_depth_pair as pair

        v = np.array([[1.0, 1.0], [1.0, -1.0]])
        z = pair.measure(v, v[::-1])
        self.assertEqual((z["gain"], z["error"], z["better"]), (-1, 2, 0))
        self.assertEqual(pair.measure(v, v + 9)["error"], 0)
        perp = pair.measure(v, v[:, ::-1])
        self.assertEqual((perp["gain"], perp["other"]), (0, 1))
        with self.assertRaises(ValueError):
            pair.measure(v[:1], v[:1])
        with self.assertRaises(ValueError):
            pair.measure(v * 0, v)

    def test_fit_sign(self):
        import rule_depth_pair as pair

        x = np.eye(24)
        p = np.ones(24, dtype=bool)
        for sign in (-1, 1):
            w = pair.update(x, x, p, p, sign)
            stats = pair.measure(x, x @ w.T)
            self.assertGreater(stats["gain"] * sign, 0.9)
        self.assertIn(pair.DONE, trial.job("paired", "tools").requires)
        self.assertNotIn(pair.DONE, trial.job("repair", "tools").requires)


class PositionTests(TestCase):
    def test_control_validation_and_scoring(self):
        import rule_depth_patch as probe
        import rule_depth_report as report

        cases = [
            ("Fourth", [([2, 3], 101), ([3, 2], 102)]),
            ("Verdict", [([4, 5], None)]),
        ]
        self.assertEqual(probe.payload(cases), b"2 2 2 2 3 2 3 2 1 2 4 5\n")
        lines = []
        for label, rows in cases:
            for _, gold in rows:
                for key in probe.methods(label):
                    first = 103 if key == "native" else gold or 104
                    lines.append(f"{key} {first} 0")
                lines.append("RESTORED")
        raw = "\n".join(lines)
        data = probe.parse(raw, cases)
        counts = {"Fourth": 2, "Verdict": 1}
        probe.validate(data, counts)
        results = report.patch_rows("Fourth", data["Fourth"], cases, {0}, "repair")
        self.assertIn("| 2 | 1 | 0 | 0 | 1 |", results[0])
        self.assertIn("| 0 | 0 | 1 | 0 | 0 |", results[1])
        self.assertEqual(
            len(report.patch_rows("Verdict", data["Verdict"], cases, None, "paired")), 5
        )
        with self.assertRaises(ValueError):
            probe.parse(raw.replace("RESTORED", ""), cases)
        data["Fourth"]["full"][0][0] = 4
        with self.assertRaises(ValueError):
            probe.validate(data, counts)

    def test_patch_dependencies(self):
        import rule_depth_patch as probe

        for arm in probe.FILES:
            j = probe.job(arm)
            self.assertIn(trial.marker(arm, "short"), j.requires)
            self.assertEqual(j.command[-2:], ("rule_depth_patch.py", arm))


class MatchedFileTests(TestCase):
    def test_control_versus_tested_file(self):
        import rule_depth_report as report

        groups = [{0, 1}, {2, 3}, {4, 5}]
        rows = report.grouped_comparisons(
            {
                ("repair", "base"): {1, 2},
                ("paired", "base"): {2, 3, 4},
                ("paired", "conditional"): {1},
            },
            {1, 2, 4},
            groups,
        )
        self.assertEqual(
            [x for x in rows if x.startswith("| base |")],
            [
                "| base | paired | repair | All | 2 | 3 | 2 | 1 | 2 | 1 | 0 | 1.0000 |",
                "| base | paired | repair | Teacher | 2 | 2 | 1 | 1 | 1 | 1 | 1 | 1.0000 |",
            ],
        )
        self.assertEqual(
            report.grouped_comparisons({("paired", "base"): {1}}, set(), groups), []
        )

    def test_completion_categories(self):
        import rule_depth_report as report

        scores = {
            "logic": ["extra"] + ["correct"] * 2 + ["wrong"] * 3 + ["timeout"] * 1014
        }
        data = {
            "scores": {"base": scores, "conditional": scores},
            "buffers": {"model": 11, "KV": 10, "compute": 1},
            "seconds": 5,
        }
        lines = report.completion("cut", data)
        self.assertIn("| cut | base | 2 | 3 | 1 | 1014 |", lines[0])
        self.assertEqual(len(lines), 2)
        scores["logic"].pop()
        with self.assertRaises(ValueError):
            report.completion("cut", data)


class CoverageTests(TestCase):
    def test_position_budget_and_holdout(self):
        def layout(rows):
            kind = np.concatenate([np.repeat(k, n) for k, _, n in rows])
            part = np.concatenate([np.repeat(s, n) for _, s, n in rows])
            return None, None, kind, part, np.zeros(len(kind), dtype=bool)

        old = layout(
            [
                ("logic", "check", 264),
                ("logic", "fit", 528),
                ("general", "fit", 176),
                ("tools", "fit", 319),
                ("tools", "select", 120),
            ]
        )
        new = layout(
            [("long", "fit", 528), ("mixed", "fit", 528), ("twin", "fit", 319)]
        )
        choices = trial.mix.indices(old, new)
        self.assertEqual(set(choices), set(trial.mix.ARMS))
        for arm, idx in choices.items():
            brief, twin = trial.mix.ARMS[arm]
            self.assertEqual(len(idx), 1870)
            self.assertEqual(len(set(idx)), 1870 if twin else 1551)
            self.assertFalse(set(idx) & set(np.flatnonzero(old[3] != "fit")))
            selected = idx[idx >= len(old[2])] - len(old[2])
            self.assertEqual(int((new[2][selected] == "mixed").sum()), 528 * brief)
            self.assertEqual(int((new[2][selected] == "twin").sum()), 319 * twin)
            for task in trial.TASKS:
                self.assertIn(trial.mix.DONE, trial.job(arm, task).requires)
        new[3][0] = "bad"
        with self.assertRaises(ValueError):
            trial.mix.indices(old, new)

    def test_matched_action(self):
        check = trial.mix.extra.check_tool
        x = ([1, 2, 3, 7, 8, 9], 3)
        y = ([2, 1, 3, 7, 8, 9], 3)
        z = ([2, 1, 3, 7, 5, 9], 3)
        check(x, y, False)
        check(x, z, True)
        for b, change in ((y, True), (z, False), (x, False)):
            with self.assertRaises(ValueError):
                check(x, b, change)
