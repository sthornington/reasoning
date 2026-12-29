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
