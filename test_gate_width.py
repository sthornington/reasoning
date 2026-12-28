"""Structural and paired comparisons for cross-width intervention replays."""

import unittest
from unittest.mock import patch

import gate_trial as t
import gate_width as g


class CrossWidth(unittest.TestCase):
    def test_locked_sites_never_enter_selection(self):
        locked, adjacent = g.FIXED.values()
        self.assertTrue(set(locked).isdisjoint(adjacent))
        self.assertEqual(
            [abs(a - b) for a, b in zip(locked, adjacent, strict=True)], [1] * 4
        )
        arms = list(g.jobs())
        for arm, job in zip(g.ARMS, arms, strict=True):
            self.assertIn(g.h.DONE, job.requires)
            self.assertEqual(job.marker, g.marker(arm))
            for k in g.n.FILES:
                self.assertEqual(g.n.marker(k) in job.requires, arm == "small")
        self.assertTrue(set(g.WIDE) | set(g.SMALL) <= set(t.FILES))

    def test_direction_is_paired(self):
        value = {"groups": 0, "margins": [2.0] * 6}
        panel = dict.fromkeys(["base", "strong", "quiet", "random"], value)
        panel["locked"] = {"margins": [1.0] * 4 + [2.0, 3.0]}
        panel["adjacent"] = {"margins": [0.0, 1.0, 2.0, 3.0, 3.0, 3.0]}
        self.assertEqual(g.contrast(panel)[:6], ["+2.000", 0, "+0.500", 4, "+0.000", 3])

    def test_files_loaded_before_use(self):
        for k in (g.h.PARENT, "native-steps", "map-pair", "answers"):
            with (
                patch.object(t, "spec", return_value={"adapter": "verified"}),
                patch.object(t.t.trial, "adapter", return_value=([], {})) as launch,
                patch.object(t, "save"),
            ):
                t.run(k, "direct")
                self.assertEqual(launch.call_args.kwargs["files"], t.t.adapter_files(k))
        with (
            patch.object(t, "spec", return_value={}),
            patch.object(t.e, "run_student", return_value=([], {})) as launch,
            patch.object(t, "save"),
        ):
            t.run(g.b.BASE, "direct")
            self.assertEqual(launch.call_args.args[0], g.b.BASE)

    def test_second_draw_and_controls(self):
        p = t.p
        sites = {"strong": g.FIXED["locked"], "random": [3, 6, 9, 25]}
        with patch.object(g.h, "config", return_value={"source": "test"}):
            cfg = {k: p.config(k, {"sites": sites}, [], []) for k in p.REPEAT}
        self.assertEqual(cfg["guard-near"]["seed"], p.SEED)
        self.assertNotEqual(p.SEED, p.SECOND)
        for k in p.REPEAT:
            self.assertEqual(cfg[k]["protected"], not k.endswith("open"))
            if k.startswith("repeat"):
                self.assertEqual(cfg[k]["seed"], p.SECOND)
            if k.endswith("near"):
                self.assertEqual(cfg[k]["layers"], g.FIXED["adjacent"])
        self.assertEqual(cfg["repeat-open"]["layers"], cfg["repeat-strong"]["layers"])
        self.assertEqual(cfg["repeat-random"]["layers"], sites["random"])
        with self.assertRaises(ValueError):
            p.config("repeat-near", {"sites": {"strong": [2, 3, 4, 5]}}, [], [])

    def test_within_draw_only(self):
        from gate_report import matched

        left = {"minimal": {0, 1, 2}, "pairs": {3}, "reading": set()}
        right = {"minimal": {1, 4}, "pairs": {4}, "reading": {1}}
        records = {"guard-strong": (left, {}), "repeat-near": (right, {})}
        self.assertFalse(matched(records, 24))
        records["repeat-strong"] = (left, {})
        self.assertIn(
            "| 2 | Neighbor, second draw | 2 / 1 / 1 | 1 / 0 / 1 | 0 / 0 / 1 |",
            matched(records, 24),
        )

    def test_substitution_keeps_three_identical_sites(self):
        v = {
            "sites": {"strong": [17, 19, 20, 24], "locked": [17, 20, 23, 24]},
            "panels": {
                name: {
                    "strong": {"margins": [0] * 6},
                    "locked": {"margins": [2.0] * 3 + [-1.0] * 3},
                }
                for name in g.h.PANELS
            },
        }
        self.assertEqual(g.substitution(v), ["+0.500", 3] * 3)
        v["sites"]["strong"] = [1, 2, 3, 4]
        self.assertIsNone(g.substitution(v))

    def test_first_command_breakdown(self):
        import state_report as r

        actions = [
            ("facts", "x"),
            ("facts", "y"),
            ("web", "y"),
            ("answer", ""),
            ("invalid", ""),
            ("cutoff", ""),
            ("answer", ""),
        ]
        qs = [
            {"uid": i, "name": "x", "condition": "reading" if i == 6 else "absent"}
            for i in range(len(actions))
        ]
        rows = [
            {"uid": i, "actions": [[kind, key, 1]]}
            for i, (kind, key) in enumerate(actions)
        ]
        self.assertEqual(r.command_counts(qs, rows), [1] * 6)
        self.assertRaises(ValueError, r.command_counts, qs, rows[::-1])

    def test_factorial_prompts_and_interaction(self):
        import gate_factorial as f

        for group in ("A", "B"):
            first, last = [f.prompts(group + " " + name) for name in ("first", "last")]
            self.assertEqual(len(set(first + last)), 48)
            for (_, a), (_, b) in zip(first, last, strict=True):
                self.assertEqual(a.splitlines()[1:3], b.splitlines()[1:3][::-1])
            for i in range(0, 24, 4):
                a, b, c, d = [q.splitlines() for _, q in first[i : i + 4]]
                self.assertEqual(a[0], b[0])
                self.assertEqual(c[0], d[0])
                self.assertEqual(a[1:], c[1:])
                self.assertEqual(b[1:], d[1:])
        self.assertEqual(len(f.SWAPS), 8)
        self.assertEqual(sorted(f.SWAPS["110"]), [17, 19, 20, 24])
        self.assertEqual(sorted(f.SWAPS["101"]), g.FIXED["locked"])
        vals = {"00": 5.0, "01": 4.0, "10": 3.0, "11": 1.0}
        fake = {
            name: {code: [vals[code[1:]] * (1 + int(code[0]))] * 6 for code in f.SWAPS}
            for name in f.PANELS
        }
        self.assertEqual(f.measures(fake, 0), [(2, 1, 1, 1)] * 12)
        self.assertEqual(f.measures(fake, 1), [(4, 2, 2, 2)] * 12)
        self.assertEqual(list(f.uncertainty(fake)), [(1,) * 5, (2,) * 5, (1,) * 5])
