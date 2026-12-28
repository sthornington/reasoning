"""Tests for causal ranking, the matched disjoint edits and transfer by index."""

import math
import unittest
from unittest.mock import patch

import torch

import gate_trial as gate
import layer_reserve as z
import rank_restore as r
import work_repeat as repeat


class RankRestore(unittest.TestCase):
    def test_collateral_damage_is_separate(self):
        # One regained ordering, one new ordering, one lost ordering, one other loss.
        self.assertEqual(
            r.transfer_counts(
                set("abcd"), set("abcf"), set("abd"), set("bf"), set("ac")
            ),
            [1, 2, 1, 1, 1, 2, 2],
        )

    def test_rank_report_includes_each_condition(self):
        def probe(n, v):
            return [{"margin": [v] * n, "both": 0}] * (2 if n == 8 else 3)

        item = {"layers": [0, 1, 2, 3], "scores": probe(16, 0.0), "bytes": 100}
        record = {
            "map": {"target": probe(8, 0.0), "scan": [probe(8, 1.0)] * 26},
            "parent": probe(16, 1.0),
            "target": probe(16, 0.0),
            "sizes": [1.0] * 26,
            "selected": item["layers"],
            "edits": {k: item for k in r.arms("local")},
        }
        with (
            patch.object(r, "marker") as marker,
            patch.object(r.f, "model") as model,
            patch.object(r, "checked", return_value=record),
        ):
            marker.return_value.exists.side_effect = [True, False, False]
            model.return_value.stat.return_value.st_size = 1024
            stats = {
                k: (set(), set(), {"order": []})
                for k in ("teacher", *r.ROUTES["local"], *r.arms("local"))
            }
            lines = r.report(stats)
        headers = [l.count("|") for l in lines if l.startswith("|---")]
        self.assertEqual(headers, [6, 6, 5, 10])
        width = None
        for line in lines:
            if not line:
                width = None
            elif line.startswith("|"):
                width = width or line.count("|")
                self.assertEqual(width, line.count("|"))

    def test_questions(self):
        other = {q.prompt for q in (*z.live.fresh(), *repeat.panel()[0])}
        other.update(x[0] for v in r.local.w.examples()[:2] for x in v)
        for flag in (False, True):
            cases = r.examples(flag)
            self.assertEqual(len(cases), 3 * r.PAIRS[flag])
            self.assertFalse(other & {q for q, _, _ in cases})
            other.update(q for q, _, _ in cases)
            for a, c, b in zip(cases[::3], cases[1::3], cases[2::3], strict=True):
                self.assertEqual(c[2], b[2])
                self.assertNotEqual(c[2], a[2])
                self.assertEqual(a[0].split("Who")[0], b[0].split("Who")[0])
                self.assertEqual(a[0].split("Who")[1], c[0].split("Who")[1])
                self.assertEqual(a[1].split(".")[0], b[1].split(".")[0])
                self.assertEqual(a[1].split(".")[1], c[1].split(".")[1])

    def test_common_reply_only(self):
        a = ([34], [90, 91], [5, 7, 2])
        b = ([33, 34], [90, 92], [5, 6, 2])
        self.assertEqual(
            r.answered(a, b, True),
            [([34, 90, 91, 35, 5], 7, 6), ([33, 34, 90, 92, 35, 5], 6, 7)],
        )
        self.assertEqual(
            r.answered(a, b, False), [([34, 35, 5], 7, 6), ([33, 34, 35, 5], 6, 7)]
        )
        self.assertRaises(ValueError, r.answered, a, a, True)

    def test_effective_sizes_and_restore(self):
        gen = torch.Generator().manual_seed(33)
        old = [
            (torch.randn(3, 18, generator=gen), torch.randn(8, 3, generator=gen))
            for _ in range(26)
        ]
        new = [(x * 0.8, y) for x, y in old]
        sizes = r.norm_changes(old, new)
        for (a, b), (x, _), length in zip(old, new, sizes, strict=True):
            self.assertAlmostEqual(
                length, float((b @ (a - x)).norm()) * r.s.d.ALPHA / r.s.d.RANK, places=5
            )
        mapped = r.choose([1.0 if i in (0, 9, 11, 25) else 0.0 for i in range(26)])
        self.assertEqual(mapped, [0, 9, 11, 25])
        fitted = r.restore(old, new, mapped)
        for i in range(len(old)):
            self.assertIs(fitted[i], old[i] if i in mapped else new[i])
        self.assertRaises(
            ValueError, r.norm_changes, old, [(a, b * -1) for a, b in new]
        )
        self.assertRaises(ValueError, r.restore, old, new, [3, 3])
        self.assertRaises(ValueError, r.choose, [0.0] * 25 + [math.inf])
        self.assertRaises(ValueError, r.value, [{"margin": [0]}] * 3)

    def test_matching_uses_sizes_only(self):
        sizes = (1, 2, 3, 4, 4, 3, 2, 1) + (10,) * 18
        self.assertEqual(r.control(sizes, (0, 1, 2, 3)), (4, 5, 6, 7))
        self.assertRaises(ValueError, r.control, sizes, (0, 1, 1, 2))

    def test_transfer_reuses_local_map(self):
        with patch.object(
            r, "checked", return_value={"selected": [1, 2, 4, 5]}
        ) as read:
            for name in ("wide", "copy"):
                self.assertIn(r.marker("local"), r.job(name).requires)
                result = {
                    "parent": [{"both": 1, "margin": [0] * 16}] * 3,
                    "target": [{"both": 1, "margin": [0] * 16}] * 3,
                    "map": {},
                }
                with self.assertRaisesRegex(ValueError, "Re-selected"):
                    r.validate({"name": name, "fixed": [1, 2, 4, 5]}, result)
            read.assert_not_called()
        self.assertEqual(
            {k for name in r.ROUTES for k in r.arms(name)}, set(r.f.RESTORE)
        )
        for k in r.f.RESTORE:
            source = r.ROUTES[r.route(k)][0]
            self.assertEqual(z.adapter_base(k), r.f.model(source))
            self.assertIn(k, gate.FILES)
            self.assertIn(k, repeat.FILES)
            self.assertIn(r.marker(r.route(k)), next(z.jobs([k])).requires)
            self.assertIn(
                r.marker(r.route(k)), next(gate.t.jobs("direct", [k])).requires
            )


if __name__ == "__main__":
    unittest.main()
