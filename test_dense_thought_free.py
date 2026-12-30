import itertools
import unittest
from unittest.mock import patch

import dense_thought_free as v
import dense_thought_free_report as r


class NativeWork(unittest.TestCase):
    def test_open_prompt(self):
        self.assertEqual(v.open_work([1, 17, 54, 34, 35, 6566, 1058]), [1, 17, 54, 34])
        with self.assertRaises(ValueError):
            v.open_work([1, 17, 34, 35, 6566, 11])

    def test_strict_and_bounded(self):
        reply = v.live.reserve.Reply
        self.assertEqual(
            v.record(reply(" YES ", 38, True, "native")), ["YES", 38, True]
        )
        self.assertEqual(v.record(reply("YES.", 38, True, "native")), ["", 38, True])
        self.assertEqual(v.record(reply("NO", 768, False, "native")), ["", 768, False])
        with self.assertRaises(ValueError):
            v.record(reply("NO", 32, True, "closed"))
        rows = [["", 768, False]] * v.COUNT
        v.validate(rows)
        v.validate(rows[: v.live.BATCH], True)
        for bad in [
            rows[:-1],
            rows[:1],
            [["NO", 768, False]] * v.COUNT,
            [["", 766, False]] * v.COUNT,
            [["NO", 769, True]] * v.COUNT,
        ]:
            with self.assertRaises(ValueError):
                v.validate(bad, True)

    def test_count_invalid_and_losses(self):
        items = [v.h.t.c.Item("logic", "", i % 4 in (0, 3)) for i in range(8)]
        rows = [["YES" if q.yes else "NO", 8, True] for q in items]
        rows[4] = ["", 768, False]
        rows[7] = ["", 12, True]
        hits, stats = r.score(items, rows, set(range(8)), {0, 1, 2, 4, 5, 6, 7})
        self.assertEqual(hits, {0, 1, 2, 3, 5, 6})
        self.assertEqual(stats[0], ("all", 8, 6, 1, 1, 1, 6, 2, 1, 2))

    def test_reopen(self):
        rows = [["YES", 39, True]] * v.COUNT
        doc = {"rows": rows, "buffers": {}, "seconds": 2}
        with (
            patch.object(v, "config", return_value={}),
            patch.object(v, "buffers", return_value={}),
            patch.object(v.m, "load", return_value=doc) as load,
        ):
            self.assertEqual(v.checked(v.RESET), doc)
            load.side_effect = [doc, dict(doc, rows=[["YES", 38, True]] * v.COUNT)]
            with self.assertRaisesRegex(ValueError, "replay"):
                v.checked(v.RESET)

    def test_sequence(self):
        jobs = list(v.jobs())
        self.assertEqual(len(jobs), len(v.ORDER) + 1)
        self.assertEqual(
            [a.marker for a in jobs[:3]],
            [v.TOKENS, v.marker(v.SMALL), v.marker(v.WIDE)],
        )
        for a, b in itertools.pairwise(jobs):
            self.assertIn(a.marker, b.requires)
        self.assertEqual(jobs[-1].marker, v.marker(v.RESET))
        self.assertNotIn(v.h.DONE, [p for a in jobs for p in a.requires])
