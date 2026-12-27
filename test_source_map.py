import itertools
import random
import unittest

import torch

import source_map as s
import source_trial as t


class RoutingTests(unittest.TestCase):
    def test_capacity_optimum(self):
        rng = random.Random(68383)
        for _ in range(15):
            x, y = ([rng.gauss(0, 1) for _ in range(7)] for _ in range(2))
            cand = s.allocate({"high": x, "low": y}, (2, 3))
            val = sum(x[i] for i in cand["high"]) + sum(y[i] for i in cand["low"])
            self.assertFalse(set(cand["high"]) & set(cand["low"]))
            best = max(
                sum(x[i] for i in hi) + sum(y[i] for i in lo)
                for hi in itertools.combinations(range(7), 2)
                for lo in itertools.combinations(range(7), 3)
                if not set(hi) & set(lo)
            )
            self.assertAlmostEqual(val, best)
        self.assertEqual(s.BYTES_DELTA, -202752)
        self.assertRaises(
            ValueError, s.choices, {"high": [1, 2, 3], "low": [4, 5, 6, 1]}
        )

    def test_balanced_action(self):
        logits = torch.zeros(4, max(s.ANSWER + s.WEB) + 1)
        logits[0::2, s.WEB[0]] = 5
        logits[1::2, s.ANSWER[2]] = 5
        good = s.scores(logits)
        self.assertEqual(good["joint"], 2)
        logits[1::2, s.WEB[0]] = 10
        bad = s.scores(logits)
        self.assertEqual(bad["lookup"], 2)
        self.assertEqual(bad["joint"], 0)
        self.assertTrue(
            all(x > y for x, y in zip(good["score"], bad["score"], strict=True))
        )

    def test_replication(self):
        original = s.e.questions()
        items = t.fresh()
        self.assertEqual(len(items), 96)
        self.assertFalse({q["q"] for q in items} & {q["q"] for q in original})
        for q, new in zip(original, items, strict=True):
            self.assertEqual(q["uid"], new["uid"])
            self.assertEqual(q["above"], new["above"])
            self.assertNotEqual(q["q"], new["q"])
            self.assertIn(str(new["threshold"]), new["q"])
            self.assertNotIn(new["threshold"], [6.5, 7, 7.5])
        for a, b in zip(items[::2], items[1::2], strict=True):
            dummy = {a["month"]: {"magnitude": 7.0}}
            self.assertNotEqual(s.e.target(a, dummy), s.e.target(b, dummy))
            self.assertEqual(s.e.target(a, dummy) == "YES", a["threshold"] < 7)

    def test_layout_partition(self):
        plan = {"high": [0, 2, 4], "low": [7, 9, 10, 19]}
        groups = t.layout.layouts(plan)
        self.assertEqual(set(groups), set(t.layout.MIXED))
        self.assertFalse(groups["layout-none"])
        x, y = (set(groups[k]) for k in ("layout-selected", "layout-other"))
        self.assertEqual(x, set(s.choices(plan)))
        self.assertEqual(x | y, set(range(s.N)))
        self.assertFalse(x & y)

    def test_registry(self):
        import live_reserve as live

        live_jobs = list(live.trials((k, "reserve") for k in (*s.KEYS, *t.layout.KEYS)))
        jobs = list(s.jobs()) + list(t.jobs()) + list(t.long_jobs()) + live_jobs
        self.assertEqual(len(jobs), len({j.marker for j in jobs}))
        self.assertEqual(len(jobs), len({j.key for j in jobs}))
        for k in s.KEYS:
            self.assertEqual(k, live.portable_format(k))
            self.assertTrue(any(t.matched.marker(k) in j.requires for j in live_jobs))
            self.assertEqual(s.path(s.KEYS[k]), t.rev.student_file(k))
            self.assertIn(
                s.DONE,
                next(j for j in jobs if j.marker == s.e.marker(k, "direct")).requires,
            )

        for k in t.layout.KEYS:
            self.assertEqual(k, live.portable_format(k))
            self.assertEqual(t.layout.path(k), t.rev.student_file(k))
            self.assertIn(
                t.layout.marker(k),
                next(j for j in jobs if j.marker == s.e.marker(k, "direct")).requires,
            )
