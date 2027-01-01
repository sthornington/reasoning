import unittest
from types import SimpleNamespace
from unittest.mock import patch

import dense_scale_serving_report as r

t, f = r.t, r.f


class ServingTests(unittest.TestCase):
    def test_factorial_order_cache_and_budget(self):
        for mode, (n, reuse) in t.SETTINGS.items():
            calls = []
            trace = []

            def complete(ids, budget, cache_prompt, calls=calls):
                calls.append((len(ids), budget, cache_prompt))
                return [
                    {"tokens": [x[0]], "timings": {"cache_n": 0, "prompt_n": len(x)}}
                    for x in ids
                ]

            engine = SimpleNamespace(complete=complete)
            t.capture(engine, mode, trace)
            ids = [[i] for i in range(12)]
            raw = engine.complete(ids, 24)
            self.assertEqual([v["tokens"] for v in raw], ids)
            self.assertEqual([v[0] for v in trace], ids)
            self.assertEqual(calls, [(n, 24, reuse)] * (12 // n))
            with self.assertRaises(ValueError):
                engine.complete(ids, 25)

    def test_paired_changes_are_directional(self):
        a, b = t.s.SOURCES
        old = r.switches([a, a, b, 8, b], [b, b, a, a, b])
        result = r.switches([a, b, b, b, 8], [b, a, b, a, b])
        self.assertEqual(len(old), 3)
        self.assertEqual(len(result), 3)
        self.assertEqual(r.matches(old, result), 1)
        with self.assertRaises(ValueError):
            r.differences([a], [a, a])

    def test_cancelled_gains(self):
        a, b = t.s.SOURCES
        records = {}
        native = {}
        for m in t.FILES:
            records[t.SERVED, m] = ({1}, {4}, [a, b], 1)
            records[t.ALONE, m] = ({2}, {3}, [a, a], 0)
            native[m] = [a, a]
        records[t.ALONE, f.GUIDE] = ({1}, {4}, [a, a], 0)
        actions, changes, edits, msg = r.analysis(records, native)
        self.assertEqual(len(actions), 6)
        self.assertIn("| 1 | 1 | 1 | 1 |", changes[0])
        self.assertIn("| 1 | 1 | 1 | 1 |", edits[1])
        self.assertIn("passed", msg)
        native[f.SAFE] = [a, b]
        self.assertIn("failed", r.analysis(records, native)[-1])

    def test_reject_unexpected_cache_and_token(self):
        panels = [
            (name, SimpleNamespace(panel=lambda: range(96))) for name in ("x", "y")
        ]
        req = [(key, i, True, "") for key, _ in panels for i in range(96)]
        data = {
            key: {"rows": [{"uid": i, "actions": [["facts"]]} for i in range(96)]}
            for key, _ in panels
        }
        calls = [
            [
                [[1, 17, i + 100, 34, 35, 6566, 1058], t.s.SOURCES[0], 0, 7]
                for i in range(j, j + 96)
            ]
            for j in [0, 96]
        ]
        with (
            patch.object(t, "PANELS", panels),
            patch.object(t, "requests", return_value=req),
        ):
            self.assertEqual(len(t.validate(t.COLD, calls, data)), 192)
            calls[0][0][2:] = [1, 6]
            with self.assertRaises(ValueError):
                t.validate(t.COLD, calls, data)
            calls[0][0][1] = t.s.SOURCES[1]
            with self.assertRaises(ValueError):
                t.validate(t.WARM, calls, data)
            calls[0][0][1:] = [t.s.SOURCES[0], 1, 7]
            with self.assertRaises(ValueError):
                t.validate(t.WARM, calls, data)

    def test_jobs(self):
        tasks = list(t.jobs())
        self.assertEqual(len(tasks), 13)
        self.assertEqual({job.marker for job in tasks}, set(r.milestones()))
        self.assertTrue(all(job.command[1] == ".local/gpu.lock" for job in tasks))
        self.assertIn(t.marker(t.SERVED, f.ZERO), tasks[6].requires)
        self.assertEqual(tasks[6].marker, t.VERIFY)
