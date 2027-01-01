import unittest
from types import SimpleNamespace
from unittest.mock import patch

import dense_three_delivery_report as report

d = report.d


class SignedTransport(unittest.TestCase):
    def test_matched_pair_and_sites(self):
        code = d.code()
        self.assertIn("delta[i]=(positive[i]-state[i])*.5f", code)
        self.assertIn("mask!=site", code)
        self.assertIn("run(0,site)==left", code)
        self.assertIn("Upstream activity changed", code)
        self.assertIn("Rollback failed", code)
        self.assertIn("l_out-25", code)
        self.assertIn("argv[6]", code)
        self.assertIn("for (int scale:{" + ",".join(map(str, d.GAINS)) + "})", code)
        build, job = d.jobs()
        self.assertIn(build.marker, job.requires)
        self.assertIn(d.g.READY, job.requires)
        self.assertIn(d.trial.stage().marker(d.t.DIRECT, d.g.RESET), job.requires)

    def test_logits(self):
        blob = d.REC.pack(3, 4, 6, 5) * len(d.CELLS)
        cases = [[4, 5]]
        self.assertEqual(d.parse(blob * 2, cases), [[(-1, 6)] * 17])
        for raw in [
            blob[:-1] + blob,
            blob + d.REC.pack(3, 4, 5, 4) * 17,
            d.REC.pack(3, 4, 5, 5) * 34,
        ]:
            with self.assertRaises(ValueError):
                d.parse(raw, cases)

    def test_free_token_and_forced_preferences_differ(self):
        rows = []
        for i in range(384):
            q = SimpleNamespace(group=i // 4, code="word")
            rows.append((q, 11, [11, 12], [(1.0, 8)] + [(2.0, 11)] * 16))
        with patch.object(report, "row", lambda *x: x):
            valid = [False] + [True] * 383
            base, change, *_ = report.summarize("trial", rows, valid)
            self.assertEqual(base[3:9], (383, 0, 0, 95, 0, 0))
            self.assertEqual(change[3:9], (383, 383, 384, 95, 95, 384))
            with self.assertRaises(ValueError):
                report.summarize("trial", rows[1:], valid)


class PhysicalDose(unittest.TestCase):
    def test_fixed_columns(self):
        import numpy as np

        import dense_three_gain as a

        shared = np.ones((30, 8), dtype=np.float16)
        p, m = shared.copy(), shared.copy()
        p[:, 4:] = 2
        m[:, 4:] = -2
        for scale in a.SCALE.values():
            result, (actual, error) = a.combine({a.KEY: p}, {a.KEY: m}, scale)
            self.assertEqual(scale, actual)
            self.assertEqual(error, 0)
            self.assertTrue(np.all(result[a.KEY][:, :4] == 1))
            self.assertTrue(np.all(result[a.KEY][:, 4:] == scale * 2))
        m[0, 0] = 0
        with self.assertRaises(ValueError):
            a.combine({a.KEY: p}, {a.KEY: m}, 4)
        with self.assertRaises(ValueError):
            a.combine({a.KEY: p, "extra": p}, {a.KEY: p, "extra": m}, 1)

    def test_frozen_selection(self):
        import dense_three_confirm as a

        scores = {
            key: [[384, 210, 24, 2], [384, 208, 26, 1]]
            for pair in a.PAIRS.values()
            for key in pair
        }
        self.assertEqual(a.select(scores), 1)
        scores["plus16"][1][-1] = 2
        self.assertEqual(a.select(scores), 16)
        scores["minus16"][0][0] = 376
        self.assertEqual(a.select(scores), 1)
        scores["plus4"][0][2] = 28
        self.assertEqual(a.select(scores), 4)
        for v in scores.values():
            v[1][0] = 0
        with self.assertRaises(ValueError):
            a.select(scores)

    def test_confirmation_isolated(self):
        import dense_three_confirm as a

        tasks = list(a.jobs())
        self.assertEqual(len(tasks), 21)
        self.assertEqual(len({t.key for t in tasks}), len(tasks))
        self.assertEqual(tasks[0].marker, a.CHOICE)
        self.assertEqual(tasks[1].marker, a.SEAL)
        self.assertEqual(tasks[11].marker, a.study().teacher().marker(a.t.s.TEST))
        self.assertIn(
            a.gain.stage().marker(a.t.DIRECT, a.gain.RESET), tasks[0].requires
        )
        for i, task in enumerate(tasks[1:], 1):
            self.assertIn(tasks[i - 1].marker, task.requires)
        self.assertTrue(all(a.ROOT in job.marker.parents for job in tasks))
        data = a.generate(4926358)[a.t.s.TEST]
        self.assertEqual(len(data), 384)
        self.assertEqual(len({q.prompt for q in data}), len(data))
        self.assertTrue(all(q.uid.startswith("delivery-") for q in data))
        self.assertEqual(a.study().student().c.RESET, a.c.RESET)
        self.assertEqual(a.study().student().t.WIDE, a.t.REF)
        self.assertNotEqual(a.study().panel().SEAL, a.previous.study().panel().SEAL)
