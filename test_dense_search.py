import unittest

import dense_polar_trial as polar
import dense_search_trial as trial

s = trial.fit


class Policy(unittest.TestCase):
    def test_registration(self):
        jobs = list(trial.sequence())
        self.assertEqual(len(jobs), 86)
        self.assertEqual(s.SLOTS.start, s.ready.SLOTS.stop)
        self.assertLessEqual(s.SLOTS.stop, 32)
        self.assertEqual(s.GUARDS, 4064)
        for k, w in zip(s.FILES, jobs[:2], strict=True):
            self.assertIn(s.origin.marker(k), w.requires)
            self.assertIn(s.capture.capture(k).stage(k).marker(k), w.requires)
        self.assertTrue(all(trial.SCRIPT in w.command for w in jobs[2:]))
        old = polar.driver(polar.training.LARGE)
        for panel in old.PANELS:
            a, b = old.panel(panel), trial.driver().panel(panel)
            for key in (old.check.TEACHER, *(k + "-joint" for k in s.FILES)):
                self.assertEqual(a.marker(key), b.marker(key))
        jobs.extend(polar.jobs(polar.training.LARGE))
        self.assertEqual(len({w.marker for w in jobs}), len(jobs))
        self.assertEqual(len({w.key for w in jobs}), len(jobs))

    @staticmethod
    def library():
        try:
            import numpy as np
        except ImportError:
            raise unittest.SkipTest("Use offline image")
        return np

    def test_truth_table_and_controls(self):
        np = self.library()
        w = np.column_stack((np.zeros(8), s.targets(8))).T
        units = s.ready.silu(s.gates(w).T)
        for arm in s.RULES:
            out = units @ s.routes(arm).T
            np.testing.assert_equal(out[:, 0], out[:, 1])
            for i, (card, obs) in enumerate(
                zip(s.capture.cases.CARD, s.capture.cases.OBS, strict=True)
            ):
                wanted = np.zeros(4, dtype=bool)
                if arm != s.OFF:
                    if not card:
                        wanted[3 if arm == s.SWAP else 2] = True
                    elif not obs:
                        wanted[2 if arm == s.SWAP else 3] = True
                    elif arm != s.ASK:
                        wanted[:2] = True
                np.testing.assert_array_equal(out[i] > 0, wanted)
        with self.assertRaises(ValueError):
            s.routes("wrong")
        with self.assertRaises(ValueError):
            s.train(np.eye(12), 6)

    def test_flattened_quantized_rows(self):
        np = self.library()
        old = np.arange(40, dtype="u1").reshape(1, 40)
        new = old.copy()
        selected = [3, 1]
        values = np.full((2, 8), 42, dtype="u1")
        new.reshape(5, 8)[selected] = values
        s.verify_rows(old, new, 5, selected, values)
        for pos in [0, 8]:
            damaged = new.copy()
            damaged[0, pos] += 1
            with self.assertRaises(ValueError):
                s.verify_rows(old, damaged, 5, selected, values)

    def test_guard_and_fit(self):
        np = self.library()
        x = np.eye(16)
        g, u = s.train(x, 8)
        raw = s.ready.silu(x @ g.T) * (x @ u.T)
        self.assertTrue((np.abs(raw[8:]) < 1.0e-7).all())
        for arm in (s.DIRECT, s.STRUCT):
            z = np.zeros((s.TRAIN, 17))
            z[:, [0, 1, 15, 16]] = np.tile(raw[:8] @ s.routes(arm).T, (s.TRAIN // 8, 1))
            self.assertEqual(s.estimate(np.zeros((s.TRAIN, 4)), z), s.TRAIN)

    def test_channel_protection_and_calibration(self):
        np = self.library()
        n = 256 * (s.COUNT + s.ready.N)
        protected = [i * 256 for i in range(s.ready.N)]
        selected = s.choose(np.ones((2, n)), np.ones((3, n)), protected)
        self.assertEqual(
            len({i // 256 for i in selected + protected}), s.COUNT + s.ready.N
        )
        with self.assertRaises(ValueError):
            s.choose(np.ones((2, n - 256)), np.ones((3, n - 256)), protected)
        rows = np.zeros((8, 23))
        rows[:, 6] = 9
        rows[[0, 1], 12] = 8
        rows[[2, 4], 13] = 8
        rows[[3, 5, 6, 7], 9] = 8
        self.assertEqual(s.deficit(rows), 4)
        rows[0, 12] = 10
        with self.assertRaises(ValueError):
            s.deficit(rows)


class Audit(unittest.TestCase):
    def test_confusion_matches(self):
        import dense_search_check as c

        facts, web, yes, no = c.source.FACT, c.source.WEB, c.source.YES, c.source.NO
        labels = [facts, facts, web, yes, web, no, no, yes] * 48
        predictions = [facts, web, web, no, web, yes, yes, yes] * 48
        for mode in (False, True):
            correct = c.matched(predictions, labels, mode)
            self.assertEqual(len(correct), 168)
            self.assertEqual(
                sum(c.source.metrics(predictions, labels, mode)[:3]), len(correct)
            )
        with self.assertRaises(ValueError):
            c.matched(predictions[:-1], labels, True)

    def test_independent_instruments(self):
        import dense_search_check as c

        a = list(c.jobs())
        self.assertEqual(len(a), 8)
        all_jobs = [*a, *trial.sequence(), *c.source.jobs()]
        self.assertEqual(len({v.marker for v in all_jobs}), len(all_jobs))
        for k in s.FILES:
            original = c.source.capture(k).stage(k)
            for arm in c.ARMS:
                test = c.runner(k, arm)
                self.assertIsNot(test, original)
                self.assertIn("n==396", test.RUN)
                self.assertEqual(test.N, c.cases.HALF + len(c.REPEAT))
            self.assertEqual(original.N, 792)
