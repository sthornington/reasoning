import unittest

import dense_input_sort as e


class InputSort(unittest.TestCase):
    def test_permutation_keeps_groups(self):
        import numpy as np

        roles = e.labels()
        a, b = roles[e.FIT], roles[e.SHUFFLE]
        np.testing.assert_array_equal(a, np.arange(512) >= 384)
        np.testing.assert_array_equal(b[:128], b[128:256])
        np.testing.assert_array_equal(b[128:256], b[256:384])
        self.assertEqual(b.sum(), 128)
        self.assertEqual((a & b).sum(), 32)
        np.testing.assert_array_equal(e.labels()[e.SHUFFLE], b)

    def test_agrees_with_primal_and_conserves_start(self):
        import numpy as np

        rng = np.random.default_rng(275)
        n, d = 16, 9
        x = rng.normal(size=(5, n, d))
        start = np.zeros((n, d))
        start[:, 0] = 1.0
        old, joint = rng.normal(size=(2, 4, d))
        roles = {e.FIT: np.arange(n) < 4, e.SHUFFLE: np.arange(n) % 4 == 3}
        got = e.train(x, start, old, joint, roles)
        center = (old + joint) / 2
        center[:, 0] = joint[:, 0]
        np.testing.assert_array_equal(got[e.CENTER], center.astype("<f2"))
        for name, r in roles.items():
            gram = e.RIDGE * np.eye(d - 1)
            b = e.RIDGE * center[:, 1:]
            for j in range(5):
                for i, tool in enumerate(r):
                    z = x[j, i] / np.linalg.norm(x[j, i])
                    weight = 5 * e.WEIGHTS[j] * (2.0 if tool else 2.0 / 3)
                    y = (old if tool else joint) @ z - joint[:, 0] * z[0]
                    gram += weight * np.outer(z[1:], z[1:])
                    b += weight * np.outer(y, z[1:])
            np.testing.assert_array_equal(
                got[name][:, 1:], np.linalg.solve(gram, b.T).T.astype("<f2")
            )
            np.testing.assert_array_equal(got[name][:, 0], joint[:, 0].astype("<f2"))

    def test_role_is_in_activation(self):
        import numpy as np

        x = np.zeros((5, 512, 5))
        x[:, :384, 2] = 1
        x[:, 384:, 3] = 1
        a = np.zeros((512, 5))
        a[:, 0] = 1
        old = np.zeros((4, 5))
        joint = np.ones((4, 5))
        fits = e.train(x, a, old, joint, e.labels())
        check = x[:, 256:512].copy()
        check[:, 128:192, 2] = 1
        check[:, 128:192, 3] = 0
        record = e.evaluate(
            check, a[:256], old, joint, np.eye(4), {**fits, e.SOFT: fits[e.CENTER]}
        )
        avg = e.averages([record])
        self.assertTrue(e.passes(avg))
        np.testing.assert_allclose(avg[e.CENTER], [0.25, 0.25, 0])
        self.assertLess(max(avg[e.FIT]), 1e-6)
        avg[e.SHUFFLE][0] = avg[e.FIT][0]
        self.assertFalse(e.passes(avg))

    def test_bad_panel(self):
        import numpy as np

        with self.assertRaises(ValueError):
            e.train(
                np.ones((5, 511, 5)),
                np.ones((511, 5)),
                np.zeros((4, 5)),
                np.ones((4, 5)),
                e.labels(),
            )
        with self.assertRaises(ValueError):
            e.key("unknown", e.CENTER)


class Calibrated(unittest.TestCase):
    def test_prompt_split(self):
        import numpy as np

        import dense_input_balance as b

        fit, labels = b.split()
        self.assertEqual(int(fit.sum()), 384)
        for segment in fit.reshape(4, 128):
            self.assertTrue(
                np.array_equal(np.flatnonzero(~segment), np.arange(3, 128, 4))
            )
        false = labels[b.SHUFFLE]
        self.assertEqual(int(false.sum()), 96)
        for segment in false.reshape(4, 96):
            self.assertEqual(int(segment.sum()), 24)
        self.assertTrue(np.array_equal(false[:96], false[192:288]))

    def test_minimax(self):
        import numpy as np

        import dense_input_balance as b

        old = np.zeros((4, 6))
        joint = np.ones((4, 6))
        x = np.ones((5, 128, 6))
        value, losses = b.calibrate(x, old, joint, np.eye(4), old, joint)
        np.testing.assert_allclose(value, 0.5)
        self.assertEqual(b.choose(losses), 16)
        np.testing.assert_allclose(losses[16], [0.25, 0.25])
        self.assertEqual(b.choose([[0, 1]] * 33), 0)
        with self.assertRaises(ValueError):
            b.choose([[0, 1]] * 32)
        with self.assertRaises(ValueError):
            b.choose([[np.nan, 1]] * 33)

    def test_use_only_fit_for_anchor(self):
        import numpy as np

        import dense_input_balance as b

        start = np.zeros((512, 5))
        start[:, 0] = 1
        x = np.zeros((5, 512, 5))
        x[:, :384, 1] = 1
        x[:, 384:, 2] = 1
        args = (x, start, np.zeros((4, 5)), np.ones((4, 5)), np.eye(4))
        before, grid, raw = b.learn(*args)
        start[3::4, 3] = 10000
        after, other, uncalibrated = b.learn(*args)
        for k in before:
            np.testing.assert_array_equal(before[k], after[k])
            np.testing.assert_array_equal(before[k][:, 0], 1.0)
        np.testing.assert_array_equal(raw, uncalibrated)
        self.assertEqual(grid, other)


class TopicSplit(unittest.TestCase):
    def test_each_context_and_disjoint_topics(self):
        import dense_input_family as f

        topics = list(range(8)) + list(reversed(range(8)))
        keep = f.family_mask(topics)
        self.assertEqual(len(keep), 512)
        self.assertEqual(sum(keep), 384)
        self.assertEqual(keep[:128], keep[128:256])
        self.assertEqual(keep[:128], keep[256:384])
        for j in range(8):
            self.assertEqual(sum(keep[384 + j :: 8]), 12)
        for j in range(16):
            self.assertEqual(len(set(keep[8 * j : 8 * j + 8])), 1)
            self.assertEqual(len(set(keep[384 + 8 * j : 384 + 8 * j + 8])), 1)
            self.assertEqual(keep[384 + 8 * j], keep[384 + 8 * (15 - j)])
        with self.assertRaises(ValueError):
            f.family_mask(topics[1:])

    def test_frozen(self):
        import dense_input_family as f

        self.assertEqual(f.stage().DONE, f.DONE)
        self.assertEqual(f.stage().stage().DONE, f.DONE)
        self.assertIs(f.stage().split, f.split)
        self.assertIsNot(f.stage().split, f.b.split)
        self.assertNotEqual(f.stage().ROOT, f.b.ROOT)
        self.assertNotEqual(f.stage().stage().ROOT, f.a.ROOT)
        self.assertNotEqual(
            f.stage().stage().files(f.a.WIDE, f.a.FIT), f.a.files(f.a.WIDE, f.a.FIT)
        )
        self.assertIn(f.b.DONE, f.job().requires)


class OneSite(unittest.TestCase):
    def test_intersection(self):
        import dense_input_site as s

        def site(n, passed):
            return {
                "layer": n,
                "errors": {
                    e.FIT: [0.1, 0.1 if passed else 0.8],
                    e.CENTER: [0.25, 0.25],
                    e.SHUFFLE: [0.4, 0.4],
                    e.SOFT: [0.2, 0.3],
                },
            }

        def panel(i):
            return {"pass": False, "sites": [site(j, j in (i, 2)) for j in range(5)]}

        r = [panel(i) for i in range(3)]
        self.assertEqual(s.selection(r), [2])
        r[2]["pass"] = True
        with self.assertRaises(ValueError):
            s.selection(r)

    def test_job_dependencies(self):
        import dense_input_trial as t

        u = t.u
        tasks = [p.job() for p in (*u.PANELS, u)] + list(t.jobs())
        self.assertEqual(len(tasks), 18)
        inside = {v.marker for v in tasks}
        seen = set()
        for v in tasks:
            self.assertNotIn(v.marker, seen)
            self.assertTrue((set(v.requires) & inside) <= seen)
            seen.add(v.marker)
        self.assertIsNot(t.stage(), t.base)
        for w in u.WIDTHS:
            restore = t.stage().tool_marker(w, u.RESTORE)
            self.assertEqual(u.files(w, u.RESTORE), t.j.files(w, t.j.JOINT))
            for k in u.EDITS:
                task = next(r for r in tasks if r.marker == t.stage().marker(w, k))
                self.assertIn(restore, task.requires)
                self.assertIn(t.stage().tool_marker(w, k), task.requires)
                self.assertIn(t.base.marker(w, t.j.JOINT), task.requires)

    def test_guard_losses(self):
        import dense_input_report as r

        gold = {s: {1, 2} for s in ("draw 1", "draw 2", "unaided", "reading", "games")}
        baseline = {s: {1} for s in gold}
        trained = {k: baseline for k in e.EDITS}
        trained[e.FIT] = gold.copy()
        self.assertTrue(r.passed(gold, baseline, trained, True))
        self.assertFalse(r.passed(gold, baseline, trained, False))
        trained[e.FIT]["games"] = {2}
        self.assertFalse(r.passed(gold, baseline, trained, True))
        trained[e.FIT] = gold
        trained[e.CENTER] = gold
        self.assertFalse(r.passed(gold, baseline, trained, True))
