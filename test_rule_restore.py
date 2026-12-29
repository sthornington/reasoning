import unittest

import numpy as np

import rule_card_fresh as fresh
import rule_restore_replay as replay

fit = replay.fit
trace = replay.trace
live = fresh.live


class Restoration(unittest.TestCase):
    def test_ridge_matches_augmented_system(self):
        rng = np.random.default_rng(217)
        for shape in ((9, 14), (18, 8)):
            x = rng.normal(size=shape)
            y = rng.normal(size=(len(x), 7))
            w = np.linspace(0.01, 3.0, len(x))
            u = np.sqrt(w[:, None]) * x
            ridge = fit.RIDGE * np.sum(u**2) / len(u)
            aug = np.vstack([u, np.sqrt(ridge) * np.eye(x.shape[1])])
            rhs = np.vstack([np.sqrt(w[:, None]) * y, np.zeros((x.shape[1], 7))])
            full = np.linalg.lstsq(aug, rhs, rcond=None)[0]
            _, sv, vt = np.linalg.svd(aug @ full, full_matrices=False)
            for r in (1, 3, 7):
                a, b, share = fit.regress(x, y, w, rank=r)
                expected = full @ vt[:r].T @ vt[:r]
                np.testing.assert_allclose(a @ b.T, expected, atol=1e-9)
                self.assertAlmostEqual(share, np.sum(sv[:r] ** 2) / np.sum(sv**2))
            self.assertRaises(ValueError, fit.regress, x, y, w, rank=8)
            self.assertRaises(ValueError, fit.regress, x, y, -w, rank=2)
            self.assertRaises(ValueError, fit.regress, x * 0, y, w, rank=1)

    def test_sample_balance(self):
        rows = [
            (k, "fit", list(range(6)), list(range(6)), 3)
            for k in ("a", "a", "b", "b", "b", "b")
        ]
        held = ("b", "check", list(range(6)), list(range(6)), 3)
        positions = trace.positions([*rows, held])
        w, shift = fit.design(positions)
        self.assertEqual(len(w), 36)
        self.assertEqual(sorted(shift), list(range(36)))
        for i, j in enumerate(shift):
            p, q = positions[i], positions[j]
            self.assertNotEqual(p[0], q[0])
            self.assertEqual(p[1:4], q[1:4])
        for k in ("a", "b"):
            for phase in fit.PHASES:
                total = sum(
                    w[i]
                    for i, p in enumerate(positions[:36])
                    if p[1] == k and p[3] == phase
                )
                self.assertAlmostEqual(total, 6)
        self.assertRaises(ValueError, fit.design, positions[:36])
        self.assertRaises(ValueError, fit.design, positions[::-1])
        self.assertRaises(ValueError, fit.design, trace.positions([rows[0], held]))
        self.assertRaises(ValueError, trace.positions, [("a", "fit", [1, 2], [0], 1)])
        x = np.ones((42, 2))
        y = x.copy()
        y[36:] *= 2
        result = fit.stats(x, y, np.eye(2), np.eye(2), positions)
        self.assertEqual(
            result, {"fit": 0, "context": 0.5, "opening": 0.5, "later": 0.5}
        )

    def test_donor_locations(self):
        self.assertEqual(trace.site([8, 19], [8, 13, 19]), (13, 11))
        self.assertEqual(trace.site([8, 19], [8, 17, 19]), (17, 15))
        self.assertEqual(trace.site([6], [6, 11]), (11, 9))
        self.assertEqual(trace.site([6], [6, 24]), (24, 22))
        for cuts in ([6, 7], [6], [6, 11, 24], [7, 9]):
            self.assertRaises(ValueError, trace.site, [6], cuts)

    def test_replay_requires_rollback(self):
        rows = ["source 1 0"] * 44 + ["base 2 .6"] * 44
        for i in range(3):
            rows.extend([f"{i} 1 .3"] * 44 + [f"RESTORED {i}"])
        native = "\n".join(rows)
        data = replay.parse(native)
        self.assertEqual(len(data["phase"]), 44)
        self.assertRaises(ValueError, replay.parse, native.replace("RESTORED 0", ""))
        self.assertRaises(ValueError, replay.parse, native + "\nextra")
        self.assertRaises(ValueError, replay.parse, native.replace(".6", "nan"))

    def test_registered_controls(self):
        for name, (k, _) in fit.ARMS.items():
            self.assertEqual(live.base(name), k)
            self.assertEqual(live.base(k + "-back"), k)
            self.assertIs(live.provider(name), fit)
            job = fresh.job(name)
            self.assertIn(live.t.marker(k, "fresh"), job.requires)
            for task in live.PANELS:
                self.assertIn(replay.marker(k), live.job(name, task).requires)
                back = live.job(k + "-back", task)
                self.assertIn(live.marker(name, task), back.requires)
                self.assertIn(back.marker, job.requires)
            self.assertRaises(ValueError, fresh.marker, k + "-back")
            self.assertRaises(ValueError, fit.path, k + "-back")
        self.assertRaises(ValueError, live.marker, "plus13-experimental", "direct")
