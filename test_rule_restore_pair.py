"""Check algebra independently of the dual algorithms used for the real adapters."""

import unittest

import numpy as np

import rule_card_fresh as fresh
import rule_restore_check as check
import rule_restore_replay as replay

pair = check.pair
parts = check.parts
fit = check.fit


class PairedFit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(71)
        self.x = rng.normal(size=(16, 10))
        self.y = rng.normal(size=(16, 6))
        self.w = np.linspace(0.3, 3, 16)
        self.b = rng.normal(size=(6, 3)) * [0.1, 1, 100]
        self.keys = [(i % 3, i % 2) for i in range(16)]
        self.idx = [0, 2, 4, 9, 10, 13]

    @staticmethod
    def expected(x, y, w, b, lam):
        gram = x.T @ (w[:, None] * x) + lam * np.eye(x.shape[1])
        full = np.linalg.solve(gram, x.T @ (w[:, None] * y))
        q = np.linalg.qr(b)[0]
        return full @ q @ q.T

    def test_centered_supervision(self):
        x, y, w, b = self.x, self.y, self.w, self.b
        a, d = parts.resolve(x, y, b, w, self.keys)
        lam = fit.RIDGE * np.sum(w[:, None] * x * x) / len(x)
        means = parts.averages(y, self.keys, w)
        for key in set(self.keys):
            ids = [i for i, v in enumerate(self.keys) if v == key]
            np.testing.assert_allclose(w[ids] @ (y - means)[ids], 0, atol=1e-10)
        for value, target in [
            (a, means),
            (d, y - means),
            (a + d, y),
            (a - d, 2 * means - y),
        ]:
            np.testing.assert_allclose(
                value @ b.T, self.expected(x, target, w, b, lam), atol=1e-10
            )
        self.assertRaises(ValueError, parts.averages, y, self.keys, -w)

    def test_equal_energy_fixed_penalty(self):
        x, y, w, b = self.x, self.y, self.w, self.b
        ids = self.idx
        xa, ya, wa, lam = pair.augment(x, y, w, ids)
        np.testing.assert_array_equal(ya[-3:], y[ids[1::2]] - y[ids[::2]])
        self.assertAlmostEqual(
            np.sum(wa[-3:, None] * ya[-3:] ** 2), np.sum(w[ids, None] * y[ids] ** 2)
        )
        self.assertAlmostEqual(lam, fit.RIDGE * np.sum(w[:, None] * x * x) / len(x))
        models, extra = pair.solve(x, y, w, ids, b)
        self.assertEqual(extra, wa[-1])
        np.testing.assert_array_equal(models["input"][1], b)
        np.testing.assert_array_equal(models["basis"][1], models["both"][1])
        for m, (a, basis) in models.items():
            xx, yy, ww = (x, y, w) if m == "basis" else (xa, ya, wa)
            np.testing.assert_allclose(
                a @ basis.T, self.expected(xx, yy, ww, basis, lam), atol=1e-9
            )
        self.assertRaises(ValueError, pair.augment, x, y * 0, w, ids)
        self.assertRaises(ValueError, fit.regress, x, y, w, 3, penalty=0)
        for bad in ([], [2], [3, 2], [0, 2, 2, 4], [3, 16]):
            self.assertRaises(ValueError, pair.differences, x, bad)

    def test_span_bound_and_scaling(self):
        b = self.b
        y = self.y
        projected = (b @ np.linalg.lstsq(b, y.T, rcond=None)[0]).T
        expected = np.linalg.norm(projected - y) / np.linalg.norm(y)
        self.assertAlmostEqual(pair.lower_bound(y, b), expected)
        self.assertAlmostEqual(pair.lower_bound(y, b * [8, 1, 5]), expected)
        self.assertAlmostEqual(pair.lower_bound(projected, b), 0)
        self.assertRaises(ValueError, pair.lower_bound, y, b * 0)
        self.assertRaises(ValueError, pair.lower_bound, y * 0, b)
        self.assertGreaterEqual(
            np.linalg.norm(y - self.x[:, :3] @ b.T) / np.linalg.norm(y), expected
        )

    def test_constant_does_not_explain_variation(self):
        y = self.y
        self.assertAlmostEqual(
            check.contrast(y, np.broadcast_to(y.mean(0), y.shape))[1], 1
        )
        self.assertEqual(check.contrast(y, y)[0:2], [0, 0])
        self.assertAlmostEqual(check.contrast(y, y + 1)[1], 0)
        self.assertAlmostEqual(check.contrast(y, -y)[1], 2)
        self.assertRaises(ValueError, check.contrast, y * 0, y)
        self.assertRaises(ValueError, check.contrast, y[:-1], y)
        v = parts.profile(y, -y, ["logic"] * 16)
        self.assertEqual(v["pairs"], 2)
        self.assertEqual(v["gain"], -1)
        parts.check_profiles({"case": v})
        v["gain"] = 1
        self.assertRaises(ValueError, parts.check_profiles, {"case": v})

    def test_deployments(self):
        live = fresh.live
        for k in parts.LIVE:
            for study, modes, restore in (
                (parts, parts.MODES, "reset"),
                (pair, ("both",), "clear"),
            ):
                replay_job = replay.job(k, study)
                self.assertIn(replay.marker(k), replay_job.requires)
                self.assertIn(study.marker(k), replay_job.requires)
                for mode in modes:
                    key = k + "-" + mode
                    self.assertIs(live.provider(key), study)
                    self.assertEqual(live.base(key), k)
                    for task in live.PANELS:
                        undo = live.job(k + "-" + restore, task)
                        self.assertIn(replay_job.marker, live.job(key, task).requires)
                        self.assertIn(live.marker(key, task), undo.requires)
                        if mode != "reverse":
                            self.assertIn(undo.marker, fresh.job(key).requires)
            self.assertRaises(ValueError, fresh.marker, k + "-reverse")
            self.assertRaises(ValueError, live.marker, k + "-basis", "year")
            self.assertIn(check.marker(k), check.job(k, True).requires)
        self.assertRaises(ValueError, live.marker, "plus13-both", "direct")

    def test_multiple_replays(self):
        for study in (parts, pair):
            keys = ("source", "base", *study.MODES)
            lines = ["source 1 0"] * 44 + ["base 2 0.1"] * 44
            for i in range(3):
                lines.extend([f"{i} 1 0.1"] * 44 + [f"RESTORED {i}"])
            parsed = replay.parse("\n".join(lines), keys)
            self.assertEqual(tuple(parsed), keys)
            self.assertRaises(ValueError, replay.parse, "\n".join(lines[:-1]), keys)


class CenteredScreen(unittest.TestCase):
    def test_reassignment_and_budget(self):
        import rule_restore_center as screen

        rng = np.random.default_rng(193)
        groups = [(rng.normal(size=(n, 7)), rng.normal(size=(n, 4))) for n in (12, 56)]
        x, y, z, w = screen.design(groups, 101.0)
        for left, right in ((0, 12), (12, 68)):
            for cols in (x, y, z):
                np.testing.assert_allclose(cols[left:right].mean(0), 0, atol=1e-12)
            np.testing.assert_array_equal(
                z[left:right], np.roll(y[left:right], (right - left) // 2, axis=0)
            )
        for v in (y, z):
            self.assertAlmostEqual(np.sum(w[:, None] * v**2), 101.0)
        sv = np.linalg.svd(y - y.mean(0), compute_uv=False)
        self.assertAlmostEqual(
            screen.ceiling(y, 2), np.linalg.norm(sv[2:]) / np.linalg.norm(sv)
        )
        self.assertRaises(ValueError, screen.design, [], 1.0)
        self.assertRaises(ValueError, screen.ceiling, y * 0, 2)

    def test_selection_requires_both_panels_and_controls(self):
        import rule_restore_center as screen

        vals = {
            p: {"center68": [0.4, 0.75], "both": [0.41, 0.82], "rotate68": [0.43, 0.84]}
            for p in screen.PANELS
        }
        self.assertTrue(screen.selected(vals))
        vals["Fifth"]["rotate68"][1] = 0.76
        self.assertFalse(screen.selected(vals))
        vals["Fifth"]["rotate68"][1] = 0.88
        vals["Fourth"]["center68"][0] = 0.43
        self.assertFalse(screen.selected(vals))

    def test_choice_rollback_and_ties(self):
        import rule_restore_choice as choice

        lines = [f"{i} {j} 1 0 1" for i in range(len(choice.CASES)) for j in range(228)]
        self.assertRaises(ValueError, choice.parse, "\n".join(lines))
        lines.extend(["RESTORED"])
        data = choice.parse("\n".join(lines))
        self.assertEqual(
            [len(v[1]) for v in choice.summary(data)["base"].values()], [55, 59]
        )
        data["base"][0] = [0, 0, 0.0]
        data["base"][6] = [0, 0, 1.0]
        binary, whole, _ = choice.summary(data)["base"]["Fourth"]
        self.assertEqual(binary, set(range(1, 55)))
        self.assertEqual(whole, binary - {3})
        data["base"][100] = [1, 0, -1.0]
        self.assertRaises(ValueError, choice.summary, data)
        self.assertRaises(ValueError, choice.marker, "open2")

    def test_unaided_configuration(self):
        from rule_card_fresh import choice

        for k, (parent, mode) in fresh.CENTERED.items():
            job = fresh.job(k)
            self.assertIn(fresh.t.marker(parent, "fresh"), job.requires)
            self.assertIn(choice.marker(parent), job.requires)
            self.assertIn(choice.marker(parent, True), job.requires)
            self.assertEqual(fresh.adapter(k), choice.path(parent, mode))
            self.assertEqual(fresh.source(k), parent)
            self.assertRaises(ValueError, fresh.live.marker, k, "direct")
        self.assertRaises(ValueError, fresh.marker, "open2-center68")
