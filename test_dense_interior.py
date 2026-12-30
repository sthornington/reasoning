import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import dense_interior as t


class Interior(unittest.TestCase):
    def test_new_corners(self):
        import random

        for split in t.SPLITS:
            rng = random.Random(t.SEED + 5)
            for d in t.c.DOMAINS:
                for j in range(20):
                    qs = t.group(d, split, rng, j)
                    self.assertEqual(len({q.prompt for q in qs}), 4)
                    a, b, c, d0 = [q.yes for q in qs]
                    self.assertNotEqual(a, b)
                    self.assertEqual((c, d0), (a, b) if split == t.NULL else (b, a))

    def test_orthogonal_parts(self):
        import numpy as np

        rng = np.random.default_rng(182)
        h = rng.normal(size=(128, 48))
        axis = rng.normal(size=48)
        b, share = t.learn(h, axis)
        self.assertTrue(0 < share < 1)
        x = rng.normal(size=(16, 48))
        z = t.parts(x, b)
        np.testing.assert_allclose(z[t.CORE] @ axis, 0, atol=1e-10)
        np.testing.assert_allclose(z[t.WHOLE], z[t.CORE] + z[t.AXIS] + z[t.REST])
        np.testing.assert_allclose(t.joint(x - z[t.WHOLE]), 0, atol=1e-12)
        np.testing.assert_allclose(t.joint(x - z[t.CORE]) @ b[2:].T, 0, atol=1e-12)
        for a, r in ((t.CORE, t.RANDOM), (t.SOLO, t.PLACEBO)):
            np.testing.assert_allclose(
                np.linalg.norm(z[a], axis=1), np.linalg.norm(z[r], axis=1)
            )
        y = x.copy()
        y[1:] += rng.normal(size=y[1:].shape)
        np.testing.assert_allclose(z[t.SOLO][0], t.parts(y, b)[t.SOLO][0])
        self.assertFalse(np.allclose(z[t.CORE][0], t.parts(y, b)[t.CORE][0]))
        with self.assertRaises(ValueError):
            t.learn(np.zeros_like(h), axis)

    def test_subtraction_closes_on_failed_generation(self):
        import numpy as np

        calls = []

        def rpc(method, args=None):
            calls.append(method)
            if args:
                self.assertEqual(args[1], 65)
                np.testing.assert_array_equal(
                    np.frombuffer(args[2], dtype="<f4"), -np.ones(t.s.D)
                )
                return [True]
            return [b""]

        engine = SimpleNamespace(model=SimpleNamespace(collective_rpc=rpc))
        with (
            patch.object(t.s, "measure", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            t.subtract(engine, [[3]], np.ones((1, t.s.D)))
        self.assertEqual(
            calls, ["begin_residual_measurement", "finish_residual_measurement"]
        )

    def test_validation(self):
        v = {k: [1.0, -1.0] for k in t.ORDER}
        e = {k: 1.0 for k in t.ARMS}
        e[t.WHOLE] = 3.0
        data = {
            "runs": [v, v.copy()],
            "inputs": "ok",
            "energy": [e, e.copy()],
            "seconds": 1,
        }
        t.validate(data, 2)
        data["energy"][1][t.RANDOM] = 1.1
        with self.assertRaises(ValueError):
            t.validate(data, 2)
        data["energy"][1] = e
        data["runs"][1].pop(t.SOLO)
        with self.assertRaises(ValueError):
            t.validate(data, 2)


class Student(unittest.TestCase):
    def test_known_rotation_and_controls(self):
        import numpy as np

        import dense_interior_fit as f

        rng = np.random.default_rng(119)
        coords = rng.normal(size=(32, t.K))
        oracle = np.linalg.qr(rng.normal(size=(31, t.K)), mode="reduced")[0].T
        out = coords @ oracle
        rotation, targets, stats = f.align(coords, out, coords[:, 0])
        np.testing.assert_allclose(rotation, oracle, atol=1e-12)
        self.assertAlmostEqual(stats["aligned"], 1.0)
        self.assertLess(stats["score_share"], 1.0)
        self.assertEqual(np.linalg.matrix_rank(targets[f.SCORE]), 1)
        np.testing.assert_allclose(targets[f.SELF], targets[f.TRANSFER], atol=1e-12)
        np.testing.assert_allclose(targets[f.REVERSE], -targets[f.TRANSFER])
        self.assertFalse(np.allclose(targets[f.SHUFFLE], targets[f.TRANSFER]))
        for z in targets.values():
            self.assertAlmostEqual(np.linalg.norm(t.joint(z)), np.linalg.norm(out))
            np.testing.assert_allclose(z[::4], z[3::4])
            np.testing.assert_allclose(z[::4], -z[1::4])
        with self.assertRaises(ValueError):
            f.align(coords, out, np.zeros(32))
        with self.assertRaises(ValueError):
            f.align(coords, np.zeros_like(out), coords[:, 0])

    def test_protected_projection(self):
        import numpy as np

        import dense_interior_fit as f

        rng = np.random.default_rng(53)
        x = rng.normal(size=(48, 224))
        g = rng.normal(size=(22, 224))
        targets = {k: rng.normal(size=(len(x), t.K)) for k in f.ARMS}
        weights = f.solve(x, g, targets)
        for v, stats in weights.values():
            self.assertEqual(v.shape, (t.K, 224))
            self.assertLess(stats["error"], 0.1)
            self.assertLess(stats["guard"], 0.01)
            np.testing.assert_allclose(np.max(abs(g @ v.astype("d").T)), stats["guard"])
        with self.assertRaises(ValueError):
            f.solve(x, g[:, :-1], targets)

    def test_dependencies(self):
        import dense_interior_fit as f

        jobs = list(f.jobs())
        self.assertIn(t.DONE, jobs[0].requires)
        self.assertEqual(jobs[-1].marker, f.marker(f.RESET))
        for a, b in itertools.pairwise(jobs):
            self.assertIn(a.marker, b.requires)
        self.assertIsNone(f.path(f.RESET))
        self.assertIsNone(f.path(f.BASE))


class Tools(unittest.TestCase):
    def test_rank_merge(self):
        import numpy as np

        import dense_interior_tools as z

        rng = np.random.default_rng(92)

        def sample(r):
            return {
                z.A: rng.normal(size=(r, z.f.net.WIDTHS[z.f.LAYER])).astype("<f2"),
                z.B: rng.normal(size=(z.f.net.DIM, r)).astype("<f2"),
            }

        old = sample(4)
        vec = rng.normal(size=old[z.A].shape[1])

        def apply(pair):
            if not pair:
                return np.zeros(z.f.net.DIM)
            return (pair[z.B].astype("d") @ (pair[z.A].astype("d") @ vec)) * (
                8 / len(pair[z.A])
            )

        for change in (sample(8), {}):
            combined = z.merge({**old, "prior": vec}, change)
            self.assertIs(combined["prior"], vec)
            np.testing.assert_allclose(
                apply(combined), apply(old) + apply(change), rtol=1e-10, atol=1e-9
            )
        with self.assertRaises(ValueError):
            z.merge(old, sample(4))

    def test_lost_requests(self):
        import dense_interior_tools as z

        self.assertEqual(
            z.reasons({1, 2, 4}, {1: "first", 2: "later", 3: "right", 4: "answer"}),
            [1, 1, 0, 1, 0],
        )
        with self.assertRaises(ValueError):
            z.reasons({3}, {3: "right"})
        jobs = list(z.jobs())
        self.assertEqual(jobs[-1].marker, z.marker(z.RESET))
        self.assertIn(z.f.marker(z.f.RESET), jobs[0].requires)


class Comparisons(unittest.TestCase):
    def test_repetition_and_control(self):
        import dense_interior_report as r

        z = {t.WHOLE: 2, t.CORE: 1, t.RANDOM: 0, t.SOLO: 1, t.PLACEBO: 0.3}
        self.assertEqual(r.criteria(z, 0.2), (True, True, True))
        self.assertEqual(r.criteria(z, 1), (False, False, False))
        self.assertEqual(r.criteria({**z, t.RANDOM: 1.0}, 0.5), (False, False, True))
        self.assertEqual(
            r.criteria({**z, t.WHOLE: 2.1, t.PLACEBO: 1}, 0.2), (True, False, False)
        )
        items = [SimpleNamespace(yes=x) for x in [True, False, True, False]]
        actual = r.stats(items, [1, -1, -1, 1], range(4))
        self.assertEqual(actual, (0, {0, 1}, set(), 2))

    def test_require_both_styles_and_irrelevant_groups(self):
        import dense_interior_report as r

        table = {k: (60, 8) for k in r.f.ORDER}
        table[r.f.TRANSFER] = (61, 8)
        spec = {k: dict(table) for k in t.SPLITS}
        self.assertTrue(r.gate(spec))
        spec[t.B][r.f.SHUFFLE] = (61, 8)
        self.assertFalse(r.gate(spec))
        spec[t.B] = dict(table)
        spec[t.NULL][r.f.TRANSFER] = (63, 7)
        self.assertFalse(r.gate(spec))

    def test_intervention_averages(self):
        import dense_interior_report as r

        obs = {k: [1, -1, -1, 1] for k in t.ORDER}
        other = {**obs, t.s.REPLAY: [-1, -1, -1, 1]}
        items = [SimpleNamespace(yes=v > 0, domain="logic") for v in obs[t.s.OPEN]]
        rows = r.averaged([obs, other])
        self.assertEqual(rows[t.s.REPLAY], [0, -1, -1, 1])
        self.assertEqual(r.noise(items, [obs, other]), ([1, 0, 1], 0.5))
        panel = [
            SimpleNamespace(yes=q.yes, domain=domain)
            for domain in t.c.DOMAINS
            for q in items
        ]
        scores = {k: v * len(t.c.DOMAINS) for k, v in rows.items()}
        self.assertEqual(len(r.decisions(panel, t.FIT, scores)), len(t.ORDER) + 12)


class Supplied(unittest.TestCase):
    def test_direct_uses_training_rotation_only(self):
        import numpy as np

        import dense_interior_direct as d

        rng = np.random.default_rng(569)
        coords = rng.normal(size=(32, t.K))
        x = rng.normal(size=(4 * len(coords), 16))
        a = rng.normal(size=(t.K, 16))
        basis = np.linalg.qr(rng.normal(size=(24, t.K)), mode="reduced")[0]
        target = coords[:16] @ basis.T
        patch = d.directions(coords, target, coords[:16, 0], x, a, basis)
        np.testing.assert_array_equal(patch[:, 0], -patch[:, 1])
        np.testing.assert_allclose(t.joint(patch[:, 0]), coords @ basis.T, atol=1e-6)
        np.testing.assert_allclose(
            np.linalg.norm(patch[:, 0], axis=1),
            np.linalg.norm(patch[:, 2], axis=1),
            rtol=1e-6,
        )
        np.testing.assert_allclose(patch[:, 3], x @ a.T @ basis.T, atol=1e-5)
        coords[16:] *= 3
        altered = d.directions(coords, target, coords[:16, 0], x, a, basis)
        np.testing.assert_array_equal(altered[:64], patch[:64])
        np.testing.assert_array_equal(altered[:, 3], patch[:, 3])
        self.assertGreater(
            np.linalg.norm(altered[64:, 0]), np.linalg.norm(patch[64:, 0])
        )
        with self.assertRaises(ValueError):
            d.directions(coords, target, coords[:16, 0], x, a, -basis)


class GroupUncertainty(unittest.TestCase):
    def test_resample_whole_quartets_by_domain(self):
        import dense_interior_report as r

        items = [
            SimpleNamespace(yes=x, domain=d)
            for d in ("logic", "balance")
            for x in [True, False, False, True]
        ]
        a = [1, -1, -1, 1] * 2
        b = [1, 1, 1, 1, 1, -1, -1, 1]
        self.assertEqual(r.intervals(items, a, b), ((0.5, 0.5), (2, 2)))
        self.assertEqual(r.intervals(items, a, a), ((0, 0), (0, 0)))
        items[0].domain = "lookup"
        with self.assertRaises(ValueError):
            r.intervals(items, a, b)
