import unittest

import numpy as np

import dense_three_operator_probe as r

s = r.states


class OperatorTests(unittest.TestCase):
    def test_prefix_plan(self):
        qs = s.panel.training(["Q" + str(i) for i in range(24)])
        seq = [
            [3, 5, q["unit"], q["word"], q["side"], 1, 7, 9, 10, q["above"]] for q in qs
        ]
        positions = [9] * len(qs)
        plan = s.plan(qs, seq, positions)
        self.assertEqual(len(plan), s.COUNT)
        self.assertTrue(all(p == 3 for _, p, x in plan[: s.N]))
        self.assertTrue(all(p == 0 for _, p, x in plan[-len(s.FLAT) :]))
        q = [qs[i] for i, _, x in plan[: s.N]]
        base, gate = r.design(q)
        np.testing.assert_array_equal(base * gate, np.tile([1, -1], 192))
        seq[1][0] = 11
        with self.assertRaises(ValueError):
            s.plan(qs, seq, positions)

    def test_dual(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=(18, 39))
        y = np.sign(np.arange(18) - 4.5)
        np.testing.assert_allclose(
            r.solve(x, y, False), r.fit.old.solve(x, y), atol=1e-6
        )
        u = r.solve(x, y, True)
        duplicated = np.concatenate(
            [np.repeat(np.arange(5), 13), np.repeat(np.arange(5, 18), 5)]
        )
        np.testing.assert_allclose(
            u, r.fit.old.solve(x[duplicated], y[duplicated]), atol=1e-6
        )
        with self.assertRaises(ValueError):
            r.solve(x, np.ones(18), True)

    def test_split(self):
        x = np.random.default_rng(141).normal(size=(384, 25))
        y = np.tile([1.0, -1.0], 192)
        p = r.predict(x, y)
        changed = y.copy()
        changed[192:] *= -1
        np.testing.assert_array_equal(p, r.predict(x, changed))
        changed = y.copy()
        changed.reshape(24, 8, 2)[:, 4] *= -1
        idx = np.arange(384) // 2 % 8 == 4
        np.testing.assert_array_equal(p[idx], r.predict(x, changed)[idx])

    def test_taps(self):
        rng = np.random.default_rng(127)
        x = rng.normal(size=(4, 5, 2816))
        z = r.normal(x, 176)
        self.assertEqual(z.shape, (4, 5, 176))
        np.testing.assert_allclose(np.linalg.norm(z, axis=-1), np.ones((4, 5)))
        np.testing.assert_allclose(r.position(z, r.CONTEXT)[:, :176], z[:, 3])
        np.testing.assert_allclose(r.position(z, r.SITES[0]), z[:, :4].mean(axis=1))
        np.testing.assert_allclose(r.cosine(x, x), [1, 1])
        with self.assertRaises(ValueError):
            r.normal(x * 0, 176)

    def test_scores(self):
        qs = s.panel.training(["N" + str(i) for i in range(24)])
        reduced = sorted(qs[::2], key=lambda q: (q["unit"], q["word"], q["side"]))
        base, gate = r.design(reduced)
        self.assertEqual(
            r.measures(base, gate, base, gate, True),
            [192, 96, 36, 192, 192, 96, 48, 36],
        )
        self.assertEqual(
            r.measures(-base, -gate, base, gate, False), [0, 0, 0, 0, 192, 96, 48, 36]
        )
        rows = [
            [k, n, p, [0, 49, 14]]
            for k in range(s.L)
            for n in r.WIDTHS
            for p in r.SITES
        ]
        self.assertEqual(r.select(rows), [0, 176, r.SITES[0]])
        rows[-1][-1] = [0, 35, 15]
        self.assertEqual(r.select(rows), rows[-1][:3])

    def test_physical(self):
        import struct

        import dense_three_operator_trial as m

        f = m.fit
        raw = bytearray(872404)
        idx = f.f.POLICY
        struct.pack_into("<i", raw, idx, 38)
        raw[-2116:] = bytes([7]) * 2116
        rows = {a: struct.pack("<f", 0.5) * f.fit.dimension(a) for a in f.EDITS}
        files = f.install(bytes(raw), rows)
        for a, b in files.items():
            self.assertEqual(len(b), len(raw) + len(rows[a]) - 2116)
            self.assertEqual(b[:idx], raw[:idx])
            self.assertEqual(b[idx + 4 : idx + 70], raw[idx + 4 : idx + 70])
            self.assertEqual(b[-2116:], raw[-2116:])
            self.assertEqual(b[-2116 - len(rows[a]) : -2116], rows[a])
        with self.assertRaises(ValueError):
            f.install(bytes(raw), {**rows, "early": rows["sample"]})
        for kind in f.KINDS:
            self.assertEqual(f.program(kind).count(f.DIRECTION), 1)
        for c in f.fit.CUTS:
            jobs = list(m.jobs(c))
            self.assertEqual(len(jobs), 17)
            self.assertEqual(m.trial.marker(c), jobs[6].marker)
            self.assertIn(m.old.trial.marker(c), jobs[0].requires)
            self.assertEqual(m.sessions.engine.marker(c), jobs[13].marker)
            self.assertEqual(m.sessions.fit.old.ROUTE, f.BASE)
            self.assertEqual(f.head(c, f.RESET), f.head(c, f.BASE))

    def test_family_fit(self):
        import dense_three_operator_fit as fit

        self.assertEqual(sorted(a for fold in fit.SETS for a in fold), list(range(8)))
        rng = np.random.default_rng(781)
        x = rng.normal(size=(144, 18))
        test = rng.normal(size=(32, 18))
        t = np.tile([1.0, -1.0], 72)
        result = fit.null(x, t, test, 1)
        self.assertEqual(result.shape, (len(test), 128))
        perm = np.tile(np.random.default_rng(1).permutation(t[:12]), 12)
        u = r.solve(x, perm, False)
        np.testing.assert_allclose(result[:, 0], test @ u[:-1] + u[-1], atol=1e-6)
        with self.assertRaises(ValueError):
            fit.null(x[:-1], t[:-1], test, 1)

    def test_streaming_scores(self):
        rng = np.random.default_rng(541)
        x = rng.normal(size=(14, 5, s.W))
        for width in r.WIDTHS:
            z = r.normal(x, width)
            w = rng.normal(size=width)
            dense = r.position(z, "pooled") @ w
            streamed = (z[:, :4] @ w).mean(axis=1)
            np.testing.assert_allclose(streamed, dense, atol=1e-9)
