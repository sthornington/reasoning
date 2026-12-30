"""Independent checks of the shared-value identity, negative control and paired tests."""

import unittest
from unittest.mock import patch

import dense_head_first_score as d

f, t, w, s = d.f, d.t, d.w, d.s


class Sum(unittest.TestCase):
    def test_preserved_when_values_shared(self):
        import numpy as np

        rng = np.random.default_rng(4102)
        x = rng.normal(size=(3, 8, 1, 128))
        v = np.broadcast_to(x, (3, 8, 4, 128))
        original = rng.normal(size=(22, 8, 4, 128))
        params = []
        for k in range(8):
            ids = list(w.h.CHOICES[k % 6])
            a = rng.normal(size=(2, 4))
            a[:, ids] = np.eye(2)
            params.append([ids, a.tolist()])
        expected = v.reshape(3, -1) @ original.reshape(22, -1).T
        initial = w.out.folded(original, params)
        kept = v[:, :, :2].reshape(3, -1)
        for name in w.EDITS:
            plan = w.rewrite(params, name)
            output = w.out.folded(original, plan)
            y = kept @ output.T
            goal = expected if name == w.SUM else kept @ initial.T
            np.testing.assert_allclose(y, goal, atol=2e-5)
        self.assertGreater(float(np.linalg.norm(expected - kept @ initial.T)), 1.0)

        def change(name):
            return np.asarray([a for _, a in w.rewrite(params, name)]) - np.asarray(
                [a for _, a in params]
            )

        plus, minus = map(change, w.EDITS)
        np.testing.assert_allclose((plus**2).sum(axis=1), (minus**2).sum(axis=1))
        np.testing.assert_allclose((plus * minus).sum(axis=1), 0, atol=1e-12)
        self.assertRaises(ValueError, w.rewrite, params, "bad")
        self.assertRaises(ValueError, w.rewrite, [([0, 1], [[0] * 4] * 2)], w.SUM)

    def test_cache_scope(self):
        import numpy as np

        parts = [
            (kind, j, i * 2048, (i + 1) * 2048, (i + 1) * 2048)
            for i, (kind, j) in enumerate(
                (k, j) for k in (s.KEYS, s.VALUES) for j in range(26)
            )
        ]
        raw = np.ones((52, 1024), dtype="<f2")
        with patch.object(s, "split", return_value=parts):
            ref = raw.tobytes()
            self.assertEqual(d.discrepancy(ref, ref), 0.0)
            raw[12] = 0
            self.assertEqual(d.discrepancy(raw.tobytes(), ref), 0.0)
            raw[27] = 2
            self.assertAlmostEqual(d.discrepancy(raw.tobytes(), ref), 1 / 25)
            raw[26] = 0
            self.assertRaises(ValueError, d.discrepancy, raw.tobytes(), ref)

    def test_cases(self):
        def rows(x):
            return {name: [x, x, 0] for name in (*d.STAGES, *d.DRAWS)}

        a, b, c = w.SOURCE[0], *w.NEW[:2]
        data = {
            a: {"error": 1.0, s.SELF: rows(1), s.DONOR: rows(0.8), d.ORDINARY: rows(1)},
            b: {
                "error": 0.9,
                s.SELF: rows(0.6),
                s.DONOR: rows(0.5),
                d.ORDINARY: rows(0.6),
            },
            c: {d.ORDINARY: rows(1)},
        }
        self.assertTrue(all(d.predictions(data, a).values()))
        data[c][d.ORDINARY]["first"][0] = 0.6
        data[b][s.DONOR] = rows(0.9)
        flags = d.predictions(data, a)
        self.assertFalse(flags["first"])
        self.assertTrue(flags["first_value"])
        self.assertFalse(flags["attenuated"])
        self.assertTrue(flags["second"])

    def test_control_flow(self):
        self.assertEqual(f.modes(s.WIDE), (s.SELF,))
        self.assertEqual(f.modes(w.NEW[0]), (*f.MODES, *t.VIEWS))
        self.assertEqual(f.modes(w.NEW[1]), t.VIEWS)
        self.assertEqual(f.path(w.h.MERGE, t.VIEWS[1]), t.path(w.h.MERGE, t.VIEWS[1]))
        build, measure = f.jobs()
        self.assertIn(build.marker, measure.requires)
        self.assertIn(w.job().marker, measure.requires)
        self.assertIn(measure.marker, d.job().requires)
        self.assertEqual(f.source().count("for(int expected: {1})"), 2)

    def test_summary(self):
        import dense_head_first_report as r

        def rows(keys):
            return {name: [1.0, 1.0, 1] for name in keys}

        reports = {}
        for arm in w.ALL:
            rec = {}
            if arm != s.WIDE:
                rec[d.ORDINARY] = rows((*d.DRAWS, *d.STAGES))
            if arm in w.SCANS:
                rec["error"] = 1.0
                rec[d.SPLIT] = rows(d.STAGES)
                if arm != s.WIDE:
                    rec[s.SELF] = rows(d.STAGES)
                    rec[s.DONOR] = rows(d.STAGES)
            reports[arm] = rec
        runs = {
            a: {
                "runs": {
                    m: {"buffers": {"compute": 1}, "seconds": 1.0} for m in f.modes(a)
                }
            }
            for a in w.ALL
        }
        text = "\n".join(r.measurements(reports, runs))
        for block in text.split("\n\n"):
            if block.startswith("|"):
                self.assertEqual(
                    len({line.count("|") for line in block.splitlines()}), 1
                )
        self.assertEqual(text.count("| average |"), 14)
