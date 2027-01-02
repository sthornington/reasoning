"""Independent small-matrix checks for response sorting and transfer accounting."""

import unittest
from unittest.mock import patch

import dense_three_response_serve as v

g, r, z, n = v.g, v.r, v.z, v.n
a = v.a


class Sorting(unittest.TestCase):
    def test_generalized_with_direct_cholesky(self):
        import numpy as np

        rng = np.random.default_rng(44)
        x = rng.normal(size=(24, 12))
        x -= x.mean(0)
        delta = rng.normal(size=(10, 12))
        parts = z.axes(x, delta, (z.LEAD, z.WEAK), 3)
        b = x.T @ x + z.f.ALPHA * np.eye(x.shape[1])
        chol = np.linalg.cholesky(b)
        _, values, vt = np.linalg.svd(
            np.linalg.solve(chol, delta.T).T, full_matrices=False
        )
        direct = np.linalg.solve(chol.T, vt.T)
        for name, which in [(z.LEAD, slice(3)), (z.WEAK, slice(-3, None))]:
            frame = parts[name]
            q, dual, spectrum = frame
            basis = direct[:, which]
            np.testing.assert_allclose(
                sorted(spectrum), sorted(values[which] ** 2), atol=1e-8
            )
            np.testing.assert_allclose(q @ dual.T, basis @ basis.T @ b, atol=1e-8)
            projected = z.component(x, frame)
            np.testing.assert_allclose(
                z.component(projected, frame), projected, atol=1e-8
            )
            np.testing.assert_allclose(
                r.exchange(r.exchange(x, frame), frame), x, atol=1e-8
            )
        np.testing.assert_allclose(parts[z.LEAD][0].T @ parts[z.WEAK][1], 0, atol=1e-8)
        with self.assertRaises(ValueError):
            z.axes(x, np.zeros_like(delta), (z.LEAD,), 3)

    def test_response_magnitude_and_bias(self):
        import numpy as np

        rng = np.random.default_rng(37)
        x = rng.normal(size=(30, 16)) * 0.12 + 0.14
        c = x - x.mean(0)
        parts = {}
        for keys in [(z.LEAD, z.WEAK), (z.WORD,), (z.SHAM,)]:
            parts.update(z.axes(c, rng.normal(size=(12, 16)), keys, 4))
        w = rng.normal(size=(9, 17)) * 0.1
        edits = {}
        for arm, new, kind, mult, size in z.interventions(x, w, parts):
            z.score_check(x, w, new.astype("<f4").astype(float), parts[kind], mult)
            edits[arm] = new, size
        for arm in (z.WEAK, z.WORD, z.SHAM):
            self.assertAlmostEqual(edits[z.BOOST][1], edits[arm][1])
        np.testing.assert_allclose(2 * edits[z.DROP][0], edits[z.REVERSE][0] + w)
        self.assertGreater(np.linalg.norm(edits[z.BOOST][0] - w), 0)
        with self.assertRaises(ValueError):
            z.score_check(x, w, w, parts[z.LEAD], 3.0)

    def test_sham_never_crosses_skills(self):
        groups = list("abbacccac")
        perm = list(z.within_skill(groups))
        self.assertEqual(sorted(perm), list(range(len(groups))))
        self.assertTrue(
            all(i != j and groups[i] == groups[j] for i, j in enumerate(perm))
        )
        self.assertEqual(perm, list(z.within_skill(groups)))
        with self.assertRaises(ValueError):
            z.within_skill(["a", "a", "b"])

    def test_routing_without_case_information(self):
        labels = g.connect(9, [(1, 2), (0, 1), (4, 3)])
        self.assertEqual(labels, bytes((0, 0, 0, 3, 3, 5, 6, 7, 8)))
        base = [1, 2, 3, 0, 0, 0, 0, 0, 0]
        edited = [4, 1, 2, 0, 0, 0, 10, 0, 0]
        self.assertEqual(g.choose(base, edited, labels)[0], g.p.ACTIONS[0])
        self.assertEqual(g.choose(edited, base, labels)[0], g.p.ACTIONS[6])
        self.assertEqual(g.choose(base, base, labels), g.act(base))
        with self.assertRaises(ValueError):
            g.choose(base, [1] * 9, labels)
        with self.assertRaises(ValueError):
            g.connect(9, [(1, 9)])

    def test_separation_and_commands(self):
        r.panel.cohort().validate()
        known = set(a.previous.requests()) | {x for s in a.ALL for x in a.requests(s)}
        new = set(v.stage().inputs(v.GPU))
        self.assertEqual((len(known), len(new)), (3456, 1152))
        self.assertFalse(known & new)
        self.assertEqual(len(set(v.stage().inputs(v.CPU))), 192)
        self.assertTrue(set(v.stage().inputs(v.CPU)) < new)
        self.assertNotEqual(
            r.source(r.NEW).marker(a.TEST[0]), r.source(r.OLD).marker(a.TEST[0])
        )
        with self.assertRaises(ValueError):
            r.marker(r.NEW, a.TRAIN)
        with self.assertRaises(ValueError):
            z.head(12, z.BOOST)
        with self.assertRaises(ValueError):
            r.block(b"", r.KEYS[0])
        jobs = list(v.jobs())
        self.assertEqual(len(jobs), 17)
        self.assertEqual(len({j.key for j in jobs}), len(jobs))
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        self.assertTrue(all(r.marker(r.NEW, s) in jobs[-1].requires for s in a.TEST))

    def test_deployment_depth_is_in_validation_record(self):
        with (
            patch.object(r, "checked"),
            patch.object(v, "read", return_value={"digest": "ok"}),
            patch.object(v, "checksum"),
            patch.object(g, "bundle"),
            patch.object(v.t.native, "built"),
            patch.object(v.a.t, "checked", return_value={v.a.z.EDGE: ({},)}),
        ):
            for i in range(len(g.ORDER) + 1):
                cfg = v.config(v.CPU, i)
                self.assertEqual(
                    (cfg["depth"], cfg["arm"]), v.stage().condition(v.CPU, i)
                )
            self.assertEqual(cfg["arm"], g.m.BASE)
