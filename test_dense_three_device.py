import unittest
from unittest.mock import patch

import dense_three_device_report as report

m, f, v, p = report.m, report.f, report.v, report.p
a, t, n = f.a, f.t, f.n


class DeviceIntervention(unittest.TestCase):
    def test_task_separation_and_native(self):
        probe, repl = (p.inputs(k) for k in p.PANELS)
        self.assertEqual((len(probe), len(repl)), (48, 96))
        self.assertFalse(set(probe) & set(repl))
        self.assertTrue(set(probe + repl) <= set(a.requests(a.TRAIN)))
        self.assertFalse(set(probe + repl) & {x for s in a.TEST for x in a.requests(s)})
        src = p.b.program(n.runner.TOOLS)
        for expected in [
            "check(depth==9,",
            "check(threads==3",
            "Pre-intervention state changed",
            "const bool gpu=false;",
            "2*a[k]-s[k]",
        ]:
            self.assertIn(expected, src)
        self.assertEqual(src.count("ggml_backend_tensor_set("), 1)
        self.assertEqual(p.D, n.K)

    def test_control_rank_and_donor(self):
        host = (1.0, 0.0, *([0.0] * 7))
        donor = (0.0, 1.0, *([0.0] * 7))
        opposite = (2.0, -1.0, *([0.0] * 7))
        record = (
            (0.97,) * 9,
            host,
            {
                i: (
                    (opposite, donor)
                    if i == 3
                    else (donor, opposite)
                    if i in (4, 9)
                    else (host, host)
                )
                for i in range(1, 10)
            },
        )
        vals = p.ranking([record], p.sites(p.PROBE))
        self.assertNotIn(9, vals)
        self.assertEqual((vals[4], vals[3]), (2.0, -2.0))
        with patch.object(p, "checked", return_value=[record]):
            layers = p.sites(p.REPEAT)
            self.assertEqual(layers, (3, 4, 8, 9))
            rows = report.patch_rows(p.REPEAT, [record], layers)
            self.assertEqual(len(rows), 8)
        with self.assertRaises(ValueError):
            p.ranking([((1.0,) * 9, host, {9: (host, host)})], (9,))

    def test_folding_identity_and_controls(self):
        import numpy as np

        rng = np.random.default_rng(142)
        x = rng.normal(size=(128, 29))
        x /= np.linalg.norm(x, axis=1)[:, None]
        w = rng.normal(size=(9, 30)).astype("f").astype(float)
        gpu = f.scores(x, w)
        cpu = gpu + rng.normal(size=gpu.shape) * 0.3
        maps = f.transforms(cpu, gpu)
        self.assertEqual(tuple(maps), f.ARMS)
        results = {}
        for name, mapping in maps.items():
            rounded, bounds = f.fold(w, mapping)
            result = np.array([f.transform(y, (*mapping, bounds, None)) for y in gpu])
            results[name] = result
            self.assertTrue((np.abs(f.scores(x, rounded) - result) <= bounds).all())
            np.testing.assert_allclose(result.sum(1), gpu.sum(1), atol=1e-9)
            if name == f.BASE:
                np.testing.assert_array_equal(w, rounded)
            else:
                diff = cpu - gpu
                sign = -1 if name == f.OPPOSITE else 1
                np.testing.assert_allclose(
                    (result - gpu).mean(0),
                    sign * (diff.mean(0) - diff.mean()),
                    atol=1e-9,
                )
        np.testing.assert_allclose(
            results[f.MATCHED] + results[f.OPPOSITE], 2 * gpu, atol=1e-9
        )
        same = f.transforms(cpu + np.arange(len(cpu))[:, None], gpu)
        for key in maps:
            for u, z in zip(maps[key], same[key], strict=True):
                np.testing.assert_allclose(u, z, atol=1.0e-9)
        with self.assertRaises(ValueError):
            f.transforms(cpu, gpu[:10])

    def test_competitors_and_physical_bounds(self):
        x = (1.0, 0.99, *([0.0] * 7))
        y = (0.99, 1.0, *([0.0] * 7))
        tiny = (0.001,) * 9
        self.assertTrue(f.certified(x, tiny))
        self.assertFalse(f.certified(x, (0.02,) * 9))
        self.assertEqual(v.check_prediction(x, x, tiny), (1, 0))
        self.assertEqual(v.check_prediction(x, y, (0.02,) * 9)[0], 0)
        with self.assertRaises(ValueError):
            v.check_prediction(x, y, tiny)
        with self.assertRaises(ValueError):
            f.certified(x, (-1.0,) * 9)

    def test_family_resample_and_missing_inputs(self):
        for group in m.h.ALL:
            ids = m.families(group)
            self.assertEqual(len(ids), 1152)
            changed = {i for i, j in enumerate(ids) if j == 0}
            self.assertEqual(len(changed), 48)
            diff = m.difference(set(), changed, ids)
            self.assertEqual(diff[:4], (0, 48, 0, 48))
            self.assertEqual(diff[-1] % 48, 0)
            with self.assertRaises(ValueError):
                m.play(group, [])
        with self.assertRaises(ValueError):
            m.deployed(m.third, 4)

    def test_physical_rollback_and_queue(self):
        self.assertEqual(v.stage().condition(t.GPU, len(f.ARMS)), (9, f.BASE))
        self.assertEqual(v.stage().inputs(t.GPU), t.inputs(t.GPU))
        with self.assertRaises(ValueError):
            v.settings(t.CPU)
        jobs = list(v.jobs())
        self.assertEqual(len(jobs), 10)
        self.assertEqual(len({j.key for j in jobs}), 10)
        self.assertEqual(len({j.marker for j in jobs}), 10)
        self.assertEqual(jobs[2].requires[0], p.marker(p.PROBE))
        self.assertEqual(jobs[3].marker, f.DONE)
        self.assertEqual(jobs[4].requires[0], m.ready(m.first, 9))
        self.assertEqual(jobs[-1].marker, v.marker(len(f.ARMS)))
        self.assertIn(f.DONE, set(report.milestones()))
