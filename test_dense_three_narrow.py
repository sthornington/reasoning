"""Width packing, folded factors, controls and the live tool path."""

import struct
from types import SimpleNamespace
from unittest import TestCase

import dense_three_narrow_report as report

fit, trial, pilot = report.fit, report.trial, report.pilot
runner = trial.runner


class NarrowBlock(TestCase):
    def test_order_and_offsets(self):
        groups, columns = fit.layout([10, 12, 13, 14, 15, 16, 17, 19])
        raw = struct.pack("<4i", 431, 1497, 1958, 4798) + b"fixed"
        swapped = fit.remap(raw, columns)
        self.assertEqual(len(columns), 3072)
        self.assertEqual(
            [columns[i] for i in struct.unpack_from("<4i", swapped)],
            [431, 1497, 1958, 4798],
        )
        self.assertEqual(swapped[16:], b"fixed")
        self.assertEqual(groups[-2:], [11, 18])
        with self.assertRaises(ValueError):
            fit.remap(raw, columns[:-256])
        with self.assertRaises(ValueError):
            fit.layout([9] * 8)
        with self.assertRaises(ValueError):
            fit.layout([*range(7), 20])

    def test_quantized_blocks(self):
        import numpy as np

        groups, columns = fit.layout(list(range(0, 16, 2)))
        data = np.arange(fit.W * (fit.H // fit.G) * 110, dtype="u1")
        down = SimpleNamespace(name=fit.w.D, data=data)
        gate = SimpleNamespace(name=fit.w.G, data=data)
        actual = fit.select(down, groups, columns)
        g = fit.select(gate, groups, columns)
        self.assertTrue(actual.flags.c_contiguous and g.flags.c_contiguous)
        for i, src in enumerate(groups):
            np.testing.assert_array_equal(
                actual[:, i, :], data.reshape(fit.W, -1)[:, src * 110 : (src + 1) * 110]
            )
            np.testing.assert_array_equal(
                g[i * 256 : (i + 1) * 256],
                data.reshape(fit.H, -1)[src * 256 : (src + 1) * 256],
            )

    def test_fold_includes_the_kept_adapter(self):
        import numpy as np

        rng = np.random.default_rng(712201)
        down = rng.normal(size=(32, 48)) * 0.2
        x = rng.normal(size=(31, 48))
        a = rng.normal(size=(8, 48)).astype("<f2")
        b = rng.normal(size=(32, 8)).astype("<f2")
        y = x @ (down + b.astype(float) @ a.astype(float) / 4).T
        for rank in (0, 4, 15):
            left, right = (rng.normal(size=(2, rank, 32)) / 5).astype("<f2")
            u, v, error = fit.fold(down, a, b, (left, right))
            expected = y + y @ left.T @ right
            actual = x @ (down + v.astype(float) @ u.astype(float) * (2 / (8 + rank))).T
            self.assertLessEqual(error, 0.002)
            self.assertEqual(u.shape, (rank + 8, 48))
            self.assertLess(
                np.linalg.norm(actual - expected) / np.linalg.norm(expected), 0.001
            )
        with self.assertRaises(ValueError):
            fit.fold(down, a, b, (left, right[:2]))

    def test_reader_width(self):
        for k in runner.KINDS:
            s = runner.program(k)
            self.assertEqual(s.count("count==3072"), 1)
            self.assertIn("channel[3]<count", s)
            self.assertIn("offset,sizeof(float)*active", s)
            self.assertNotIn("ggml_nelements(t)-hidden", s)
            self.assertEqual("constexpr bool gpu=false;" in s, k == runner.CPU)
            self.assertEqual("constexpr bool gpu=true;" in s, k != runner.CPU)

    def test_pilot_has_one_complete_scenario_per_family(self):
        selected = set(pilot.selection())
        keys = [
            k
            for k, i in pilot.data.pairs(pilot.data.questions()).items()
            if i in selected
        ]
        self.assertEqual(len(keys), 64)
        self.assertEqual({k[1] for k in keys}, {0})
        self.assertEqual({k[-1] for k in keys}, {"word"})
        qs = [pilot.data.questions()[j] for j in sorted(selected)]
        self.assertEqual(
            report.hits(qs, [(q.answer, True) for q in qs]), set(range(64))
        )
        self.assertFalse(report.hits(qs, [(q.answer, False) for q in qs]))

    def test_ordering(self):
        for p in trial.PANELS:
            jobs = list(trial.jobs(p))
            for i, j in enumerate(jobs):
                self.assertIn(pilot.READY, j.requires)
                self.assertIn(trial.parent.marker(p, fit.local.RESET), j.requires)
                self.assertEqual(j.marker, trial.marker(p, fit.ORDER[i]))
                self.assertTrue(all(a.marker in j.requires for a in jobs[:i]))
                self.assertEqual(j.command[-3:], (trial.SCRIPT.name, p, fit.ORDER[i]))
        z = trial.experiment().evidence()
        env = z.Engine.generate.__globals__
        self.assertIs(env["stage"](), z)
        self.assertEqual(env["binary"](11), runner.native(trial.TOOLS).EXE)
        self.assertEqual(z.b.PAD, fit.BASE)
        self.assertEqual(z.b.RESET, fit.RESET)
        for a in fit.ORDER:
            self.assertEqual(env["b"].vector(a), fit.head(a))
        self.assertEqual(len(set(report.milestones())), 5)
