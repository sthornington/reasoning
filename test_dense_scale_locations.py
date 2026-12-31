"""Checks for position sampling, exchange controls and held measurements."""

from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

import dense_scale_location_report as report
import dense_scale_tail as t

u, z = t.u, t.z


class Positions(TestCase):
    def test_location(self):
        x = list(range(32))
        y = x.copy()
        y[10] = 70
        y[14] = 71
        self.assertEqual(z.locations(x, y), [0, 5, 10, 22, 30, 31])
        self.assertRaises(ValueError, z.locations, x, x)
        self.assertRaises(ValueError, z.locations, x, y[:-1])

    def test_sample_indices(self):
        for task in u.TASKS:
            x, p = u.conditions(task)
            y, q = u.conditions(task, shift=True)
            self.assertEqual(len(x), 6)
            self.assertEqual(len(p), 4)
            for (i, h), (j, k) in zip(x, y, strict=True):
                self.assertIsNone(h)
                self.assertIsNone(k)
                np.testing.assert_array_equal(i, j)
            for pos, ((i, h), (j, k)) in enumerate(zip(p, q, strict=True), 2):
                np.testing.assert_array_equal(i, j)
                np.testing.assert_array_equal(h, i + 6)
                np.testing.assert_array_equal(np.sort(k), h)
                self.assertTrue((h != k).all())
                self.assertTrue((i % 6 == pos).all())
                if task == "evidence":
                    self.assertTrue((h // 24 != k // 24).all())
            self.assertFalse(set(x[0][0]) & set(x[-1][0]))

    def test_weight_balance(self):
        for m in u.ARMS:
            parts = u.views(m)
            self.assertEqual(len(parts), 4 if m == u.LAST else 48)
            for h in range(2):
                group = [(a, b) for a, b in parts if a[0] // 288 == h]
                self.assertEqual(len(group), len(parts) // 2)
                self.assertEqual(len(group), 2 * sum(b is None for _, b in group))
                self.assertTrue(all(0 <= min(a) and max(a) < 576 for a, _ in group))
                if m == u.LAST:
                    self.assertTrue(all((a % 6 == 5).all() for a, _ in group))
        self.assertRaises(ValueError, u.views, "test")

    def test_code(self):
        source = t.source()
        self.assertIn("if (s==45) tap.control.apply(t);", source)
        self.assertIn("arm<(state.control.write?1:9)", source)
        self.assertIn("mp.n_gpu_layers = 0;", z.source())
        self.assertIn("dim = 2816", z.source())
        self.assertIn("s%2==0 && s<46", z.source())

    def test_different_adapters(self):
        fixed = [t.b.files(m) for m in (u.LAST, u.ALIGNED, u.WRONG)]
        self.assertEqual(len({p for _, p in fixed}), 1)
        self.assertEqual(len({p for p, _ in fixed}), 3)
        self.assertNotEqual(fixed[0][1], t.b.files(u.FREE)[1])
        self.assertRaises(ValueError, t.b.files, "unknown")

    def test_donor_uses_padded_adapter(self):
        def parent(m):
            return t.c.W, {"bytes": 10, "adapter": m}, ("model", m)

        refs = {"fit": {"parameters": t.d.PARAMETERS}}
        with (
            mock.patch.object(t, "requests", return_value=[[1]]),
            mock.patch.object(t, "built", return_value={}),
            mock.patch.object(t.d, "checked", return_value={"refs": refs}),
            mock.patch.object(t.d, "original", side_effect=parent),
            mock.patch.object(t.d, "deployment", side_effect=AssertionError),
        ):
            cfg, _, paths = t.settings(t.REFERENCE)
            self.assertEqual(cfg["ref"]["adapter"], "padded")
            self.assertEqual(paths, ("model", "padded"))

    def test_exact_controls(self):
        def block(i):
            return bytes([i]) * 4 + t.c.trace.REC.pack(0, 1, 0, 0, 1, 0, 0, 0, 1349, 2)

        def arm(i, key):
            return block(
                i if key == "full" else (i ^ 1) if key == "opposite" else i + 5
            )

        with (
            mock.patch.object(t, "z", SimpleNamespace(WIDTH=1)),
            mock.patch.object(t, "N", 2),
            mock.patch.object(t, "DUP", (0,)),
        ):
            ref = block(0) + block(1)
            trial = b"".join(arm(i, key) for i in range(2) for key in t.ORDER)
            self.assertEqual(len(t.parse(ref * 2, None)), 2)
            self.assertEqual(len(t.parse(trial * 2, ref)), 2)
            for key in ("full", "opposite", "self", "reset"):
                changed = bytearray(trial)
                changed[t.ORDER.index(key) * len(block(0))] ^= 1
                self.assertRaises(ValueError, t.parse, changed * 2, ref)
            self.assertRaises(ValueError, t.parse, trial * 2 + b"x", ref)
            self.assertRaises(ValueError, t.parse, trial + bytes(len(trial)), ref)

    def test_reversal(self):
        def record(token):
            return {
                "base": [
                    0,
                    0,
                    0,
                    0,
                    3 if token == 57445 else 0,
                    3 if token == 14089 else 0,
                    0,
                    0,
                    token if token not in (57445, 14089) else 1359,
                    1,
                ]
            }

        gold = (
            [1] * 48
            + [19267, 1488, 19267, 14089] * 12
            + [19267, 1488, 19267, 57445] * 12
        )
        data = list(map(record, gold))
        self.assertEqual(report.reversals(data, gold, "base"), [24, 12, 12])
        data[96:] = data[48:96]
        self.assertEqual(report.reversals(data, gold, "base"), [24, 12, 0])

    def test_schedule(self):
        a = list(t.jobs())
        self.assertEqual(len(a), 7)
        self.assertTrue(all(a[1].marker in x.requires for x in a[2:]))
        self.assertTrue(all(u.TEST in x.requires for x in a[3:]))
        jobs = [k for m in report.trial.MODES for k in report.trial.jobs(m)]
        self.assertEqual(len(jobs), 15)
        self.assertTrue(
            all(u.TEST in k.requires and t.b.READY in k.requires for k in jobs)
        )
