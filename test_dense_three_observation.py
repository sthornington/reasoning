import struct
from unittest import TestCase

import numpy as np

import dense_three_observation_report as r

z, f = r.z, r.fit


class MeasurementTests(TestCase):
    def test_weight_boundaries(self):
        raw = bytearray(868660)
        struct.pack_into("<i", raw, f.parent.previous.POLICY, 45)
        struct.pack_into("<60f", raw, f.START, *range(60))
        raw = bytes(raw)
        zero = f.install(raw, f.ZERO)
        self.assertEqual(zero[: f.STOP - 16], raw[: f.STOP - 16])
        self.assertEqual(zero[f.STOP - 16 : f.STOP], bytes(16))
        self.assertEqual(zero[f.STOP :], raw[f.STOP :])
        flip = f.install(raw, f.INVERT)
        self.assertEqual(f.install(flip, f.INVERT), raw)
        self.assertEqual(f.install(raw, f.RETRAIN, range(56)), zero)
        self.assertRaises(ValueError, f.install, raw, f.RETRAIN, [1] * 55)
        self.assertRaises(ValueError, f.install, raw, f.RETRAIN, [np.nan] * 56)
        self.assertRaises(ValueError, f.install, raw[:-1], f.ZERO)

    def test_offset_features(self):
        x = np.arange(8 * 176, dtype=float).reshape(1, 8, 176)
        a = f.features(x)
        self.assertEqual(a.shape, (1, 8, 56))
        np.testing.assert_array_equal(a[0, 0, :28], np.zeros(28))
        np.testing.assert_array_equal(a[0, 3, :28], x[0, 2, 3:171:6])
        np.testing.assert_array_equal(a[0, 3, 28:], x[0, 6, 3:171:6])
        np.testing.assert_array_equal(a[0, 5, 28:], np.zeros(28))

    def test_held_counts(self):
        qs = r.panel.examples([[f"Name{i}X{j}" for j in range(3)] for i in range(36)])
        out = [([1, 2], q["gold"]) for q in qs]
        rows = r.results(qs, {f.BASE: (out, 12.0, 33.0)}, {"direct": set(range(384))})
        self.assertIn("| sorted | 2 | 192 | 192 | 192 | 48 |", rows)
        self.assertIn("| sorted | direct | 384 | 384 | 384 | 0 | 0 | 0 | 0 | 0 |", rows)

    def test_trial(self):
        self.assertIn(f.READY, z.job().requires)
        self.assertIn(z.previous.READY, z.job().requires)
        self.assertEqual(z.trial.native, z.previous.trial.native)

    def test_only_card_and_action_change_month(self):
        qs = r.crossed.examples([[f"N{i}W{j}" for j in range(3)] for i in range(36)])
        for i, q in enumerate(qs):
            lines = q["user"].splitlines()
            self.assertEqual(lines[4:], qs[i ^ 1]["user"].splitlines()[4:])
            self.assertNotEqual(q["gold"].split()[-1], qs[i ^ 1]["gold"].split()[-1])
            self.assertEqual(q["gold"], qs[i ^ 4]["gold"])
            self.assertEqual(lines[4], qs[i ^ 4]["user"].splitlines()[5])
        bad = [dict(q) for q in qs]
        bad[1]["user"] = bad[1]["user"].replace("Event", "Altered")
        self.assertRaises(ValueError, r.crossed.validate, bad)

    def test_perfect_and_recency(self):
        qs = r.crossed.examples([[f"N{i}W{j}" for j in range(3)] for i in range(36)])
        exact, counts = r.order_score(qs, [(q["gold"], True) for q in qs])
        self.assertEqual(len(exact), 384)
        self.assertEqual(counts, (384, 384, 384, 192, 192, 192, 192, 192, 192, 48))
        last = [
            (qs[i ^ 1]["gold"] if q["order"] == q["above"] else q["gold"], True)
            for i, q in enumerate(qs)
        ]
        _, counts = r.order_score(qs, last)
        self.assertEqual(counts, (192, 192, 192, 0, 192, 0, 0, 96, 0, 0))

    def test_frozen_models_and_controls(self):
        held, direct, long = r.crossed.jobs()
        self.assertIn(z.READY, held.requires)
        self.assertIn(held.marker, direct.requires)
        self.assertIn(direct.marker, long.requires)
        self.assertEqual(r.crossed.trial.native, z.trial.native)
        for p in r.transfer.PANELS:
            a, b, c = r.transfer.jobs(p)
            self.assertIn(z.READY, a.requires)
            self.assertIn(a.marker, b.requires)
            self.assertIn(b.marker, c.requires)
            self.assertIn(z.previous.marker(p, f.BASE), a.requires)
