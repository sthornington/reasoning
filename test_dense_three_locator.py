import unittest
from unittest.mock import patch

import numpy as np

import dense_three_locator_report as r

s = r.study


class LocatorTest(unittest.TestCase):
    def test_controlled_byte_edits(self):
        raw = b"a" * (s.f.LENGTH + 8 + 9 * s.STRIDE)
        keys = [bytes([i + 1]) * s.STRIDE for i in range(3)]
        data = s.install(raw, keys)
        for arm, expected in (
            (s.CARD, [1, 97, 97]),
            (s.VALUES, [97, 2, 3]),
            (s.BOTH, [1, 2, 3]),
            (s.SWAP, [1, 3, 2]),
        ):
            self.assertEqual([data[arm][s.field(i).start] for i in s.FIELDS], expected)
            unchanged = bytearray(data[arm])
            for field in s.FIELDS:
                unchanged[s.field(field)] = raw[s.field(field)]
            self.assertEqual(unchanged, raw)
        with self.assertRaises(ValueError):
            s.install(raw, keys[:-1])

    def test_mask_and_exact_locations(self):
        keys = np.eye(3, s.f.source.W, dtype="<f4")
        raw = b"a" * (s.f.LENGTH + 8 + 9 * s.STRIDE)
        heads = s.install(raw, [v.tobytes() for v in keys])
        features = np.zeros((2, 4, s.f.source.W), dtype=np.float32)
        features[:, :3, :] = keys
        features[:, 3, :] = 20
        target = np.array([[0, 1, 2], [0, 1, 2]])
        lengths = np.array([3, 4])
        self.assertEqual(
            s.metrics(features, target, lengths, heads[s.BOTH]), [1, 1, 1, 1]
        )
        self.assertEqual(
            s.metrics(features, target, lengths, heads[s.SWAP]), [1, 0, 0, 0]
        )

    def test_training_boundaries(self):
        n = s.capture.N
        x = np.zeros((n, 1, 3), dtype=np.float32)
        labels = np.zeros((n, 3), dtype=np.int32)
        labels[s.capture.TRAIN :] = 1

        def fake(a, b, c):
            self.assertEqual(len(a), s.capture.TRAIN)
            self.assertFalse(b.any())
            self.assertTrue((c == 1).all())
            return np.zeros(3, dtype=np.float32)

        with patch.object(s.f.source.f, "optimize", side_effect=fake):
            self.assertEqual(len(s.learn(x, labels, np.ones(n))), 3)

    def test_plan(self):
        self.assertEqual(len(set(r.milestones())), 12)
        self.assertIn("bridge.locations.data()", s.capture.native.program())
        for c in s.f.cap.CUTS:
            jobs = list(s.jobs(c))
            self.assertEqual(len(jobs), 11)
            self.assertIn(s.capture.job(c).marker, jobs[0].requires)
            self.assertIn(s.d.assisted(c), jobs[1].requires)
            self.assertIn(s.d.sessions.engine.marker(c), jobs[2].requires)
            self.assertEqual(s.sessions.engine.marker(c), jobs[7].marker)
            self.assertNotEqual(s.d.assisted(c), s.probe.assisted(c))
            self.assertEqual(s.head(c, s.RESET), s.d.head(c, s.d.FIT))
