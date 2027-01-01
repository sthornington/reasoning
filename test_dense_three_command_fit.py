import struct
import unittest

import numpy as np

import dense_three_command_fit_report as r

f = r.fit


class CommandRefitTests(unittest.TestCase):
    def test_partial_answers(self):
        self.assertEqual(
            r.parts(" NO 012 7.00", "YES", "012", 7.0),
            {"total": 1, "verdict": 1, "right": 0, "card": 1, "magnitude": 1},
        )
        self.assertEqual(
            r.parts("YES012 107.0", "YES", "012", 7.0),
            {"total": 1, "verdict": 0, "right": 0, "card": 0, "magnitude": 0},
        )
        self.assertEqual(r.parts("YES.", "YES", "012", 7.0)["right"], 1)

    def test_exact_payload_preservation(self):
        source = bytearray(f.LENGTH + 8 + 9 * 4 * f.source.W)
        struct.pack_into("<iff", source, 11280, 4, 0.35, 48)
        source[f.LENGTH :] = b"q" * (len(source) - f.LENGTH)
        source[f.LENGTH - 2 * f.WIDTH : f.LENGTH - f.WIDTH] = b"r" * f.WIDTH
        parent = bytes(source)
        rows = b"".join(bytes([i + 1]) * f.WIDTH for i in range(23))
        gate = b"g" * f.WIDTH
        got = f.install(parent, rows, gate)
        for a, raw in got.items():
            self.assertEqual(len(raw), len(parent))
            self.assertEqual(raw[: f.OFFSET], parent[: f.OFFSET])
            self.assertEqual(raw[f.LENGTH :], parent[f.LENGTH :])
            self.assertEqual(
                raw[f.LENGTH - 2 * f.WIDTH : f.LENGTH - f.WIDTH], b"r" * f.WIDTH
            )
            self.assertEqual(
                raw[f.LENGTH - f.WIDTH : f.LENGTH],
                parent[f.LENGTH - f.WIDTH : f.LENGTH] if a == f.SLOTS else gate,
            )
        self.assertEqual(got[f.BOTH][f.OFFSET : f.OFFSET + len(rows)], rows)
        self.assertEqual(
            got[f.GATE][: f.LENGTH - f.WIDTH], parent[: f.LENGTH - f.WIDTH]
        )
        self.assertEqual(got[f.SWAP][f.OFFSET], 2)
        self.assertEqual(got[f.SWAP][f.OFFSET + f.WIDTH], 1)
        self.assertEqual(
            got[f.SWAP][f.OFFSET + 2 * f.WIDTH :], got[f.BOTH][f.OFFSET + 2 * f.WIDTH :]
        )
        with self.assertRaises(ValueError):
            f.install(parent, rows, gate[:-1])

    def test_training_does_not_read_held_labels(self):
        roles = np.array([*range(23), -1, 4, 17])
        x = np.eye(len(roles))
        train = np.arange(len(x)) < 24
        a, b = f.learn(x, roles, train)
        roles[-2:] = [8, 2]
        c, d = f.learn(x, roles, train)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)
        self.assertEqual(a.shape, (23, len(x)))
        self.assertTrue(np.all(a[:, 23:] == 0))
        self.assertTrue(np.all(b[23:] == 0))
        self.assertTrue(np.all(b[:23] > 0.7))

    def test_plan(self):
        for c in f.cap.CUTS:
            jobs = list(r.study.jobs(c))
            self.assertEqual(len(jobs), 10)
            self.assertEqual(jobs[6].marker, r.study.engine.marker(c))
            self.assertTrue(all(jobs[6].marker in j.requires for j in jobs[7:]))
            self.assertEqual(f.head(c, f.RESET), f.head(c, f.BASE))
            self.assertEqual(f.head(c, f.BASE), f.old.head(c, f.old.ROUTE))
        self.assertEqual(len(set(r.milestones())), 10)
