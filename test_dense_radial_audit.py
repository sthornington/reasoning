"""Synthetic checks for the CPU-only block 11 analysis."""

import math
import unittest
from unittest.mock import patch

import dense_radial_audit as r


class RadialAuditTests(unittest.TestCase):
    def test_projection_and_error(self):
        # Project [1, 13] onto [2, 0]. Orthogonal displacement must disappear.
        s = r.sample(0, 0, "tools opening", [1, -13], [2, 0], [1.75, 3])
        self.assertEqual(s.scale, -0.125)
        self.assertEqual(s.yy - 2 * s.scale * s.xy + s.scale**2 * s.xx, 9)
        self.assertEqual(s.vectors, ())
        with self.assertRaises(ValueError):
            r.sample(0, 0, "", [1], [0], [2])
        with self.assertRaises(ValueError):
            r.sample(0, 0, "", [math.nan], [1], [2])

    def test_capture_layout_and_boundary(self):
        # Two sampled tokens, one FFN and two residual channels per position.
        buf = [0.0] * 120
        buf[2:6] = [1, 0, 2, 0]
        buf[32:36] = [2, 0, 4, 0]
        buf[38:42] = [1, 2, 4, 3]
        rows = [("logic", "fit", [0, 0, 0], [0, 2], 1)]
        with patch.object(r, "HIDDEN", 2):
            a, b = list(r.decode(buf, 1, rows))
            self.assertEqual((a.group, b.group), ("logic earlier", "logic opening"))
            self.assertEqual((a.scale, b.scale), (-0.125, -0.125))
            self.assertEqual(b.vectors, ([4, 0], [0, 3]))
            with self.assertRaises(ValueError):
                list(r.decode(buf[:-1], 1, rows))
            rows[0] = ("logic", "check", [0, 0, 0], [0, 2], 1)
            with self.assertRaises(ValueError):
                list(r.decode(buf, 1, rows))

    def test_constant_generalizes_from_opposite_fold(self):
        samples = [
            r.sample(i, i // 2, "tools opening", [i], [v], [v + y])
            for i, (v, y) in enumerate(((2, 2), (1, 0), (1, -1), (1, -3)))
        ]
        constants, weights = r.controls(samples)
        self.assertEqual(constants, [-2, 0.8])
        for i, (s, w) in enumerate(zip(samples, weights)):
            self.assertEqual(
                w, (0, s.scale, constants[s.fold], samples[i ^ 1].scale, -s.scale)
            )
        with self.assertRaises(ValueError):
            r.controls(samples[:3])

    def test_pair_centering(self):
        raw, centered = r.pair_energy([[1, 5], [3, 6], [3, 8], [7, 9]])
        self.assertEqual((raw, centered), (22, 2))
        self.assertEqual(r.pair_energy([[0], [1], [5], [6]]), (2, 0))
        with self.assertRaises(ValueError):
            r.pair_energy([[1]])

    def test_complete_synthetic_replay(self):
        # Make the fixed correction exact and vary the true logic contrasts.
        rows = []
        for kind, count in (("general", 8), ("tools", 12), ("logic", 24)):
            for j in range(count):
                length = 18 if kind == "tools" else 21
                n = 1 if kind != "tools" else 8 + int(j < 7)
                seq = [0] * (length + n)
                rows.append((kind, "fit", seq, list(range(len(seq))), n))
        samples = []
        for i, (kind, _, seq, indices, n) in enumerate(rows):
            fold = (i if kind == "tools" else i // 2) % 2
            for j in indices:
                step = j - len(seq) + n
                stage = "earlier" if step < 0 else "later" if step else "opening"
                a = (i + 1) ** 2
                samples.append(
                    r.sample(i, fold, f"{kind} {stage}", [a], [1], [1 + (a - 1) / 4])
                )
        data = r.score(samples)
        for scores in data["relative"].values():
            self.assertEqual(scores[0], 1)
            self.assertEqual(scores[1], 0)
            self.assertGreater(scores[3], 0)
            self.assertEqual(scores[4], 4)
        with self.assertRaises(ValueError):
            r.score(samples[:-1])

    def test_changed_capture_rejected(self):
        with (
            patch.object(r.wide, "checked", return_value=[]),
            patch.object(r.narrow, "checked", return_value={"states": "changed"}),
            patch.object(r, "read", return_value={"trace": r.PINS["3.25B"]}),
            self.assertRaises(ValueError),
        ):
            r.sources()

    def test_job_is_cpu_only(self):
        (job,) = r.jobs()
        self.assertEqual(job.marker, r.DONE)
        self.assertEqual(job.command, ("python3", "-B", "dense_radial_audit.py"))
        self.assertIn(r.narrow.STATES, job.requires)
        self.assertIn(r.wide.TRACE, job.requires)


if __name__ == "__main__":
    unittest.main()
