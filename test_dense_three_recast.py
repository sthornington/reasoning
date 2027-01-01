import unittest
from unittest.mock import patch

import numpy as np

import dense_three_recast_report as report

s = report.s
trial = report.trial


class TopicTests(unittest.TestCase):
    def test_thresholds_and_wrong_choices(self):
        events = []
        for index, strength, detector in (
            (0, 1, 0.1),
            (0, 0.2, 1),
            (1, 1, 1),
            (2, 1, 1),
            (3, 1, 1),
        ):
            scores = [0.0] * 23
            scores[index] = strength
            events.append((1, scores, detector))
        self.assertEqual(report.choice_counts(events), ([0, 1, 1], [0, 1, 0]))

    def test_shift_cancels_only_nuisance_axis(self):
        x = np.eye(3)[:1]
        y = np.eye(3)[1:2]
        z = np.eye(3)[2:]
        w = np.arange(72, dtype=float).reshape(24, -1)
        change = s.solve(x, [x + y, x - y], z, w)
        np.testing.assert_allclose(
            (w + change) @ y.T, w @ y.T * s.RIDGE / (2 + s.RIDGE), atol=1e-12
        )
        np.testing.assert_array_equal(change @ np.vstack((x, z)).T, 0)
        for variants in ([x + y], [x + y, x], [x - y, np.vstack((x, x))]):
            with self.assertRaises(ValueError):
                s.solve(x, variants, z, w)

    def test_only_registered_ranges_change(self):
        f = s.f
        parent = bytes(f.LENGTH + 8 + 9 * 4 * f.source.W)
        pos = b"a" * 23 * f.WIDTH + b"d" * f.WIDTH
        neg = b"b" * 24 * f.WIDTH
        with patch.object(
            f.struct, "unpack_from", return_value=(4, f.capture.probe.MINIMUM, 48.0)
        ):
            proposed = s.install(parent, pos, neg)
        self.assertEqual(s.extract(proposed[s.BOTH]), pos)
        self.assertEqual(s.extract(proposed[s.REVERSE]), neg)
        self.assertEqual(
            s.extract(proposed[s.GATE]), bytes(23 * f.WIDTH) + b"d" * f.WIDTH
        )
        self.assertEqual(
            s.extract(proposed[s.SLOTS]), b"a" * 23 * f.WIDTH + bytes(f.WIDTH)
        )
        for v in proposed.values():
            self.assertEqual(len(v), len(parent))
            self.assertEqual(v[: f.OFFSET], parent[: f.OFFSET])
            self.assertEqual(v[s.earlier.NEW.stop : f.LENGTH - f.WIDTH], bytes(f.WIDTH))
            self.assertEqual(v[f.LENGTH :], parent[f.LENGTH :])
        with self.assertRaises(ValueError):
            s.install(parent, pos[:-1], neg)

    def test_held_and_unassisted_separation(self):
        with self.assertRaises(ValueError):
            s.capture.stage(s.data.WIND)
        with self.assertRaises(ValueError):
            trial.inputs(s.sessions.REPLAY)
        qs = [{"gold": t} for t in ("YES 1 2", "FACT P", "WEB 1", "NO 1 2")]
        self.assertEqual(
            report.groups(qs), {"catalog": {1}, "date": {2}, "decision": {0, 3}}
        )
        with self.assertRaises(ValueError):
            report.groups([{"gold": "WRONG"}])
        self.assertEqual(
            report.scoring.success(
                [("YES 1 2", False), ("FACT P", True), ("WEB", True), ("NO 1 2", True)],
                qs,
            ),
            {1, 3},
        )

    def test_independent_files_and_restoration(self):
        names = set()
        for c in s.f.cap.CUTS:
            jobs = [*s.capture.jobs(c), s.fit_job(c), *s.jobs(c), *trial.jobs(c)]
            self.assertEqual(len(jobs), 18)
            for j in jobs:
                self.assertNotIn(j.marker, names)
                names.add(j.marker)
            self.assertIn(trial.marker(c), names)
            self.assertEqual(s.head(c, s.BASE), s.head(c, s.RESET))
            self.assertEqual(s.head(c, s.BASE), s.earlier.head(c, s.earlier.JOINT))
            self.assertEqual(len({s.head(c, a) for a in s.ORDER}), 5)
            self.assertIn(s.sessions.engine.marker(c), names)
            self.assertFalse(
                set(names)
                & {
                    s.earlier.sessions.engine.stage(c).marker(a)
                    for a in s.earlier.ORDER
                }
            )
